"""Variable-length FlashAttention helpers for FoxNovo inference.

The valid peak tokens of every spectrum in a batch are packed into one
``[total_valid_tokens, dim]`` tensor, and FlashAttention's varlen kernel runs
encoder self-attention and decoder cross-attention directly on that packed
representation.  Padding positions are never attended to and, more
importantly, they are not processed by the encoder transformer layers at all.

The helper functions reuse the parameters of the original
``torch.nn.TransformerEncoderLayer`` / ``TransformerDecoderLayer`` modules
(``self_attn``, ``linear1/2``, ``norm1/2/3``, ``dropout*``) without adding or
renaming any parameter.  Checkpoints trained with the original padded model
therefore load with the exact same ``state_dict`` keys and shapes.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

try:
    from flash_attn import flash_attn_varlen_func

    FLASH_ATTN_AVAILABLE = True
except (ImportError, OSError, RuntimeError):
    flash_attn_varlen_func = None
    FLASH_ATTN_AVAILABLE = False


class FlashAttentionError(RuntimeError):
    """An optional flash-attn call failed and can be retried with PyTorch."""


def _flash_dtype(dtype: torch.dtype) -> torch.dtype:
    """FlashAttention-2 supports fp16/bf16 only; use fp16 by default for fp32 models.

    ``FOXNOVO_FLASH_DTYPE=bf16`` selects bf16 attention compute instead.
    """
    if dtype == torch.float32:
        choice = os.environ.get("FOXNOVO_FLASH_DTYPE", "fp16").lower()
        return torch.bfloat16 if choice in ("bf16", "bfloat16") else torch.float16
    return dtype


def pack_valid_tokens(
    x: torch.Tensor, valid_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Pack ``[B, S, D]`` tokens selected by ``valid_mask`` (``[B, S]``, True = valid).

    Returns the packed ``[total_valid, D]`` tensor, cumulative sequence lengths
    (``int32``, ``[B+1]``) and the maximum valid sequence length in the batch.
    """
    lengths = valid_mask.sum(dim=1).to(torch.int32)
    cu_seqlens = torch.zeros(lengths.numel() + 1, dtype=torch.int32, device=x.device)
    cu_seqlens[1:] = torch.cumsum(lengths, dim=0)
    max_seqlen = int(lengths.max().item())
    return x[valid_mask], cu_seqlens, max_seqlen


def unpack_to_padded(packed: torch.Tensor, valid_mask: torch.Tensor, seq_len: int) -> torch.Tensor:
    """Scatter packed ``[total_valid, D]`` tokens back into zero-padded ``[B, S, D]``."""
    out = packed.new_zeros(valid_mask.shape[0], seq_len, packed.shape[-1])
    out[valid_mask] = packed
    return out


def _flash_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p):
    if flash_attn_varlen_func is None:
        raise ImportError(
            "flash-attn is required for variable-length FlashAttention; install with: "
            "pip install flash-attn --no-build-isolation"
        )
    compute_dtype = _flash_dtype(q.dtype)
    q = q.to(compute_dtype).contiguous()
    k = k.to(compute_dtype).contiguous()
    v = v.to(compute_dtype).contiguous()
    try:
        return flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p=dropout_p,
        )
    except torch.cuda.OutOfMemoryError:
        raise
    except (RuntimeError, ImportError, OSError, TypeError, ValueError, AssertionError) as exc:
        # Do not retry on a corrupted CUDA context or memory exhaustion.
        fatal = ("device-side assert", "illegal memory access", "out of memory", "launch failure")
        if any(msg in str(exc).lower() for msg in fatal):
            raise
        raise FlashAttentionError(str(exc)) from exc


def _self_attention_varlen(layer, x: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int):
    """Packed self-attention using the existing ``layer.self_attn`` projection weights."""
    sa = layer.self_attn
    embed_dim = sa.embed_dim
    n_head = sa.num_heads
    head_dim = embed_dim // n_head
    total = x.shape[0]

    # Same packed projection as nn.MultiheadAttention when q is k is v.
    qkv = F.linear(x, sa.in_proj_weight, sa.in_proj_bias)
    q, k, v = qkv.chunk(3, dim=-1)
    q = q.reshape(total, n_head, head_dim)
    k = k.reshape(total, n_head, head_dim)
    v = v.reshape(total, n_head, head_dim)

    dropout_p = layer.dropout1.p if layer.training else 0.0
    out = _flash_varlen(
        q,
        k,
        v,
        cu_seqlens,
        cu_seqlens,
        max_seqlen,
        max_seqlen,
        dropout_p,
    )
    out = out.to(x.dtype).reshape(total, embed_dim)
    return F.linear(out, sa.out_proj.weight, sa.out_proj.bias)


def encoder_layer_forward_varlen(
    layer,
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
) -> torch.Tensor:
    """``TransformerEncoderLayer.forward`` (post-norm) on packed tokens."""
    if layer.norm_first:
        raise NotImplementedError("varlen path assumes a post-norm TransformerEncoderLayer")
    sa_out = layer.dropout1(_self_attention_varlen(layer, x, cu_seqlens, max_seqlen))
    x = layer.norm1(x + sa_out)
    x = layer.norm2(x + layer._ff_block(x))
    return x


def decoder_layer_forward_varlen(
    layer,
    x: torch.Tensor,
    memory_packed: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_k: int,
    tgt_key_padding_mask: torch.Tensor | None = None,
    tgt_mask: torch.Tensor | None = None,
    memory_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """``TransformerDecoderLayer.forward`` (post-norm) with packed cross-attention.

    Self-attention over the fixed-length peptide queries is kept as the
    original PyTorch MultiheadAttention call; cross-attention uses the packed
    valid encoder tokens (``memory_packed``) with FlashAttention varlen.
    """
    if layer.norm_first:
        raise NotImplementedError("varlen path assumes a post-norm TransformerDecoderLayer")
    if memory_mask is not None:
        raise NotImplementedError("varlen cross-attention does not support memory_mask")

    b, t, d = x.shape
    sa_out = layer.self_attn(
        x,
        x,
        x,
        attn_mask=tgt_mask,
        key_padding_mask=tgt_key_padding_mask,
        is_causal=False,
        need_weights=False,
    )[0]
    x = layer.norm1(x + layer.dropout1(sa_out))

    mha = layer.multihead_attn
    n_head = mha.num_heads
    head_dim = d // n_head
    # Match nn.MultiheadAttention._in_projection_packed for key is value.
    w_q, w_kv = mha.in_proj_weight.split([d, 2 * d], dim=0)
    if mha.in_proj_bias is None:
        b_q = b_kv = None
    else:
        b_q, b_kv = mha.in_proj_bias.split([d, 2 * d], dim=0)

    q = F.linear(x, w_q, b_q).reshape(b * t, n_head, head_dim)
    kv = F.linear(memory_packed, w_kv, b_kv)
    k, v = kv.chunk(2, dim=-1)
    total_k = memory_packed.shape[0]
    k = k.reshape(total_k, n_head, head_dim)
    v = v.reshape(total_k, n_head, head_dim)

    cu_seqlens_q = (torch.arange(b + 1, dtype=torch.int32, device=x.device) * t).to(torch.int32)
    dropout_p = layer.dropout2.p if layer.training else 0.0
    out = _flash_varlen(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        t,
        max_seqlen_k,
        dropout_p,
    )
    out = out.to(x.dtype).reshape(b, t, d)
    out = layer.dropout2(F.linear(out, mha.out_proj.weight, mha.out_proj.bias))
    x = layer.norm2(x + out)
    x = layer.norm3(x + layer._ff_block(x))
    return x
