import torch
from torch import nn

from foxnovo.encoders.base_encoders import FloatEncoder, PositionalEncoder
from foxnovo.model.flash_varlen import (
    FLASH_ATTN_AVAILABLE,
    decoder_layer_forward_varlen,
    pack_valid_tokens,
)


class PeptideNARDecoder(nn.Module):
    """
    Deep Learning-based Decoder
    """

    def __init__(
        self,
        dim_model: int = 512,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 9,
        drop_out: float = 0.0,
        pos_encoder: bool = True,
        max_charge: int = 5,
        max_length: int = 14,
        num_classes: int = 20,
        use_varlen_flash_attn: bool = True,
    ):
        nn.Module.__init__(self)
        self.max_length = max_length
        self.num_classes = num_classes
        self.dim_model = dim_model
        # Use packed variable-length FlashAttention cross-attention during
        # eval/inference when flash-attn is installed. Training keeps the
        # original padded TransformerDecoder path unchanged.
        self.use_varlen_flash_attn = bool(use_varlen_flash_attn and FLASH_ATTN_AVAILABLE)
        if pos_encoder:
            self.pos_encoder = PositionalEncoder(dim_model)
        else:
            self.pos_encoder = torch.nn.Identity()
        self.charge_encoder = torch.nn.Embedding(max_charge, dim_model)
        self.mass_encoder = FloatEncoder(dim_model)

        "Transformer NAR Decoder"
        layer = torch.nn.TransformerDecoderLayer(
            d_model=dim_model,
            nhead=n_head,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            dropout=drop_out,
        )

        self.transformer_decoder = torch.nn.TransformerDecoder(layer, num_layers=n_layers)
        self.final = torch.nn.Linear(dim_model, num_classes + 1)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(
        self,
        memory: torch.Tensor,
        precursors: torch.Tensor,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        forward: generate logits

        Args:
            precursors: [B, 5] precursor_mass, precursor_charge
            memory: [B, L_mem, D] encoder output
            memory_key_padding_mask: [B, L_mem] mask

        Returns:
            logits: [B, L_tgt, num_classes+1] logits
        """
        masses = self.mass_encoder(precursors[:, None, 0])
        charges = self.charge_encoder(precursors[:, 1].int() - 1)
        precursors = masses + charges[:, None, :]
        tgt = precursors.repeat(1, self.max_length + 1, 1)
        tgt_key_padding_mask = tgt.sum(axis=2) == 0
        tgt = self.pos_encoder(tgt)

        if self.use_varlen_flash_attn and not self.training and memory.is_cuda:
            if memory_key_padding_mask is not None:
                valid_memory = ~memory_key_padding_mask.bool()
            else:
                valid_memory = torch.ones(
                    memory.shape[0], memory.shape[1], dtype=torch.bool, device=memory.device
                )
            memory_packed, cu_seqlens_k, max_seqlen_k = pack_valid_tokens(memory, valid_memory)
            dec_out = tgt
            for layer in self.transformer_decoder.layers:
                dec_out = decoder_layer_forward_varlen(
                    layer,
                    dec_out,
                    memory_packed,
                    cu_seqlens_k,
                    max_seqlen_k,
                    tgt_key_padding_mask=tgt_key_padding_mask,
                )
            if self.transformer_decoder.norm is not None:
                dec_out = self.transformer_decoder.norm(dec_out)
            return self.final(dec_out)

        dec_out = self.transformer_decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=None,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        logits = self.final(dec_out)
        return logits
