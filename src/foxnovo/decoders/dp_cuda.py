"""CUDA-accelerated FoxNovo DP beam decoder.

PyTorch builds for the visible GPU architectures on first use. The default
PyTorch extension cache can be overridden with FOXNOVO_DP_CUDA_BUILD_DIR.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import torch

from foxnovo.constants import WATER_MASS

logger = logging.getLogger(__name__)

_MODULE = None
_LOAD_ERROR: str | None = None


def cuda_dp_available() -> bool:
    return torch.cuda.is_available()


def _get_module():
    global _MODULE, _LOAD_ERROR
    if _MODULE is not None:
        return _MODULE
    if _LOAD_ERROR is not None:
        raise RuntimeError(_LOAD_ERROR)

    from torch.utils.cpp_extension import load

    source = Path(__file__).with_name("dp_cuda_kernel.cu")
    build_dir = os.environ.get("FOXNOVO_DP_CUDA_BUILD_DIR") or None
    try:
        if build_dir:
            Path(build_dir).mkdir(parents=True, exist_ok=True)
        _MODULE = load(
            name="foxnovo_dp_cuda",
            sources=[str(source)],
            build_directory=build_dir,
            extra_cflags=["/O2"] if os.name == "nt" else ["-O3"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    except Exception as exc:  # pragma: no cover - depends on local toolchain
        # Keeping an exception alive would also retain the first batch's tensors.
        _LOAD_ERROR = str(exc)
        raise
    logger.info("Loaded FoxNovo CUDA DP extension from %s", _MODULE.__file__)
    return _MODULE


def find_top_sequence_cuda(dp_decoder, logits: torch.Tensor, precursors_masses):
    """CUDA counterpart of ``DP_Decoder.find_top_sequence``.

    Parameters
    ----------
    dp_decoder : DP_Decoder
        Object providing ``_idx2mass``, ``_idx2aa``, ``target_lengths``,
        ``top_k``, ``top_k_output``, ``eos_idx``, ``mass_tol`` and ``ppm``.
    logits : torch.Tensor
        Encoder/decoder logits of shape ``[B, L, V]`` on CUDA.
    precursors_masses : torch.Tensor or np.ndarray
        Precursor neutral masses, shape ``[B]``.

    Returns
    -------
    tuple
        Same tuple as the CPU path: ``(final_seqs, seqs_list, scores_list, valid_mask)``.
    """
    if not logits.is_cuda:
        raise ValueError("find_top_sequence_cuda requires a CUDA logits tensor")
    module = _get_module()

    logits = logits.to(dtype=torch.float32).contiguous()
    masked = logits.clone()
    masked[..., 0] = -1e9
    probs = torch.softmax(masked, dim=-1)
    log_probs = torch.log(probs + 1e-10).contiguous()

    if isinstance(precursors_masses, torch.Tensor):
        precursor_mass = precursors_masses.to(
            device=logits.device, dtype=torch.float32
        ).contiguous()
    else:
        precursor_mass = torch.as_tensor(
            np.asarray(precursors_masses), device=logits.device, dtype=torch.float32
        ).contiguous()
    idx2mass = torch.as_tensor(
        np.asarray(dp_decoder._idx2mass), device=logits.device, dtype=torch.float32
    ).contiguous()
    target_lengths = torch.as_tensor(
        np.asarray(dp_decoder.target_lengths), device=logits.device, dtype=torch.int32
    ).contiguous()

    out_seqs, out_scores, out_counts = module.decode(
        log_probs,
        precursor_mass,
        idx2mass,
        target_lengths,
        int(dp_decoder.top_k),
        int(dp_decoder.top_k_output),
        int(dp_decoder.eos_idx),
        float(dp_decoder.mass_tol),
        float(dp_decoder.ppm),
        float(WATER_MASS),
    )

    out_seqs_np = out_seqs.cpu().numpy()
    out_scores_np = out_scores.cpu().numpy()
    out_counts_np = out_counts.cpu().numpy()
    b = out_counts_np.shape[0]
    idx2aa = dp_decoder._idx2aa
    eos = int(dp_decoder.eos_idx)

    seqs_list = []
    scores_list = []
    final_seqs = []
    valid_mask = np.zeros(b, dtype=np.int8)
    for i in range(b):
        n = int(out_counts_np[i])
        if n <= 0:
            seqs_list.append(np.empty((0, out_seqs_np.shape[2]), dtype=np.int8))
            scores_list.append(np.empty(0, dtype=np.float32))
            final_seqs.append([])
            continue
        valid_mask[i] = 1
        seqs = out_seqs_np[i, :n].copy()
        scores = out_scores_np[i, :n].copy()
        translated = []
        for s in seqs:
            stop = np.flatnonzero(s == eos)
            end = int(stop[0]) if len(stop) else len(s)
            translated.append("".join(idx2aa[s[:end]]))
        seqs_list.append(seqs)
        scores_list.append(scores)
        final_seqs.append(translated)
    return final_seqs, seqs_list, scores_list, valid_mask
