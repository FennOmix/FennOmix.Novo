import torch

from foxnovo.encoders.base_encoders import PeakEncoder, TokenizerEncoder
from foxnovo.model.flash_varlen import FLASH_ATTN_AVAILABLE, encoder_layer_forward_varlen


class SpectrumEncoder(torch.nn.Module):
    def __init__(
        self,
        dim_model: int = 128,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 1,
        dropout: float = 0,
        peak_encoder: bool = True,
        dim_intensity: int | None = None,
        peaks_max_int: int = 3000,
        use_varlen_flash_attn: bool = True,
    ):
        super().__init__()
        self.dim_model = dim_model
        self.peaks_max_int = peaks_max_int
        # Use packed variable-length FlashAttention during eval/inference when
        # flash-attn is installed. Training keeps the original padded path.
        self.use_varlen_flash_attn = bool(use_varlen_flash_attn and FLASH_ATTN_AVAILABLE)
        self.tokenizer_encoder = TokenizerEncoder(
            dim_model=self.dim_model, peaks_max_int=self.peaks_max_int, padding_idx=0
        )
        if peak_encoder:
            self.peak_encoder = PeakEncoder(
                dim_model,
                dim_intensity=dim_intensity,
            )
        else:
            self.peak_encoder = torch.nn.Linear(2, dim_model)
        self.latent_spectrum = torch.nn.Parameter(torch.randn(1, 1, dim_model))
        torch.nn.Linear(dim_model * 4, dim_model)
        layer = torch.nn.TransformerEncoderLayer(
            d_model=dim_model,
            nhead=n_head,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            dropout=dropout,
        )
        self.transformer_encoder = torch.nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
        )
        self.tokenizer_encoder.input_proj = torch.nn.Linear(4 * dim_model, dim_model)

    def forward(
        self, spectra: torch.Tensor, precursors: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        zeros = ~spectra.sum(dim=2).bool()
        if self.use_varlen_flash_attn and not self.training and spectra.is_cuda:
            return self._forward_varlen(spectra, zeros)

        int_token_embedding, dec_token_embedding = self.tokenizer_encoder(spectra)
        mask = [
            torch.tensor([[False]] * spectra.shape[0]).type_as(zeros),
            zeros,
        ]
        mask = torch.cat(mask, dim=1)
        peaks = self.peak_encoder(spectra)
        x1 = torch.cat([peaks, int_token_embedding], dim=-1)
        x2 = torch.cat([peaks, dec_token_embedding], dim=-1)
        fused_spectra = torch.cat([x1, x2], dim=-1)
        peaks = self.tokenizer_encoder.input_proj(fused_spectra)
        latent_spectra = self.latent_spectrum.expand(peaks.shape[0], -1, -1)
        peaks = torch.cat([latent_spectra, peaks], dim=1)
        return self.transformer_encoder(peaks, src_key_padding_mask=mask), mask

    def _forward_varlen(
        self, spectra: torch.Tensor, zeros: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Eval/inference path that never materializes padded peak tokens.

        Peak embedding, tokenizer embeddings and the input projection are
        computed only for valid peaks; the latent token is prepended per
        spectrum and the existing TransformerEncoder layers run on the packed
        [latent_0, valid_peaks_0, latent_1, valid_peaks_1, ...] representation.
        """
        b, p, _ = spectra.shape
        device = spectra.device
        valid_peaks = ~zeros  # [B, P], True for real/sentinel peaks

        peak_input = spectra[valid_peaks].unsqueeze(0)  # [1, N_valid, 2]
        int_embedding, dec_embedding = self.tokenizer_encoder(peak_input)
        peak_embedding = self.peak_encoder(peak_input)
        x1 = torch.cat([peak_embedding, int_embedding], dim=-1)
        x2 = torch.cat([peak_embedding, dec_embedding], dim=-1)
        fused = torch.cat([x1, x2], dim=-1)
        peak_tokens = self.tokenizer_encoder.input_proj(fused).squeeze(0)  # [N_valid, D]
        n_valid = peak_tokens.shape[0]

        peak_lengths = valid_peaks.sum(dim=1).to(torch.int32)
        seqlens = peak_lengths + 1  # + latent token
        cu_seqlens = torch.zeros(b + 1, dtype=torch.int32, device=device)
        cu_seqlens[1:] = torch.cumsum(seqlens, dim=0)
        max_seqlen = int(seqlens.max().item())
        total = n_valid + b
        starts = cu_seqlens[:-1].long()
        keep = torch.ones(total, dtype=torch.bool, device=device)
        keep[starts] = False

        latent = self.latent_spectrum.expand(b, -1, -1).reshape(b, self.dim_model)
        packed = peak_tokens.new_zeros(total, self.dim_model)
        packed[keep] = peak_tokens
        packed[starts] = latent
        for layer in self.transformer_encoder.layers:
            packed = encoder_layer_forward_varlen(layer, packed, cu_seqlens, max_seqlen)
        if self.transformer_encoder.norm is not None:
            packed = self.transformer_encoder.norm(packed)

        latent_out = packed[starts]
        peak_out = packed[keep]
        peak_memory = peak_tokens.new_zeros(b * p, self.dim_model)
        peak_memory[valid_peaks.reshape(-1)] = peak_out
        memory = torch.cat([latent_out.unsqueeze(1), peak_memory.view(b, p, self.dim_model)], dim=1)
        mask = torch.cat([zeros.new_zeros((b, 1)), zeros], dim=1)
        return memory, mask

    @property
    def device(self):
        return next(self.parameters()).device
