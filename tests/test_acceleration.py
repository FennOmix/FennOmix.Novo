import shutil
import unittest
from unittest.mock import patch

import numpy as np
import torch

from foxnovo.constants import WATER_MASS
from foxnovo.decoders.dp_decoder import DP_Decoder
from foxnovo.model import flash_varlen as flash


class AccelerationTests(unittest.TestCase):
    def test_single_peak_batches(self):
        from foxnovo.encoders.spectrum_encoder import SpectrumEncoder

        encoder = SpectrumEncoder(dim_model=32, n_head=2, n_layers=1).eval()
        with torch.inference_mode():
            for size in (1, 16):
                spectra = torch.tensor([[[101.5, 1.0]]]).repeat(size, 1, 1)
                memory, mask = encoder(spectra)
                self.assertEqual(memory.shape, (size, 2, 32))
                self.assertEqual(mask.shape, (size, 2))
                self.assertTrue(torch.isfinite(memory).all())

    def test_auto_sizing(self):
        from foxnovo.model.config import ModelConfig

        cfg = ModelConfig(device="cpu")
        for cpus, expected in [
            (1, (1, 1, 32)),
            (4, (1, 3, 32)),
            (16, (2, 3, 64)),
            (128, (8, 3, 64)),
        ]:
            with patch("foxnovo.model.config._cpu_budget", return_value=cpus):
                selected = cfg.resolved()
                self.assertEqual(
                    (selected.cpu_process, selected.cpu_threads, selected.eval_batch_size), expected
                )
        self.assertEqual(cfg.cpu_process, "auto")
        self.assertEqual(ModelConfig(device="cuda:1").resolved().eval_batch_size, 256)
        self.assertEqual(ModelConfig(device="mps").resolved().eval_batch_size, 256)
        with self.assertRaises(ValueError):
            ModelConfig(cpu_threads=0).resolved()

    def test_flash_kernel_errors(self):
        q = torch.ones(2, 1, 8)
        cu = torch.tensor([0, 2], dtype=torch.int32)
        for error, expected in (
            (RuntimeError("unsupported kernel"), flash.FlashAttentionError),
            (torch.cuda.OutOfMemoryError(), torch.cuda.OutOfMemoryError),
            (RuntimeError("CUDA error: an illegal memory access"), RuntimeError),
        ):
            with (
                patch.object(flash, "flash_attn_varlen_func", side_effect=error),
                self.assertRaises(expected) as ctx,
            ):
                flash._flash_varlen(q, q, q, cu, cu, 2, 2, 0)
            self.assertIs(type(ctx.exception), expected)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @torch.inference_mode()
    def test_flash_retry_whole_batch(self):
        from foxnovo.model.config import AA_MASS
        from foxnovo.model.foxnovo import FoxNovoNARModel

        model = (
            FoxNovoNARModel(
                dim_model=64,
                dim_feedforward=128,
                n_layers=1,
                n_head=2,
                residues=AA_MASS,
                use_varlen_flash_attn=False,
            )
            .cuda()
            .eval()
        )
        x = torch.tensor([[[101.0, 0.5], [0.0, 0.0]], [[80.0, 0.4], [90.0, 0.5]]], device="cuda")
        prec = torch.tensor([[850.0, 2.0, 426.0], [970.0, 2.0, 486.0]], device="cuda")
        scans = [5, 7]
        expected = model(x, prec, scans)[0]
        for layer in (model.encoder, model.decoder):
            layer.use_varlen_flash_attn = True
            with (
                patch.object(
                    flash, "flash_attn_varlen_func", side_effect=RuntimeError("incompatible")
                ) as kernel,
                self.assertLogs("foxnovo.model.foxnovo", level="WARNING"),
            ):
                for _ in range(2):
                    logits, ids, _ = model(x, prec, scans)
                    torch.testing.assert_close(logits, expected)
                    self.assertEqual(ids, scans)
            kernel.assert_called_once()
            self.assertFalse(model.encoder.use_varlen_flash_attn)
            self.assertFalse(model.decoder.use_varlen_flash_attn)

    def test_bucket_tail_and_identity(self):
        from torch.utils.data import DataLoader

        from foxnovo.model.denovo import PeakCountBatches

        rows = [([0] * n, i) for i, n in enumerate([3, 1, 4, 2, 8, 6, 7])]
        loader = DataLoader(rows, batch_size=2, collate_fn=lambda group: [r[1] for r in group])
        batches = PeakCountBatches(loader, 5)
        self.assertEqual(len(batches), 4)
        self.assertEqual(list(batches), [[1, 3], [0, 2], [5, 6], [4]])

    def test_prediction_overrides(self):
        from tempfile import TemporaryDirectory

        from foxnovo.api_denovo import DeNovoAPI, create_parser

        api = DeNovoAPI(model_weights="test.ckpt")
        with (
            TemporaryDirectory() as folder,
            patch("foxnovo.model.denovo.ModelRunner") as runner,
            patch("foxnovo.model.config.setup_runtime"),
        ):
            api.predict(
                folder,
                folder,
                device="cpu",
                use_cuda_dp=False,
                use_varlen_flash_attn=False,
                cpu_process=2,
                cpu_threads=4,
                eval_batch_size=64,
            )
            cfg = runner.call_args.args[0]
            self.assertEqual(
                (cfg.device, cfg.cpu_process, cfg.cpu_threads, cfg.eval_batch_size),
                ("cpu", 2, 4, 64),
            )
            self.assertFalse(cfg.use_cuda_dp)
            self.assertFalse(cfg.use_varlen_flash_attn)
            self.assertTrue(api.config.config.use_cuda_dp)
        flags = [
            "predict",
            "--model-weights",
            "test",
            "--predict-folder",
            "a",
            "--output-folder",
            "b",
        ]
        parser = create_parser()
        self.assertIsNone(parser.parse_args(flags).use_cuda_dp)
        args = parser.parse_args(flags + ["--no-cuda-dp", "--varlen-flash-attn"])
        self.assertEqual((args.use_cuda_dp, args.use_varlen_flash_attn), (False, True))
        self.assertEqual(parser.parse_args(flags + ["--cpu-process", "auto"]).cpu_process, "auto")

    def test_packed_layers(self):
        def reference(q, k, v, cq, ck, *args):
            parts = []
            for i in range(len(cq) - 1):
                a = q[cq[i] : cq[i + 1]].transpose(0, 1)
                b = k[ck[i] : ck[i + 1]].transpose(0, 1)
                c = v[ck[i] : ck[i + 1]].transpose(0, 1)
                parts.append(
                    torch.nn.functional.scaled_dot_product_attention(a, b, c).transpose(0, 1)
                )
            return torch.cat(parts)

        self.enterContext(patch.object(flash, "_flash_varlen", reference))
        enc = torch.nn.TransformerEncoderLayer(16, 2, batch_first=True).eval()
        dec = torch.nn.TransformerDecoderLayer(16, 2, batch_first=True).eval()
        x = torch.randn(2, 3, 16)
        valid = torch.tensor([[True, False, False], [True, True, True]])
        packed, cu, size = flash.pack_valid_tokens(x, valid)
        assert cu.tolist() == [0, 1, 4]
        actual = flash.encoder_layer_forward_varlen(enc, packed, cu, size)
        torch.testing.assert_close(actual, enc(x, src_key_padding_mask=~valid)[valid])
        tgt = torch.randn(2, 4, 16)
        out = flash.decoder_layer_forward_varlen(dec, tgt, packed, cu, size)
        torch.testing.assert_close(out, dec(tgt, x, memory_key_padding_mask=~valid))

    def test_forced_cuda_never_falls_back(self):
        dp = DP_Decoder(residues={"A": 71.0}, eos_idx=2, top_k=1)
        with self.assertRaisesRegex(ValueError, "CUDA logits"):
            dp.find_top_sequence(torch.zeros(1, 3, 3), [160.0], use_cuda=True)

    def test_unavailable_build_tool_is_cached(self):
        from foxnovo.decoders import dp_cuda

        with (
            patch.object(dp_cuda, "_MODULE", None),
            patch.object(dp_cuda, "_LOAD_ERROR", None),
            patch(
                "torch.utils.cpp_extension.load", side_effect=RuntimeError("missing Ninja")
            ) as build,
        ):
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "missing Ninja"):
                    dp_cuda._get_module()
            build.assert_called_once()

    def test_device(self):
        from foxnovo.model.config import Config, ModelConfig

        with patch("torch.cuda.is_available", return_value=False):
            for available in (True, False):
                with patch("torch.backends.mps.is_available", return_value=available):
                    cfg = Config(config=ModelConfig(device="auto"))
                    self.assertEqual(cfg.device.type, "mps" if available else "cpu")

    def test_cpu(self):
        self.check_dp(False)

    def test_cuda(self):
        self.check_dp(True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fallback(self):
        with (
            patch("foxnovo.decoders.dp_cuda.find_top_sequence_cuda", side_effect=RuntimeError),
            self.assertLogs("foxnovo.decoders.dp_decoder", level="WARNING"),
        ):
            self.check_dp(True, automatic=True)

    def check_dp(self, cuda, automatic=False):
        if (
            cuda
            and not automatic
            and not (torch.cuda.is_available() and shutil.which("nvcc") and shutil.which("ninja"))
        ):
            self.skipTest("CUDA DP requires GPU, nvcc and ninja")
        dp = DP_Decoder(
            residues={"A": 71.0}, eos_idx=2, top_k=1, top_k_output=1, min_length=2, max_length=2
        )
        logits = torch.tensor([[[0.0, 4.0, 1.0], [0.0, 4.0, 1.0], [0.0, 1.0, 4.0]]]).repeat(2, 1, 1)
        masses = np.array([142 + WATER_MASS, 500], dtype=np.float32)
        seq, _, scores, valid = dp.find_top_sequence(
            logits.cuda() if cuda else logits, masses, use_cuda=None if automatic else cuda
        )
        assert valid.tolist() == [1, 0]
        assert seq[0][0] == "AA"
        self.assertAlmostEqual(scores[0][0], -np.log1p(np.exp(-3)), delta=1e-5)
