# Optional inference acceleration

Set `use_varlen_flash_attn: true` and/or `use_cuda_dp: true` in the model
configuration. Both default to true on compatible CUDA inputs. Set either
to false for comparisons. CPU and MPS use PyTorch attention and Numba DP.
Device auto-selection prefers CUDA, then MPS, then CPU. Training attention stays padded.
FlashAttention requires a compatible flash-attn 2 installation and GPU.
It uses FP16 for FP32 inputs by default (`FOXNOVO_FLASH_DTYPE=bf16` selects BF16).
Check both encoder and decoder flags before benchmarking since missing
flash-attn disables packing. Validate recall against the same checkpoint.

The wheel ships CUDA DP source only. On the first CUDA DP call, PyTorch
builds for the visible CUDA architectures and caches the module. Identical
GPUs share the same build. Keep Ninja, the CUDA toolkit (nvcc), and a host
compiler (MSVC on Windows, GCC on Linux) installed for JIT use.
PyTorch manages the default cache. Set `FOXNOVO_DP_CUDA_BUILD_DIR` to use a
specific writable directory, preferably separate for each environment.
An unavailable compiler or a failed build logs a warning and switches only
DP to CPU. The model stays on its selected device.
Use `find_top_sequence(..., use_cuda=True)` for strict comparisons.
Keep batch size fixed when comparing throughput. Decoding per batch bounds
workspace growth independently of the number of spectra in the file.

## Prediction controls

`foxnovo.api.predict` and `DeNovoAPI.predict` accept the YAML keys below
as per-call overrides. The CLI uses `--config` for YAML. Omitted overrides
keep the YAML value or the built-in default.

| Python / YAML | CLI | Default |
| --- | --- | --- |
| device | --device | auto (cuda, mps, cpu) |
| use_varlen_flash_attn | --varlen-flash-attn / --no-varlen-flash-attn | true |
| use_cuda_dp | --cuda-dp / --no-cuda-dp | true |
| cpu_process | --cpu-process | auto (up to 8) |
| cpu_threads | --cpu-threads | auto (up to 3 per worker) |
| eval_batch_size | --eval-batch-size | auto (CPU 32 or 64, CUDA 256, MPS 128) |
| cpu_bucket_size | --cpu-bucket-size | 0 (off) |

```python
from foxnovo.api import predict

if __name__ == "__main__":
    predict("sample.hdf5", "output", "model.ckpt", device="cpu",
            cpu_process=8, cpu_threads=3, eval_batch_size=64, cpu_bucket_size=8192)
```

Use `auto` or a positive integer for each of the three sizing controls.
Explicit numbers override the heuristic. For prediction, `auto` uses 256 spectra per
batch on CUDA and 128 on MPS. It does not probe free memory or retry with a
smaller batch after an out-of-memory error. CPU sizing uses logical CPU count,
process affinity when available, and the Linux cgroup v2 quota when present.
With all three set to auto, allow one worker per six logical CPUs with at
least one worker and up to three threads each. CPU batches have 32 spectra
on up to four logical CPUs and 64 otherwise. Training validation retains
its default batch size of 256. Inspect the resolved values on `runner.config`.

CPU multiprocessing needs an importable main script with the entry guard above.
For interactive notebooks use cpu_process=1. Bucketing sorts filtered peaks by
spectrum length inside a bounded window (rounded down to a multiple of the
batch size). It can change output order. Compare by spec_idx and rank.
The CPU process count only applies to CPU model inference, including DP.
CUDA forward with CPU DP runs in the main process. FOXNOVO_USE_CUDA_DP=0
disables CUDA DP even when enabled in the configuration.

PyTorch can select optimized SDPA kernels independently of the external
flash-attn switch. The external kernel requires a compatible installation
and a CUDA GPU with compute capability 8.0 or later. On a recoverable external
kernel error, the model logs a warning, disables both packed attention paths
and retries the same batch once using PyTorch. CUDA DP remains independent.
Out-of-memory errors and fatal CUDA faults such as illegal memory access
are propagated. No per-batch synchronization is added for error detection.
