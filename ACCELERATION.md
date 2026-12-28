# Optional inference acceleration

Set `use_varlen_flash_attn: true` and/or `use_cuda_dp: true` in the model
configuration. Both default to true on compatible CUDA inputs. Set either
to false for comparisons. CPU and MPS use PyTorch attention and Numba DP.
Device auto-selection prefers CUDA, then MPS, then CPU. Training attention stays padded.
FlashAttention requires a compatible flash-attn 2 installation and GPU.
For FP32 models, the external FlashAttention kernel takes FP16 queries, keys
and values by default (`FOXNOVO_FLASH_DTYPE=bf16` selects BF16). Its output
returns to FP32. The model weights and CUDA DP inputs stay in FP32.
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
| peak_bucket_size | --peak-bucket-size | auto (2048 spectra on CPU/MPS, off on CUDA) |

```python
from foxnovo.api import predict

if __name__ == "__main__":
    predict("sample.hdf5", "output", "model.ckpt", device="cpu",
            cpu_process=8, cpu_threads=3, eval_batch_size=64, peak_bucket_size=2048)
```

Use `auto` or a positive integer for CPU processes, threads and batch size.
Explicit numbers override the heuristic. For prediction, `auto` uses 256 spectra per
batch on CUDA and 128 on MPS. It does not probe free memory or retry with a
smaller batch after an out-of-memory error. CPU sizing uses logical CPU count,
process affinity when available, and the Linux cgroup v2 quota when present.
With all three set to auto, allow one worker per six logical CPUs with at
least one worker and up to three threads each. CPU batches have 32 spectra
on up to four logical CPUs and 64 otherwise. Training validation retains
its default batch size of 256. Inspect the resolved values on `runner.config`.

CPU multiprocessing needs an importable main script with the entry guard above.
For interactive notebooks use `cpu_process=1`. Spawned CPU workers default to
one active OpenMP level, a thread limit of `cpu_threads` and passive waiting.
Explicit OpenMP environment settings take precedence.

CPU and MPS prediction group spectra with similar filtered peak counts within
each window to reduce padding. This preserves the peak limit and batch size
but can change row order. Compare by `spec_idx` and `nar_dp_top`. Set
`peak_bucket_size: 0` to disable grouping. The legacy `cpu_bucket_size`
option still controls CPU prediction only. CUDA ignores both settings.
MPS uses FP32 with nested tensors disabled only on the prediction encoder.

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

## HLA inference throughput

| Platform | CPU workers × threads | Batch size | Peak window | Overall spectra/s | Median spectra/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Windows · Intel Core i9-14900K | 8 × 4 | 8 | 8,192 | 153.8 | 153.2 |
| Windows · RTX 3090 (CUDA) | — | 2,048 | Off | 1,633.1 | 1,633.6 |
| macOS · M4 Pro CPU | 12 × 1 | 16 | 8,192 | 325.8 | 324.3 |
| macOS · M4 Pro GPU (MPS) | — | 128 | 8,192 | 548.5 | 543.6 |
| RTX 4090 (CUDA, separate run) | — | — | — | — | ~4,600 |

The first four rows cover the same six HDF5 files (344,819 MS2 spectra).
Overall throughput divides the total MS2 count by total elapsed time. The
median uses the six individual file rates. Only the median is available
for the separate RTX 4090 run.

The six-file tests used the FoxNovo HLA-I v1.0 checkpoint, HCD, FP32, Top-10
decoding and a precursor tolerance of 0 Da plus 20 ppm. Timing includes
local HDF5 reads, preprocessing, inference, DP and CSV output
(`spec_idx`, `modified_sequence`). It excludes model loading, worker
startup, warm-up and pGlyco scoring. CPU workers persisted across files.
The Windows CPU run restarted before completing the last file. Its timing
includes the successful retry only.

The RTX 3090 used PyTorch attention and the project's CUDA DP kernel
compiled with NVRTC. Batch 1,024 reached 1,632.0 spectra/s on the same
files. The four platforms agreed on every Top-1 prediction.
