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
| convert_process | --convert-process | auto (about 30% of available logical CPUs, subject to the limits below) |
| cpu_threads | --cpu-threads | auto (up to 3 per worker) |
| eval_batch_size | --eval-batch-size | auto (CPU 32 or 64, CUDA 256, MPS 128) |
| peak_bucket_size | --peak-bucket-size | auto (2048 spectra on CPU/MPS, off on CUDA) |

```python
from foxnovo.api import predict

if __name__ == "__main__":
    predict("sample.hdf5", "output", "model.ckpt", device="cpu")
```

Use `auto` or a positive integer for CPU processes, threads and batch size.
Explicit numbers override the heuristic. For prediction, `auto` uses 256 spectra per
batch on CUDA and 128 on MPS. It does not probe free memory or retry with a
smaller batch after an out-of-memory error. CPU sizing uses logical CPU count,
process affinity when available, and the Linux cgroup v2 quota when present.
With automatic CPU settings, native Apple Silicon prediction uses one
single-threaded worker per core, capped at eight workers. Reduce
`cpu_process` if memory is limited. Other CPUs use one worker per six
logical CPUs, with at least one worker, at most eight workers and up to
three threads each. CPU batches have 32 spectra on up to four logical
CPUs and 64 otherwise. Training validation retains its default batch
size of 256. Inspect the resolved values on `runner.config`.

CPU multiprocessing needs an importable main script with the entry guard above.
For interactive notebooks use `cpu_process=1`. Spawned CPU workers default to
one active OpenMP level, a thread limit of `cpu_threads` and passive waiting.
Explicit OpenMP environment settings take precedence.

CPU and MPS sort each window of spectra by filtered peak count before
forming batches. Grouping similar lengths reduces padding. For large files,
try `--peak-bucket-size 8192`. Larger windows buffer more spectra and delay
the first batch. The peak limit and batch size stay the same, but output
order can change. Compare by `spec_idx` and `nar_dp_top`. Set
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

## Input conversion

For folders of MGF, mzML or Thermo RAW files, FoxNovo can prepare the next
files while predicting one file at a time in input order. HDF inputs bypass
conversion. Automatic sizing rounds 30% of the available logical CPUs down
to a minimum of one. It caps background workers at four on CUDA, two on
MPS and one on CPU. This budget applies only to conversion. Total CPU
usage also depends on prediction, scoring and the reader.

Set `--convert-process 1` to run serially or specify a higher worker limit.
A single Thermo RAW file can use up to ten processes within the automatic
budget. For parallel file conversion, each Thermo reader runs in one process.
Use the Python main guard for multiprocessing.

FoxNovo checks the source path, size, modification time and conversion
schema version before reusing a cached HDF. It validates new files before
replacing existing ones. To force conversion, remove the corresponding
file from `_foxnovo_hdf_cache` in the output folder.

## HLA inference throughput

Use these tested settings as starting points for high-throughput prediction
on similar hardware. For automatic defaults, see [Prediction controls](#prediction-controls).

| Platform | Median spectra/s | CPU processes × threads per process | Batch size | Peak bucket size | HDF5 files |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 (CUDA) | ~4,600 | — | 1024 | Off | 626 |
| Linux · AMD EPYC 9554 | ~700 | 12 × 8 | 16 | 8192 | 626 |
| Windows · RTX 3090 (CUDA) | ~1,600 | — | 2048 | Off | 6 |
| Windows · Intel Core i9-14900K | ~150 | 8 × 4 | 8 | 8192 | 6 |
| macOS · M4 Pro GPU (MPS) | ~540 | — | 128 | 8192 | 6 |
| macOS · M4 Pro CPU | ~320 | 12 × 1 | 16 | 8192 | 6 |


The RTX 4090 and EPYC 9554 processed the same 626 HLA-I hdf5 files
(24,086,979 MS2 spectra). The other four platforms used a separate set
of six local HLA-I hdf5 files.
