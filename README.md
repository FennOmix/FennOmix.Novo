# FennOmix.Novo (FoxNovo)

FoxNovo is a deep learning and combinatorial framework for accurate and scalable de novo sequencing of HLA-I immunopeptides from tandem mass spectra.

FoxNovo integrates a dual-token m/z representation, a non-autoregressive transformer architecture, and dynamic programming-based precursor-mass constrained decoding for high-confidence peptide sequencing.

`foxnovo` provides training and prediction for de novo peptide sequencing from HDF5-based MS/MS data, with optional one-step conversion from MGF, mzML, and Thermo RAW inputs at prediction time.

## Installation

### Create a conda environment

FoxNovo requires Python 3.11 or later. We recommend a dedicated conda environment with Python 3.11.

```bash
conda create -n foxnovo_env python=3.11
conda activate foxnovo_env
```

### Install PyTorch

Choose one installation method for your hardware.

**NVIDIA GPU on Windows or Linux**

Check the CUDA version supported by your driver.

```bash
nvidia-smi
```

Use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) to choose a compatible CUDA build.

**CPU on Windows or Linux**

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**macOS (Apple MPS or CPU)**

```bash
pip install torch
```

### Install FoxNovo

Run the following command from the repository root.

```bash
pip install -e .
```

`pip install -e .` installs FoxNovo and its non-PyTorch runtime dependencies. PyTorch is intentionally not installed automatically because CPU/CUDA wheels depend on the user's local environment.

## Input Data

Training expects HDF5 inputs. Prediction defaults to HDF5-only behavior unless you explicitly set `--data-format`.

- Training expects folders containing annotated `.hdf5` files with peptide labels in `psm/psm_df`.
- Prediction reads `ms_data/spectrum_df` and `ms_data/peak_df` from `.hdf` or `.hdf5` files.
- Prediction can also convert `.mgf`, `.mzML`, or Thermo `.raw` inputs when `--data-format` is set explicitly.

## Model Checkpoint

The pretrained model checkpoint for HLA-I immunopeptides is available upon request. Request information is collected solely for tracking usage and demand statistics.<br>
[Request access to FoxNovo_HLAI_v1.0.ckpt](https://fennomix.lab.westlake.edu.cn/register/)

### Fragmentation mode

Choose the `HCD` or `EThcD` mode that matches the spectra and corresponding checkpoint.
Both `foxnovo train` and `foxnovo predict` accept `--fragmentation-type`.
You can also set `fragmentation_type` in YAML or pass it to the Python API.
An explicit argument overrides YAML.

| Mode | Training labels and DP recall | Fragment series used for scoring |
| --- | --- | --- |
| `HCD` (default) | Treat I as L | b, y |
| `EThcD` | Distinguish I and L | b, y, c, z |

## Training

Training functionality is provided for users who want to train or fine-tune FoxNovo models on custom datasets.
If `--model-weights` is provided, FoxNovo loads the full checkpoint and fine-tunes all model parameters. If it is omitted, training starts from scratch.

```bash
foxnovo train \
  --train-folder /path/to/train_hdf5 \
  --val-folder /path/to/val_hdf5 \
  --model-save-path /path/to/output/model.ckpt
```

Fine-tune from a pretrained checkpoint:

```bash
foxnovo train \
  --train-folder /path/to/train_hdf5 \
  --val-folder /path/to/val_hdf5 \
  --model-weights /path/to/FoxNovo_HLAI_v1.0.ckpt \
  --model-save-path /path/to/output/model.ckpt
```

## Prediction

We recommend starting with the command below. FoxNovo automatically selects
CUDA, Apple MPS or CPU and sets the prediction batch size. On CPU, it can use
multiple processes and threads even for a single file.

```bash
foxnovo predict \
  --predict-folder /path/to/predict_hdf5 \
  --model-weights /path/to/model.ckpt \
  --output-folder /path/to/output_csv
```

Add `--device cpu` to force CPU prediction. If you run out of GPU memory,
try `--eval-batch-size 64`. See [advanced settings](ACCELERATION.md) for tuning.

For EThcD spectra, use the EThcD checkpoint.

```bash
foxnovo predict --fragmentation-type EThcD \
  --predict-folder /path/to/ethcd_hdf5 \
  --model-weights /path/to/FoxNovo_HLAI_EXD_v1.0.ckpt \
  --output-folder /path/to/ethcd_results
```

Single HDF file prediction also works:

```bash
foxnovo predict \
  --predict-folder /path/to/sample.hdf5 \
  --model-weights /path/to/model.ckpt \
  --output-folder /path/to/output_csv
```

Explicit MGF conversion and prediction:

```bash
foxnovo predict \
  --predict-folder /path/to/predict_mgf \
  --data-format mgf \
  --model-weights /path/to/model.ckpt \
  --output-folder /path/to/output_csv
```

Explicit mzML conversion and prediction:

```bash
foxnovo predict \
  --predict-folder /path/to/predict_mzml \
  --data-format mzml \
  --model-weights /path/to/model.ckpt \
  --output-folder /path/to/output_csv
```

Explicit Thermo RAW conversion and prediction:

```bash
foxnovo predict \
  --predict-folder /path/to/predict_raw \
  --data-format raw \
  --model-weights /path/to/model.ckpt \
  --output-folder /path/to/output_csv
```

FoxNovo can convert upcoming files while predicting the current one. It reuses
valid HDF files in `<output_folder>/_foxnovo_hdf_cache/` when the input is
unchanged. Use `--convert-process 1` for serial conversion. See
[input conversion](ACCELERATION.md#input-conversion) for details.
Thermo RAW requires AlphaRaw and its Python/.NET reader support.

## Configuration

FoxNovo includes an editable YAML configuration template at `config.yaml`. The `--config` option is optional; when it is omitted, FoxNovo uses the built-in defaults from `ModelConfig`. CLI arguments override overlapping YAML values when they are provided.

```bash
foxnovo train --config config.yaml --train-folder /path/to/train_hdf5 --val-folder /path/to/val_hdf5 --model-save-path /path/to/model.ckpt
foxnovo predict --config config.yaml --predict-folder /path/to/predict_hdf5 --model-weights /path/to/model.ckpt --output-folder /path/to/output_csv
```

## Test

The repository includes a small MGF example at `tests/test_data/test.mgf`. After downloading a model checkpoint, you can run a quick prediction test with:

```bash
foxnovo predict \
  --predict-folder tests/test_data/test.mgf \
  --data-format mgf \
  --model-weights /path/to/FoxNovo_HLAI_v1.0.ckpt \
  --output-folder tests/test_output
```

This command converts the MGF file to a temporary prediction HDF under `tests/test_output/_foxnovo_hdf_cache/` and writes the prediction CSV to `tests/test_output/`.

## Python API

```python
from foxnovo.api import predict

if __name__ == "__main__":
    # Keep the main guard when using multiple CPU processes.
    predict(
        predict_folder="/path/to/predict_hdf5",
        output_folder="/path/to/output_csv",
        model_weights="/path/to/model.ckpt",
    )
```

To train from Python, call `train` separately.

```python
from foxnovo.api import train

if __name__ == "__main__":
    train(
        train_folder="/path/to/train_hdf5",
        val_folder="/path/to/val_hdf5",
        model_save_path="/path/to/output/model.ckpt",
        config_path="config.yaml",
    )
```

## Output

The CLI and Python API write one CSV per input file. Both modes report the
decoder score (`nar_dp_score`) and the pGlyco fragment match score (`score`).
The columns shared by both modes are:

- `spec_idx`
- `scan_num`
- `modified_sequence`
- `nar_dp_score`
- `nar_dp_top`
- `sequence`
- `mods`
- `mod_sites`
- `charge`
- `precursor_mz`
- `nAA`
- `modified_sequence mass`
- `precursor_mass`
- `score`
- `matched_ion_count`
- `matched_ion_ratio`
- `b_matched_ion_count`
- `y_matched_ion_count`
- `b_matched_ion_ratio`
- `y_matched_ion_ratio`


### EThcD-specific output

EThcD adds `c_matched_ion_count`, `z_matched_ion_count`, `c_matched_ion_ratio`
and `z_matched_ion_ratio`. Two further columns describe I/L evidence.

- `w_ion_intensity` reports the matched intensities for both I and L hypotheses
  at each non-N-terminal I/L site.
- `w_ion_corrected_sequence` selects the stronger hypothesis while preserving
  modifications. Ties, missing evidence and N-terminal sites keep the model
  assignment. The original `modified_sequence` is retained.

### Recommended peptide selection and quality control

For each MS2 spectrum, multiple candidate peptide sequences may be generated using DP-decoder. We recommend the following filtering strategy:

1. **Precursor mass filtering**

   First, filter candidate sequences based on precursor mass consistency. Candidates with incompatible peptide mass and precursor mass should be removed.

2. **Select the highest-ranked candidate using `nar_dp_top`**

   After mass filtering, select the candidate with the smallest `nar_dp_top` value as the most reliable prediction for each MS2 spectrum.

3. **Score and match-ion based filtering using `score` and `matched_ion_ratio`**

   We evaluated a score cutoff of **30** for HCD. Assess the cutoff separately for EThcD.
   Higher fragment-ion matching ratios indicate stronger agreement between the predicted peptide sequence and the experimental MS/MS spectrum. Therefore, `matched_ion_ratio` can be used for more stringent quality control.

## CPU/GPU Note

Across 626 HLA-I HDF5 files, median per-file throughput was about **4,600 spectra/s** on a single NVIDIA RTX 4090 and **700 spectra/s** on an AMD EPYC 9554. See [benchmark settings and other devices](ACCELERATION.md#hla-inference-throughput).

## Citation

> **Accurate and ultra-fast de novo HLA-I immunopeptide sequencing with FoxNovo.**
> Chen, Z.-X., You, C.-R., Tarn, C., Zhou, X.-X., & Zeng, W.-F. (2026). *LangTaoSha Preprint Server*.
> doi: [https://doi.org/10.65215/LTSpreprints.2026.08.02.000299](https://doi.org/10.65215/LTSpreprints.2026.08.02.000299)


## License

This project is released under the Apache License 2.0.
