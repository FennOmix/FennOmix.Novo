import contextlib
import logging
import os
import platform
import random
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from foxnovo.constants import normalize_fragmentation_type

logger = logging.getLogger(__name__)

AA_MASS = {
    "G": 57.021464,
    "A": 71.037114,
    "S": 87.032028,
    "P": 97.052764,
    "V": 99.068414,
    "T": 101.047670,
    "C+57.021": 160.030649,
    "L": 113.084064,
    "I": 113.084064,
    "C": 103.009649,
    "N": 114.042927,
    "D": 115.026943,
    "Q": 128.058578,
    "K": 128.094963,
    "E": 129.042593,
    "M": 131.040485,
    "H": 137.058912,
    "F": 147.068414,
    "R": 156.101111,
    "Y": 163.063329,
    "W": 186.079313,
    "M+15.995": 147.035400,
    "C+119.004": 222.014,
}

MOD_TO_AA_TOKEN = {
    "Carbamidomethyl@C": "C+57.021",
    "Oxidation@M": "M+15.995",
    "Cysteinyl@C": "C+119.004",
}


def get_default_device():
    """Pick GPU if available, else CPU"""

    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda"
    elif torch.backends.mps.is_available():
        return torch.device("mps"), "mps"
    else:
        return torch.device("cpu"), "cpu"


def _cpu_budget() -> int:
    """Use CPUs available to this process, respecting affinity and cgroup v2."""
    count = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        with contextlib.suppress(OSError):
            count = min(count, len(os.sched_getaffinity(0)))
    if os.name == "posix":
        with contextlib.suppress(OSError, ValueError, ZeroDivisionError):
            quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
            count = min(count, int(quota) // int(period))
    return max(1, count)


@dataclass
class ModelConfig:
    use_weighted_sample: bool = True  # useful for long tail data in training
    use_chunked_weighted_sample: bool = False  # Set as True when dataset size large than 1800w, and set use_weighted_sample=False in training
    use_weighted_score: bool = (
        False  # may useful for low quality data in training,set as True if need
    )
    score_mean: float = 2.16
    score_std: float = 0.75
    weight_min: float = 0.5
    weight_max: float = 1.5

    random_seed: int = 454
    n_peaks: int = 150
    min_mz: float = 50.0
    max_mz: int = 2500
    min_intensity: float = 0.01
    remove_precursor_tol: float = 2.0
    max_charge: int = 10
    top_k: int = 10
    top_k_output: int = 10
    precursor_mass_tol: int = 2  # Da
    precursor_mass_ppm: int = 20  # ppm
    fragment_mass_ppm: int = 20  # ppm
    min_length: int = 8
    max_length: int = 14
    dim_model: int = 512
    n_head: int = 8
    dim_feedforward: int = 1024
    n_layers: int = 9
    dropout: float = 0.1
    dim_intensity: int | None = None
    use_varlen_flash_attn: bool = True
    use_cuda_dp: bool = True
    residues: dict[str, float] = field(default_factory=AA_MASS.copy)
    train_label_smoothing: float = 0.01
    model_save_path: str = ""
    warmup_iters: int = 100_000
    cosine_schedule_period_iters: int = 600_000
    learning_rate: float = 0.0001
    weight_decay: float = 1e-5
    train_batch_size: int = 64
    eval_batch_size: int | str = "auto"
    max_epochs: int = 20
    device: str = field(default_factory=lambda: get_default_device()[1])
    cpu_threads: int | str = "auto"
    cpu_process: int | str = "auto"
    cpu_bucket_size: int | None = None  # Legacy CPU-only override
    fragmentation_type: str = "HCD"
    peak_bucket_size: int | str = "auto"
    convert_process: int | str = "auto"

    def __post_init__(self):
        self.fragmentation_type = normalize_fragmentation_type(self.fragmentation_type)

    def conversion_limits(self, file_count: int) -> tuple[int, int]:
        """Return file workers and the standalone Thermo reader's process budget."""
        if not file_count or self.convert_process == 1:
            return 0, 1
        auto = self.convert_process == "auto"
        # Keep the standalone Thermo reader within its usual ten-process limit.
        budget = min(10, max(1, _cpu_budget() * 3 // 10)) if auto else int(self.convert_process)
        if file_count == 1:
            return 0, budget
        workers = min(budget, file_count)
        if auto:
            cap = {"cpu": 1, "mps": 2, "cuda": 4}
            workers = min(workers, cap.get(torch.device(self.device).type, 1))
        return workers, budget

    def _peak_window(self, device_type: str) -> int:
        if self.cpu_bucket_size is not None and (
            type(self.cpu_bucket_size) is not int or self.cpu_bucket_size < 0
        ):
            raise ValueError("cpu_bucket_size must be a non-negative integer")
        window = self.peak_bucket_size
        if window == "auto":
            window = 2048
        elif type(window) is not int or window < 0:
            raise ValueError("peak_bucket_size must be 'auto' or a non-negative integer")

        if device_type == "cpu" and self.cpu_bucket_size is not None:
            return self.cpu_bucket_size
        return window if device_type in ("cpu", "mps") else 0

    def resolved(self, *, training: bool = False) -> "ModelConfig":
        """Resolve per-call defaults without changing the reusable configuration."""
        for name in ("cpu_process", "cpu_threads", "eval_batch_size", "convert_process"):
            value = getattr(self, name)
            if value != "auto" and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be 'auto' or a positive integer")
        device = get_default_device()[1] if self.device == "auto" else self.device
        device_type = torch.device(device).type
        budget = _cpu_budget() if device_type == "cpu" else 1
        processes, threads = self.cpu_process, self.cpu_threads
        apple_cpu = (
            device_type == "cpu"
            and not training
            and platform.system() == "Darwin"
            and platform.machine() == "arm64"
        )
        # Apple Silicon has no SMT. Prefer independent single-threaded workers.
        if apple_cpu and threads == "auto" and processes != 1:
            threads = 1
        if processes == "auto":
            per_worker = 3 if threads == "auto" else threads
            slots = per_worker if apple_cpu else 2 * per_worker
            processes = min(8, max(1, budget // slots))
        if threads == "auto":
            threads = min(3, max(1, budget // processes))
        batch = self.eval_batch_size
        if batch == "auto":
            if device_type == "cpu":
                batch = 32 if budget <= 4 else 64
            else:
                batch = 128 if device_type == "mps" else 256
        return replace(
            self,
            device=device,
            cpu_process=processes,
            cpu_threads=threads,
            eval_batch_size=batch,
            peak_bucket_size=self._peak_window(device_type),
        )


@dataclass
class Config:
    device: torch.device | None = None
    device_str: str | None = None
    config: ModelConfig = field(default_factory=ModelConfig)

    def __post_init__(self):
        try:
            self.device_str = self.config.device
            if self.device_str == "auto":
                self.device_str = self.config.device = get_default_device()[1]
            kind = torch.device(self.device_str).type
            if (kind == "cuda" and not torch.cuda.is_available()) or (
                kind == "mps" and not torch.backends.mps.is_available()
            ):
                logger.warning("%s unavailable, falling back to CPU.", kind)
                self.device_str = "cpu"
                self.config.device = "cpu"
            self.device = torch.device(self.device_str)
        except (TypeError, RuntimeError) as exc:
            raise ValueError(f"Invalid device: {self.config.device}") from exc
        if self.device.type not in ("cpu", "cuda", "mps"):
            raise ValueError(f"Unsupported device: {self.device}")

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> "Config":
        return cls(config=load_model_config(config_path))


def _read_yaml_config(config_path: str | Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to load config.yaml. Install package dependency 'pyyaml'."
        ) from exc

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {path}")
    return data


def _extract_model_config_values(data: dict[str, Any]) -> dict[str, Any]:
    for key in ("model_config", "config"):
        value = data.get(key)
        if isinstance(value, dict):
            return value
    return data


def load_model_config(config_path: str | Path | None = None) -> ModelConfig:
    if config_path is None:
        return ModelConfig()

    values = _extract_model_config_values(_read_yaml_config(config_path))
    valid_fields = set(ModelConfig.__dataclass_fields__)
    unknown = sorted(set(values) - valid_fields)
    if unknown:
        raise ValueError(f"Unknown ModelConfig field(s) in {config_path}: {', '.join(unknown)}")
    return ModelConfig(**values)


def load_config(config_path: str | Path | None = None) -> Config:
    return Config(config=load_model_config(config_path))


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seeding(seed: int) -> None:
    """Backward-compatible alias for seed_everything."""
    seed_everything(seed)


def setup_runtime(config: Config, *, training: bool = False) -> None:
    if config.device_str == "cpu":
        threads = config.config.resolved(training=training).cpu_threads
        torch.set_num_threads(threads)
        with contextlib.suppress(RuntimeError):
            torch.set_num_interop_threads(1)
        torch.backends.mkldnn.enabled = True
        torch.jit.enable_onednn_fusion(True)
        torch.backends.openmp.enabled = True
        torch.set_flush_denormal(True)
    seed_everything(config.config.random_seed)


Modelconfig = ModelConfig
