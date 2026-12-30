"""
FoxNovo - Unified Train and Predict API

This module provides a high-level API and CLI for training and prediction with the
DeNovo peptide sequencing model.

Key features:
- Weighted sampling for long-tail data
- Weighted scoring for low-quality data
- Dual decoder system (NAR + DP)
- Mass tolerance in both Da and ppm

Usage:
    # Train
    foxnovo train --train-folder /path/to/train --val-folder /path/to/val
    # Predict
    foxnovo predict --predict-folder /path/to/test --output-folder /path/to/output --model-weights /path/to/model.ckpt
"""

import argparse
import logging
import sys
import warnings
from dataclasses import replace
from pathlib import Path

from foxnovo.constants import normalize_fragmentation_type

logger = logging.getLogger(__name__)


class DeNovoAPI:
    """
    High-level API for FoxNovo de novo peptide sequencing model.
    This class provides simplified interfaces for:
    - Training the model on new data
    - Making predictions on MS/MS spectra

    Features:
    - Weighted sampling for long-tail data handling
    - Weighted scoring for low-quality spectrum handling
    - Dual decoder system (Non-Autoregressive + Dynamic Programming)
    - Improved mass tolerance handling (Da and ppm)

    Examples:
        >>> from foxnovo.api import train
        >>> train(
        ...     train_folder="/path/to/train",
        ...     val_folder="/path/to/val",
        ... )
        >>> from foxnovo.api import predict
        >>> predict(
        ...     predict_folder="/path/to/test",
        ...     output_folder="/path/to/output",
        ...     model_weights="/path/to/model.ckpt",
        ... )
    """

    def __init__(
        self,
        model_weights: str | None = None,
        config_path: str | None = None,
        fragmentation_type: str | None = None,
    ):
        """
        Initialize the DeNovo API.
        Args:
            model_weights (Optional[str]): Path to pre-trained model weights.
                If None, will initialize model from scratch or use default config.
            config_path (Optional[str]): Path to a YAML config file. If None,
                built-in ModelConfig defaults are used.
            fragmentation_type: Override the configured HCD or EThcD mode.
        Examples:
            >>> # Initialize with default configuration
            >>> api = DeNovoAPI()
            >>> # Initialize with pre-trained weights
            >>> api = DeNovoAPI(
            ...     model_weights="/path/to/model.ckpt"
            ... )
        """
        self.model_weights = model_weights
        from foxnovo.model.config import load_config

        self.config = load_config(config_path)
        if fragmentation_type is not None:
            self.config.config.fragmentation_type = normalize_fragmentation_type(fragmentation_type)
        self.runner = None

    def train(  # noqa: C901
        self,
        train_folder: str,
        val_folder: str,
        model_save_path: str | None = None,
        batch_size: int | None = None,
        max_epochs: int | None = None,
        learning_rate: float | None = None,
        use_weighted_sample: bool | None = None,
        use_weighted_score: bool | None = None,
        **kwargs,
    ) -> None:
        """
            Train the DeNovo model on new data.
            Args:
                train_folder (str): Path to training data folder containing HDF5 files.
                val_folder (str): Path to validation data folder containing HDF5 files.
                model_save_path (Optional[str]): Path where to save the trained model.
                    If None, uses default path from config.
                batch_size (int): Training batch size. Default: 64.
                max_epochs (int): Maximum number of epochs to train. Default: 20.
                learning_rate (float): Initial learning rate. Default: 0.0001.
                use_weighted_sample (bool): Use weighted sampling for long-tail data. Default: True.
                use_weighted_score (bool): Use weighted scoring for low-quality spectra. Default: True.
                **kwargs: Additional keyword arguments for model configuration.
            Returns:
                None
            Raises:
                FileNotFoundError: If train_folder or val_folder don't exist.
        Examples:
            >>> from foxnovo.api import train
            >>> train(
            ...     train_folder="/data/train",
            ...     val_folder="/data/val",
            ...     model_save_path="/models/trained_model.ckpt",
                ...     batch_size=32,
                ...     max_epochs=50,
                ...     use_weighted_sample=True,
                ... )
        """
        # Validate input paths
        train_path = Path(train_folder)
        val_path = Path(val_folder)
        if not train_path.exists():
            raise FileNotFoundError(f"Training folder not found: {train_folder}")
        if not val_path.exists():
            raise FileNotFoundError(f"Validation folder not found: {val_folder}")
        # Update configuration
        if batch_size is not None:
            self.config.config.train_batch_size = batch_size
        if max_epochs is not None:
            self.config.config.max_epochs = max_epochs
        if learning_rate is not None:
            self.config.config.learning_rate = learning_rate
        if use_weighted_sample is not None:
            self.config.config.use_weighted_sample = use_weighted_sample
        if use_weighted_score is not None:
            self.config.config.use_weighted_score = use_weighted_score
        if model_save_path:
            self.config.config.model_save_path = model_save_path
        # Update with any additional kwargs
        for key, value in kwargs.items():
            if hasattr(self.config.config, key):
                setattr(self.config.config, key, value)
            else:
                warnings.warn(f"Unknown configuration parameter: {key}", UserWarning, stacklevel=2)
        # Train model
        logger.info("=" * 70)
        logger.info("DENOVO MODEL TRAINING")
        logger.info("=" * 70)
        logger.info("Training folder: %s", train_folder)
        logger.info("Validation folder: %s", val_folder)
        logger.info("Batch size: %s", self.config.config.train_batch_size)
        logger.info("Max epochs: %s", self.config.config.max_epochs)
        logger.info("Learning rate: %s", self.config.config.learning_rate)
        logger.info(
            "Training initialization: %s",
            "fine-tune full checkpoint" if self.model_weights else "from scratch",
        )
        logger.info("Use weighted sampling: %s", self.config.config.use_weighted_sample)
        logger.info("Use weighted scoring: %s", self.config.config.use_weighted_score)
        if model_save_path:
            logger.info("Model save path: %s", model_save_path)
        logger.info("=" * 70)
        from foxnovo.model.config import setup_runtime
        from foxnovo.model.denovo import ModelRunner

        setup_runtime(self.config, training=True)
        runner = ModelRunner(self.config.config, self.model_weights)  # noqa: F811
        runner.train(train_folder, val_folder)
        logger.info("=" * 70)
        logger.info("TRAINING COMPLETED SUCCESSFULLY")
        logger.info("=" * 70)

    def predict(
        self,
        predict_folder: str,
        output_folder: str,
        model_weights: str | None = None,
        data_format: str = "hdf5",
        *,
        fragmentation_type: str | None = None,
        device: str | None = None,
        use_varlen_flash_attn: bool | None = None,
        use_cuda_dp: bool | None = None,
        cpu_process: int | str | None = None,
        cpu_threads: int | str | None = None,
        cpu_bucket_size: int | None = None,
        peak_bucket_size: int | str | None = None,
        eval_batch_size: int | str | None = None,
        convert_process: int | str | None = None,
    ) -> None:
        """
            Run prediction on MS/MS spectra using the DeNovo model.
            The DeNovo model uses a dual decoder system (NAR + DP) and provides:
            - Modified sequence predictions
            - NAR-DP scores
            - Top-10 DP predictions
            - Filtered results based on scoring
            Args:
                predict_folder (str): Path to a prediction HDF file/folder, or raw/mzML/MGF input.
                output_folder (str): Path where to save prediction results as CSV files.
                model_weights (Optional[str]): Path to model weights to use for prediction.
                    If None, uses weights provided during initialization.
                data_format (str): Input format. Default: "hdf5".
                fragmentation_type: HCD or EThcD for this call only.
                peak_bucket_size: CPU/MPS sorting window in spectra. Zero disables sorting.
                convert_process: Conversion process budget. Use 1 for serial conversion.
            Returns:
                None
            Raises:
                FileNotFoundError: If predict_folder doesn't exist.
                ValueError: If no model weights are specified.
        Examples:
            >>> from foxnovo.api import predict
            >>> predict(
            ...     predict_folder="/data/test_spectra",
            ...     output_folder="/results/predictions",
            ...     model_weights="/models/trained_model.ckpt",
            ... )
        """
        # Validate input path
        predict_path = Path(predict_folder)
        if not predict_path.exists():
            raise FileNotFoundError(f"Prediction folder not found: {predict_folder}")
        # Determine which model weights to use
        weights_to_use = model_weights or self.model_weights
        if not weights_to_use:
            raise ValueError(
                "No model weights specified. Please provide model_weights "
                "either during initialization or in the predict() call."
            )
        # Create output folder if it doesn't exist
        output_path = Path(output_folder)
        output_path.mkdir(parents=True, exist_ok=True)
        # Run prediction
        logger.info("=" * 70)
        logger.info("DENOVO MODEL PREDICTION")
        logger.info("=" * 70)
        logger.info("Prediction folder: %s", predict_folder)
        logger.info("Output folder: %s", output_folder)
        logger.info("Model weights: %s", weights_to_use)
        logger.info("Input data format: %s", data_format)
        logger.info("=" * 70)
        from foxnovo.model.config import Config, setup_runtime
        from foxnovo.model.denovo import ModelRunner

        options = {
            "fragmentation_type": fragmentation_type,
            "device": device,
            "use_varlen_flash_attn": use_varlen_flash_attn,
            "use_cuda_dp": use_cuda_dp,
            "cpu_process": cpu_process,
            "cpu_threads": cpu_threads,
            "cpu_bucket_size": cpu_bucket_size,
            "peak_bucket_size": peak_bucket_size,
            "eval_batch_size": eval_batch_size,
            "convert_process": convert_process,
        }
        overrides = {k: v for k, v in options.items() if v is not None}
        if peak_bucket_size is not None:
            # An explicit per-call window takes precedence over legacy CPU-only YAML.
            overrides["cpu_bucket_size"] = None
        cfg = replace(self.config.config, **overrides)
        runtime = Config(config=cfg)
        setup_runtime(runtime)
        runner = ModelRunner(runtime.config, weights_to_use)
        logger.info(
            "Device=%s fragmentation=%s scoring=pGlyco", runtime.device_str, cfg.fragmentation_type
        )
        runner.predict_batch(predict_folder, output_folder, data_format=data_format)
        logger.info("=" * 70)
        logger.info("PREDICTION COMPLETED SUCCESSFULLY")
        logger.info("=" * 70)


# Convenience functions for quick usage
def train(
    train_folder: str,
    val_folder: str,
    model_weights: str | None = None,
    config_path: str | None = None,
    **kwargs,
) -> None:
    """
    Quick function to train the model without creating an API instance.
    Args:
        train_folder (str): Path to training data folder.
        val_folder (str): Path to validation data folder.
        model_weights (Optional[str]): Path to pre-trained model weights.
        **kwargs: Additional arguments passed to DeNovoAPI.train()
    Examples:
        >>> from foxnovo.api import train
        >>> train(
        ...     train_folder="/data/train",
        ...     val_folder="/data/val",
        ...     model_save_path="/models/my_model.ckpt",
        ... )
    """
    api = DeNovoAPI(model_weights=model_weights, config_path=config_path)
    api.train(train_folder, val_folder, **kwargs)


def predict(
    predict_folder: str,
    output_folder: str,
    model_weights: str,
    data_format: str = "hdf5",
    config_path: str | None = None,
    fragmentation_type: str | None = None,
    *,
    device: str | None = None,
    use_varlen_flash_attn: bool | None = None,
    use_cuda_dp: bool | None = None,
    cpu_process: int | str | None = None,
    cpu_threads: int | str | None = None,
    cpu_bucket_size: int | None = None,
    peak_bucket_size: int | str | None = None,
    eval_batch_size: int | str | None = None,
    convert_process: int | str | None = None,
) -> None:
    """
    Quick function to run prediction without creating an API instance.
    Args:
        predict_folder (str): Path to prediction data folder.
        output_folder (str): Path to save results.
        model_weights (str): Path to model weights.
        fragmentation_type: Override the YAML mode with HCD or EThcD.
    Examples:
        >>> from foxnovo.api import predict
        >>> predict(
        ...     predict_folder="/data/test",
        ...     output_folder="/results",
        ...     model_weights="/models/trained_model.ckpt",
        ... )
    """
    api = DeNovoAPI(model_weights=model_weights, config_path=config_path)
    api.predict(
        predict_folder,
        output_folder,
        data_format=data_format,
        fragmentation_type=fragmentation_type,
        device=device,
        use_varlen_flash_attn=use_varlen_flash_attn,
        use_cuda_dp=use_cuda_dp,
        cpu_process=cpu_process,
        cpu_threads=cpu_threads,
        cpu_bucket_size=cpu_bucket_size,
        peak_bucket_size=peak_bucket_size,
        eval_batch_size=eval_batch_size,
        convert_process=convert_process,
    )


def _auto_or_int(value: str) -> str | int:
    return "auto" if value == "auto" else int(value)


def create_parser() -> argparse.ArgumentParser:
    """Create and configure the argument parser."""
    parser = argparse.ArgumentParser(
        prog="foxnovo",
        description="FoxNovo - DeNovo Peptide Sequencing Model",
        epilog="For more information, visit the project repository.",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    # ==================== TRAIN COMMAND ====================
    train_parser = subparsers.add_parser("train", help="Train the DeNovo model")
    train_parser.add_argument(
        "--train-folder",
        required=True,
        type=str,
        help="Path to training data folder containing HDF5 files",
    )
    train_parser.add_argument(
        "--val-folder",
        required=True,
        type=str,
        help="Path to validation data folder containing HDF5 files",
    )
    train_parser.add_argument(
        "--model-weights",
        type=str,
        default=None,
        help="Optional full checkpoint for fine-tuning; omitted means train from scratch",
    )
    train_parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML config file; uses built-in defaults when omitted",
    )
    train_parser.add_argument(
        "--model-save-path", type=str, default=None, help="Path to save the trained model"
    )
    train_parser.add_argument("--batch-size", type=int, default=None, help="Training batch size")
    train_parser.add_argument(
        "--max-epochs", type=int, default=None, help="Maximum number of epochs"
    )
    train_parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Initial learning rate",
    )
    train_parser.add_argument(
        "--use-weighted-sample",
        action="store_true",
        default=None,
        help="Use weighted sampling for long-tail data",
    )
    train_parser.add_argument(
        "--no-weighted-sample",
        dest="use_weighted_sample",
        action="store_false",
        help="Disable weighted sampling",
    )
    train_parser.add_argument(
        "--use-weighted-score",
        action="store_true",
        default=None,
        help="Use weighted scoring for low-quality spectra",
    )
    train_parser.add_argument(
        "--no-weighted-score",
        dest="use_weighted_score",
        action="store_false",
        help="Disable weighted scoring",
    )
    # ==================== PREDICT COMMAND ====================
    predict_parser = subparsers.add_parser("predict", help="Run prediction on MS/MS spectra")
    predict_parser.add_argument("--device", help="auto, cpu, mps, cuda or cuda:N")
    predict_parser.add_argument(
        "--varlen-flash-attn", dest="use_varlen_flash_attn", action=argparse.BooleanOptionalAction
    )
    predict_parser.add_argument(
        "--cuda-dp", dest="use_cuda_dp", action=argparse.BooleanOptionalAction
    )
    predict_parser.add_argument("--cpu-process", type=_auto_or_int)
    predict_parser.add_argument(
        "--convert-process",
        type=_auto_or_int,
        help="Input conversion processes (auto, 1 for serial)",
    )
    predict_parser.add_argument("--cpu-threads", type=_auto_or_int)
    predict_parser.add_argument(
        "--peak-bucket-size",
        type=_auto_or_int,
        help="CPU/MPS spectra per sorting window (auto, 0 to disable)",
    )
    predict_parser.add_argument("--cpu-bucket-size", type=int, help=argparse.SUPPRESS)
    predict_parser.add_argument("--eval-batch-size", type=_auto_or_int)
    predict_parser.add_argument(
        "--predict-folder",
        required=True,
        type=str,
        help="Path to a prediction file/folder; defaults to existing HDF inputs unless --data-format is set",
    )
    predict_parser.add_argument(
        "--output-folder",
        required=True,
        type=str,
        help="Path to save prediction results as CSV files",
    )
    predict_parser.add_argument(
        "--model-weights", required=True, type=str, help="Path to model weights for prediction"
    )
    predict_parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML config file; uses built-in defaults when omitted",
    )
    predict_parser.add_argument(
        "--data-format",
        type=str,
        default="hdf5",
        choices=["hdf5", "hdf", "raw", "mzml", "mgf", "auto"],
        help="Prediction input format (default: hdf5)",
    )
    for subparser in (train_parser, predict_parser):
        subparser.add_argument(
            "--fragmentation-type",
            type=normalize_fragmentation_type,
            choices=["HCD", "EThcD"],
            help="Fragmentation mode (default HCD). EThcD also accepts the legacy name EXD.",
        )
    return parser


def cli_train(args: argparse.Namespace) -> int:
    """Handle the train command."""
    try:
        api = DeNovoAPI(args.model_weights, args.config, args.fragmentation_type)
        api.train(
            train_folder=args.train_folder,
            val_folder=args.val_folder,
            model_save_path=args.model_save_path,
            batch_size=args.batch_size,
            max_epochs=args.max_epochs,
            learning_rate=args.learning_rate,
            use_weighted_sample=args.use_weighted_sample,
            use_weighted_score=args.use_weighted_score,
        )
        return 0
    except FileNotFoundError as e:
        logger.error("Error: %s", e)
        return 1
    except Exception as e:
        logger.exception("Training failed with error: %s", e)
        return 1


def cli_predict(args: argparse.Namespace) -> int:
    """Handle the predict command."""
    try:
        api = DeNovoAPI(model_weights=args.model_weights, config_path=args.config)
        api.predict(
            predict_folder=args.predict_folder,
            output_folder=args.output_folder,
            data_format=args.data_format,
            fragmentation_type=args.fragmentation_type,
            device=args.device,
            use_varlen_flash_attn=args.use_varlen_flash_attn,
            use_cuda_dp=args.use_cuda_dp,
            cpu_process=args.cpu_process,
            cpu_threads=args.cpu_threads,
            cpu_bucket_size=args.cpu_bucket_size,
            peak_bucket_size=args.peak_bucket_size,
            eval_batch_size=args.eval_batch_size,
            convert_process=args.convert_process,
        )
        return 0
    except FileNotFoundError as e:
        logger.error("Error: %s", e)
        return 1
    except ValueError as e:
        logger.error("Error: %s", e)
        return 1
    except Exception as e:
        logger.exception("Prediction failed with error: %s", e)
        return 1


def main() -> int:
    """Main entry point for the CLI."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    parser = create_parser()
    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        return 0
    if args.command == "train":
        return cli_train(args)
    elif args.command == "predict":
        return cli_predict(args)
    else:
        logger.error("Unknown command: %s", args.command)
        return 1


# Example usage
if __name__ == "__main__":
    # ======================== CLI USAGE ========================
    # Uncomment to test as CLI:
    #
    # Train from scratch:
    #   foxnovo train \\
    #       --train-folder /path/to/train \\
    #       --val-folder /path/to/val \\
    #       --batch-size 64 \\
    #       --max-epochs 20
    #
    # Fine-tune a full checkpoint:
    #   foxnovo train \\
    #       --train-folder /path/to/train \\
    #       --val-folder /path/to/val \\
    #       --model-weights /path/to/pretrained.ckpt
    #
    # Predict:
    #   foxnovo predict \\
    #       --predict-folder /path/to/test \\
    #       --output-folder /path/to/output \\
    #       --model-weights /path/to/model.ckpt
    #
    # ============================================================
    # Or use programmatically:
    # from foxnovo.api import train, predict
    # train(train_folder="/path/to/train", val_folder="/path/to/val")
    # predict(predict_folder="/path/to/test", output_folder="/path/to/output", model_weights="/path/to/model.ckpt")
    if len(sys.argv) > 1 and sys.argv[1] == "predict":
        from foxnovo.model.denovo import setup_multiprocessing

        setup_multiprocessing()
    sys.exit(main())
