import logging
import os
import queue
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
from tqdm import tqdm

from foxnovo.data_set import hdf_dataloader
from foxnovo.io.prediction_inputs import (
    collect_prediction_source_files,
    prepare_single_prediction_hdf,
)
from foxnovo.model.checkpoint import load_model_weight
from foxnovo.model.config import ModelConfig, load_config, setup_runtime
from foxnovo.model.foxnovo import FoxNovoNARModel
from foxnovo.model.scheduler import CosineWarmupScheduler
from foxnovo.model.utils import worker_predict_step
from foxnovo.scoring import pGlyco_score

logger = logging.getLogger(__name__)


def setup_multiprocessing(start_method: str = "spawn") -> None:
    if mp.get_start_method(allow_none=True) is None:
        mp.set_start_method(start_method)


_spawn_lock = threading.Lock()


@contextmanager
def _cpu_worker_env(threads: int):
    # OpenMP reads these before worker_predict_step runs. Only set missing defaults
    # while spawning, and serialize concurrent FoxNovo launches in the same process.
    defaults = {
        "OMP_THREAD_LIMIT": str(threads),
        "OMP_MAX_ACTIVE_LEVELS": "1",
        "OMP_WAIT_POLICY": "PASSIVE",
    }
    with _spawn_lock:
        missing = {k: v for k, v in defaults.items() if k not in os.environ}
        try:
            os.environ.update(missing)
            yield
        finally:
            for key in missing:
                os.environ.pop(key, None)


class PeakCountBatches:
    """Rebatch sequential test data by filtered peak count within bounded windows."""

    def __init__(self, loader, window):
        self.loader = loader
        self.batch_size = loader.batch_size
        self.window = max(1, window // self.batch_size) * self.batch_size

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        dataset = self.loader.dataset
        for start in range(0, len(dataset), self.window):
            rows = [dataset[i] for i in range(start, min(start + self.window, len(dataset)))]
            rows.sort(key=lambda row: len(row[0]))
            for offset in range(0, len(rows), self.batch_size):
                yield self.loader.collate_fn(rows[offset : offset + self.batch_size])


class ModelRunner:
    def __init__(
        self,
        config: ModelConfig,
        model_filename: None,
    ) -> None:
        self.config = config.resolved()
        self.model_filename = model_filename
        self.device = torch.device(self.config.device)
        self.validation_batch_size = (
            256 if config.eval_batch_size == "auto" else config.eval_batch_size
        )
        self.trainer = None
        self.model = None
        self.loaders = None
        self.model_save_path = Path(self.config.model_save_path)
        self.max_recall = 0.0

    def train(
        self,
        train_folder: str,
        val_folder: str,
    ) -> None:
        if not self.config.model_save_path:
            raise ValueError("config.model_save_path must be provided for training.")
        self.initialize_model()

        self.loaders = hdf_dataloader.DeNovoDataModule(
            train_folder=train_folder,
            val_folder=val_folder,
            train_batch_size=self.config.train_batch_size,
            eval_batch_size=self.validation_batch_size,
            n_peaks=self.config.n_peaks,
            min_mz=self.config.min_mz,
            max_mz=self.config.max_mz,
            random_state=self.config.random_seed,
            min_intensity=self.config.min_intensity,
            remove_precursor_tol=self.config.remove_precursor_tol,
            weighted_sample=self.config.use_weighted_sample,
            chunked_weighted_sample=self.config.use_chunked_weighted_sample,
        )
        self.loaders.setup()

        train_loader = self.loaders.get_train_loader()  # train
        valid_loader = self.loaders.get_val_loader()  # val
        train_eval_loader = self.loaders.get_train_eval_loader()  # eval

        num_epochs = self.config.max_epochs
        logger.info("model_save_path: %s", self.model_save_path)
        for epoch in range(num_epochs):
            logger.info("Epoch %s/%s", epoch + 1, num_epochs)
            self.model.train()
            train_losses = []
            epoch_loss = 0
            progress_bar = tqdm(train_loader)
            for _step, batch in enumerate(progress_bar):
                batch = tuple(
                    x.to(self.device) if isinstance(x, torch.Tensor) else x for x in batch
                )  # spectra, precursors, peptides, raw_names, spec_idx, score
                loss, peptide_recall = self.model.training_step(batch, mode="train")
                loss.backward()

                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad()
                train_losses.append(loss.item())
                epoch_loss += loss.item()
                progress_bar.set_postfix(
                    train_loss=loss.item(), train_pep_top1_recall=peptide_recall
                )

            epoch_loss /= len(train_loader)
            "train_eval_dataset"
            self.model.eval()
            train_eval_loss, train_eval_recall, train_eval_dp_recall = 0, 0, 0
            with torch.no_grad():
                for batch in train_eval_loader:
                    batch = tuple(
                        x.to(self.device) if isinstance(x, torch.Tensor) else x for x in batch
                    )
                    loss, recall, dp_recall = self.model.training_step(batch, mode="val")
                    train_eval_loss += loss.item()
                    train_eval_recall += recall
                    train_eval_dp_recall += dp_recall if dp_recall is not None else 0

            train_eval_loss /= len(train_eval_loader)
            train_eval_recall /= len(train_eval_loader)
            train_eval_dp_recall /= len(train_eval_loader)

            val_loss, top1_val_peptide_recall, val_dp_recall = self.validate(valid_loader)

            if top1_val_peptide_recall > self.max_recall:
                self.max_recall = top1_val_peptide_recall
                model_save_path = (
                    str(self.model_save_path).replace(".ckpt", "")
                    + "_val1_recall_"
                    + f"{top1_val_peptide_recall:.3f}"
                    + ".ckpt"
                )
                torch.save(self.model.state_dict(), model_save_path)
            logger.info(
                "Epoch %s: Train Loss = %.4f, Train Eval Loss = %.4f, "
                "Train Eval Top1 Recall = %.3f, Train Eval Top10 Recall = %.3f, "
                "Val Loss = %.4f, Val Top1 Recall = %.3f, Val Top10 Recall = %.3f",
                epoch + 1,
                epoch_loss,
                train_eval_loss,
                train_eval_recall,
                train_eval_dp_recall,
                val_loss,
                top1_val_peptide_recall,
                val_dp_recall,
            )

    def validate(self, valid_loader):
        self.model.eval()
        losses = []
        recalls = []
        dp_recalls = []
        with torch.no_grad():
            for batch in valid_loader:
                batch = tuple(
                    x.to(self.device) if isinstance(x, torch.Tensor) else x for x in batch
                )
                loss, top1_recall, dp_recall = self.model.training_step(batch, mode="val")

                losses.append(float(loss.item()) if not torch.isnan(loss) else 0.0)
                recalls.append(float(top1_recall) if top1_recall is not None else 0.0)
                dp_recalls.append(
                    float(dp_recall) if dp_recall is not None and not np.isnan(dp_recall) else 0.0
                )

        avg_loss = np.mean(losses) if losses else 0.0
        avg_recall = np.mean(recalls) if recalls else 0.0
        avg_dp_recall = np.mean(dp_recalls) if dp_recalls else 0.0

        return avg_loss, avg_recall, avg_dp_recall

    def _create_predict_loader(self, hdf5_path: str):
        return hdf_dataloader.DeNovoDataModule(
            test_path=hdf5_path,
            eval_batch_size=self.config.eval_batch_size,
            n_peaks=self.config.n_peaks,
            min_mz=self.config.min_mz,
            max_mz=self.config.max_mz,
            min_intensity=self.config.min_intensity,
            remove_precursor_tol=self.config.remove_precursor_tol,
            annotated=False,
        )

    def predict_one_file(self, hdf5_path: str) -> pd.DataFrame:
        """
        input: one hdf5 file path
        output: one predicted dataframe with peak_ion_match_score
        """
        if self.model is None:
            self.initialize_model(mode="predict")
        datamodule = self._create_predict_loader(hdf5_path)
        datamodule.setup()
        loader = datamodule.get_test_loader()
        if self.device.type == "mps":
            loader.pin_memory = False
        if self.config.peak_bucket_size > 0:
            loader = PeakCountBatches(loader, self.config.peak_bucket_size)
        if self.device.type == "cpu" and self.config.cpu_process > 1 and len(loader) > 1:
            raw_results = self._predict_cpu_parallel(loader)
        else:
            raw_results = self._predict_single_device(loader)
        scored_results = self._score_predictions(raw_results, hdf5_path)
        return scored_results

    def predict_files(
        self,
        input_files: list[str | Path],
        output_folder: str | None = None,
        data_format: str = "hdf5",
    ):
        if output_folder is None:
            raise ValueError("output_folder must be provided for prediction.")
        self.initialize_model(mode="predict")
        success_count = 0
        source_files = [Path(path) for path in input_files]
        total_files = len(source_files)

        for file_index, source_file in enumerate(source_files, start=1):
            try:
                logger.info(
                    "Preparing prediction input %s/%s: %s",
                    file_index,
                    total_files,
                    source_file,
                )
                hdf5_path = prepare_single_prediction_hdf(
                    source_file,
                    output_folder,
                    data_format=data_format,
                )
                logger.info("Processing file %s/%s: %s", file_index, total_files, hdf5_path.name)
                df = self.predict_one_file(str(hdf5_path))
                if output_folder:
                    out_dir = Path(output_folder)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    df.to_csv(out_dir / f"{hdf5_path.stem}_result.csv", index=False)
                success_count += 1
            except Exception as exc:
                logger.exception("Skipping prediction input %s due to error: %s", source_file, exc)

        if success_count == 0:
            raise RuntimeError("No prediction input files completed successfully.")
        return

    def predict_batch(
        self,
        folder: str,
        output_folder: str | None = None,
        data_format: str = "hdf5",
    ):
        """
        input: folder path with hdf5 files
        output: for each hdf5 file, one csv file with peak_ion_match_score
        """
        if output_folder is None:
            raise ValueError("output_folder must be provided for batch prediction.")
        input_files = collect_prediction_source_files(folder, data_format=data_format)
        logger.info("Found %s prediction input files.", len(input_files))
        self.predict_files(input_files, output_folder=output_folder, data_format=data_format)
        return

    def _predict_single_device(self, loader):
        """Predict on CPU, CUDA or MPS."""
        self.model.eval()
        predict_result = []
        with torch.no_grad():
            for batch in tqdm(loader, desc="Inference..."):
                batch = tuple(
                    x.to(self.device) if isinstance(x, torch.Tensor) else x for x in batch
                )
                batch_result = self.model.predict_step(batch)
                predict_result.extend(batch_result)
        return predict_result

    def _predict_cpu_parallel(self, loader):  # noqa: C901
        num_batches = len(loader)
        if not num_batches:
            return []
        n_process = min(self.config.cpu_process, num_batches)
        logger.info("CPU workers=%d threads/worker=%d", n_process, self.config.cpu_threads)
        # A host application may already have selected fork after OpenMP started.
        ctx = mp.get_context("spawn")
        input_queue = ctx.Queue(maxsize=n_process * 2)
        output_queue = ctx.Queue()
        processes = []
        sentinels_sent = False

        predict_result = []
        sent_count = 0
        received_count = 0
        loader_iter = iter(loader)

        try:
            threads = self.config.cpu_threads
            with _cpu_worker_env(threads):
                for _ in range(n_process):
                    p = ctx.Process(
                        target=worker_predict_step,
                        args=(input_queue, output_queue, self.model, self.device, threads),
                        daemon=True,
                    )
                    p.start()
                    processes.append(p)

            with tqdm(
                total=num_batches, desc="predicting (CPU parallel)...", leave=False, unit="batch"
            ) as pbar:
                while received_count < num_batches:
                    while sent_count < num_batches and not input_queue.full():
                        try:
                            batch = next(loader_iter)
                            input_queue.put(batch)
                            sent_count += 1
                        except StopIteration:
                            break

                    if sent_count == num_batches and not sentinels_sent:
                        for _ in processes:
                            while True:
                                dead_workers = [
                                    p.pid
                                    for p in processes
                                    if p.exitcode is not None and p.exitcode != 0
                                ]
                                if dead_workers:
                                    raise RuntimeError(
                                        "Prediction worker exited unexpectedly before sentinel shutdown: "
                                        f"{dead_workers}"
                                    )
                                try:
                                    input_queue.put(None, timeout=0.1)
                                    break
                                except queue.Full:
                                    continue
                        sentinels_sent = True

                    dead_workers = [
                        p.pid for p in processes if p.exitcode is not None and p.exitcode != 0
                    ]
                    if dead_workers:
                        raise RuntimeError(
                            f"Prediction worker exited unexpectedly before completion: {dead_workers}"
                        )

                    while received_count < sent_count:
                        try:
                            result = output_queue.get(timeout=0.01)
                        except queue.Empty:
                            if (
                                sentinels_sent
                                and not any(p.is_alive() for p in processes)
                                and received_count < sent_count
                            ):
                                raise RuntimeError(
                                    "Prediction workers exited before all queued batch results were received."
                                ) from None
                            break
                        predict_result.extend(result)
                        received_count += 1
                        pbar.update(1)
            for p in processes:
                p.join()
        except Exception:
            for p in processes:
                if p.is_alive():
                    p.terminate()
                p.join()
            raise

        return predict_result

    def initialize_model(self, mode=None):
        self.model = FoxNovoNARModel(
            dim_model=self.config.dim_model,
            n_head=self.config.n_head,
            dim_feedforward=self.config.dim_feedforward,
            n_layers=self.config.n_layers,
            dropout=self.config.dropout,
            dim_intensity=self.config.dim_intensity,
            max_length=self.config.max_length,
            residues=self.config.residues,
            fragmentation_type=self.config.fragmentation_type,
            max_charge=self.config.max_charge,
            precursor_mass_tol=self.config.precursor_mass_tol,
            min_length=self.config.min_length,
            train_label_smoothing=self.config.train_label_smoothing,
            warmup_iters=self.config.warmup_iters,
            cosine_schedule_period_iters=self.config.cosine_schedule_period_iters,
            top_k=self.config.top_k,
            top_k_output=self.config.top_k_output,
            use_weighted_score=self.config.use_weighted_score,
            score_mean=self.config.score_mean,
            score_std=self.config.score_std,
            weight_min=self.config.weight_min,
            weight_max=self.config.weight_max,
            precursor_mass_ppm=self.config.precursor_mass_ppm,
            use_varlen_flash_attn=(
                self.config.use_varlen_flash_attn
                and self.device.type == "cuda"
                and torch.cuda.get_device_capability(self.device)[0] >= 8
            ),
            use_cuda_dp=self.config.use_cuda_dp,
        ).to(self.device)

        if mode == "predict":
            self.model = load_model_weight(self.model, self.model_filename)
            if self.device.type == "mps":
                # MPS lacks the nested tensor mask check. Keep the global MHA fast path.
                self.model.encoder.transformer_encoder.use_nested_tensor = False
            self.model.eval()
            logger.info(
                "Prediction device=%s attention=%s DP=%s batch=%d peak_bucket_size=%d",
                self.device,
                "flash-attn varlen" if self.model.encoder.use_varlen_flash_attn else "PyTorch",
                "CUDA requested"
                if self.device.type == "cuda" and self.model.dp_decoder.use_cuda_dp
                else "CPU",
                self.config.eval_batch_size,
                self.config.peak_bucket_size,
            )
            if self.device.type == "cpu" and self.config.cpu_process > 1:
                self.model.share_memory()
        else:
            if self.model_filename:
                logger.info("Fine-tuning from checkpoint: %s", self.model_filename)
                self.model = load_model_weight(self.model, self.model_filename)
            else:
                logger.info("Training from scratch...")
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
            self.lr_scheduler = CosineWarmupScheduler(
                self.optimizer,
                self.config.warmup_iters,
                self.config.cosine_schedule_period_iters,
            )

    def _score_predictions(self, raw_results: list, hdf5_path: str) -> pd.DataFrame:
        """model_predicted_results -> scored_results"""
        if not raw_results:
            return pd.DataFrame()
        all_merged = np.vstack(raw_results)
        columns = ["spec_idx", "modified_sequence", "nar_dp_score", "nar_dp_top"]
        df = pd.DataFrame(all_merged, columns=columns)
        _, filtered_df = pGlyco_score.score_sequence(df, hdf5_path, self.config.fragmentation_type)
        return filtered_df


def train(
    train_folder: str,
    val_folder: str,
    model: str | None,
    config_path: str | None = None,
) -> None:
    mconfig = load_config(config_path)
    setup_runtime(mconfig, training=True)
    config = mconfig.config
    runner = ModelRunner(config, model)
    logger.info("Training model from:\n  %s", train_folder)
    logger.info("Validating on:\n  %s", val_folder)
    runner.train(train_folder, val_folder)
    logger.info("Training Done")


def predict(
    predict_folder: str,
    model: str | None,
    output_folder: str,
    data_format: str = "hdf5",
    config_path: str | None = None,
) -> None:
    mconfig = load_config(config_path)
    setup_runtime(mconfig)
    config = mconfig.config
    runner = ModelRunner(config, model)
    logger.info("Predicting model from:\n %s", predict_folder)
    runner.predict_batch(predict_folder, output_folder, data_format=data_format)
    logger.info("Predicting Done")


if __name__ == "__main__":
    start_time = time.time()
    predict(
        predict_folder="./example_data/predict",
        model="./example_data/model.ckpt",
        output_folder="./example_output",
    )
    logger.info("All prediction done!")
    end_time = time.time()
    logger.info("Time cost: %s", end_time - start_time)
