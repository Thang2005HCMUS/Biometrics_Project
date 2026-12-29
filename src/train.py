"""Vòng lặp huấn luyện đầy đủ cho pipeline Nes2Net (tích hợp Weights & Biases tùy chọn).

Tham chiếu:
- `train.py` từ repo gốc `https://github.com/Liu-Tianchi/Nes2Net` (Apache-2.0 License):
  AdamW (`lr=1e-6`, `weight_decay=1e-4`), CosineAnnealingLR (`T_max=5`, `eta_min=1e-9`),
  lịch validate quanh cực tiểu LR, lưu `newest_checkpoint_for_resume.pth` và `best_model.pt`.
- Tích hợp `src.wandb_logger.WandbLogger` với lazy import (không yêu cầu `wandb` trong CI).
"""

import argparse
import datetime
import json
import os
import random
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader

from src.data.dataset import CtrSVDDDataset
from src.pipeline import Nes2NetPipeline
from src.stage3_batching import BatchCollator
from src.wandb_logger import WandbConfig, WandbLogger, collect_runtime_env_info


def set_seed(seed: int) -> None:
    """Đặt seed tái lập cho `random`, `numpy` và `torch`."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    """Khởi tạo seed cho từng DataLoader worker."""
    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def should_validate(
    epoch: int,
    t_max: int,
    validate_every_epoch: bool = False,
) -> bool:
    """Kiểm tra có chạy validation ở `epoch` hiện tại hay không.

    Khớp `check_condition(i, m)` trong `train.py` gốc của tác giả:
    kiểm tra ở epoch 1 và quanh các epoch có learning rate cực tiểu theo chu kỳ `2 * t_max`.
    """
    if validate_every_epoch:
        return True
    if t_max <= 0:
        return True
    return epoch == 1 or (
        epoch > 2 * t_max + 1 and (epoch - t_max) % (2 * t_max) in (2 * t_max - 1, 0, 1)
    )


def make_collate_fn(
    collator: BatchCollator,
) -> Callable[
    [Sequence[Tuple[torch.Tensor, int, str]]],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]],
]:
    """Bọc `BatchCollator` (Stage 3) để dùng trực tiếp với `CtrSVDDDataset`."""

    def _collate(
        batch: Sequence[Tuple[torch.Tensor, int, str]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
        samples = [(x, y) for x, y, _ in batch]
        file_names = [str(name) for _, _, name in batch]
        x_batch, label_batch, soft_label = collator.collate(samples)
        return x_batch, label_batch, soft_label, file_names

    return _collate


def build_dataloaders_from_config(
    cfg: Mapping[str, Any],
    pipeline: Nes2NetPipeline,
    base_dir: Optional[str] = None,
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """Khởi tạo `train_loader` và `dev_loader` từ cấu hình JSON và các stage của pipeline."""
    dataset_cfg = cfg["dataset"]
    preproc_cfg = cfg["preprocessor"]
    batch_cfg = cfg["batching"]

    root_dir = base_dir if base_dir is not None else dataset_cfg["base_dir"]
    train_partition = str(dataset_cfg.get("train_partition", "train"))
    dev_partition = str(dataset_cfg.get("dev_partition", "dev"))
    train_mode = str(preproc_cfg.get("train_mode", "train"))
    eval_mode = str(preproc_cfg.get("eval_mode", "full"))

    train_batch_size = int(batch_cfg.get("train_batch_size", 34))
    eval_batch_size = int(batch_cfg.get("eval_batch_size", 1))
    num_workers = int(batch_cfg.get("num_workers", 0))

    collate_fn = make_collate_fn(pipeline.collator)

    train_dataset = CtrSVDDDataset(
        base_dir=root_dir,
        partition=train_partition,  # type: ignore[arg-type]
        reader=pipeline.reader,
        preprocessor=pipeline.preprocessor,
        mode=train_mode,  # type: ignore[arg-type]
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        collate_fn=collate_fn,
    )

    dev_loader: Optional[DataLoader] = None
    dev_label_path = os.path.join(root_dir, f"{dev_partition}.txt")
    if os.path.isfile(dev_label_path):
        dev_dataset = CtrSVDDDataset(
            base_dir=root_dir,
            partition=dev_partition,  # type: ignore[arg-type]
            reader=pipeline.reader,
            preprocessor=pipeline.preprocessor,
            mode=eval_mode,  # type: ignore[arg-type]
        )
        dev_loader = DataLoader(
            dev_dataset,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=num_workers,
            worker_init_fn=seed_worker,
            collate_fn=collate_fn,
        )

    return train_loader, dev_loader


def _unpack_batch(
    batch: Sequence[Any],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chuẩn hóa đầu ra batch thành `(x_batch, label_batch, soft_label)`."""
    if len(batch) < 3:
        raise ValueError(
            f"Batch phải có tối thiểu 3 phần tử (x_batch, label_batch, soft_label), nhận {len(batch)}."
        )
    return batch[0], batch[1], batch[2]


class Nes2NetTrainer:
    """Bộ điều phối huấn luyện, validation, checkpointing và ghi log W&B cho pipeline Nes2Net."""

    def __init__(
        self,
        pipeline: Nes2NetPipeline,
        cfg: Mapping[str, Any],
        device: Optional[torch.device] = None,
        wandb_logger: Optional[WandbLogger] = None,
        wandb_module: Optional[Any] = None,
        verbose: bool = True,
    ) -> None:
        self.pipeline = pipeline
        self.cfg = dict(cfg)
        train_cfg = dict(cfg.get("train", {}) or {})

        self.epochs = int(train_cfg.get("epochs", 75))
        self.lr = float(train_cfg.get("lr", 1e-6))
        self.min_lr = float(train_cfg.get("min_lr", 1e-9))
        self.weight_decay = float(train_cfg.get("weight_decay", 1e-4))
        self.t_max = int(train_cfg.get("T_max", 5))
        self.seed = int(train_cfg.get("seed", 42))
        self.log_dir = str(train_cfg.get("log_dir", "logs"))
        self.ssl_freeze_epoch = int(train_cfg.get("ssl_freeze_epoch", -1))
        self.resume_checkpoint_path: Optional[str] = train_cfg.get("resume_checkpoint_path") or None
        self.validate_every_epoch = bool(train_cfg.get("validate_every_epoch", False))
        max_steps_raw = train_cfg.get("max_steps_per_epoch", None)
        self.max_steps_per_epoch: Optional[int] = (
            int(max_steps_raw) if max_steps_raw is not None else None
        )

        self.device = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.pipeline.model.to(self.device)

        self.optimizer = optim.AdamW(
            self.pipeline.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999),
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, self.t_max),
            eta_min=self.min_lr,
        )

        if wandb_logger is not None:
            self.wandb_logger = wandb_logger
        else:
            wb_cfg = WandbConfig.from_pipeline_config(cfg, default_job_type="train")
            self.wandb_logger = WandbLogger(config=wb_cfg, wandb_module=wandb_module)

        self.start_epoch = 1
        self.best_val_eer = float("inf")
        self.global_step = 0
        self.verbose = bool(verbose)

        if self.resume_checkpoint_path:
            self.load_resume_checkpoint(self.resume_checkpoint_path)

    def _print(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def load_resume_checkpoint(self, checkpoint_path: str) -> None:
        """Khôi phục trạng thái mô hình, optimizer, scheduler và `best_val_eer`."""
        try:
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        except TypeError:
            ckpt = torch.load(checkpoint_path, map_location=self.device)

        self.pipeline.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.start_epoch = int(ckpt["epoch"]) + 1
        self.best_val_eer = float(ckpt.get("best_val_eer", float("inf")))
        self.global_step = int(ckpt.get("global_step", 0))
        self._print(
            f"[Resume] Loaded checkpoint: {checkpoint_path} | "
            f"start_epoch={self.start_epoch} | best_val_eer={self.best_val_eer}"
        )

    def _save_resume_checkpoint(self, checkpoint_dir: str, epoch: int) -> str:
        path = os.path.join(checkpoint_dir, "newest_checkpoint_for_resume.pth")
        payload = {
            "epoch": epoch,
            "global_step": self.global_step,
            "best_val_eer": self.best_val_eer,
            "model_state_dict": self.pipeline.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
        }
        torch.save(payload, path)
        return path

    def train_one_epoch(
        self,
        train_loader: DataLoader,
        epoch: int,
        ssl_freeze: bool = False,
    ) -> Dict[str, float]:
        """Huấn luyện 1 epoch và ghi log step-level lên W&B (nếu bật)."""
        model = self.pipeline.model
        criterion = self.pipeline.criterion
        model.train()

        total_loss = 0.0
        n_batches = 0
        pos_list: List[np.ndarray] = []
        neg_list: List[np.ndarray] = []

        log_every = self.wandb_logger.config.log_every_n_steps
        try:
            total_steps: Optional[int] = len(train_loader)
        except TypeError:
            total_steps = None
        if self.max_steps_per_epoch is not None:
            total_steps = (
                min(total_steps, self.max_steps_per_epoch)
                if total_steps is not None
                else self.max_steps_per_epoch
            )
        steps_display = str(total_steps) if total_steps is not None else "?"

        for step_idx, batch in enumerate(train_loader):
            if self.max_steps_per_epoch is not None and step_idx >= self.max_steps_per_epoch:
                break

            x_batch, label_batch, soft_label = _unpack_batch(batch)
            x_batch = x_batch.to(self.device)
            label_batch = label_batch.to(self.device)
            soft_label = soft_label.to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            pred = model(x_batch, ssl_freeze=ssl_freeze)  # (B, 1)
            loss = criterion(pred, soft_label)  # ()
            loss.backward()
            self.optimizer.step()

            loss_val = float(loss.detach().item())
            total_loss += loss_val
            n_batches += 1
            self.global_step += 1

            pred_flat = pred.detach().cpu().numpy().reshape(-1)
            labels_flat = label_batch.detach().cpu().numpy().reshape(-1)
            pos_mask = labels_flat == 1
            neg_mask = labels_flat == 0
            if np.any(pos_mask):
                pos_list.append(pred_flat[pos_mask])
            if np.any(neg_mask):
                neg_list.append(pred_flat[neg_mask])

            should_log_step = self.global_step % log_every == 0
            if should_log_step:
                self.wandb_logger.log(
                    {
                        "train/global_step": self.global_step,
                        "train/step_loss": loss_val,
                        "epoch": epoch,
                    }
                )
            if should_log_step or step_idx == 0:
                self._print(
                    f"[Train] Epoch {epoch}/{self.epochs} | "
                    f"step {step_idx + 1}/{steps_display} (global={self.global_step}) | "
                    f"step_loss={loss_val:.6f} | avg_loss={total_loss / n_batches:.6f}"
                )

        avg_loss = total_loss / max(1, n_batches)
        metrics: Dict[str, float] = {"train_loss": avg_loss}

        if pos_list and neg_list:
            pos_scores = np.concatenate(pos_list, axis=0)
            neg_scores = np.concatenate(neg_list, axis=0)
            metrics["train_eer"] = float(self.pipeline.metrics.compute_eer(pos_scores, neg_scores))

        return metrics

    def validate(self, dev_loader: DataLoader) -> Dict[str, float]:
        """Chạy đánh giá trên tập dev (`eval`, `torch.no_grad`)."""
        model = self.pipeline.model
        criterion = self.pipeline.criterion
        model.eval()

        total_loss = 0.0
        n_batches = 0
        pos_list: List[np.ndarray] = []
        neg_list: List[np.ndarray] = []

        with torch.no_grad():
            for step_idx, batch in enumerate(dev_loader):
                if self.max_steps_per_epoch is not None and step_idx >= self.max_steps_per_epoch:
                    break

                x_batch, label_batch, soft_label = _unpack_batch(batch)
                x_batch = x_batch.to(self.device)
                label_batch = label_batch.to(self.device)
                soft_label = soft_label.to(self.device)

                pred = model(x_batch)  # (B, 1)
                loss = criterion(pred, soft_label)
                total_loss += float(loss.detach().item())
                n_batches += 1

                pred_flat = pred.detach().cpu().numpy().reshape(-1)
                labels_flat = label_batch.detach().cpu().numpy().reshape(-1)
                pos_mask = labels_flat == 1
                neg_mask = labels_flat == 0
                if np.any(pos_mask):
                    pos_list.append(pred_flat[pos_mask])
                if np.any(neg_mask):
                    neg_list.append(pred_flat[neg_mask])

        avg_loss = total_loss / max(1, n_batches)
        metrics: Dict[str, float] = {"val_loss": avg_loss}

        if pos_list and neg_list:
            pos_scores = np.concatenate(pos_list, axis=0)
            neg_scores = np.concatenate(neg_list, axis=0)
            eer, mindcf = self.pipeline.metrics.evaluate(pos_scores, neg_scores)
            metrics["val_eer"] = float(eer)
            metrics["val_mindcf"] = float(mindcf)

        return metrics

    def fit(
        self,
        train_loader: DataLoader,
        dev_loader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        """Chạy toàn bộ quá trình huấn luyện, lưu checkpoint và đóng phiên W&B an toàn."""
        set_seed(self.seed)

        run_name = (
            self.wandb_logger.config.name
            or datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        )
        run_dir = os.path.join(self.log_dir, run_name)
        checkpoint_dir = os.path.join(run_dir, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)

        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(self.cfg, f, indent=2, ensure_ascii=False)

        best_model_path: Optional[str] = None
        last_resume_path: Optional[str] = None
        history: List[Dict[str, Any]] = []

        run_config = {
            **self.cfg,
            "runtime_env": collect_runtime_env_info(self.device),
        }

        with self.wandb_logger:
            run = self.wandb_logger.start(run_config=run_config)

            if hasattr(self.pipeline.model, "count_parameters"):
                p_info = self.pipeline.model.count_parameters(trainable_only=True)
                param_str = (
                    f"total={p_info['total']:,} (ssl={p_info['ssl']:,}, backend={p_info['backend']:,})"
                )
            else:
                n_trainable = sum(
                    p.numel() for p in self.pipeline.model.parameters() if p.requires_grad
                )
                param_str = f"total={n_trainable:,}"

            wb_cfg = self.wandb_logger.config
            wb_url = getattr(run, "url", None) if run is not None else None
            self._print(
                f"[Setup] device={self.device} | run_dir={run_dir} | "
                f"epochs={self.start_epoch}..{self.epochs} | lr={self.lr:.2e} | T_max={self.t_max} | "
                f"params: {param_str}"
            )
            self._print(
                f"[W&B] active={self.wandb_logger.is_active} | mode={wb_cfg.mode} | "
                f"entity={wb_cfg.entity or '<default>'} | project={wb_cfg.project} | "
                f"name={wb_cfg.name or '<auto>'}"
                + (f" | url={wb_url}" if wb_url else "")
            )

            for epoch in range(self.start_epoch, self.epochs + 1):
                epoch_t0 = time.perf_counter()
                ssl_freeze = epoch <= self.ssl_freeze_epoch
                train_metrics = self.train_one_epoch(
                    train_loader=train_loader,
                    epoch=epoch,
                    ssl_freeze=ssl_freeze,
                )
                self.scheduler.step()
                current_lr = float(self.scheduler.get_last_lr()[0])
                epoch_sec = time.perf_counter() - epoch_t0

                epoch_log: Dict[str, Any] = {
                    "epoch": epoch,
                    "train/lr": current_lr,
                    "train/loss": train_metrics["train_loss"],
                    "train/eer": train_metrics.get("train_eer"),
                }

                train_eer_str = (
                    f"{train_metrics['train_eer'] * 100:.2f}%"
                    if "train_eer" in train_metrics
                    else "N/A"
                )
                self._print(
                    f"[Epoch {epoch}/{self.epochs}] lr={current_lr:.2e} | "
                    f"train_loss={train_metrics['train_loss']:.6f} | "
                    f"train_eer={train_eer_str} | ssl_freeze={ssl_freeze} | "
                    f"time={epoch_sec:.1f}s"
                )

                last_resume_path = self._save_resume_checkpoint(checkpoint_dir, epoch)

                if dev_loader is not None and should_validate(
                    epoch=epoch,
                    t_max=self.t_max,
                    validate_every_epoch=self.validate_every_epoch,
                ):
                    val_metrics = self.validate(dev_loader)
                    epoch_log["val/loss"] = val_metrics["val_loss"]
                    if "val_eer" in val_metrics:
                        val_eer = val_metrics["val_eer"]
                        epoch_log["val/eer"] = val_eer
                        epoch_log["val/mindcf"] = val_metrics["val_mindcf"]

                        epoch_ckpt_path = os.path.join(
                            checkpoint_dir, f"model_{epoch}_EER_{val_eer:.6f}.pt"
                        )
                        torch.save(self.pipeline.model.state_dict(), epoch_ckpt_path)

                        is_best = val_eer < self.best_val_eer
                        if is_best:
                            self.best_val_eer = val_eer
                            best_model_path = os.path.join(checkpoint_dir, "best_model.pt")
                            torch.save(self.pipeline.model.state_dict(), best_model_path)

                        self._print(
                            f"[Val   {epoch}/{self.epochs}] val_loss={val_metrics['val_loss']:.6f} | "
                            f"val_eer={val_eer * 100:.2f}% | "
                            f"val_mindcf={val_metrics['val_mindcf']:.6f} | "
                            f"best_val_eer={self.best_val_eer * 100:.2f}%"
                        )
                        if is_best:
                            self._print(
                                f"[Checkpoint] Saved new best model -> {best_model_path} "
                                f"(val_eer={val_eer * 100:.2f}%)"
                            )
                    else:
                        self._print(
                            f"[Val   {epoch}/{self.epochs}] val_loss={val_metrics['val_loss']:.6f} | "
                            "val_eer=N/A (thiếu một lớp trong dev_loader)"
                        )

                self.wandb_logger.log(epoch_log)
                history.append(epoch_log)

            summary = {
                "best_val_eer": self.best_val_eer if np.isfinite(self.best_val_eer) else None,
                "final_epoch": self.epochs,
                "global_step": self.global_step,
                "best_model_path": best_model_path,
                "resume_checkpoint_path": last_resume_path,
            }
            self.wandb_logger.log_summary(summary)
            best_str = (
                f"{self.best_val_eer * 100:.2f}%"
                if np.isfinite(self.best_val_eer)
                else "N/A"
            )
            self._print(
                f"[Summary] Finished epochs={self.epochs} | global_step={self.global_step} | "
                f"best_val_eer={best_str} | best_model={best_model_path}"
            )

        return {
            "run_dir": run_dir,
            "checkpoint_dir": checkpoint_dir,
            "best_val_eer": self.best_val_eer,
            "best_model_path": best_model_path,
            "resume_checkpoint_path": last_resume_path,
            "history": history,
        }


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Huấn luyện đầy đủ Nes2Net (Stage 1 -> Stage 6).")
    parser.add_argument(
        "--config",
        type=str,
        default="config/nes2net_x.json",
        help="Đường dẫn tới file cấu hình JSON đầy đủ.",
    )
    parser.add_argument(
        "--base_dir",
        type=str,
        default=None,
        help="Ghi đè dataset.base_dir từ file config.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Ghi đè train.epochs từ file config.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Đường dẫn tới checkpoint newest_checkpoint_for_resume.pth để tiếp tục train.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Thiết bị chạy ('auto', 'cpu', 'cuda').",
    )
    parser.add_argument(
        "--dummy_ssl_backbone",
        action="store_true",
        help="Dùng backbone SSL giả lập nhẹ trên CPU/CI thay vì tải checkpoint WavLM.",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Bật ghi log Weights & Biases (ghi đè wandb.enabled trong config).",
    )
    parser.add_argument(
        "--wandb_mode",
        type=str,
        default=None,
        choices=["online", "offline", "disabled"],
        help="Ghi đè wandb.mode ('online', 'offline', 'disabled').",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default=None,
        help="Ghi đè wandb.project.",
    )
    parser.add_argument(
        "--wandb_name",
        type=str,
        default=None,
        help="Ghi đè wandb.name.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Chế độ debug: chỉ chạy tối đa 2 step/epoch và validate mỗi epoch.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    from main import build_pipeline_from_config, load_config

    parser = build_argparser()
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    cfg.setdefault("train", {})
    cfg.setdefault("wandb", {})

    if args.epochs is not None:
        cfg["train"]["epochs"] = int(args.epochs)
    if args.resume is not None:
        cfg["train"]["resume_checkpoint_path"] = args.resume
    if args.debug:
        cfg["train"]["max_steps_per_epoch"] = 2
        cfg["train"]["validate_every_epoch"] = True
    if args.wandb:
        cfg["wandb"]["enabled"] = True
    if args.wandb_mode is not None:
        cfg["wandb"]["mode"] = args.wandb_mode
    if args.wandb_project is not None:
        cfg["wandb"]["project"] = args.wandb_project
    if args.wandb_name is not None:
        cfg["wandb"]["name"] = args.wandb_name

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    pipeline = build_pipeline_from_config(cfg, dummy_ssl_backbone=args.dummy_ssl_backbone)
    train_loader, dev_loader = build_dataloaders_from_config(
        cfg=cfg,
        pipeline=pipeline,
        base_dir=args.base_dir,
    )

    trainer = Nes2NetTrainer(pipeline=pipeline, cfg=cfg, device=device)
    result = trainer.fit(train_loader=train_loader, dev_loader=dev_loader)
    print(
        f"[Train done] run_dir={result['run_dir']} "
        f"best_val_eer={result['best_val_eer']:.6f} "
        f"best_model={result['best_model_path']}"
    )


if __name__ == "__main__":
    main()
