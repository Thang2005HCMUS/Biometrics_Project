import argparse
import json
import os
import time
from typing import Any, Dict, List

import torch
import torch.nn as nn

from src.pipeline import Nes2NetPipeline, create_pipeline
from src.stage1_input import create_audio_reader
from src.stage2_preprocess import create_preprocessor
from src.stage3_batching import create_collator
from src.stage4_model import create_backend, create_model, create_ssl_frontend
from src.stage5_loss import create_loss
from src.stage6_evaluation import create_metrics
from src.wandb_logger import WandbConfig, WandbLogger, collect_runtime_env_info


class _LightweightSSLBackbone(nn.Module):
    """Backbone SSL giả lập nhẹ trên CPU/CI để kiểm thử `WavLMSSLFrontend` mà không tải 1.2GB checkpoint."""

    def __init__(self, n_layer: int = 25, out_dim: int = 1024, stride: int = 320) -> None:
        super().__init__()
        self.n_layer = n_layer
        self.out_dim = out_dim
        self.stride = stride
        self.proj = nn.Linear(1, out_dim)

    def forward(self, x: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
        b, length = x.shape
        t_frames = max(1, length // self.stride)
        trimmed = x[:, : t_frames * self.stride]
        if trimmed.shape[1] < t_frames * self.stride:
            trimmed = nn.functional.pad(trimmed, (0, t_frames * self.stride - trimmed.shape[1]))
        energy = trimmed.view(b, t_frames, self.stride).mean(dim=-1, keepdim=True)
        base = self.proj(energy)
        return {"hidden_states": [base * (1.0 + 0.01 * i) for i in range(self.n_layer)]}


def load_config(config_path: str) -> Dict[str, Any]:
    """Đọc 1 file cấu hình JSON chứa đầy đủ thông tin toàn bộ pipeline."""
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_pipeline_from_config(
    cfg: Dict[str, Any],
    *,
    dummy_ssl_backbone: bool = False,
) -> Nes2NetPipeline:
    """Khởi tạo toàn bộ các stage từ 1 dict cấu hình qua các hàm factory."""
    reader_cfg = cfg["dataset"]["reader"]
    reader = create_audio_reader(
        kind=reader_cfg["kind"],
        **reader_cfg.get("params", {}),
    )

    preproc_cfg = cfg["preprocessor"]
    preprocessor = create_preprocessor(
        kind=preproc_cfg["kind"],
        **preproc_cfg.get("params", {}),
    )

    collator_cfg = cfg["batching"]["collator"]
    collator = create_collator(
        kind=collator_cfg["kind"],
        **collator_cfg.get("params", {}),
    )

    model_cfg = cfg["model"]
    ssl_params = dict(model_cfg["ssl_frontend"].get("params", {}))
    if dummy_ssl_backbone and model_cfg["ssl_frontend"]["kind"] == "wavlm":
        ssl_params.setdefault(
            "backbone",
            _LightweightSSLBackbone(
                n_layer=int(ssl_params.get("n_layer", 25)),
                out_dim=int(ssl_params.get("out_dim", 1024)),
            ),
        )
    ssl_frontend = create_ssl_frontend(
        kind=model_cfg["ssl_frontend"]["kind"],
        **ssl_params,
    )
    backend = create_backend(
        kind=model_cfg["backend"]["kind"],
        **model_cfg["backend"].get("params", {}),
    )
    wrapper_cfg = model_cfg["wrapper"]
    model = create_model(
        kind=wrapper_cfg["kind"],
        ssl_model=ssl_frontend,
        backend=backend,
        **wrapper_cfg.get("params", {}),
    )

    loss_cfg = cfg["loss"]
    criterion = create_loss(
        kind=loss_cfg["kind"],
        **loss_cfg.get("params", {}),
    )

    metrics_cfg = cfg["evaluation"]["metrics"]
    metrics = create_metrics(
        kind=metrics_cfg["kind"],
        **metrics_cfg.get("params", {}),
    )

    return create_pipeline(
        kind=cfg.get("pipeline_kind", "default"),
        reader=reader,
        preprocessor=preprocessor,
        collator=collator,
        model=model,
        criterion=criterion,
        metrics=metrics,
        train_mode=preproc_cfg.get("train_mode", "train"),
        eval_mode=preproc_cfg.get("eval_mode", "full"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Nes2Net Modular Pipeline Entrypoint")
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.json",
        help="Đường dẫn tới 1 file .json chứa cấu hình đầy đủ",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "eval", "infer"],
        help="Chế độ chạy pipeline",
    )
    parser.add_argument(
        "--file_to_test",
        type=str,
        default="sample.flac",
        help="Đường dẫn file audio khi chạy smoke test / --mode infer",
    )
    parser.add_argument(
        "--dummy_ssl_backbone",
        action="store_true",
        help="Dùng backbone SSL giả lập nhẹ trên CPU/CI thay vì tải checkpoint WavLM 1.2GB",
    )
    parser.add_argument(
        "--full_train",
        action="store_true",
        help="Chạy vòng lặp huấn luyện đầy đủ (DataLoader + AdamW + CosineAnnealingLR + checkpoint)",
    )
    parser.add_argument(
        "--base_dir",
        type=str,
        default=None,
        help="Ghi đè dataset.base_dir khi chạy --mode train --full_train",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Ghi đè train.epochs khi chạy --mode train --full_train",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Đường dẫn checkpoint newest_checkpoint_for_resume.pth khi chạy --full_train",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Thiết bị chạy ('auto', 'cpu', 'cuda')",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Bật ghi log Weights & Biases (ghi đè wandb.enabled trong config)",
    )
    parser.add_argument(
        "--wandb_mode",
        type=str,
        default=None,
        choices=["online", "offline", "disabled"],
        help="Ghi đè wandb.mode ('online', 'offline', 'disabled')",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default=None,
        help="Ghi đè wandb.project",
    )
    parser.add_argument(
        "--wandb_name",
        type=str,
        default=None,
        help="Ghi đè wandb.name",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg.setdefault("train", {})
    cfg.setdefault("wandb", {})

    if args.epochs is not None:
        cfg["train"]["epochs"] = int(args.epochs)
    if args.resume is not None:
        cfg["train"]["resume_checkpoint_path"] = args.resume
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

    if args.mode == "train" and args.full_train:
        from src.train import Nes2NetTrainer, build_dataloaders_from_config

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
        return

    has_real_test_file = os.path.isfile(args.file_to_test)
    wb_cfg = WandbConfig.from_pipeline_config(cfg, default_job_type=args.mode)
    wb_logger = WandbLogger(config=wb_cfg)
    run_config = {**cfg, "runtime_env": collect_runtime_env_info(device)}

    with wb_logger:
        wb_logger.start(run_config=run_config)
        if args.mode == "train":
            pos_path = args.file_to_test if has_real_test_file else "sample_bonafide.flac"
            neg_path = args.file_to_test if has_real_test_file else "sample_spoof.flac"
            dummy_batch = [(pos_path, 1), (neg_path, 0)]
            loss = pipeline.run_train_step(dummy_batch)
            loss.backward()
            loss_val = float(loss.item())
            wb_logger.log({"train/loss": loss_val, "epoch": 1})
            wb_logger.log_summary({"train/loss": loss_val})
            print(f"[Train step] config={args.config} loss = {loss_val:.6f}")
        elif args.mode == "eval":
            import numpy as np

            pos_path = args.file_to_test if has_real_test_file else "bonafide.flac"
            neg_path = args.file_to_test if has_real_test_file else "spoof.flac"
            pos_scores = np.array([pipeline.run_inference(pos_path)], dtype=np.float32)
            neg_scores = np.array([pipeline.run_inference(neg_path)], dtype=np.float32)
            eer, mindcf = pipeline.metrics.evaluate(pos_scores, neg_scores)
            wb_logger.log({"eval/eer": eer, "eval/mindcf": mindcf})
            wb_logger.log_summary({"eval/eer": eer, "eval/mindcf": mindcf})
            print(f"[Eval] config={args.config} EER = {eer:.6f}, minDCF = {mindcf:.6f}")
        elif args.mode == "infer":
            t0 = time.perf_counter()
            score = pipeline.run_inference(args.file_to_test)
            elapsed = time.perf_counter() - t0
            wb_logger.log_inference_results([(args.file_to_test, score)], elapsed_sec=elapsed)
            print(f"[Infer] config={args.config} {args.file_to_test} -> score = {score:.6f}")


if __name__ == "__main__":
    main()
