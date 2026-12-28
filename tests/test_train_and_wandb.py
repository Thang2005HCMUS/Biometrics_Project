"""Offline unit tests cho WandbLogger và vòng lặp huấn luyện Nes2NetTrainer (không cần token W&B)."""

import os
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Tuple
import unittest

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.pipeline import DefaultNes2NetPipeline
from src.stage3_batching import create_collator
from src.stage4_model import NestedRes2NetTDNN, SSLFrontend, create_model
from src.stage5_loss import create_loss
from src.stage6_evaluation import create_metrics
from src.train import Nes2NetTrainer, make_collate_fn, set_seed, should_validate
from src.wandb_logger import WandbConfig, WandbLogger


class _FakeTable:
    def __init__(self, columns: List[str], data: List[List[Any]]) -> None:
        self.columns = columns
        self.data = data


class _FakeWandbRun:
    def __init__(self, init_kwargs: Mapping[str, Any]) -> None:
        self.init_kwargs = dict(init_kwargs)
        self.defined_metrics: List[Tuple[str, Optional[str]]] = []
        self.logged: List[Tuple[Dict[str, Any], Optional[int]]] = []
        self.summary: Dict[str, Any] = {}
        self.finished = False

    def define_metric(self, name: str, step_metric: Optional[str] = None) -> None:
        self.defined_metrics.append((name, step_metric))

    def log(self, payload: Mapping[str, Any], step: Optional[int] = None) -> None:
        self.logged.append((dict(payload), step))

    def finish(self) -> None:
        self.finished = True


class _FakeWandbModule:
    Table = _FakeTable

    def __init__(self) -> None:
        self.runs: List[_FakeWandbRun] = []

    def init(self, **kwargs: Any) -> _FakeWandbRun:
        run = _FakeWandbRun(kwargs)
        self.runs.append(run)
        return run


class _TinySSL(SSLFrontend):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Conv1d(1, 16, kernel_size=1)

    def _se_merge(self, hidden_states: List[torch.Tensor]) -> torch.Tensor:
        return hidden_states[-1]

    def _weighted_sum(self, hidden_states: List[torch.Tensor]) -> torch.Tensor:
        return hidden_states[-1]

    def _att_merge(self, hidden_states: List[torch.Tensor]) -> torch.Tensor:
        return hidden_states[-1]

    def extract_hidden_states(self, x: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
        return {"hidden_states": [x.unsqueeze(-1)]}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.unsqueeze(1))  # (B, 16, L)


class _TinyBackend(NestedRes2NetTDNN):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.mean(dim=-1))  # (B, 1)


class _InMemoryAudioDataset(Dataset):
    def __init__(self, n_samples: int = 8, seq_len: int = 64) -> None:
        self.items: List[Tuple[torch.Tensor, int, str]] = []
        for i in range(n_samples):
            label = 1 if i % 2 == 0 else 0
            # Mẫu bonafide lệch dương, mẫu spoof lệch âm để EER hội tụ nhanh
            signal = torch.randn(seq_len, dtype=torch.float32) * 0.2 + (0.8 if label == 1 else -0.8)
            self.items.append((signal, label, f"sample_{i:03d}"))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, str]:
        return self.items[index]


class TestWandbLogger(unittest.TestCase):
    """Kiểm thử WandbLogger hoàn toàn offline bằng _FakeWandbModule (không cần token)."""

    def test_disabled_mode_never_calls_init(self) -> None:
        fake_wandb = _FakeWandbModule()
        cfg = WandbConfig(enabled=False, mode="offline")
        logger = WandbLogger(config=cfg, wandb_module=fake_wandb)
        self.assertIsNone(logger.start(run_config={"a": 1}))
        self.assertFalse(logger.is_active)
        logger.log({"train/loss": 0.5})
        logger.finish()
        self.assertEqual(len(fake_wandb.runs), 0)

    def test_config_parsing_and_validation(self) -> None:
        parsed = WandbConfig.from_pipeline_config(
            {
                "wandb": {
                    "enabled": True,
                    "project": "TestProj",
                    "mode": "offline",
                    "tags": ["t1", "t2"],
                    "log_every_n_steps": 5,
                }
            }
        )
        self.assertTrue(parsed.enabled)
        self.assertEqual(parsed.project, "TestProj")
        self.assertEqual(parsed.mode, "offline")
        self.assertEqual(parsed.tags, ("t1", "t2"))
        self.assertEqual(parsed.log_every_n_steps, 5)

        with self.assertRaises(ValueError):
            WandbConfig.from_pipeline_config({"wandb": {"mode": "invalid"}})
        with self.assertRaises(ValueError):
            WandbConfig.from_pipeline_config({"wandb": {"log_every_n_steps": 0}})

    def test_full_lifecycle_filters_nan_and_logs_tables_and_reports(self) -> None:
        fake_wandb = _FakeWandbModule()
        cfg = WandbConfig(enabled=True, project="OfflineTest", mode="offline", max_table_rows=2)
        with WandbLogger(config=cfg, wandb_module=fake_wandb) as logger:
            run = logger.start(run_config={"epochs": 2})
            self.assertIsNotNone(run)
            self.assertTrue(logger.is_active)
            self.assertGreater(len(run.defined_metrics), 0)

            logger.log(
                {
                    "train/loss": np.float32(0.25),
                    "bad_nan": float("nan"),
                    "bad_inf": float("inf"),
                    "epoch": np.int64(1),
                }
            )
            logger.log_summary({"best_val_eer": 0.1, "skip_nan": float("nan")})
            logger.log_inference_results(
                [("f1", 0.9), ("f2", -0.5), ("f3", 0.2)],
                elapsed_sec=0.3,
                threshold=0.0,
            )
            logger.log_ctrsvdd_eval_report(
                {
                    "num_matched": 10,
                    "num_missing": 0,
                    "wo_acesinger": {"eer": 0.025, "eer_percent": 2.5, "mindcf": 0.02},
                    "by_attack": {"A09": {"eer_percent": 1.2, "mindcf": 0.01}},
                }
            )

        self.assertTrue(run.finished)
        self.assertFalse(logger.is_active)
        first_payload = run.logged[0][0]
        self.assertIn("train/loss", first_payload)
        self.assertIn("epoch", first_payload)
        self.assertNotIn("bad_nan", first_payload)
        self.assertNotIn("bad_inf", first_payload)
        self.assertNotIn("skip_nan", run.summary)
        self.assertIn("eval/wo_acesinger_eer_pct", run.summary)
        self.assertIn("eval/attack_A09_eer_pct", run.summary)
        self.assertIn("infer/predictions", run.logged[1][0])
        self.assertEqual(len(run.logged[1][0]["infer/predictions"].data), 2)


class TestNes2NetTrainer(unittest.TestCase):
    """Kiểm thử helpers, vòng lặp fit() 2 epoch, lưu/resume checkpoint và ghi log W&B giả lập."""

    def test_should_validate_schedule(self) -> None:
        self.assertTrue(should_validate(epoch=1, t_max=5))
        self.assertFalse(should_validate(epoch=2, t_max=5))
        self.assertTrue(should_validate(epoch=14, t_max=5))  # (14-5)%10 == 9
        self.assertTrue(should_validate(epoch=15, t_max=5))  # (15-5)%10 == 0
        self.assertTrue(should_validate(epoch=16, t_max=5))  # (16-5)%10 == 1
        self.assertTrue(should_validate(epoch=2, t_max=5, validate_every_epoch=True))

    def test_fit_two_epochs_updates_weights_logs_wandb_and_resumes(self) -> None:
        set_seed(42)
        collator = create_collator("default")
        collate_fn = make_collate_fn(collator)
        train_loader = DataLoader(_InMemoryAudioDataset(n_samples=8), batch_size=4, collate_fn=collate_fn)
        dev_loader = DataLoader(_InMemoryAudioDataset(n_samples=6), batch_size=2, collate_fn=collate_fn)

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = {
                "train": {
                    "epochs": 2,
                    "lr": 1e-2,
                    "min_lr": 1e-4,
                    "weight_decay": 1e-4,
                    "T_max": 2,
                    "seed": 42,
                    "log_dir": tmpdir,
                    "ssl_freeze_epoch": -1,
                    "validate_every_epoch": True,
                },
                "wandb": {
                    "enabled": True,
                    "project": "TestTrain",
                    "name": "offline_run",
                    "mode": "offline",
                    "log_every_n_steps": 1,
                },
            }

            pipeline = DefaultNes2NetPipeline(
                collator=collator,
                model=create_model("wavlm_nes2net", ssl_model=_TinySSL(), backend=_TinyBackend()),
                criterion=create_loss("binary_focal", gamma=2.0, alpha=0.25, use_logits=True),
                metrics=create_metrics("eer_mindcf", prior=0.5, cost_fn=1.0),
            )
            init_weight = pipeline.model.backend.fc.weight.detach().clone()

            fake_wandb = _FakeWandbModule()
            trainer = Nes2NetTrainer(
                pipeline=pipeline,
                cfg=cfg,
                device=torch.device("cpu"),
                wandb_module=fake_wandb,
            )
            result = trainer.fit(train_loader=train_loader, dev_loader=dev_loader)

            # Kiểm tra trọng số đã được cập nhật và checkpoint đã tạo
            after_weight = pipeline.model.backend.fc.weight.detach()
            self.assertFalse(torch.allclose(init_weight, after_weight))
            self.assertTrue(os.path.isfile(result["best_model_path"]))
            self.assertTrue(os.path.isfile(result["resume_checkpoint_path"]))
            self.assertTrue(os.path.isfile(os.path.join(result["run_dir"], "config.json")))
            self.assertEqual(len(result["history"]), 2)

            # Kiểm tra W&B fake nhận đủ log step + epoch + val + summary và đã finish
            run = fake_wandb.runs[0]
            self.assertTrue(run.finished)
            self.assertEqual(run.summary["final_epoch"], 2)
            self.assertEqual(run.summary["global_step"], 4)  # 2 epochs * 2 batches
            logged_keys = {k for payload, _ in run.logged for k in payload.keys()}
            self.assertIn("train/step_loss", logged_keys)
            self.assertIn("train/loss", logged_keys)
            self.assertIn("train/lr", logged_keys)
            self.assertIn("val/loss", logged_keys)
            self.assertIn("val/eer", logged_keys)
            self.assertIn("val/mindcf", logged_keys)

            # Kiểm tra resume từ newest_checkpoint_for_resume.pth tới epoch 3
            cfg_resume = {
                "train": {
                    **cfg["train"],
                    "epochs": 3,
                    "resume_checkpoint_path": result["resume_checkpoint_path"],
                },
                "wandb": {**cfg["wandb"], "name": "offline_resume"},
            }
            pipeline2 = DefaultNes2NetPipeline(
                collator=collator,
                model=create_model("wavlm_nes2net", ssl_model=_TinySSL(), backend=_TinyBackend()),
                criterion=create_loss("binary_focal", gamma=2.0, alpha=0.25, use_logits=True),
                metrics=create_metrics("eer_mindcf", prior=0.5, cost_fn=1.0),
            )
            fake_wandb2 = _FakeWandbModule()
            trainer2 = Nes2NetTrainer(
                pipeline=pipeline2,
                cfg=cfg_resume,
                device=torch.device("cpu"),
                wandb_module=fake_wandb2,
            )
            self.assertEqual(trainer2.start_epoch, 3)
            self.assertEqual(trainer2.global_step, 4)
            resumed = trainer2.fit(train_loader=train_loader, dev_loader=dev_loader)
            self.assertEqual(len(resumed["history"]), 1)
            self.assertEqual(resumed["history"][0]["epoch"], 3)


if __name__ == "__main__":
    unittest.main()
