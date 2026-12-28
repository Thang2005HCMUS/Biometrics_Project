import json
import os
import unittest


REQUIRED_TOP_LEVEL_KEYS = {
    "pipeline_kind",
    "dataset",
    "preprocessor",
    "batching",
    "model",
    "loss",
    "evaluation",
    "train",
    "wandb",
}


class TestConfigs(unittest.TestCase):
    """Kiểm tra các file cấu hình trong config/*.json hợp lệ và đủ trường."""

    def test_all_json_configs_valid_and_complete(self) -> None:
        config_dir = "config"
        json_files = [f for f in os.listdir(config_dir) if f.endswith(".json")]
        self.assertGreater(len(json_files), 0, "Thư mục config/ phải có ít nhất 1 file .json")

        for fname in json_files:
            path = os.path.join(config_dir, fname)
            with self.subTest(config_file=fname):
                with open(path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                self.assertIsInstance(cfg, dict)
                missing = REQUIRED_TOP_LEVEL_KEYS - set(cfg.keys())
                self.assertEqual(missing, set(), f"{fname} thiếu các key: {missing}")

                # Kiểm tra các sub-key quan trọng
                self.assertIn("reader", cfg["dataset"])
                self.assertIn("collator", cfg["batching"])
                self.assertIn("ssl_frontend", cfg["model"])
                self.assertIn("backend", cfg["model"])
                self.assertIn("wrapper", cfg["model"])
                self.assertIn("metrics", cfg["evaluation"])
                self.assertIn("enabled", cfg["wandb"])
                self.assertIn("project", cfg["wandb"])
                self.assertIn("mode", cfg["wandb"])
                self.assertIn(cfg["wandb"]["mode"], ("online", "offline", "disabled"))
                self.assertIsInstance(cfg["wandb"]["log_every_n_steps"], int)
                self.assertGreaterEqual(cfg["wandb"]["log_every_n_steps"], 1)

    def test_wandb_config_parser_if_torch_available(self) -> None:
        try:
            from src.wandb_logger import WandbConfig
        except ImportError:
            self.skipTest("torch/numpy chưa cài trong môi trường này")

        config_dir = "config"
        for fname in sorted(f for f in os.listdir(config_dir) if f.endswith(".json")):
            with self.subTest(config_file=fname):
                with open(os.path.join(config_dir, fname), "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                wb_cfg = WandbConfig.from_pipeline_config(cfg)
                self.assertEqual(wb_cfg.project, cfg["wandb"]["project"])
                self.assertEqual(wb_cfg.mode, cfg["wandb"]["mode"])


if __name__ == "__main__":
    unittest.main()
