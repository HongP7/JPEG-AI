import tempfile
import unittest
from pathlib import Path

from src.config import load_config, normalize_config, save_run_metadata


class ConfigTests(unittest.TestCase):
    def test_base_config_normalizes_legacy_keys(self) -> None:
        config = load_config("configs/base.yaml")
        self.assertEqual(config["loss"]["type"], "mse")
        self.assertEqual(config["model"]["num_features"], 64)
        self.assertEqual(config["train"]["batch_size"], 1)
        self.assertEqual(config["data"]["val_fraction"], 0.2)

    def test_legacy_config_keys_remain_supported(self) -> None:
        config = normalize_config(
            {
                "seed": 9,
                "model": {"num_channels": 96},
                "loss": {"loss_type": "msssim"},
                "data": {"batch_size": 3, "num_workers": 2},
                "train": {"save_dir": "artifacts"},
                "exp_name": "legacy_run",
            }
        )
        self.assertEqual(config["model"]["num_features"], 96)
        self.assertEqual(config["loss"]["type"], "msssim")
        self.assertEqual(config["train"]["run_dir"], "artifacts")
        self.assertEqual(config["train"]["exp_name"], "legacy_run")
        self.assertEqual(config["train"]["seed"], 9)
        self.assertEqual(config["train"]["batch_size"], 3)
        self.assertEqual(config["train"]["num_workers"], 2)

    def test_invalid_patch_size_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "multiple of 64"):
            normalize_config({"data": {"patch_size": 128 + 1}})

    def test_run_metadata_is_saved(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            save_run_metadata(load_config("configs/base.yaml"), temp_dir)
            self.assertTrue((Path(temp_dir) / "config.yaml").is_file())
            self.assertTrue((Path(temp_dir) / "environment.yaml").is_file())


if __name__ == "__main__":
    unittest.main()
