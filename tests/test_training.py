import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.train import train


class TrainingIntegrationTests(unittest.TestCase):
    def test_one_epoch_uses_validation_split_and_saves_resumable_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            train_dir = root / "train"
            train_dir.mkdir()
            for index in range(3):
                Image.new("RGB", (64, 64), color=(index * 50, 20, 40)).save(
                    train_dir / f"image_{index}.png"
                )

            config = {
                "exp_name": "smoke",
                "data": {
                    "train_dir": str(train_dir),
                    "kodak_dir": str(root / "unused_kodak"),
                    "patch_size": 64,
                    "patches_per_image": 1,
                    "max_train_images": 3,
                    "val_fraction": 0.34,
                },
                "model": {
                    "arch": "scale_hyperprior",
                    "num_features": 4,
                    "latent_channels": 4,
                    "hyper_channels": 2,
                },
                "loss": {"type": "mse", "lmbda": 0.01},
                "train": {
                    "seed": 12,
                    "batch_size": 1,
                    "grad_accum_steps": 2,
                    "epochs": 1,
                    "num_workers": 0,
                    "run_dir": str(root / "runs"),
                },
            }
            run_dir = train(config)

            self.assertTrue((run_dir / "checkpoints" / "last.pt").is_file())
            self.assertTrue((run_dir / "checkpoints" / "best.pt").is_file())
            split = json.loads((run_dir / "data_split.json").read_text(encoding="utf-8"))
            self.assertFalse(set(split["train_images"]) & set(split["validation_images"]))
            self.assertFalse(split["kodak_is_training_validation"])
            self.assertTrue((run_dir / "config.yaml").is_file())
            self.assertTrue((run_dir / "environment.yaml").is_file())

            resumed_config = {
                **config,
                "train": {**config["train"], "epochs": 2},
            }
            train(resumed_config, cli_overrides={"resume": "last"})
            log_rows = (run_dir / "train_log.csv").read_text(encoding="utf-8").splitlines()
            self.assertIn("2,", log_rows[-1])


if __name__ == "__main__":
    unittest.main()
