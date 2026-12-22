import csv
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from src.eval_rd import _format_console_path, evaluate_dataset
from src.models import build_model


class EvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.images = self.root / "images"
        self.images.mkdir()
        Image.new("RGB", (64, 64), color=(90, 120, 150)).save(self.images / "sample.png")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_console_path_escapes_characters_unavailable_in_legacy_encodings(self) -> None:
        path = "C:/Users/test/Ta\u0300i liệu/output.csv"
        display_path = _format_console_path(path)
        self.assertTrue(display_path.isascii())
        self.assertIn("\\u0300", display_path)

    def test_jpeg_baseline_records_actual_rate_and_quality_label(self) -> None:
        output_csv = self.root / "jpeg.csv"
        rows = evaluate_dataset(
            data_dir=str(self.images),
            out_csv=str(output_csv),
            quality=55,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["rate_source"], "actual_jpeg_bytes")
        self.assertEqual(rows[0]["loss_type"], "jpeg_q55")
        self.assertGreater(rows[0]["actual_bpp"], 0)
        self.assertEqual(rows[0]["estimated_bpp"], "")
        with output_csv.open(newline="", encoding="utf-8") as file:
            self.assertEqual(len(list(csv.DictReader(file))), 1)

    def test_learned_model_labels_likelihood_rate_as_estimated(self) -> None:
        model_config = {
            "arch": "scale_hyperprior",
            "num_features": 4,
            "latent_channels": 4,
            "hyper_channels": 2,
        }
        model = build_model(model_config)
        checkpoint = self.root / "model.pt"
        torch.save(
            {
                "model_state": model.state_dict(),
                "config": {
                    "model": model_config,
                    "loss": {"type": "mse", "lmbda": 0.08},
                },
            },
            checkpoint,
        )
        rows = evaluate_dataset(
            data_dir=str(self.images),
            out_csv=str(self.root / "learned.csv"),
            checkpoint=str(checkpoint),
            arch="scale_hyperprior",
        )
        self.assertEqual(rows[0]["rate_source"], "estimated_entropy")
        self.assertEqual(rows[0]["lambda_val"], "0.08")
        self.assertGreater(rows[0]["estimated_bpp"], 0)
        self.assertEqual(rows[0]["actual_bpp"], "")
        self.assertEqual(rows[0]["dec_ms"], "")
        self.assertGreater(rows[0]["inference_ms"], 0)

    def test_architecture_is_inferred_from_checkpoint_when_omitted(self) -> None:
        model_config = {
            "arch": "mean_scale_hyperprior",
            "num_features": 4,
            "latent_channels": 4,
            "hyper_channels": 2,
        }
        model = build_model(model_config)
        checkpoint = self.root / "mean_scale.pt"
        torch.save(
            {
                "model_state": model.state_dict(),
                "config": {
                    "model": model_config,
                    "loss": {"type": "mse", "lmbda": 0.01},
                },
            },
            checkpoint,
        )
        rows = evaluate_dataset(
            data_dir=str(self.images),
            out_csv=str(self.root / "mean_scale.csv"),
            checkpoint=str(checkpoint),
        )
        self.assertEqual(rows[0]["arch"], "mean_scale_hyperprior")

    def test_mismatched_existing_csv_schema_is_rejected(self) -> None:
        output_csv = self.root / "old.csv"
        output_csv.write_text("bpp,psnr\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "does not match"):
            evaluate_dataset(data_dir=str(self.images), out_csv=str(output_csv))

    def test_bitstream_mode_reports_actual_and_estimated_bpp(self) -> None:
        model_config = {
            "arch": "scale_hyperprior",
            "num_features": 4,
            "latent_channels": 4,
            "hyper_channels": 2,
        }
        model = build_model(model_config)
        checkpoint = self.root / "model_bitstream.pt"
        torch.save(
            {
                "model_state": model.state_dict(),
                "config": {
                    "model": model_config,
                    "loss": {"type": "mse", "lmbda": 0.01},
                },
            },
            checkpoint,
        )
        rows = evaluate_dataset(
            data_dir=str(self.images),
            out_csv=str(self.root / "bitstream.csv"),
            checkpoint=str(checkpoint),
            arch="scale_hyperprior",
            codec_mode="bitstream",
        )
        self.assertEqual(rows[0]["rate_source"], "actual_entropy_bitstream")
        self.assertGreater(rows[0]["actual_bpp"], 0)
        self.assertGreater(rows[0]["estimated_bpp"], 0)
        self.assertGreater(rows[0]["enc_ms"], 0)
        self.assertGreater(rows[0]["dec_ms"], 0)


if __name__ == "__main__":
    unittest.main()
