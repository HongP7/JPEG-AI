import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.synthesize_report import load_summary, synthesize_report


class SynthesizeReportTests(unittest.TestCase):
    def test_legacy_and_new_rate_rows_are_not_mislabeled(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "summary.csv"
            pd.DataFrame(
                [
                    {
                        "exp_name": "jpeg",
                        "arch": "jpeg_baseline",
                        "loss_type": "jpeg_q75",
                        "lambda_val": "q75",
                        "bpp": 1.2,
                        "psnr": 30.0,
                        "ms_ssim": 0.9,
                    },
                    {
                        "exp_name": "learned",
                        "arch": "scale_hyperprior",
                        "loss_type": "mse",
                        "lambda_val": "0.01",
                        "bpp": 0.2,
                        "rate_source": "estimated_entropy",
                        "estimated_bpp": 0.2,
                        "actual_bpp": "",
                        "psnr": 20.0,
                        "ms_ssim": 0.7,
                    },
                ]
            ).to_csv(source, index=False)

            frame = load_summary(source)
            jpeg_row = frame[frame["arch"] == "jpeg_baseline"].iloc[0]
            learned_row = frame[frame["arch"] == "scale_hyperprior"].iloc[0]
            self.assertEqual(jpeg_row["rate_source"], "actual_jpeg_bytes")
            self.assertEqual(jpeg_row["actual_bpp"], 1.2)
            self.assertTrue(pd.isna(jpeg_row["estimated_bpp"]))
            self.assertEqual(learned_row["estimated_bpp"], 0.2)
            self.assertTrue(pd.isna(learned_row["actual_bpp"]))

            csv_path, markdown_path = synthesize_report(source, Path(temp_dir) / "out")
            self.assertTrue(csv_path.is_file())
            self.assertTrue(markdown_path.is_file())
            self.assertIn("Không so sánh hai loại rate", markdown_path.read_text(encoding="utf-8"))

    def test_missing_summary_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(FileNotFoundError):
                load_summary(Path(temp_dir) / "missing.csv")


if __name__ == "__main__":
    unittest.main()
