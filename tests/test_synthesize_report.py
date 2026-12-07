import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.synthesize_report import (
    aggregate_rd_points,
    bd_psnr,
    bd_rate,
    compute_bd_table,
    load_summary,
    synthesize_report,
)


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


class BjontegaardTests(unittest.TestCase):
    ANCHOR_METRICS = np.array([30.0, 32.0, 34.0, 36.0])
    ANCHOR_RATES = np.array([1.0, 0.8, 0.6, 0.45])

    def test_identical_curves_give_zero(self) -> None:
        value = bd_rate(
            self.ANCHOR_RATES,
            self.ANCHOR_METRICS,
            self.ANCHOR_RATES,
            self.ANCHOR_METRICS,
        )
        self.assertAlmostEqual(value, 0.0, places=9)

    def test_half_rate_gives_minus_fifty_percent(self) -> None:
        value = bd_rate(
            self.ANCHOR_RATES,
            self.ANCHOR_METRICS,
            self.ANCHOR_RATES * 0.5,
            self.ANCHOR_METRICS,
        )
        self.assertAlmostEqual(value, -50.0, places=6)

    def test_bd_psnr_for_one_db_shift(self) -> None:
        value = bd_psnr(
            self.ANCHOR_RATES,
            self.ANCHOR_METRICS,
            self.ANCHOR_RATES,
            self.ANCHOR_METRICS + 1.0,
        )
        self.assertAlmostEqual(value, 1.0, places=6)

    def test_fewer_than_four_points_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bd_rate([1.0, 0.8, 0.6], [30.0, 32.0, 34.0], self.ANCHOR_RATES, self.ANCHOR_METRICS)

    def test_non_increasing_metrics_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bd_rate(
                self.ANCHOR_RATES,
                self.ANCHOR_METRICS,
                self.ANCHOR_RATES,
                np.array([30.0, 30.0, 34.0, 36.0]),
            )

    def test_missing_overlap_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bd_rate(
                self.ANCHOR_RATES,
                self.ANCHOR_METRICS,
                self.ANCHOR_RATES,
                self.ANCHOR_METRICS + 20.0,
            )

    def test_non_positive_rates_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bd_rate(
                self.ANCHOR_RATES,
                self.ANCHOR_METRICS,
                np.array([0.5, 0.4, 0.0, 0.2]),
                self.ANCHOR_METRICS,
            )

    def test_small_grid_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bd_rate(
                self.ANCHOR_RATES,
                self.ANCHOR_METRICS,
                self.ANCHOR_RATES,
                self.ANCHOR_METRICS,
                grid_points=4,
            )


class RdArtifactTests(unittest.TestCase):
    def _write_summary(self, path: Path) -> None:
        metrics = [30.0, 32.0, 34.0, 36.0]
        jpeg_rates = [1.0, 0.8, 0.6, 0.45]
        rows = []
        for index, (quality, rate, metric) in enumerate(zip([30, 45, 60, 75], jpeg_rates, metrics)):
            rows.append(
                {
                    "exp_name": "jpeg_baseline",
                    "arch": "jpeg_baseline",
                    "loss_type": f"jpeg_q{quality}",
                    "lambda_val": f"q{quality}",
                    "bpp": rate,
                    "rate_source": "actual_jpeg_bytes",
                    "psnr": metric,
                    "ms_ssim": 0.7 + 0.05 * index,
                }
            )
            rows.append(
                {
                    "exp_name": "lic_mse",
                    "arch": "scale_hyperprior",
                    "loss_type": "mse",
                    "lambda_val": f"{0.01 * (index + 1):.4f}",
                    "bpp": rate * 0.5,
                    "rate_source": "estimated_entropy",
                    "estimated_bpp": rate * 0.5,
                    "psnr": metric,
                    "ms_ssim": 0.7 + 0.05 * index,
                }
            )
        pd.DataFrame(rows).to_csv(path, index=False)

    def test_bd_table_and_plots_are_written(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "summary.csv"
            self._write_summary(source)
            output_dir = Path(temp_dir) / "out"
            synthesize_report(source, output_dir)

            for filename in ("rd_curve_psnr.png", "rd_curve_ms_ssim.png", "bd_rate_table.csv"):
                self.assertTrue((output_dir / filename).is_file(), filename)

            bd_table = pd.read_csv(output_dir / "bd_rate_table.csv")
            self.assertFalse(bd_table.empty)
            lic_row = bd_table[
                (bd_table["arch"] == "scale_hyperprior") & (bd_table["metric"] == "psnr")
            ].iloc[0]
            self.assertAlmostEqual(float(lic_row["bd_rate_percent"]), -50.0, places=4)
            self.assertIn("khác nguồn rate", str(lic_row["note"]))

            markdown = (output_dir / "report_draft_stage7.md").read_text(encoding="utf-8")
            self.assertIn("BD-rate so với anchor", markdown)
            self.assertIn("rd_curve_psnr.png", markdown)

    def test_points_and_table_degrade_gracefully_without_enough_data(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "summary.csv"
            pd.DataFrame(
                [
                    {
                        "exp_name": "jpeg_baseline",
                        "arch": "jpeg_baseline",
                        "loss_type": "jpeg_q75",
                        "lambda_val": "q75",
                        "bpp": 1.2,
                        "psnr": 30.0,
                        "ms_ssim": 0.9,
                    }
                ]
            ).to_csv(source, index=False)

            frame = load_summary(source)
            points = aggregate_rd_points(frame)
            self.assertEqual(len(points), 1)
            self.assertTrue(compute_bd_table(points).empty)
            _, markdown_path = synthesize_report(source, Path(temp_dir) / "out")
            self.assertIn("Chưa đủ điểm R–D", markdown_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
