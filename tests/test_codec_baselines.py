import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image, features

from src.eval_rd import evaluate_dataset

SUPPORTED = {
    "webp": features.check("webp"),
    "avif": features.check("avif"),
}


class CodecBaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.images = self.root / "images"
        self.images.mkdir()
        Image.new("RGB", (64, 64), color=(90, 120, 150)).save(self.images / "sample.png")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_webp_baseline_labels_and_saves_decoded(self) -> None:
        if not SUPPORTED["webp"]:
            self.skipTest("Pillow không hỗ trợ WebP")
        decoded = self.root / "decoded"
        rows = evaluate_dataset(
            data_dir=str(self.images),
            out_csv=str(self.root / "webp.csv"),
            baseline="webp",
            quality=40,
            save_decoded_dir=str(decoded),
        )
        self.assertEqual(rows[0]["rate_source"], "actual_webp_bytes")
        self.assertEqual(rows[0]["loss_type"], "webp_q40")
        self.assertEqual(rows[0]["arch"], "webp_baseline")
        self.assertGreater(rows[0]["actual_bpp"], 0)
        self.assertTrue((decoded / rows[0]["exp_name"] / "sample.png").is_file())

    def test_avif_baseline_produces_actual_bytes(self) -> None:
        if not SUPPORTED["avif"]:
            self.skipTest("Pillow không hỗ trợ AVIF")
        rows = evaluate_dataset(
            data_dir=str(self.images),
            out_csv=str(self.root / "avif.csv"),
            baseline="avif",
            quality=50,
        )
        self.assertEqual(rows[0]["rate_source"], "actual_avif_bytes")
        self.assertGreater(rows[0]["actual_bpp"], 0)

    def test_unknown_baseline_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported baseline"):
            evaluate_dataset(
                data_dir=str(self.images),
                out_csv=str(self.root / "bad.csv"),
                baseline="bpg",
            )

    def test_csv_schema_is_shared_across_codecs(self) -> None:
        if not SUPPORTED["webp"]:
            self.skipTest("Pillow không hỗ trợ WebP")
        output = self.root / "shared.csv"
        evaluate_dataset(
            data_dir=str(self.images), out_csv=str(output), quality=30
        )
        evaluate_dataset(
            data_dir=str(self.images),
            out_csv=str(output),
            baseline="webp",
            quality=30,
        )
        with output.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["arch"] for row in rows}, {"jpeg_baseline", "webp_baseline"})


if __name__ == "__main__":
    unittest.main()
