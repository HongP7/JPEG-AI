import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.pad_overhead import area_overhead, pad_to_multiple, summarize
from src.semantic_eval import load_bpp_by_name, load_flat_images, run_semantic_eval
from src.pca_sweep import load_face_samples


def make_faces(root: Path, n_identities: int = 6, per_identity: int = 4, size: int = 32, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    bases = rng.normal(size=(n_identities, size * size)) * 0.15 + 0.5
    for identity_index in range(n_identities):
        identity_dir = root / f"s{identity_index + 1}"
        identity_dir.mkdir(parents=True, exist_ok=True)
        for image_index in range(per_identity):
            pixels = np.clip(
                bases[identity_index] + rng.normal(scale=0.02, size=size * size), 0.0, 1.0
            ).reshape(size, size)
            Image.fromarray((pixels * 255.0).astype(np.uint8), mode="L").save(
                identity_dir / f"{image_index + 1}.png"
            )


class SemanticEvalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.train = self.root / "faces"
        make_faces(self.train)
        self.reference = self.root / "reference"
        self.reference.mkdir()
        groups = {}
        for sample in load_face_samples(self.train, grayscale=True):
            groups.setdefault(sample.identity, []).append(sample)
        test_ids = sorted(groups)[:2]
        for identity in test_ids:
            for sample in groups[identity]:
                Image.open(sample.path).convert("L").save(
                    self.reference / f"{identity}__{sample.path.stem}.png"
                )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_identity_copy_scores_perfect(self) -> None:
        rows = run_semantic_eval(
            str(self.train), str(self.reference), {"copy": str(self.reference)}, num_components=10
        )
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(float(rows[0]["mean_cosine"]), 1.0, places=5)
        self.assertEqual(float(rows[0]["rank1_accuracy"]), 1.0)
        self.assertGreater(float(rows[0]["psnr"]), 90.0)

    def test_garbage_frames_score_low(self) -> None:
        """Ảnh giải mã là nhiễu ngẫu nhiên: metric ngữ nghĩa phải giảm mạnh."""
        garbage = self.root / "garbage"
        garbage.mkdir()
        rng = np.random.default_rng(1)
        for path in load_flat_images(self.reference):
            shape = np.asarray(Image.open(path).convert("L"), dtype=np.float64).shape
            noise = (rng.random(shape) * 255.0).astype(np.uint8)
            Image.fromarray(noise, mode="L").save(garbage / path.name)
        rows = run_semantic_eval(
            str(self.train), str(self.reference), {"garbage": str(garbage)}, num_components=10
        )
        self.assertLess(float(rows[0]["mean_cosine"]), 0.5)
        self.assertLess(float(rows[0]["psnr"]), 20.0)

    def test_missing_decoded_image_is_reported(self) -> None:
        partial = self.root / "partial"
        partial.mkdir()
        for path in load_flat_images(self.reference)[:-1]:
            Image.open(path).save(partial / path.name)
        with self.assertRaisesRegex(ValueError, "Thiếu"):
            run_semantic_eval(
                str(self.train), str(self.reference), {"partial": str(partial)}, num_components=8
            )

    def test_bpp_join_by_exp_name(self) -> None:
        metrics = self.root / "metrics.csv"
        metrics.write_text(
            "exp_name,bpp\njpeg_q30,0.5\njpeg_q30,0.7\n", encoding="utf-8"
        )
        self.assertAlmostEqual(load_bpp_by_name(str(metrics))["jpeg_q30"], 0.6)
        self.assertEqual(load_bpp_by_name(None), {})


class PadOverheadTests(unittest.TestCase):
    def test_pad_to_multiple_rounds_up(self) -> None:
        self.assertEqual(pad_to_multiple(112, 92, 64), (128, 128))
        self.assertEqual(pad_to_multiple(128, 128, 64), (128, 128))

    def test_area_overhead_is_positive_and_exact(self) -> None:
        expected = (128 * 128) / (112 * 92) - 1.0
        self.assertAlmostEqual(area_overhead(112, 92, 64), expected, places=9)
        self.assertEqual(area_overhead(128, 128, 64), 0.0)

    def test_summarize_converts_bpp_to_coded_pixels(self) -> None:
        rows = [
            {"rate_source": "bitstream", "bpp": "0.2", "psnr": "13.5"},
            {"rate_source": "bitstream", "bpp": "0.3", "psnr": "14.5"},
        ]
        summary = summarize(rows, (112, 92), 64)
        self.assertEqual(len(summary), 1)
        row = summary[0]
        self.assertEqual(row["padded_shape"], "128x128")
        self.assertAlmostEqual(
            row["mean_bpp_coded"], 0.25 * (112 * 92) / (128 * 128), places=5
        )
        self.assertAlmostEqual(row["mean_psnr"], 14.0, places=4)


if __name__ == "__main__":
    unittest.main()
