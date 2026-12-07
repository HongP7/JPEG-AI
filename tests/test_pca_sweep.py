import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.pca_sweep import (
    PCA_SUMMARY_COLUMNS,
    export_test_dir,
    identity_of,
    load_face_samples,
    rank1_accuracy,
    run_sweep,
    split_identities,
    write_csv,
)


def make_face_set(
    root: Path,
    n_identities: int = 6,
    per_identity: int = 4,
    size: int = 32,
    seed: int = 0,
) -> Path:
    """Sinh tập mặt tổng hợp: mỗi danh tính một pattern nền + nhiễu nhỏ."""
    rng = np.random.default_rng(seed)
    bases = rng.normal(size=(n_identities, size * size)) * 0.15 + 0.5
    for identity_index in range(n_identities):
        identity_dir = root / f"s{identity_index + 1}"
        identity_dir.mkdir(parents=True, exist_ok=True)
        for image_index in range(per_identity):
            pixels = bases[identity_index] + rng.normal(scale=0.02, size=size * size)
            pixels = np.clip(pixels, 0.0, 1.0).reshape(size, size)
            image = Image.fromarray((pixels * 255.0).astype(np.uint8), mode="L")
            image.save(identity_dir / f"{image_index + 1}.png")
    return root


class IdentityLayoutTests(unittest.TestCase):
    def test_identity_comes_from_parent_or_prefix(self) -> None:
        self.assertEqual(identity_of(Path("data/faces/s3/7.png")), "s3")
        self.assertEqual(identity_of(Path("data/faces/s12_07.png")), "s12")
        self.assertEqual(identity_of(Path("data/faces/portrait.png")), "portrait")

    def test_split_is_deterministic_and_disjoint(self) -> None:
        identities = [f"s{index}" for index in range(1, 11)]
        first = split_identities(identities, seed=7)
        second = split_identities(identities, seed=7)
        self.assertEqual(first, second)
        train, val, test = first
        self.assertTrue(train and test)
        self.assertFalse(set(train) & set(test))
        self.assertFalse(set(train) & set(val))
        self.assertFalse(set(val) & set(test))
        self.assertEqual(len(train) + len(val) + len(test), len(identities))

    def test_split_requires_three_identities(self) -> None:
        with self.assertRaises(ValueError):
            split_identities(["s1", "s2"], seed=1)

    def test_split_rejects_invalid_fractions(self) -> None:
        identities = [f"s{index}" for index in range(1, 8)]
        with self.assertRaises(ValueError):
            split_identities(identities, val_fraction=0.6, test_fraction=0.5)
        with self.assertRaises(ValueError):
            split_identities(identities, val_fraction=-0.1)


class FaceLoadingTests(unittest.TestCase):
    def test_missing_directory_raises(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(FileNotFoundError):
                load_face_samples(Path(temp_dir) / "missing")

    def test_mismatched_sizes_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "s1").mkdir()
            Image.new("L", (16, 16), color=10).save(root / "s1" / "1.png")
            Image.new("L", (24, 16), color=20).save(root / "s1" / "2.png")
            with self.assertRaisesRegex(ValueError, "cùng kích thước"):
                load_face_samples(root)

    def test_resize_normalizes_sizes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "s1").mkdir()
            Image.new("L", (16, 16), color=10).save(root / "s1" / "1.png")
            Image.new("L", (24, 32), color=20).save(root / "s1" / "2.png")
            samples = load_face_samples(root, resize=(16, 16))
            self.assertEqual({sample.pixels.shape for sample in samples}, {(16, 16)})


class SweepTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.faces = make_face_set(self.root / "faces")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_sweep_rate_matches_formula_and_metrics_are_finite(self) -> None:
        samples = load_face_samples(self.faces)
        rows, summary = run_sweep(samples, k_values=[2, 4], bits_values=[4])
        test_images = summary["test_images"]
        self.assertEqual(len(rows), 2 * test_images)
        num_pixels = summary["num_pixels"]
        for row in rows:
            k = int(str(row["lambda_val"]).split("b")[0][1:])
            self.assertAlmostEqual(float(row["bpp"]), round(k * 4 / num_pixels, 6))
            self.assertEqual(row["rate_source"], "actual_pca_coefficients")
            self.assertEqual(row["estimated_bpp"], "")
            self.assertGreater(float(row["psnr"]), 0.0)
            self.assertGreaterEqual(float(row["mean_cosine"]), 0.0)
            self.assertIn(float(row["rank1_accuracy"]), (0.0, 1.0))
        self.assertEqual(len(summary["configs"]), 2)

    def test_two_bits_depths_produce_distinct_rates(self) -> None:
        samples = load_face_samples(self.faces)
        rows, summary = run_sweep(samples, k_values=[3], bits_values=[2, 8])
        rates = sorted({row["bpp"] for row in rows})
        self.assertEqual(len(rates), 2)
        self.assertEqual(len(summary["configs"]), 2)

    def test_csv_schema_matches_eval_summary(self) -> None:
        samples = load_face_samples(self.faces)
        rows, _ = run_sweep(samples, k_values=[2], bits_values=[4])
        path = write_csv(rows, self.root / "out" / "pca_sweep.csv")
        with path.open(newline="", encoding="utf-8") as file:
            header = next(csv.reader(file))
        self.assertEqual(header, PCA_SUMMARY_COLUMNS)

    def test_export_test_dir_contains_only_test_images(self) -> None:
        samples = load_face_samples(self.faces)
        _, summary = run_sweep(samples, k_values=[2], bits_values=[4])
        from src.pca_sweep import group_by_identity

        groups = group_by_identity(samples)
        test_samples = [item for key in summary["test_identities"] for item in groups[key]]
        target = export_test_dir(test_samples, self.root / "test_export")
        self.assertEqual(len(list(target.glob("*"))), summary["test_images"])

    def test_invalid_k_or_bits_are_rejected(self) -> None:
        samples = load_face_samples(self.faces)
        with self.assertRaises(ValueError):
            run_sweep(samples, k_values=[0], bits_values=[4])
        with self.assertRaises(ValueError):
            run_sweep(samples, k_values=[2], bits_values=[0])
        with self.assertRaises(ValueError):
            run_sweep(samples, k_values=[], bits_values=[4])

    def test_rank1_accuracy_is_one_for_unchanged_features(self) -> None:
        features = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
        ids = ["a", "a", "b", "b"]
        self.assertAlmostEqual(rank1_accuracy(features, features, ids, ids), 1.0)

    def test_summary_json_is_serialisable(self) -> None:
        samples = load_face_samples(self.faces)
        _, summary = run_sweep(samples, k_values=[2], bits_values=[4])
        payload = json.dumps(summary, ensure_ascii=False)
        self.assertIn("test_identities", payload)


if __name__ == "__main__":
    unittest.main()
