import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from src.datasets import TrainPatchDataset, load_rgb_tensor, split_image_paths
from src.eval_rd import pad_to_multiple, unpad


class DatasetSplitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.paths = [Path(f"image_{index:02}.png") for index in range(10)]

    def test_split_is_deterministic_and_disjoint(self) -> None:
        train_a, val_a = split_image_paths(self.paths, 0.2, seed=7)
        train_b, val_b = split_image_paths(self.paths, 0.2, seed=7)
        self.assertEqual(train_a, train_b)
        self.assertEqual(val_a, val_b)
        self.assertFalse(set(train_a) & set(val_a))
        self.assertEqual(set(train_a) | set(val_a), set(self.paths))

    def test_split_caps_image_count_before_split(self) -> None:
        train_paths, val_paths = split_image_paths(self.paths, 0.25, seed=2, max_images=8)
        self.assertEqual(len(train_paths) + len(val_paths), 8)

    def test_split_requires_two_images(self) -> None:
        with self.assertRaisesRegex(ValueError, "At least two"):
            split_image_paths(self.paths[:1], 0.2, seed=1)

    def test_tiny_image_can_be_padded_to_patch_size(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tiny.png"
            Image.new("RGB", (1, 2), color=(10, 20, 30)).save(path)
            dataset = TrainPatchDataset(
                root_dir=temp_dir,
                patch_size=64,
                patches_per_image=1,
                random_hflip=False,
            )
            self.assertEqual(tuple(dataset[0].shape), (3, 64, 64))

    def test_dataset_returns_rgb_patch_in_unit_range(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "rgb.png"
            Image.new("RGB", (80, 72), color=(0, 128, 255)).save(path)
            image = load_rgb_tensor(path)
            dataset = TrainPatchDataset(
                root_dir=temp_dir,
                patch_size=64,
                patches_per_image=1,
                random_hflip=False,
            )
            patch = dataset[0]
            self.assertEqual(tuple(image.shape), (3, 72, 80))
            self.assertEqual(tuple(patch.shape), (3, 64, 64))
            self.assertEqual(patch.dtype, torch.float32)
            self.assertGreaterEqual(float(patch.min()), 0.0)
            self.assertLessEqual(float(patch.max()), 1.0)

    def test_padding_and_unpadding_preserve_original_shape(self) -> None:
        image = torch.rand(1, 3, 5, 11)
        padded, height, width = pad_to_multiple(image, multiple=8)
        self.assertEqual(tuple(padded.shape[-2:]), (8, 16))
        self.assertEqual(tuple(unpad(padded, height, width).shape), tuple(image.shape))

    def test_padding_handles_odd_non_multiple_dimensions(self) -> None:
        image = torch.rand(1, 3, 129, 257)
        padded, height, width = pad_to_multiple(image, multiple=64)
        self.assertEqual(tuple(padded.shape[-2:]), (192, 320))
        self.assertTrue(torch.equal(unpad(padded, height, width), image))


if __name__ == "__main__":
    unittest.main()
