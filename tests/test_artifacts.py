import unittest

import numpy as np

from src.analyze_artifacts import select_top_k_patches


class ArtifactAnalysisTests(unittest.TestCase):
    def test_selected_patches_do_not_overlap(self) -> None:
        error = np.zeros((20, 20), dtype=np.float32)
        error[1:5, 1:5] = 10
        error[4:8, 4:8] = 9
        error[12:16, 12:16] = 8
        boxes = select_top_k_patches(error, patch_size=4, top_k=3)
        self.assertEqual(len(boxes), 3)
        for index, (y, x, _) in enumerate(boxes):
            for other_y, other_x, _ in boxes[index + 1 :]:
                overlaps = not (
                    y >= other_y + 4
                    or other_y >= y + 4
                    or x >= other_x + 4
                    or other_x >= x + 4
                )
                self.assertFalse(overlaps)

    def test_invalid_patch_request_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "patch_size"):
            select_top_k_patches(np.zeros((8, 8)), patch_size=0, top_k=1)
        with self.assertRaisesRegex(ValueError, "top_k"):
            select_top_k_patches(np.zeros((8, 8)), patch_size=2, top_k=0)

    def test_empty_error_map_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty 2D"):
            select_top_k_patches(np.zeros((0, 0)), patch_size=2, top_k=1)


if __name__ == "__main__":
    unittest.main()
