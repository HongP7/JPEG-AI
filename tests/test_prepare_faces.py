import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.prepare_faces import prepare_face_training_data


class FacePreparationTests(unittest.TestCase):
    def _make_faces(self, root: Path) -> Path:
        for identity in range(8):
            identity_dir = root / f"s{identity + 1}"
            identity_dir.mkdir(parents=True)
            for image_index in range(2):
                Image.new(
                    "L",
                    (12, 10),
                    color=identity * 20 + image_index,
                ).save(identity_dir / f"{image_index + 1}.pgm")
        return root

    def test_preparation_exports_only_training_identities(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = self._make_faces(root / "source")
            output = root / "prepared"

            manifest = prepare_face_training_data(source, output, seed=42)
            saved = json.loads(
                (output / "identity_split.json").read_text(encoding="utf-8")
            )
            train_dirs = {path.name for path in (output / "images").iterdir()}

            self.assertEqual(saved, manifest)
            self.assertEqual(train_dirs, set(manifest["train"]))
            self.assertFalse(train_dirs & set(manifest["val"]))
            self.assertFalse(train_dirs & set(manifest["test"]))
            self.assertEqual(manifest["train_images"], 12)
            self.assertEqual(len(list((output / "images").rglob("*.png"))), 12)

    def test_nonempty_output_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = self._make_faces(root / "source")
            output = root / "prepared"
            images_dir = output / "images"
            images_dir.mkdir(parents=True)
            (images_dir / "keep.txt").write_text("preserve", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                prepare_face_training_data(source, output)
            self.assertEqual(
                (images_dir / "keep.txt").read_text(encoding="utf-8"),
                "preserve",
            )


if __name__ == "__main__":
    unittest.main()
