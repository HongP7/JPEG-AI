"""Prepare an identity-disjoint ORL training folder for the face LIC config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

from PIL import Image

from src.pca_sweep import group_by_identity, load_face_samples, split_identities


def prepare_face_training_data(
    image_dir: str | Path,
    out_dir: str | Path,
    *,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> Dict[str, object]:
    samples = load_face_samples(image_dir, grayscale=True)
    groups = group_by_identity(samples)
    train_ids, val_ids, test_ids = split_identities(
        list(groups),
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )

    target = Path(out_dir)
    images_dir = target / "images"
    manifest_path = target / "identity_split.json"
    if manifest_path.exists():
        raise FileExistsError(f"Identity split manifest already exists: '{manifest_path}'")
    if images_dir.exists() and any(images_dir.iterdir()):
        raise FileExistsError(f"Training image directory is not empty: '{images_dir}'")

    images_dir.mkdir(parents=True, exist_ok=True)
    for identity in train_ids:
        identity_dir = images_dir / identity
        identity_dir.mkdir(parents=True, exist_ok=True)
        for sample in groups[identity]:
            destination = identity_dir / f"{sample.path.stem}.png"
            with Image.open(sample.path) as image:
                image.convert("RGB").save(destination, format="PNG")

    manifest: Dict[str, object] = {
        "seed": int(seed),
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
        "train_images": sum(len(groups[identity]) for identity in train_ids),
        "val_images": sum(len(groups[identity]) for identity in val_ids),
        "test_images": sum(len(groups[identity]) for identity in test_ids),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an identity-disjoint ORL face training directory."
    )
    parser.add_argument("--image-dir", type=str, default="data/faces")
    parser.add_argument("--out-dir", type=str, default="runs/faces_train")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = prepare_face_training_data(
        args.image_dir,
        args.out_dir,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    train_dir = Path(args.out_dir) / "images"
    print(
        f"Prepared {manifest['train_images']} train images for "
        f"{len(manifest['train'])} identities in "
        f"{str(train_dir).encode('ascii', 'backslashreplace').decode('ascii')}"
    )


if __name__ == "__main__":
    main()
