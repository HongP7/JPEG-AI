import random
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def list_images(root_dir: str | Path) -> List[Path]:
    root = Path(root_dir)
    if not root.exists():
        return []
    files = [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    ]
    return sorted(files)


def split_image_paths(
    image_paths: Sequence[Path],
    val_fraction: float,
    seed: int,
    max_images: Optional[int] = None,
) -> Tuple[List[Path], List[Path]]:
    paths = sorted(Path(path) for path in image_paths)
    if max_images is not None and max_images > 0:
        paths = paths[:max_images]
    if len(paths) < 2:
        raise ValueError("At least two training images are required for a train/validation split.")
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1.")

    shuffled = paths.copy()
    random.Random(seed).shuffle(shuffled)
    val_count = min(len(paths) - 1, max(1, round(len(paths) * val_fraction)))
    val_paths = sorted(shuffled[:val_count])
    train_paths = sorted(shuffled[val_count:])
    return train_paths, val_paths


def load_rgb_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        return TF.to_tensor(rgb)  # float32 [0.0, 1.0], shape (3, H, W)


class TrainPatchDataset(Dataset):
    """Dataset huấn luyện: cắt ngẫu nhiên patch kích thước (patch_size, patch_size)."""

    def __init__(
        self,
        root_dir: str | Path,
        patch_size: int = 256,
        patches_per_image: int = 1,
        random_hflip: bool = True,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        image_paths: Optional[Sequence[Path]] = None,
    ) -> None:
        self.image_paths = sorted(Path(path) for path in image_paths) if image_paths is not None else list_images(root_dir)
        if len(self.image_paths) == 0:
            raise FileNotFoundError(
                f"Không tìm thấy file ảnh nào trong thư mục huấn luyện: '{root_dir}'"
            )
        self.patch_size = int(patch_size)
        self.patches_per_image = max(1, int(patches_per_image))
        self.random_hflip = bool(random_hflip)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths) * self.patches_per_image

    def _random_crop_with_pad(self, img: torch.Tensor) -> torch.Tensor:
        _, h, w = img.shape
        ps = self.patch_size

        pad_h = max(0, ps - h)
        pad_w = max(0, ps - w)
        if pad_h > 0 or pad_w > 0:
            mode = "reflect" if pad_h < h and pad_w < w else "replicate"
            img = F.pad(img, (0, pad_w, 0, pad_h), mode=mode)
            _, h, w = img.shape

        top = 0 if h == ps else int(torch.randint(0, h - ps + 1, (1,)).item())
        left = 0 if w == ps else int(torch.randint(0, w - ps + 1, (1,)).item())
        return img[:, top : top + ps, left : left + ps]

    def __getitem__(self, idx: int) -> torch.Tensor:
        img_idx = idx // self.patches_per_image
        patch = load_rgb_tensor(self.image_paths[img_idx])
        patch = self._random_crop_with_pad(patch)

        if self.random_hflip and torch.rand(1).item() < 0.5:
            patch = TF.hflip(patch)

        if self.transform is not None:
            patch = self.transform(patch)

        return patch


class EvalImageDataset(Dataset):
    """Dataset đánh giá (như Kodak): giữ nguyên kích thước gốc của từng ảnh."""

    def __init__(
        self,
        root_dir: str | Path,
        image_paths: Optional[Sequence[Path]] = None,
    ) -> None:
        self.image_paths = sorted(Path(path) for path in image_paths) if image_paths is not None else list_images(root_dir)
        if len(self.image_paths) == 0:
            raise FileNotFoundError(
                f"Không tìm thấy file ảnh nào trong thư mục đánh giá: '{root_dir}'"
            )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str, Tuple[int, int]]:
        path = self.image_paths[idx]
        img = load_rgb_tensor(path)
        _, h, w = img.shape
        return img, path.name, (h, w)
