"""Sweep PCA (eigenface) trên tập ảnh mặt: rate vs chất lượng pixel và ngữ nghĩa.

Mỗi cấu hình ``(k, b)`` được đánh giá trên đúng tập test (chia theo danh tính),
xuất CSV cùng schema với ``src/eval_rd.py`` để ``src/synthesize_report.py`` vẽ
được đường cong R–D và tính BD-rate so với JPEG.

Torch-free: chỉ dùng numpy + Pillow, nên nhánh PCA chạy được cả khi môi trường
chưa cài PyTorch. MS-SSIM được tính khi có ``torch`` + ``pytorch_msssim``; nếu
không có, cột ``ms_ssim`` để trống (không bịa số).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from src.pca_features import (
    PCAModel,
    dequantize_codes,
    estimated_bpp,
    fit_pca,
    inverse_transform,
    quantize_codes,
    spatial_pixel_count,
    transform,
)

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".pgm", ".webp"}
PCA_ARCH_NAME = "pca"
PCA_RATE_SOURCE = "actual_pca_coefficients"
PCA_SUMMARY_COLUMNS = [
    "exp_name",
    "arch",
    "loss_type",
    "lambda_val",
    "bpp",
    "rate_source",
    "estimated_bpp",
    "actual_bpp",
    "psnr",
    "ms_ssim",
    "inference_ms",
    "enc_ms",
    "dec_ms",
    "mean_cosine",
    "rank1_accuracy",
    "basis_bytes",
    "bpp_with_basis",
]


@dataclass(frozen=True)
class FaceSample:
    path: Path
    identity: str
    pixels: np.ndarray


def _list_images(image_dir: str | Path) -> List[Path]:
    root = Path(image_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh mặt: '{image_dir}'")
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
    if not files:
        raise FileNotFoundError(f"Không có file ảnh nào trong '{image_dir}'")
    return sorted(files)


def identity_of(path: Path) -> str:
    """Suy ra danh tính từ tên thư mục (``s1/1.pgm``) hoặc tiền tố file (``s1_01.png``)."""
    parent = path.parent.name
    if re.fullmatch(r"[sS]\d+", parent):
        return parent.lower()
    stem = path.stem
    if "_" in stem and stem.split("_")[0]:
        return stem.split("_")[0]
    if re.fullmatch(r"\d+", stem) and parent:
        return parent.lower()
    return stem


def load_face_samples(
    image_dir: str | Path,
    *,
    resize: Optional[Tuple[int, int]] = None,
    grayscale: bool = True,
) -> List[FaceSample]:
    """Đọc toàn bộ ảnh mặt; yêu cầu mọi ảnh cùng kích thước (đã align)."""
    samples: List[FaceSample] = []
    shapes = set()
    for path in _list_images(image_dir):
        with Image.open(path) as image:
            converted = image.convert("L" if grayscale else "RGB")
            if resize is not None:
                height, width = int(resize[0]), int(resize[1])
                if height < 1 or width < 1:
                    raise ValueError("resize phải dương, ví dụ --resize 112 112.")
                converted = converted.resize((width, height), Image.BILINEAR)
            pixels = np.asarray(converted, dtype=np.float64) / 255.0
        shapes.add(pixels.shape)
        samples.append(FaceSample(path=path, identity=identity_of(path), pixels=pixels))

    if len(shapes) != 1:
        detail = ", ".join(str(shape) for shape in sorted(shapes))
        raise ValueError(
            "Các ảnh mặt phải cùng kích thước (hãy align/resize trước): " + detail
        )
    return samples


def group_by_identity(samples: Sequence[FaceSample]) -> Dict[str, List[FaceSample]]:
    groups: Dict[str, List[FaceSample]] = {}
    for sample in samples:
        groups.setdefault(sample.identity, []).append(sample)
    return {key: groups[key] for key in sorted(groups)}


def split_identities(
    identities: Sequence[str],
    *,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    """Chia theo danh tính để không rò rỉ cùng một người sang test."""
    unique = sorted(set(identities))
    if len(unique) < 3:
        raise ValueError("Cần ít nhất 3 danh tính để chia train/val/test.")
    for name, value in (("val_fraction", val_fraction), ("test_fraction", test_fraction)):
        if not 0.0 <= float(value) < 1.0:
            raise ValueError(f"{name} phải trong [0, 1).")
    if float(val_fraction) + float(test_fraction) >= 1.0:
        raise ValueError("val_fraction + test_fraction phải nhỏ hơn 1.")

    shuffled = unique.copy()
    random.Random(seed).shuffle(shuffled)

    n_total = len(shuffled)
    n_test = max(1, int(round(n_total * float(test_fraction))))
    n_val = max(0, int(round(n_total * float(val_fraction))))
    while n_total - n_val - n_test < 1:
        if n_val > 0:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1
        else:
            raise ValueError("Không đủ danh tính để tạo cả train và test.")
    n_train = n_total - n_val - n_test

    train_ids = sorted(shuffled[:n_train])
    val_ids = sorted(shuffled[n_train : n_train + n_val])
    test_ids = sorted(shuffled[n_train + n_val :])
    return train_ids, val_ids, test_ids


def _resolve_msssim_scorer() -> Optional[Callable[[np.ndarray, np.ndarray], float]]:
    """Trả hàm MS-SSIM nếu môi trường có torch; ngược lại ``None``."""
    try:
        import torch

        from src.eval_rd import compute_ms_ssim
    except ImportError:
        return None

    def score(reference: np.ndarray, reconstructed: np.ndarray) -> float:
        first = torch.from_numpy(np.ascontiguousarray(reference)).float()
        second = torch.from_numpy(np.ascontiguousarray(reconstructed)).float()
        if first.ndim == 2:
            first = first.unsqueeze(0).unsqueeze(0)
            second = second.unsqueeze(0).unsqueeze(0)
        elif first.ndim == 3:
            first = first.permute(2, 0, 1).unsqueeze(0)
            second = second.permute(2, 0, 1).unsqueeze(0)
        else:
            raise ValueError(f"Unsupported sample rank {first.ndim} for MS-SSIM.")
        return compute_ms_ssim(first, second, data_range=1.0)

    return score


def compute_psnr(reference: np.ndarray, reconstructed: np.ndarray) -> float:
    mse = float(np.mean(np.square(reference - reconstructed)))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(1.0 / mse))


def _normalized_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


def rank1_accuracy(
    gallery_features: np.ndarray,
    probe_features: np.ndarray,
    gallery_ids: Sequence[str],
    probe_ids: Sequence[str],
) -> float:
    """Rank-1 trong không gian đặc trưng PCA của ảnh đã nén (loại chính nó)."""
    gallery = _normalized_rows(np.asarray(gallery_features, dtype=np.float64))
    probe = _normalized_rows(np.asarray(probe_features, dtype=np.float64))
    similarity = probe @ gallery.T
    np.fill_diagonal(similarity, -np.inf)
    best = np.argmax(similarity, axis=1)
    correct = sum(
        1 for index, match in enumerate(best) if gallery_ids[match] == probe_ids[index]
    )
    return float(correct) / float(len(probe_ids))


def _encode_decode(
    model: PCAModel, samples: np.ndarray, bits: int
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Trả (ảnh tái tạo, codes đã lượng tử, enc_ms, dec_ms) cho một batch mẫu."""
    started = time.perf_counter()
    codes = transform(model, samples)
    quantized = quantize_codes(model, codes, bits)
    enc_ms = (time.perf_counter() - started) * 1000.0

    started = time.perf_counter()
    reconstructed = inverse_transform(model, dequantize_codes(model, quantized, bits))
    dec_ms = (time.perf_counter() - started) * 1000.0
    return np.asarray(reconstructed), quantized, float(enc_ms), float(dec_ms)


def run_sweep(
    samples: Sequence[FaceSample],
    *,
    k_values: Sequence[int],
    bits_values: Sequence[int],
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
    exp_name: str = PCA_ARCH_NAME,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Fit trên train identities, đo trên test identities cho mọi cặp (k, b)."""
    if not k_values:
        raise ValueError("Cần ít nhất một giá trị k.")
    if not bits_values:
        raise ValueError("Cần ít nhất một giá trị bits.")

    groups = group_by_identity(samples)
    train_ids, val_ids, test_ids = split_identities(
        list(groups.keys()),
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )
    train_samples = [item for key in train_ids for item in groups[key]]
    test_samples = [item for key in test_ids for item in groups[key]]
    if len(train_samples) < 2:
        raise ValueError("Cần ít nhất 2 ảnh ở tập train để fit PCA.")

    train_pixels = np.stack([item.pixels for item in train_samples])
    test_pixels = np.stack([item.pixels for item in test_samples])
    test_ids_flat = [item.identity for item in test_samples]
    num_pixels = spatial_pixel_count(train_samples[0].pixels.shape)

    msssim = _resolve_msssim_scorer()
    rows: List[Dict[str, object]] = []
    model_summary: Dict[str, object] = {
        "num_samples": len(samples),
        "num_identities": len(groups),
        "train_identities": train_ids,
        "val_identities": val_ids,
        "test_identities": test_ids,
        "train_images": len(train_samples),
        "test_images": len(test_samples),
        "image_shape": list(train_samples[0].pixels.shape),
        "num_pixels": num_pixels,
        "configs": [],
    }

    for n_components in k_values:
        if isinstance(n_components, bool) or int(n_components) < 1:
            raise ValueError(f"k phải là số nguyên dương, nhận {n_components!r}.")
        model = fit_pca(train_pixels, n_components=int(n_components))
        basis_bytes = model.basis_bytes()
        for bits in bits_values:
            if isinstance(bits, bool) or int(bits) < 1:
                raise ValueError(f"bits phải là số nguyên dương, nhận {bits!r}.")
            bit_depth = int(bits)
            bit_vector = np.full(model.n_components, bit_depth, dtype=np.int64)
            reconstructed, _, enc_ms, dec_ms = _encode_decode(model, test_pixels, bit_depth)

            bpp = estimated_bpp(bit_vector, num_pixels=num_pixels)
            # Basis là chi phí dùng chung: khấu hao trên số ảnh test của lần đo này.
            amortized_basis_bits = basis_bytes * 8.0 / float(len(test_samples))
            bpp_with_basis = (float(bit_vector.sum()) + amortized_basis_bits) / float(num_pixels)
            reference_features = transform(model, test_pixels)
            decoded_features = transform(model, reconstructed)
            cosine = float(
                np.mean(
                    np.sum(_normalized_rows(reference_features) * _normalized_rows(decoded_features), axis=1)
                )
            )
            rank1 = rank1_accuracy(
                reference_features,
                decoded_features,
                test_ids_flat,
                test_ids_flat,
            )

            for index, sample in enumerate(test_samples):
                reference = sample.pixels
                decoded = reconstructed[index]
                rows.append(
                    {
                        "exp_name": f"{exp_name}_k{model.n_components}_b{bit_depth}",
                        "arch": exp_name,
                        "loss_type": PCA_ARCH_NAME,
                        "lambda_val": f"k{model.n_components}b{bit_depth}",
                        "bpp": round(bpp, 6),
                        "rate_source": PCA_RATE_SOURCE,
                        "estimated_bpp": "",
                        "actual_bpp": round(bpp, 6),
                        "psnr": round(compute_psnr(reference, decoded), 4),
                        "ms_ssim": (
                            round(float(msssim(reference, decoded)), 6) if msssim else ""
                        ),
                        "inference_ms": "",
                        "enc_ms": round(enc_ms / len(test_samples), 3),
                        "dec_ms": round(dec_ms / len(test_samples), 3),
                        "mean_cosine": round(cosine, 6),
                        "rank1_accuracy": round(rank1, 6),
                        "basis_bytes": int(basis_bytes),
                        "bpp_with_basis": round(bpp_with_basis, 6),
                    }
                )

            model_summary["configs"].append(
                {
                    "k": model.n_components,
                    "bits": bit_depth,
                    "bpp": round(bpp, 6),
                    "basis_bytes": basis_bytes,
                    "bpp_with_basis": round(bpp_with_basis, 6),
                    "explained_variance": round(
                        float(model.explained_variance_ratio[-1]), 6
                    ),
                    "mean_cosine": round(cosine, 6),
                    "rank1_accuracy": round(rank1, 6),
                }
            )
    return rows, model_summary


def write_csv(rows: Sequence[Dict[str, object]], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=PCA_SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in PCA_SUMMARY_COLUMNS})
    return target


def export_test_dir(samples: Sequence[FaceSample], output_dir: str | Path) -> Path:
    """Xuất đúng tập test ra thư mục phẳng dạng PNG để chạy baseline trên cùng ảnh.

    Ghi lại dạng PNG (lossless, 8-bit) thay vì copy nguyên file để mọi ảnh
    ``.pgm`` của ORL cũng đọc được bằng ``src/eval_rd.py``.
    """
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    for sample in samples:
        destination = target / f"{sample.identity}__{sample.path.stem}.png"
        with Image.open(sample.path) as image:
            image.save(destination, format="PNG")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep PCA/eigenface trên tập ảnh mặt.")
    parser.add_argument("--image-dir", type=str, required=True, help="Thư mục ảnh mặt đã align.")
    parser.add_argument("--out-dir", type=str, default="runs/pca_sweep")
    parser.add_argument("--k", type=int, nargs="+", default=[10, 20, 40, 80, 160])
    parser.add_argument("--bits", type=int, nargs="+", default=[4, 6, 8])
    parser.add_argument("--resize", type=int, nargs=2, default=None, metavar=("R", "C"))
    parser.add_argument("--rgb", action="store_true", help="Dùng ảnh màu thay vì xám.")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-name", type=str, default=PCA_ARCH_NAME)
    parser.add_argument(
        "--export-test-dir",
        type=str,
        default=None,
        help="Chép tập test ra thư mục này để chạy baseline trên cùng ảnh.",
    )
    args = parser.parse_args()

    resize = tuple(args.resize) if args.resize else None
    samples = load_face_samples(args.image_dir, resize=resize, grayscale=not args.rgb)
    rows, summary = run_sweep(
        samples,
        k_values=args.k,
        bits_values=args.bits,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
        exp_name=args.exp_name,
    )

    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = write_csv(rows, output_dir / "pca_sweep.csv")
    summary_path = output_dir / "pca_sweep_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if args.export_test_dir:
        groups = group_by_identity(samples)
        test_keys = summary["test_identities"]
        test_samples = [item for key in test_keys for item in groups[key]]
        export_test_dir(test_samples, args.export_test_dir)

    best = min(
        summary["configs"],
        key=lambda item: (-float(item["bpp"]), -item["k"]),
    )
    # Console Windows có thể chỉ hỗ trợ cp1252: in ASCII để không lỗi encoding.
    print(
        f"OK - {len(rows)} rows, {len(summary['configs'])} configs "
        f"(train ids={len(summary['train_identities'])}, test ids={len(summary['test_identities'])}) "
        f"-> {str(csv_path).encode('ascii', 'backslashreplace').decode('ascii')}"
    )
    print(
        f"Lowest rate: k={best['k']}, b={best['bits']} -> {best['bpp']:.4f} bpp, "
        f"cosine={best['mean_cosine']:.4f}, rank-1={best['rank1_accuracy']:.3f}"
    )


if __name__ == "__main__":
    main()
