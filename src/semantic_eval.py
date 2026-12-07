"""Đo chất lượng *ngữ nghĩa* của một codec bất kỳ trên cùng tập ảnh mặt test.

PSNR/MS-SSIM đo độ giống pixel, nhưng câu hỏi của đề tài là "nén ảnh mặt để làm
gì" — thường là nhận dạng. Script này chiếu ảnh đã giải mã của **bất kỳ codec**
(JPEG/WebP/AVIF/LIC) lên cùng một basis PCA fit từ tập train, rồi đo:

- ``mean_cosine``: trung bình cosine giữa đặc trưng ảnh gốc và ảnh giải mã;
- ``rank1_accuracy``: 1-NN leave-one-out trong không gian đặc trưng PCA.

Basis và giao thức chia danh tính dùng lại đúng ``src/pca_sweep.py``, nên con số
so sánh được trực tiếp với dòng ``pca`` trong CSV R–D.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

from src.pca_features import fit_pca, transform
from src.pca_sweep import (
    compute_psnr,
    identity_of,
    load_face_samples,
    rank1_accuracy,
)

SEMANTIC_COLUMNS = [
    "codec",
    "num_images",
    "num_components",
    "bpp",
    "psnr",
    "mean_cosine",
    "rank1_accuracy",
]


def _normalized_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


def load_flat_images(directory: str | Path) -> List[Path]:
    """Liệt kê ảnh phẳng trong một thư mục (không đệ quy thêm cấp danh tính)."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh: '{directory}'")
    files = sorted(
        path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    )
    if not files:
        raise FileNotFoundError(f"Không có ảnh nào trong '{directory}'")
    return files


def read_gray(path: str | Path) -> np.ndarray:
    """Đọc ảnh về xám, chuẩn hóa [0, 1] — cùng không gian với basis PCA."""
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float64) / 255.0


def _match_by_stem(reference: Sequence[Path], decoded: Sequence[Path]) -> List[tuple[Path, Path]]:
    """Ghép ảnh gốc và ảnh giải mã theo tên file; thiếu/thừa đều báo lỗi."""
    index = {path.stem: path for path in decoded}
    pairs: List[tuple[Path, Path]] = []
    missing = [path.stem for path in reference if path.stem not in index]
    if missing:
        raise ValueError(
            f"Thiếu {len(missing)} ảnh giải mã, ví dụ: {', '.join(missing[:3])}"
        )
    for path in reference:
        pairs.append((path, index[path.stem]))
    if len(pairs) != len(decoded):
        raise ValueError(
            f"Số ảnh giải mã ({len(decoded)}) khác số ảnh gốc ({len(pairs)})."
        )
    return pairs


def load_bpp_by_name(metrics_csv: Optional[str]) -> Dict[str, float]:
    """Đọc bpp trung bình theo ``exp_name`` từ CSV của ``src/eval_rd.py``."""
    if not metrics_csv:
        return {}
    path = Path(metrics_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy CSV metric: '{metrics_csv}'")
    sums: Dict[str, List[float]] = {}
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            value = row.get("bpp", "")
            if value in ("", None):
                continue
            sums.setdefault(str(row["exp_name"]), []).append(float(value))
    return {name: float(np.mean(values)) for name, values in sums.items()}


def evaluate_decoded_dir(
    basis,
    reference_paths: Sequence[Path],
    reference_pixels: np.ndarray,
    gallery_ids: Sequence[str],
    decoded_dir: str | Path,
) -> Dict[str, object]:
    """Chiếu ảnh gốc và ảnh giải mã lên basis, trả cosine/rank-1/PSNR."""
    # Ghép theo tên file để thứ tự ảnh giải mã trùng thứ tự ảnh gốc.
    pairs = _match_by_stem(reference_paths, load_flat_images(decoded_dir))
    decoded_pixels = np.stack([read_gray(decoded) for _, decoded in pairs])
    if decoded_pixels.shape != reference_pixels.shape:
        raise ValueError(
            f"Kích thước ảnh giải mã {decoded_pixels.shape} khác ảnh gốc "
            f"{reference_pixels.shape}."
        )

    reference_features = transform(basis, reference_pixels)
    decoded_features = transform(basis, decoded_pixels)
    cosine = float(
        np.mean(
            np.sum(
                _normalized_rows(reference_features) * _normalized_rows(decoded_features),
                axis=1,
            )
        )
    )
    rank1 = rank1_accuracy(
        reference_features,
        decoded_features,
        gallery_ids,
        list(gallery_ids),
    )
    psnr = float(
        np.mean(
            [
                compute_psnr(reference_pixels[index], decoded_pixels[index])
                for index in range(len(reference_pixels))
            ]
        )
    )
    return {
        "num_images": int(len(reference_pixels)),
        "psnr": round(psnr, 4),
        "mean_cosine": round(cosine, 6),
        "rank1_accuracy": round(rank1, 6),
    }


def run_semantic_eval(
    train_dir: str,
    reference_dir: str,
    decoded_dirs: Dict[str, str],
    *,
    num_components: int = 160,
    bpp_by_name: Optional[Dict[str, float]] = None,
) -> List[Dict[str, object]]:
    train_samples = load_face_samples(train_dir, grayscale=True)
    train_pixels = np.stack([sample.pixels for sample in train_samples])
    basis = fit_pca(train_pixels, n_components=int(num_components))

    reference_paths = load_flat_images(reference_dir)
    reference_pixels = np.stack([read_gray(path) for path in reference_paths])
    gallery_ids = [identity_of(path) for path in reference_paths]
    if reference_pixels.shape[1:] != train_samples[0].pixels.shape:
        raise ValueError(
            "Ảnh test và ảnh train khác kích thước; hãy align cùng kích thước trước."
        )

    rows: List[Dict[str, object]] = []
    for name in sorted(decoded_dirs):
        stats = evaluate_decoded_dir(
            basis,
            reference_paths,
            reference_pixels,
            gallery_ids,
            decoded_dirs[name],
        )
        rows.append(
            {
                "codec": name,
                "num_images": stats["num_images"],
                "num_components": int(basis.n_components),
                "bpp": round(float((bpp_by_name or {}).get(name, float("nan"))), 6)
                if name in (bpp_by_name or {})
                else "",
                "psnr": stats["psnr"],
                "mean_cosine": stats["mean_cosine"],
                "rank1_accuracy": stats["rank1_accuracy"],
            }
        )
    return rows


def write_csv(rows: Sequence[Dict[str, object]], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SEMANTIC_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in SEMANTIC_COLUMNS})
    return target


def _parse_decoded_dirs(values: Sequence[str]) -> Dict[str, str]:
    parsed: Dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--decoded phải có dạng name=thư_mục, nhận {value!r}")
        name, directory = value.split("=", 1)
        if not name or not directory:
            raise ValueError(f"--decoded không hợp lệ: {value!r}")
        parsed[name] = directory
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Đo rank-1/cosine của ảnh đã giải mã trên cùng basis PCA."
    )
    parser.add_argument("--train-dir", type=str, default="data/faces")
    parser.add_argument("--reference-dir", type=str, required=True)
    parser.add_argument(
        "--decoded",
        action="append",
        required=True,
        metavar="NAME=DIR",
        help="Thư mục ảnh đã giải mã; NAME khớp exp_name trong metrics CSV.",
    )
    parser.add_argument("--metrics-csv", type=str, default=None)
    parser.add_argument("--k", type=int, default=160)
    parser.add_argument("--out-csv", type=str, required=True)
    args = parser.parse_args()

    rows = run_semantic_eval(
        args.train_dir,
        args.reference_dir,
        _parse_decoded_dirs(args.decoded),
        num_components=args.k,
        bpp_by_name=load_bpp_by_name(args.metrics_csv),
    )
    path = write_csv(rows, args.out_csv)
    print(
        f"OK - {len(rows)} codec -> {str(path).encode('ascii', 'backslashreplace').decode('ascii')}"
    )
    for row in rows:
        bpp = row["bpp"] if row["bpp"] != "" else float("nan")
        print(
            f"  {row['codec']:<28} bpp={bpp:.4f} psnr={row['psnr']:.2f} "
            f"cos={row['mean_cosine']:.4f} rank1={row['rank1_accuracy']:.3f}"
        )


if __name__ == "__main__":
    main()
