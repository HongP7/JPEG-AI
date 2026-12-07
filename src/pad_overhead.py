"""Định lượng chi phí padding 64-multiple của LIC trên ảnh không chia hết 64.

Mô hình cần cạnh là bội số 64 (4 tầng stride-2 của ``g_a`` × 2 tầng của ``h_a``),
nên ảnh mặt ORL 112×92 bị đệm thành 128×128 — mã hóa nhiều pixel hơn thực tế.
Script đọc CSV của ``src/eval_rd.py``, nhân bpp với số pixel gốc để lấy số bit
thật, rồi chia lại cho số pixel **đã mã hóa** để thấy chi phí đó lớn bao nhiêu.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image

OUTPUT_COLUMNS = [
    "rate_source",
    "num_images",
    "image_shape",
    "padded_shape",
    "area_overhead",
    "mean_bpp_original",
    "mean_bpp_coded",
    "mean_psnr",
]


def pad_to_multiple(height: int, width: int, multiple: int = 64) -> Tuple[int, int]:
    if height < 1 or width < 1:
        raise ValueError("Kích thước ảnh phải dương.")
    if multiple < 1:
        raise ValueError("multiple phải dương.")
    padded_h = int(np.ceil(height / multiple) * multiple)
    padded_w = int(np.ceil(width / multiple) * multiple)
    return padded_h, padded_w


def area_overhead(height: int, width: int, multiple: int = 64) -> float:
    """Tỉ lệ diện tích phải mã hóa thêm (0,59 = +59 %)."""
    padded_h, padded_w = pad_to_multiple(height, width, multiple)
    return float(padded_h * padded_w) / float(height * width) - 1.0


def image_shape(directory: str | Path) -> Tuple[int, int]:
    for path in sorted(Path(directory).rglob("*")):
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
            with Image.open(path) as image:
                width, height = image.size
            return int(height), int(width)
    raise FileNotFoundError(f"Không có ảnh nào trong '{directory}'")


def summarize(
    rows: Sequence[Dict[str, str]],
    shape: Tuple[int, int],
    multiple: int = 64,
) -> List[Dict[str, object]]:
    padded = pad_to_multiple(shape[0], shape[1], multiple)
    orig_pixels = float(shape[0] * shape[1])
    coded_pixels = float(padded[0] * padded[1])

    groups: Dict[str, List[Dict[str, str]]] = {}
    for row in rows:
        value = row.get("bpp", "")
        if value in ("", None):
            continue
        groups.setdefault(str(row.get("rate_source", "unknown")), []).append(row)

    summary: List[Dict[str, object]] = []
    for source in sorted(groups):
        items = groups[source]
        bpp = np.array([float(item["bpp"]) for item in items], dtype=np.float64)
        psnr = np.array([float(item["psnr"]) for item in items], dtype=np.float64)
        bits = bpp * orig_pixels
        summary.append(
            {
                "rate_source": source,
                "num_images": len(items),
                "image_shape": f"{shape[0]}x{shape[1]}",
                "padded_shape": f"{padded[0]}x{padded[1]}",
                "area_overhead": round(float(coded_pixels / orig_pixels - 1.0), 4),
                "mean_bpp_original": round(float(bits.mean() / orig_pixels), 6),
                "mean_bpp_coded": round(float(bits.mean() / coded_pixels), 6),
                "mean_psnr": round(float(psnr.mean()), 4),
            }
        )
    return summary


def write_csv(rows: Sequence[Dict[str, object]], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in OUTPUT_COLUMNS})
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Phân tích chi phí padding của LIC.")
    parser.add_argument("--csv", type=str, required=True, help="CSV từ src/eval_rd.py.")
    parser.add_argument("--eval-dir", type=str, required=True, help="Thư mục ảnh đã đánh giá.")
    parser.add_argument("--multiple", type=int, default=64)
    parser.add_argument("--out-csv", type=str, required=True)
    args = parser.parse_args()

    shape = image_shape(args.eval_dir)
    with Path(args.csv).open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    summary = summarize(rows, shape, multiple=args.multiple)
    path = write_csv(summary, args.out_csv)
    display_path = str(path).encode("ascii", "backslashreplace").decode("ascii")
    if not summary:
        print("No bpp rows to analyse.")
        return
    print(
        f"OK - {display_path} (image {shape[0]}x{shape[1]}, "
        f"+{summary[0]['area_overhead'] * 100:.1f}% coded area)"
    )
    for row in summary:
        print(
            f"  {row['rate_source']:<26} bpp_goc={row['mean_bpp_original']:.4f} "
            f"bpp_pixel_ma_hoa={row['mean_bpp_coded']:.4f}"
        )


if __name__ == "__main__":
    main()
