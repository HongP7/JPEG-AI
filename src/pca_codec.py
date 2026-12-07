"""Bitstream thật cho nhánh PCA: range coder + header, đo bpp thực thay vì lý thuyết.

``src/pca_sweep.py`` báo bpp từ công thức ``Σ b_j / (r·c)``. Module này mã hóa
đúng các hệ số đã lượng tử bằng ``constriction`` (cùng thư viện với LIC), kèm
header nhỏ chứa scale từng thành phần, để trả lời hai câu:

1. bpp lý thuyết có đạt được trên bitstream thật không (overhead header bao nhiêu)?
2. basis phải dùng chung cho bao nhiêu ảnh mới rẻ hơn codec cổ điển?

Header lặp lại cho **mỗi ảnh** (k scale float16 + metadata) — đây là chi phí thật
của một codec không chia sẻ trạng thái giữa các ảnh.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import struct
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import constriction
import numpy as np

from src.pca_features import (
    PCAModel,
    dequantize_codes,
    fit_pca,
    inverse_transform,
    quantize_codes,
    quantization_steps,
    transform,
)
from src.pca_sweep import (
    compute_psnr,
    group_by_identity,
    load_face_samples,
    rank1_accuracy,
    split_identities,
)

MAGIC = b"PCAC"
VERSION = 1
# Sàn bpp đo được của codec cổ điển trên cùng 60 ảnh test (mục 4.4 của báo cáo).
WEBP_FLOOR_BPP = 0.263975
JPEG_FLOOR_BPP = 0.664169


def basis_fingerprint(model: PCAModel) -> str:
    """Băm basis + mean để bitstream không bị giải mã bằng basis khác."""
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(model.mean, dtype=np.float64).tobytes())
    digest.update(np.ascontiguousarray(model.components, dtype=np.float64).tobytes())
    return digest.hexdigest()


def _header_bytes(
    model: PCAModel,
    bits: int,
    shape: Tuple[int, int],
    low: int,
    high: int,
    words: int,
    scales: np.ndarray,
) -> bytes:
    meta = {
        "v": VERSION,
        "basis": basis_fingerprint(model),
        "k": model.n_components,
        "b": int(bits),
        "h": int(shape[0]),
        "w": int(shape[1]),
        "low": int(low),
        "high": int(high),
        "words": int(words),
    }
    payload = json.dumps(meta, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return MAGIC + struct.pack(">I", len(payload)) + payload + scales.astype("<f2").tobytes()


class PCABitstreamCodec:
    """Range coder cho hệ số PCA với prior Gaussian cố định từ tập train."""

    def __init__(self, model: PCAModel, bits: int, train_codes: np.ndarray) -> None:
        if model.n_components < 1:
            raise ValueError("model must have at least one component.")
        if int(bits) < 1:
            raise ValueError("bits must be positive.")
        self.model = model
        self.bits = int(bits)
        self.steps = quantization_steps(model, self.bits)
        train_symbols = quantize_codes(model, train_codes, self.bits)
        self.low = int(train_symbols.min())
        self.high = int(train_symbols.max()) + 1
        if self.high <= self.low:
            raise ValueError("Train symbols have a degenerate support.")
        # Làm tròn về float16 ngay từ đầu: encoder và decoder phải dùng đúng một
        # bộ scale, nếu không range coder sẽ giải ra symbol khác.
        raw_scales = np.clip(train_symbols.std(axis=0), 0.5, None)
        self.scales = raw_scales.astype(np.float16).astype(np.float32)

    def encode(self, sample: np.ndarray) -> Tuple[bytes, int]:
        """Mã hóa một ảnh (shape ảnh, không phải vector) → (bitstream, số symbol bị clip)."""
        array = np.asarray(sample, dtype=np.float64)
        shape = (
            (int(self.model.input_shape[0]), int(self.model.input_shape[1]))
            if len(self.model.input_shape) == 2
            else (int(array.size), 1)
        )
        flat = array.reshape(-1)
        codes = transform(self.model, flat[None, :])
        symbols = quantize_codes(self.model, codes, self.bits)[0]
        clipped_symbols = np.clip(symbols, self.low, self.high - 1)
        clipped = int(np.count_nonzero(clipped_symbols != symbols))
        encoder = constriction.stream.queue.RangeEncoder()
        # constriction yêu cầu int32/fp32 và mảng C-contiguous.
        encoder.encode(
            np.ascontiguousarray(clipped_symbols, dtype=np.int32),
            constriction.stream.model.QuantizedGaussian(self.low, self.high - 1),
            np.zeros(self.model.n_components, dtype=np.float32),
            np.ascontiguousarray(self.scales, dtype=np.float32),
        )
        words = encoder.get_compressed().astype("<u4", copy=False)
        header = _header_bytes(
            self.model,
            self.bits,
            (int(shape[0]), int(shape[1])),
            self.low,
            self.high,
            int(words.size),
            self.scales,
        )
        return header + words.tobytes(), clipped

    def decode(self, bitstream: bytes) -> np.ndarray:
        """Giải mã về ảnh (shape gốc của model)."""
        if len(bitstream) < 8 or bitstream[:4] != MAGIC:
            raise ValueError("Invalid PCA bitstream magic.")
        meta_size = struct.unpack(">I", bitstream[4:8])[0]
        meta_end = 8 + meta_size
        if meta_end > len(bitstream):
            raise ValueError("Truncated PCA bitstream header.")
        meta = json.loads(bitstream[8:meta_end].decode("utf-8"))
        if meta.get("v") != VERSION:
            raise ValueError(f"Unsupported PCA bitstream version: {meta.get('v')!r}")
        if int(meta["k"]) != self.model.n_components or int(meta["b"]) != self.bits:
            raise ValueError("Bitstream k/b does not match the loaded basis.")
        if meta.get("basis") != basis_fingerprint(self.model):
            raise ValueError("Bitstream basis does not match the loaded PCA model.")
        scales = np.frombuffer(
            bitstream[meta_end : meta_end + 2 * self.model.n_components], dtype="<f2"
        ).astype(np.float64)
        body = bitstream[meta_end + 2 * self.model.n_components :]
        words = np.frombuffer(body, dtype="<u4").copy()
        if words.size != int(meta["words"]):
            raise ValueError("PCA bitstream payload length does not match its header.")
        decoder = constriction.stream.queue.RangeDecoder(words)
        symbols = decoder.decode(
            constriction.stream.model.QuantizedGaussian(int(meta["low"]), int(meta["high"]) - 1),
            np.zeros(self.model.n_components, dtype=np.float32),
            np.ascontiguousarray(scales, dtype=np.float32),
        )
        codes = dequantize_codes(self.model, symbols.astype(np.int64)[None, :], self.bits)
        return inverse_transform(self.model, codes)[0]


def run_sweep(
    k_values: Sequence[int],
    bits_values: Sequence[int],
    *,
    image_dir: str = "data/faces",
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> List[Dict[str, object]]:
    samples = load_face_samples(image_dir, grayscale=True)
    groups = group_by_identity(samples)
    train_ids, _, test_ids = split_identities(
        list(groups), val_fraction=val_fraction, test_fraction=test_fraction, seed=seed
    )
    train_samples = [item for key in train_ids for item in groups[key]]
    test_samples = [item for key in test_ids for item in groups[key]]
    train_pixels = np.stack([item.pixels for item in train_samples])
    test_pixels = np.stack([item.pixels for item in test_samples])
    num_pixels = int(test_samples[0].pixels.size)

    rows: List[Dict[str, object]] = []
    for n_components in k_values:
        model = fit_pca(train_pixels, n_components=int(n_components))
        train_codes = transform(model, train_pixels)
        for bits in bits_values:
            codec = PCABitstreamCodec(model, int(bits), train_codes)
            total_bits = 0
            header_bits = 0
            clipped_total = 0
            decoded: List[np.ndarray] = []
            for sample in test_samples:
                bitstream, clipped = codec.encode(sample.pixels)
                meta_size = struct.unpack(">I", bitstream[4:8])[0]
                total_bits += len(bitstream) * 8
                # Header: magic(4) + len(4) + JSON + k scale float16.
                header_bits += (8 + meta_size + 2 * model.n_components) * 8
                clipped_total += clipped
                decoded.append(codec.decode(bitstream))
            payload_bits = total_bits - header_bits

            reference = np.stack([sample.pixels for sample in test_samples]).reshape(len(test_samples), -1)
            reference_features = transform(model, reference)
            decoded_features = transform(model, np.stack(decoded).reshape(len(test_samples), -1))
            ids = [sample.identity for sample in test_samples]
            cosine = float(
                np.mean(
                    np.sum(
                        reference_features / np.clip(np.linalg.norm(reference_features, axis=1, keepdims=True), 1e-12, None)
                        * decoded_features / np.clip(np.linalg.norm(decoded_features, axis=1, keepdims=True), 1e-12, None),
                        axis=1,
                    )
                )
            )
            rank1 = rank1_accuracy(reference_features, decoded_features, ids, ids)
            psnr = float(np.mean([compute_psnr(test_samples[i].pixels, decoded[i]) for i in range(len(test_samples))]))
            basis_bytes = model.basis_bytes()
            payload_bpp = payload_bits / float(num_pixels * len(test_samples))
            header_bpp = header_bits / float(num_pixels * len(test_samples))
            total_bpp = payload_bpp + header_bpp
            basis_bits = basis_bytes * 8.0
            rows.append(
                {
                    "k": model.n_components,
                    "bits": int(bits),
                    "payload_bpp": round(payload_bpp, 6),
                    "header_bpp": round(header_bpp, 6),
                    "total_bpp": round(total_bpp, 6),
                    "theoretical_bpp": round(model.n_components * int(bits) / float(num_pixels), 6),
                    "basis_bytes": basis_bytes,
                    "clipped_symbols": clipped_total,
                    "psnr": round(psnr, 4),
                    "mean_cosine": round(cosine, 6),
                    "rank1_accuracy": round(rank1, 6),
                    "images_to_beat_webp": _break_even(basis_bits, payload_bpp + header_bpp, WEBP_FLOOR_BPP, num_pixels),
                    "images_to_beat_jpeg": _break_even(basis_bits, payload_bpp + header_bpp, JPEG_FLOOR_BPP, num_pixels),
                    # Nếu scale table + basis được chia sẻ (cùng một corpus), chỉ còn payload.
                    "images_to_beat_webp_shared": _break_even(basis_bits, payload_bpp, WEBP_FLOOR_BPP, num_pixels),
                    "images_to_beat_jpeg_shared": _break_even(basis_bits, payload_bpp, JPEG_FLOOR_BPP, num_pixels),
                }
            )
    return rows


def _break_even(basis_bits: float, payload_bpp: float, reference_bpp: float, num_pixels: int) -> int:
    """Số ảnh tối thiểu để (basis/n + payload) ≤ reference_bpp; 0 nếu vô nghiệm."""
    budget = reference_bpp - payload_bpp
    if budget <= 0.0:
        return 0
    return int(np.ceil(basis_bits / (budget * num_pixels)))


OUTPUT_COLUMNS = [
    "k",
    "bits",
    "payload_bpp",
    "header_bpp",
    "total_bpp",
    "theoretical_bpp",
    "basis_bytes",
    "clipped_symbols",
    "psnr",
    "mean_cosine",
    "rank1_accuracy",
    "images_to_beat_webp",
    "images_to_beat_jpeg",
    "images_to_beat_webp_shared",
    "images_to_beat_jpeg_shared",
]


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
    parser = argparse.ArgumentParser(description="Mã hóa bitstream thật cho PCA.")
    parser.add_argument("--image-dir", type=str, default="data/faces")
    parser.add_argument("--k", type=int, nargs="+", default=[5, 10, 20, 160])
    parser.add_argument("--bits", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--out-csv", type=str, required=True)
    args = parser.parse_args()
    rows = run_sweep(args.k, args.bits, image_dir=args.image_dir)
    path = write_csv(rows, args.out_csv)
    print(f"OK - {len(rows)} configs -> {str(path).encode('ascii', 'backslashreplace').decode('ascii')}")
    for row in rows:
        print(
            f"  k={row['k']:<4} b={row['bits']} total={row['total_bpp']:.4f} "
            f"(payload={row['payload_bpp']:.4f}, header={row['header_bpp']:.4f}) "
            f"psnr={row['psnr']:.2f} rank1={row['rank1_accuracy']:.3f} "
            f"n_webp={row['images_to_beat_webp']} n_jpeg={row['images_to_beat_jpeg']} "
            f"(shared header: {row['images_to_beat_webp_shared']})"
        )


if __name__ == "__main__":
    main()
