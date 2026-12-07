"""PCA (eigenface) cho tập ảnh mặt m ảnh kích thước r×c.

Module cài đặt nhánh PCA của PLAN.md mục 2.4: vector hóa từng ảnh thành
``x_i ∈ R^d``, fit basis bằng phân tích trị riêng của ma trận hiệp phương sai
(qua ma trận Gram ``m×m`` khi ``m ≪ d``), chiếu ra vector đặc trưng ``k`` chiều,
tái tạo ảnh, lượng tử hệ số và tính tỉ lệ bit theo công thức ``R = Σ b_j / (r·c)``.

Quy ước:
- Ảnh đầu vào là mảng thứ tự kênh trước (channel-first), ví dụ ``(m, 3, r, c)``
  hoặc ``(m, r, c)``; mọi phần tử hữu hạn.
- ``components`` có shape ``(k, d)`` — mỗi hàng là một thành phần chính, tức
  ``components.T`` chính là ``W_k`` trong PLAN.md.
- Lượng tử là mid-rise đều theo từng thành phần, bước
  ``Δ_j = 6·σ_j / 2^{b_j}`` với ``σ_j = sqrt(λ_j)`` (xấp xỉ phủ ±3σ).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

import numpy as np

BitsLike = Union[int, Sequence[int], np.ndarray]


@dataclass(frozen=True)
class PCAModel:
    """Basis PCA đã fit trên m ảnh; bất biến (không sửa sau khi tạo)."""

    mean: np.ndarray
    components: np.ndarray
    eigenvalues: np.ndarray
    input_shape: Tuple[int, ...]
    n_samples: int
    total_variance: float

    @property
    def n_components(self) -> int:
        return int(self.components.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.components.shape[1])

    @property
    def explained_variance_ratio(self) -> np.ndarray:
        """Tỉ lệ phương sai tích lũy của k thành phần đầu."""
        if self.total_variance <= 0.0:
            return np.zeros(self.n_components, dtype=np.float64)
        cumulative = np.cumsum(self.eigenvalues) / self.total_variance
        return np.clip(cumulative, 0.0, 1.0)

    def basis_bytes(self, bytes_per_value: int = 4) -> int:
        """Chi phí truyền basis: ``W_k`` (k·d) + vector trung bình (d)."""
        if bytes_per_value < 1:
            raise ValueError("bytes_per_value must be positive.")
        return int((self.n_components * self.n_features + self.n_features) * bytes_per_value)


def flatten_samples(samples: np.ndarray) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """Chuyển ``(m, ...)`` thành ``(m, d)`` và trả kèm shape gốc của một mẫu."""
    array = np.asarray(samples, dtype=np.float64)
    if array.ndim < 2:
        raise ValueError(
            f"Expected samples with shape (m, ...), got array with {array.ndim} dimension(s)."
        )
    if array.shape[0] < 1:
        raise ValueError("At least one sample is required.")
    if not np.all(np.isfinite(array)):
        raise ValueError("Samples must contain only finite values.")
    return array.reshape(array.shape[0], -1), tuple(array.shape[1:])


def restore_samples(matrix: np.ndarray, input_shape: Tuple[int, ...]) -> np.ndarray:
    """Đưa ma trận ``(m, d)`` về lại shape ảnh ban đầu."""
    array = np.asarray(matrix, dtype=np.float64)
    expected = int(np.prod(input_shape))
    if array.ndim != 2 or array.shape[1] != expected:
        raise ValueError(
            f"Expected matrix with shape (m, {expected}), got {tuple(array.shape)}."
        )
    return array.reshape((array.shape[0],) + tuple(input_shape))


def fit_pca(samples: np.ndarray, n_components: Optional[int] = None) -> PCAModel:
    """Fit basis PCA trên ``m`` mẫu.

    ``n_components=None`` giữ toàn bộ hạng số (numerical rank) của dữ liệu đã
    trừ trung bình, tối đa ``min(m-1, d)``. Khi ``m-1 <= d`` dùng phân rã ma
    trận Gram ``m×m`` để tránh dựng ma trận ``d×d``.
    """
    matrix, input_shape = flatten_samples(samples)
    n_samples, n_features = matrix.shape
    if n_samples < 2:
        raise ValueError("At least two samples are required to fit PCA.")

    mean = matrix.mean(axis=0)
    centered = matrix - mean
    total_variance = float(np.square(centered).sum() / float(n_samples - 1))

    if n_samples - 1 <= n_features:
        gram = centered @ centered.T / float(n_samples - 1)
        raw_values, raw_vectors = np.linalg.eigh(gram)
        dual = True
    else:
        covariance = centered.T @ centered / float(n_samples - 1)
        raw_values, raw_vectors = np.linalg.eigh(covariance)
        dual = False

    raw_values = np.clip(raw_values, 0.0, None)
    order = np.argsort(raw_values)[::-1]
    sorted_values = raw_values[order]
    tolerance = max(
        1e-12,
        float(sorted_values[0]) * max(matrix.shape) * np.finfo(np.float64).eps,
    )
    significant = sorted_values > tolerance
    numerical_rank = int(np.count_nonzero(significant))
    if numerical_rank == 0:
        raise ValueError("All samples are identical; the PCA basis is undefined.")

    if n_components is None:
        n_keep = numerical_rank
    else:
        if isinstance(n_components, bool) or not isinstance(n_components, (int, np.integer)):
            raise ValueError("n_components must be a positive integer or None.")
        n_keep = int(n_components)
        if not 1 <= n_keep <= numerical_rank:
            raise ValueError(
                "n_components must be between 1 and the available rank "
                f"{numerical_rank}, got {n_keep}."
            )

    selected = order[significant][:n_keep]
    eigenvalues = raw_values[selected]
    vectors = raw_vectors[:, selected]
    components = (centered.T @ vectors).T if dual else vectors.T

    norms = np.linalg.norm(components, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Degenerate PCA basis: a component has zero norm.")
    components = components / norms

    # Quy ước dấu cố định để kết quả tái lập được: phần tử có |giá trị| lớn nhất dương.
    dominant = np.abs(components).argmax(axis=1)
    signs = np.sign(components[np.arange(n_keep), dominant])
    signs[signs == 0.0] = 1.0
    components = components * signs[:, None]

    return PCAModel(
        mean=mean.astype(np.float64),
        components=components.astype(np.float64),
        eigenvalues=eigenvalues.astype(np.float64),
        input_shape=input_shape,
        n_samples=int(n_samples),
        total_variance=total_variance,
    )


def transform(model: PCAModel, samples: np.ndarray) -> np.ndarray:
    """Chiếu mẫu lên basis: trả ``(m, k)`` — vector đặc trưng của từng ảnh."""
    matrix, _ = flatten_samples(samples)
    if matrix.shape[1] != model.n_features:
        raise ValueError(
            f"Expected {model.n_features} features per sample, got {matrix.shape[1]}."
        )
    return (matrix - model.mean) @ model.components.T


def inverse_transform(model: PCAModel, codes: np.ndarray) -> np.ndarray:
    """Tái tạo mẫu từ hệ số PCA.

    ``codes`` là ``(m, k)`` (trả về ``(m, ...)``) hoặc ``(k,)`` (trả về ``(...)``).
    """
    array = np.asarray(codes, dtype=np.float64)
    if array.ndim not in (1, 2):
        raise ValueError(f"Expected codes with 1 or 2 dimensions, got {array.ndim}.")
    if array.shape[-1] != model.n_components:
        raise ValueError(
            f"Expected {model.n_components} coefficients per sample, got {array.shape[-1]}."
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("Codes must contain only finite values.")
    single = array.ndim == 1
    if single:
        array = array[None, :]
    reconstructed = array @ model.components + model.mean
    restored = restore_samples(reconstructed, model.input_shape)
    return restored[0] if single else restored


def reconstruction_error(model: PCAModel, samples: np.ndarray) -> float:
    """MSE tái tạo trung bình trên toàn bộ phần tử ảnh."""
    matrix, _ = flatten_samples(samples)
    codes = transform(model, samples)
    reconstructed = (codes @ model.components + model.mean).reshape(matrix.shape)
    return float(np.mean(np.square(matrix - reconstructed)))


def quantization_steps(model: PCAModel, bits: BitsLike) -> np.ndarray:
    """Bước lượng tử từng thành phần: ``Δ_j = 6·sqrt(λ_j) / 2^{b_j}``."""
    bits_array = _validate_bits(bits, model.n_components)
    sigma = np.sqrt(np.clip(model.eigenvalues, 1e-12, None))
    return 6.0 * sigma / np.power(2.0, bits_array.astype(np.float64))


def quantize_codes(model: PCAModel, codes: np.ndarray, bits: BitsLike) -> np.ndarray:
    """Lượng tử hệ số PCA thành số nguyên, làm tròn về bội số của bước."""
    array = np.asarray(codes, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != model.n_components:
        raise ValueError(
            f"Expected codes with shape (m, {model.n_components}), got {tuple(array.shape)}."
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("Codes must contain only finite values.")
    steps = quantization_steps(model, bits)
    return np.rint(array / steps).astype(np.int64)


def dequantize_codes(model: PCAModel, quantized: np.ndarray, bits: BitsLike) -> np.ndarray:
    """Khôi phục hệ số thực từ hệ số nguyên đã lượng tử."""
    array = np.asarray(quantized)
    if array.ndim != 2 or array.shape[1] != model.n_components:
        raise ValueError(
            f"Expected quantized codes with shape (m, {model.n_components}), got {tuple(array.shape)}."
        )
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"Expected integer codes, got dtype {array.dtype}.")
    steps = quantization_steps(model, bits)
    return array.astype(np.float64) * steps


def water_filling_bits(
    eigenvalues: np.ndarray,
    distortion: float,
    *,
    max_bits: int = 8,
    min_bits: int = 0,
) -> np.ndarray:
    """Phân bổ bit tối ưu cho nguồn Gaussian: ``b_j = ½·log2(λ_j / D)``.

    Thành phần có ``λ_j <= D`` nhận ``min_bits`` (mặc định bỏ hẳn).
    """
    values = np.asarray(eigenvalues, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("eigenvalues must not be empty.")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("eigenvalues must be finite and non-negative.")
    target = float(distortion)
    if not np.isfinite(target) or target <= 0.0:
        raise ValueError("distortion must be a finite positive number.")
    if int(max_bits) < 1 or int(min_bits) < 0 or int(min_bits) > int(max_bits):
        raise ValueError("Require 0 <= min_bits <= max_bits and max_bits >= 1.")

    bits = np.full(values.shape, float(min_bits), dtype=np.float64)
    active = values > target
    bits[active] = 0.5 * np.log2(values[active] / target)
    return np.clip(bits, float(min_bits), float(max_bits))


def estimated_bpp(bits: BitsLike, num_pixels: int) -> float:
    """Tỉ lệ bit trên pixel: ``Σ b_j / (r·c)`` (chưa kể header)."""
    if int(num_pixels) <= 0:
        raise ValueError("num_pixels must be positive.")
    return float(np.sum(np.asarray(bits, dtype=np.float64))) / float(num_pixels)


def spatial_pixel_count(input_shape: Tuple[int, ...]) -> int:
    """Số pixel không gian của một mẫu (``r·c``), hỗ trợ ảnh channel-first."""
    shape = tuple(int(size) for size in input_shape)
    if len(shape) == 2:
        return shape[0] * shape[1]
    if len(shape) == 3 and shape[0] in (1, 2, 3, 4):
        return shape[1] * shape[2]
    raise ValueError(
        "input_shape must be (r, c) or channel-first (C, r, c); "
        f"got {input_shape}."
    )


def _validate_bits(bits: BitsLike, n_components: int) -> np.ndarray:
    """Chuẩn hóa ``bits`` thành mảng int shape ``(k,)``."""
    array = np.asarray(bits)
    if array.ndim == 0:
        array = np.full(n_components, array, dtype=np.float64)
    else:
        array = array.reshape(-1).astype(np.float64)
        if array.size != n_components:
            raise ValueError(
                f"Expected {n_components} bit depths, got {array.size}."
            )
    if not np.all(np.isfinite(array)):
        raise ValueError("bits must contain only finite values.")
    if np.any(array < 1.0):
        raise ValueError("Each component needs at least 1 bit.")
    rounded = np.rint(array)
    if np.any(np.abs(array - rounded) > 1e-9):
        raise ValueError("bits must be integers.")
    return rounded.astype(np.int64)
