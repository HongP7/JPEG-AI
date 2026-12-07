import unittest

import numpy as np

from src.pca_features import (
    estimated_bpp,
    fit_pca,
    quantization_steps,
    quantize_codes,
    dequantize_codes,
    reconstruction_error,
    spatial_pixel_count,
    transform,
    inverse_transform,
    water_filling_bits,
)


def make_low_rank_samples(
    n_samples: int = 24,
    n_features: int = 48,
    rank: int = 3,
    seed: int = 7,
) -> np.ndarray:
    """Sinh dữ liệu hạng thấp: X = A·W + mean, với W trực giao hàng."""
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(rng.normal(size=(n_features, rank)))
    coefficients = rng.normal(size=(n_samples, rank))
    offset = rng.normal(size=n_features)
    return coefficients @ basis.T + offset


class PCADimensionTests(unittest.TestCase):
    def test_low_rank_data_is_reconstructed_exactly(self) -> None:
        samples = make_low_rank_samples()
        model = fit_pca(samples, n_components=3)
        self.assertEqual(model.n_components, 3)
        self.assertEqual(model.n_features, samples.shape[1])
        self.assertLess(reconstruction_error(model, samples), 1e-18)
        self.assertEqual(transform(model, samples).shape, (samples.shape[0], 3))

    def test_full_rank_reconstruction_is_exact(self) -> None:
        samples = np.random.default_rng(12).normal(size=(10, 13))
        model = fit_pca(samples)
        self.assertEqual(model.n_components, 9)
        self.assertLess(reconstruction_error(model, samples), 1e-18)

    def test_default_components_follow_numerical_rank(self) -> None:
        samples = make_low_rank_samples(n_samples=10, n_features=31, rank=3)
        model = fit_pca(samples)
        self.assertEqual(model.n_components, 3)
        with self.assertRaises(ValueError):
            fit_pca(samples, n_components=5)

    def test_components_are_orthonormal_and_eigenvalues_sorted(self) -> None:
        samples = np.random.default_rng(3).normal(size=(40, 25))
        model = fit_pca(samples, n_components=6)
        gram = model.components @ model.components.T
        np.testing.assert_allclose(gram, np.eye(6), atol=1e-10)
        self.assertTrue(np.all(np.diff(model.eigenvalues) <= 1e-12))

    def test_explained_variance_ratio_reaches_one_at_full_rank(self) -> None:
        samples = np.random.default_rng(11).normal(size=(15, 10))
        model = fit_pca(samples)
        self.assertAlmostEqual(float(model.explained_variance_ratio[-1]), 1.0, places=9)
        self.assertTrue(np.all(np.diff(model.explained_variance_ratio) >= -1e-12))

    def test_three_dimensional_images_keep_shape(self) -> None:
        rng = np.random.default_rng(5)
        images = rng.normal(size=(12, 3, 8, 6))
        model = fit_pca(images)
        codes = transform(model, images)
        self.assertEqual(codes.shape, (12, 11))
        restored = inverse_transform(model, codes)
        self.assertEqual(restored.shape, images.shape)
        self.assertLess(np.mean(np.square(restored - images)), 1e-18)
        self.assertEqual(spatial_pixel_count(model.input_shape), 8 * 6)

    def test_fewer_components_increase_reconstruction_error(self) -> None:
        images = np.random.default_rng(8).normal(size=(12, 3, 8, 6))
        coarse = fit_pca(images, n_components=2)
        finer = fit_pca(images, n_components=8)
        self.assertGreater(
            reconstruction_error(coarse, images),
            reconstruction_error(finer, images),
        )

    def test_single_sample_inverse_transform_returns_image_shape(self) -> None:
        images = np.random.default_rng(9).normal(size=(6, 5, 4))
        model = fit_pca(images, n_components=2)
        code = transform(model, images)[0]
        restored = inverse_transform(model, code)
        self.assertEqual(restored.shape, (5, 4))

    def test_same_data_with_primal_covariance_path_matches_rank(self) -> None:
        # n-1 > d buộc dùng nhánh hiệp phương sai d×d.
        samples = np.random.default_rng(2).normal(size=(9, 4))
        model = fit_pca(samples)
        self.assertEqual(model.n_components, 4)
        self.assertLess(reconstruction_error(model, samples), 1e-18)


class PCAValidationTests(unittest.TestCase):
    def test_single_sample_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            fit_pca(np.zeros((1, 4)))

    def test_non_finite_samples_are_rejected(self) -> None:
        samples = np.zeros((4, 3))
        samples[1, 1] = np.nan
        with self.assertRaises(ValueError):
            fit_pca(samples)

    def test_too_many_components_are_rejected(self) -> None:
        samples = np.random.default_rng(1).normal(size=(5, 8))
        with self.assertRaises(ValueError):
            fit_pca(samples, n_components=5)

    def test_identical_samples_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            fit_pca(np.ones((6, 4)))

    def test_transform_with_wrong_feature_count_is_rejected(self) -> None:
        model = fit_pca(np.random.default_rng(1).normal(size=(5, 8)), n_components=2)
        with self.assertRaises(ValueError):
            transform(model, np.zeros((3, 7)))

    def test_one_dimensional_sample_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            fit_pca(np.zeros(5))


class PCAQuantizationTests(unittest.TestCase):
    def test_quantization_error_is_bounded_by_half_step(self) -> None:
        samples = make_low_rank_samples(n_samples=30, n_features=12, rank=4)
        model = fit_pca(samples, n_components=4)
        codes = transform(model, samples)
        bits = np.array([4, 6, 8, 3])
        steps = quantization_steps(model, bits)
        quantized = quantize_codes(model, codes, bits)
        restored = dequantize_codes(model, quantized, bits)
        self.assertLessEqual(float(np.abs(codes - restored).max()), float(steps.max()) / 2.0 + 1e-9)

    def test_bpp_matches_rate_formula(self) -> None:
        bits = np.array([4, 6])
        self.assertAlmostEqual(estimated_bpp(bits, num_pixels=100), 10.0 / 100.0, places=12)
        with self.assertRaises(ValueError):
            estimated_bpp(bits, num_pixels=0)

    def test_non_integer_or_zero_bits_are_rejected(self) -> None:
        model = fit_pca(np.random.default_rng(4).normal(size=(8, 6)), n_components=3)
        with self.assertRaises(ValueError):
            quantization_steps(model, np.array([2, 0, 3]))
        with self.assertRaises(ValueError):
            quantization_steps(model, np.array([2, 2.5, 3]))
        with self.assertRaises(ValueError):
            quantization_steps(model, np.array([2, 3]))


class PCAWaterFillingTests(unittest.TestCase):
    def test_more_bits_for_larger_variance(self) -> None:
        eigenvalues = np.array([9.0, 4.0, 1.0, 1e-4])
        bits = water_filling_bits(eigenvalues, distortion=0.5, max_bits=8)
        self.assertGreater(bits[0], bits[1])
        self.assertGreater(bits[1], bits[2])
        self.assertEqual(bits[3], 0.0)
        self.assertLessEqual(float(bits.max()), 8.0)

    def test_invalid_inputs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            water_filling_bits(np.array([1.0, 2.0]), distortion=0.0)
        with self.assertRaises(ValueError):
            water_filling_bits(np.array([-1.0, 2.0]), distortion=1.0)
        with self.assertRaises(ValueError):
            water_filling_bits(np.array([]), distortion=1.0)
        with self.assertRaises(ValueError):
            water_filling_bits(np.array([1.0]), distortion=1.0, min_bits=4, max_bits=2)

    def test_basis_cost_covers_components_and_mean(self) -> None:
        model = fit_pca(np.random.default_rng(6).normal(size=(10, 7)), n_components=3)
        self.assertEqual(model.basis_bytes(4), (3 * 7 + 7) * 4)


if __name__ == "__main__":
    unittest.main()
