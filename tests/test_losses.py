import unittest

import torch

from src.losses import RateDistortionLoss


class RateDistortionLossTests(unittest.TestCase):
    def test_mse_rate_distortion_is_finite_and_differentiable(self) -> None:
        reference = torch.rand(1, 3, 64, 64)
        reconstruction = torch.rand_like(reference, requires_grad=True)
        likelihoods = {"y": torch.full((1, 4, 4, 4), 0.5), "z": torch.full((1, 2, 1, 1), 0.25)}
        result = RateDistortionLoss("mse", 0.01)(reference, reconstruction, likelihoods)
        self.assertTrue(torch.isfinite(result["loss"]))
        self.assertGreater(float(result["bpp_loss"]), 0)
        result["loss"].backward()
        self.assertIsNotNone(reconstruction.grad)

    def test_ms_ssim_rate_distortion_is_finite_and_differentiable(self) -> None:
        reference = torch.rand(1, 3, 176, 176)
        reconstruction = (reference * 0.9 + 0.05).detach().requires_grad_(True)
        likelihoods = {"y": torch.full((1, 4, 11, 11), 0.5), "z": torch.full((1, 2, 3, 3), 0.25)}
        result = RateDistortionLoss("msssim", 0.08)(reference, reconstruction, likelihoods)
        self.assertTrue(torch.isfinite(result["loss"]))
        self.assertGreaterEqual(float(result["distortion"]), 0.0)
        result["loss"].backward()
        self.assertIsNotNone(reconstruction.grad)
        self.assertTrue(torch.isfinite(reconstruction.grad).all())

    def test_invalid_lambda_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            RateDistortionLoss("mse", float("nan"))

    def test_non_finite_likelihood_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite values"):
            RateDistortionLoss("mse", 0.01).compute_bpp_loss(
                {"y": torch.tensor([float("nan")])}, num_pixels=1
            )

    def test_shape_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Shape mismatch"):
            RateDistortionLoss("mse", 0.01)(
                torch.rand(1, 3, 8, 8),
                torch.rand(1, 3, 8, 7),
                {"y": torch.full((1,), 0.5)},
            )


if __name__ == "__main__":
    unittest.main()
