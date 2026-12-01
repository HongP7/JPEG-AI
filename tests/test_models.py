import unittest
import tempfile

import torch

from src.models import HyperpriorAutoencoder, build_model, gaussian_likelihood, quantize_ste


class HyperpriorModelTests(unittest.TestCase):
    def test_all_variants_forward_and_backpropagate(self) -> None:
        image = torch.rand(1, 3, 64, 64)
        for variant in (
            "scale_hyperprior",
            "mean_scale_hyperprior",
            "residual_hyperprior",
        ):
            with self.subTest(variant=variant):
                model = HyperpriorAutoencoder(
                    variant=variant,
                    num_features=8,
                    latent_ch=8,
                    hyper_ch=4,
                )
                output = model(image)
                self.assertEqual(output["x_hat"].shape, image.shape)
                self.assertEqual(output["y_symbols"].shape, output["y_hat"].shape)
                self.assertEqual(set(output["likelihoods"]), {"y", "z"})
                self.assertTrue(all(torch.isfinite(value).all() for value in output["likelihoods"].values()))
                output["x_hat"].mean().backward()
                self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))

    def test_eval_quantization_produces_integer_centered_symbols(self) -> None:
        model = HyperpriorAutoencoder(
            variant="mean_scale_hyperprior",
            num_features=8,
            latent_ch=8,
            hyper_ch=4,
        ).eval()
        output = model(torch.rand(1, 3, 64, 64))
        self.assertTrue(torch.equal(output["y_symbols"], output["y_symbols"].round()))
        self.assertTrue(torch.equal(output["z_hat"], output["z_hat"].round()))

    def test_likelihood_is_finite_for_small_scales(self) -> None:
        symbols = torch.tensor([-1.0, 0.0, 1.0])
        likelihood = gaussian_likelihood(
            symbols,
            mean=torch.zeros_like(symbols),
            scale=torch.full_like(symbols, 1e-12),
        )
        self.assertTrue(torch.isfinite(likelihood).all())
        self.assertTrue(((likelihood > 0) & (likelihood <= 1)).all())

    def test_training_quantizer_has_identity_gradient(self) -> None:
        latent = torch.randn(4, requires_grad=True)
        quantize_ste(latent, training=False).sum().backward()
        self.assertTrue(torch.equal(latent.grad, torch.ones_like(latent)))

    def test_each_architecture_checkpoint_load_preserves_output(self) -> None:
        for variant in (
            "scale_hyperprior",
            "mean_scale_hyperprior",
            "residual_hyperprior",
        ):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as temp_dir:
                config = {
                    "arch": variant,
                    "num_features": 4,
                    "latent_channels": 4,
                    "hyper_channels": 2,
                }
                original = build_model(config).eval()
                image = torch.rand(1, 3, 64, 64)
                expected = original(image)["x_hat"]
                checkpoint = f"{temp_dir}\\model.pt"
                torch.save(
                    {"model_state": original.state_dict(), "config": config},
                    checkpoint,
                )
                restored = build_model(config).eval()
                payload = torch.load(checkpoint, map_location="cpu")
                restored.load_state_dict(payload["model_state"])
                actual = restored(image)["x_hat"]
                self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
