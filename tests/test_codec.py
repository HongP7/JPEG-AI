import unittest

import torch

from src.codec import HyperpriorCodec
from src.models import HyperpriorAutoencoder


class HyperpriorCodecTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(4)
        self.model = HyperpriorAutoencoder(
            variant="mean_scale_hyperprior",
            num_features=4,
            latent_ch=4,
            hyper_ch=2,
        ).eval()
        self.codec = HyperpriorCodec(self.model)

    def test_entropy_coded_round_trip_preserves_reconstruction(self) -> None:
        image = torch.rand(1, 3, 57, 61)
        bitstream, estimated_bpp = self.codec.encode_with_estimated_bpp(image)
        decoded = self.codec.decode(bitstream)
        self.assertEqual(tuple(decoded.shape), (1, 3, 57, 61))
        self.assertGreater(len(bitstream), 8)
        self.assertGreater(estimated_bpp, 0)

        padded = torch.nn.functional.pad(image, (0, 3, 0, 7), mode="reflect")
        with torch.no_grad():
            expected = self.model(padded)["x_hat"][..., :57, :61].clamp(0, 1)
        self.assertTrue(torch.equal(decoded, expected))

    def test_each_architecture_supports_bitstream_round_trip(self) -> None:
        image = torch.rand(1, 3, 64, 64)
        for variant in (
            "scale_hyperprior",
            "mean_scale_hyperprior",
            "residual_hyperprior",
        ):
            with self.subTest(variant=variant):
                model = HyperpriorAutoencoder(
                    variant=variant,
                    num_features=4,
                    latent_ch=4,
                    hyper_ch=2,
                ).eval()
                codec = HyperpriorCodec(model)
                bitstream = codec.encode(image)
                self.assertEqual(tuple(codec.decode(bitstream).shape), tuple(image.shape))

    def test_truncated_bitstream_is_rejected(self) -> None:
        bitstream = self.codec.encode(torch.rand(1, 3, 64, 64))
        with self.assertRaisesRegex(ValueError, "Invalid bitstream|Truncated|payload length"):
            self.codec.decode(bitstream[:-1])

    def test_wrong_checkpoint_is_rejected(self) -> None:
        bitstream = self.codec.encode(torch.rand(1, 3, 64, 64))
        other_model = HyperpriorAutoencoder(
            variant="mean_scale_hyperprior",
            num_features=4,
            latent_ch=4,
            hyper_ch=2,
        ).eval()
        with self.assertRaisesRegex(ValueError, "different model checkpoint"):
            HyperpriorCodec(other_model).decode(bitstream)

    def test_out_of_range_input_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, r"\[0, 1\]"):
            self.codec.encode(torch.full((1, 3, 64, 64), 1.5))


if __name__ == "__main__":
    unittest.main()
