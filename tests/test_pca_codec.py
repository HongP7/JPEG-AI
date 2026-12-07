import struct
import unittest

import numpy as np

from src.pca_codec import PCABitstreamCodec, _break_even
from src.pca_features import fit_pca, quantize_codes, transform


def make_codes(seed: int = 0, n: int = 12, size: int = 16, k: int = 6):
    rng = np.random.default_rng(seed)
    basis = rng.normal(size=(k, size * size))
    coeffs = rng.normal(scale=np.linspace(8.0, 0.5, k), size=(n, k))
    samples = 0.5 + coeffs @ basis / size
    train = np.clip(samples, 0.0, 1.0)
    model = fit_pca(train, n_components=k)
    return model, transform(model, train)


class PCABitstreamTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model, self.codes = make_codes()
        self.train_pixels = np.clip(
            self.model.mean + self.codes @ self.model.components, 0.0, 1.0
        )
        self.codec = PCABitstreamCodec(self.model, 4, self.codes)

    def test_roundtrip_matches_quantized_reconstruction(self) -> None:
        sample = self.train_pixels[0].reshape(16, 16)
        bitstream, clipped = self.codec.encode(sample)
        self.assertIsInstance(bitstream, bytes)
        self.assertGreater(len(bitstream), 8)
        decoded = self.codec.decode(bitstream)
        self.assertEqual(decoded.shape, self.model.input_shape)
        self.assertGreaterEqual(clipped, 0)

        symbols = quantize_codes(self.model, transform(self.model, sample.reshape(1, -1)), 4)[0]
        clipped_symbols = np.clip(symbols, self.codec.low, self.codec.high - 1)
        expected_codes = clipped_symbols.astype(np.float64) * self.codec.steps
        expected = (self.model.mean + expected_codes @ self.model.components).reshape(-1)
        np.testing.assert_allclose(decoded.reshape(-1), expected, atol=1e-6)

    def test_header_reports_shape_and_support(self) -> None:
        bitstream, _ = self.codec.encode(self.train_pixels[0].reshape(16, 16))
        meta_size = struct.unpack(">I", bitstream[4:8])[0]
        self.assertGreater(meta_size, 10)
        self.assertEqual(bitstream[:4], b"PCAC")

    def test_wrong_basis_is_rejected(self) -> None:
        other_model, _ = make_codes(seed=3)
        other = PCABitstreamCodec(other_model, 4, transform(other_model, self.train_pixels))
        bitstream, _ = self.codec.encode(self.train_pixels[0].reshape(16, 16))
        with self.assertRaisesRegex(ValueError, "does not match"):
            other.decode(bitstream)

    def test_truncated_bitstream_is_rejected(self) -> None:
        bitstream, _ = self.codec.encode(self.train_pixels[0].reshape(16, 16))
        with self.assertRaisesRegex(ValueError, "payload length"):
            self.codec.decode(bitstream[:-4])

    def test_break_even_shrinks_as_payload_grows(self) -> None:
        self.assertLess(
            _break_even(1_000_000.0, 0.05, 0.264, 10304),
            _break_even(1_000_000.0, 0.20, 0.264, 10304),
        )
        self.assertEqual(_break_even(1_000_000.0, 0.30, 0.264, 10304), 0)


if __name__ == "__main__":
    unittest.main()
