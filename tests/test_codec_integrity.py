import unittest

import torch

from src.codec import HyperpriorCodec
from src.models import build_model


class BitstreamIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        model = build_model(
            {"arch": "scale_hyperprior", "num_features": 4, "latent_channels": 4, "hyper_channels": 2}
        )
        model.eval()
        cls.codec = HyperpriorCodec(model, pad_multiple=64)
        torch.manual_seed(0)
        cls.image = torch.rand(1, 3, 64, 64)
        cls.bitstream = cls.codec.encode(cls.image)

    def test_roundtrip_shape(self) -> None:
        decoded = self.codec.decode(self.bitstream)
        self.assertEqual(tuple(decoded.shape), (1, 3, 64, 64))

    def test_bad_magic_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "magic"):
            self.codec.decode(b"XXXX" + self.bitstream[4:])

    def test_truncated_header_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "header"):
            self.codec.decode(self.bitstream[:6])

    def test_corrupted_header_json_is_rejected(self) -> None:
        corrupted = bytearray(self.bitstream)
        corrupted[8] = 0xFF
        with self.assertRaisesRegex(ValueError, "header"):
            self.codec.decode(bytes(corrupted))

    def test_payload_length_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "payload length"):
            self.codec.decode(self.bitstream[:-4])

    def test_flipped_payload_bit_does_not_crash_decoder(self) -> None:
        """Sửa 1 bit trong payload: decoder vẫn chạy (range coder không có checksum)."""
        corrupted = bytearray(self.bitstream)
        corrupted[-1] ^= 0x01
        decoded = self.codec.decode(bytes(corrupted))
        self.assertEqual(tuple(decoded.shape), (1, 3, 64, 64))
        self.assertFalse(torch.isnan(decoded).any())

    def test_other_model_checkpoint_is_rejected(self) -> None:
        other = build_model(
            {"arch": "scale_hyperprior", "num_features": 4, "latent_channels": 4, "hyper_channels": 2}
        )
        other_codec = HyperpriorCodec(other, pad_multiple=64)
        with self.assertRaisesRegex(ValueError, "different model"):
            other_codec.decode(self.bitstream)


if __name__ == "__main__":
    unittest.main()
