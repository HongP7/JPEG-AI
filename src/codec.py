from __future__ import annotations

import hashlib
import json
import struct
from typing import Dict, Tuple

import constriction
import numpy as np
import torch
import torch.nn.functional as F

from src.models import HyperpriorAutoencoder


_MAGIC = b"JALC"
_VERSION = 1


def _symbol_support(symbols: np.ndarray) -> Tuple[int, int]:
    low = int(symbols.min())
    high = int(symbols.max())
    if high - low > 65534:
        raise ValueError("Latent symbol range is too wide for the experimental coder.")
    if low == high:
        return low - 1, high + 1
    return low, high


def _model_fingerprint(model: HyperpriorAutoencoder) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _image_to_bchw(image: torch.Tensor) -> torch.Tensor:
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[1] != 3:
        raise ValueError("Expected one RGB image with shape (3,H,W) or (1,3,H,W).")
    if image.shape[-2] < 1 or image.shape[-1] < 1:
        raise ValueError("Image height and width must be positive.")
    if not torch.isfinite(image).all():
        raise ValueError("Image tensor must contain only finite values.")
    if bool((image < 0).any()) or bool((image > 1).any()):
        raise ValueError("Image tensor values must be in the range [0, 1].")
    return image


def _pad_image(image: torch.Tensor, multiple: int) -> torch.Tensor:
    height, width = image.shape[-2:]
    pad_h = (multiple - height % multiple) % multiple
    pad_w = (multiple - width % multiple) % multiple
    if pad_h or pad_w:
        mode = "reflect" if pad_h < height and pad_w < width else "replicate"
        image = F.pad(image, (0, pad_w, 0, pad_h), mode=mode)
    return image


def _numpy_scale(tensor: torch.Tensor, shape: Tuple[int, ...]) -> np.ndarray:
    return np.broadcast_to(
        tensor.detach().float().cpu().numpy(),
        shape,
    ).astype(np.float32, copy=False).reshape(-1)


class HyperpriorCodec:
    """Range-coded image codec for a fixed, shared Hyperprior model checkpoint."""

    def __init__(self, model: HyperpriorAutoencoder, pad_multiple: int = 64) -> None:
        if pad_multiple < 64 or pad_multiple % 64:
            raise ValueError("pad_multiple must be a positive multiple of 64.")
        self.model = model
        self.pad_multiple = int(pad_multiple)

    @torch.no_grad()
    def encode_with_estimated_bpp(self, image: torch.Tensor) -> Tuple[bytes, float]:
        image = _image_to_bchw(image)
        device = next(self.model.parameters()).device
        image = image.to(device=device, dtype=torch.float32)
        _, _, original_h, original_w = image.shape
        padded = _pad_image(image, self.pad_multiple)

        was_training = self.model.training
        self.model.eval()
        try:
            output = self.model(padded)
        finally:
            self.model.train(was_training)

        y_symbols = output["y_symbols"].round().to(torch.int32).cpu().numpy().reshape(-1)
        z_symbols = output["z_hat"].round().to(torch.int32).cpu().numpy().reshape(-1)
        y_shape = tuple(int(value) for value in output["y_symbols"].shape)
        z_shape = tuple(int(value) for value in output["z_hat"].shape)
        y_low, y_high = _symbol_support(y_symbols)
        z_low, z_high = _symbol_support(z_symbols)

        z_scales = _numpy_scale(self.model.z_prior.scale(), z_shape)
        z_model = constriction.stream.model.QuantizedGaussian(z_low, z_high)
        y_model = constriction.stream.model.QuantizedGaussian(y_low, y_high)
        encoder = constriction.stream.queue.RangeEncoder()
        encoder.encode(
            z_symbols,
            z_model,
            np.zeros(z_symbols.size, dtype=np.float32),
            z_scales,
        )
        _, y_scale = self.model.entropy_parameters(output["z_hat"])
        encoder.encode(
            y_symbols,
            y_model,
            np.zeros(y_symbols.size, dtype=np.float32),
            _numpy_scale(y_scale, y_shape),
        )
        compressed_words = encoder.get_compressed().astype("<u4", copy=False)
        body = compressed_words.tobytes()

        estimated_bits = sum(
            float((-torch.log2(probability.float().clamp_min(1e-9))).sum().item())
            for probability in output["likelihoods"].values()
        )
        estimated_bpp = estimated_bits / float(original_h * original_w)
        header: Dict[str, object] = {
            "version": _VERSION,
            "model_fingerprint": _model_fingerprint(self.model),
            "arch": self.model.variant,
            "original_shape": [original_h, original_w],
            "padded_shape": [int(padded.shape[-2]), int(padded.shape[-1])],
            "y_shape": list(y_shape),
            "z_shape": list(z_shape),
            "y_support": [y_low, y_high],
            "z_support": [z_low, z_high],
            "range_coder_words": int(compressed_words.size),
        }
        header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
        bitstream = _MAGIC + struct.pack(">I", len(header_bytes)) + header_bytes + body
        return bitstream, estimated_bpp

    @torch.no_grad()
    def encode(self, image: torch.Tensor) -> bytes:
        return self.encode_with_estimated_bpp(image)[0]

    @torch.no_grad()
    def decode(self, bitstream: bytes) -> torch.Tensor:
        if len(bitstream) < 8 or bitstream[:4] != _MAGIC:
            raise ValueError("Invalid bitstream magic or truncated header.")
        header_size = struct.unpack(">I", bitstream[4:8])[0]
        header_end = 8 + header_size
        if header_end > len(bitstream):
            raise ValueError("Truncated bitstream header.")
        try:
            header = json.loads(bitstream[8:header_end].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid bitstream header.") from exc
        if not isinstance(header, dict):
            raise ValueError("Bitstream header must be a JSON object.")
        if header.get("version") != _VERSION:
            raise ValueError(f"Unsupported bitstream version: {header.get('version')!r}")
        if header.get("model_fingerprint") != _model_fingerprint(self.model):
            raise ValueError("Bitstream was encoded with a different model checkpoint.")
        if header.get("arch") != self.model.variant:
            raise ValueError("Bitstream architecture does not match the loaded model.")

        try:
            original_h, original_w = (int(value) for value in header["original_shape"])
            padded_h, padded_w = (int(value) for value in header["padded_shape"])
            y_shape = tuple(int(value) for value in header["y_shape"])
            z_shape = tuple(int(value) for value in header["z_shape"])
            y_low, y_high = (int(value) for value in header["y_support"])
            z_low, z_high = (int(value) for value in header["z_support"])
            word_count = int(header["range_coder_words"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Bitstream header contains invalid shape or support metadata.") from exc

        if (
            original_h < 1
            or original_w < 1
            or padded_h < original_h
            or padded_w < original_w
            or padded_h % self.pad_multiple
            or padded_w % self.pad_multiple
            or padded_h * padded_w > 100_000_000
        ):
            raise ValueError("Bitstream image dimensions are invalid or exceed the supported limit.")
        expected_y_shape = (1, self.model.latent_ch, padded_h // 16, padded_w // 16)
        expected_z_shape = (1, self.model.hyper_ch, padded_h // 64, padded_w // 64)
        if y_shape != expected_y_shape or z_shape != expected_z_shape:
            raise ValueError("Bitstream latent shapes do not match its image dimensions and model.")
        int32_min = np.iinfo(np.int32).min
        int32_max = np.iinfo(np.int32).max
        if (
            y_low >= y_high
            or z_low >= z_high
            or y_high - y_low > 65536
            or z_high - z_low > 65536
            or min(y_low, z_low) < int32_min
            or max(y_high, z_high) > int32_max
            or word_count < 1
        ):
            raise ValueError("Bitstream symbol support or range-coder payload is invalid.")

        body = bitstream[header_end:]
        expected_bytes = word_count * 4
        if len(body) != expected_bytes:
            raise ValueError("Bitstream payload length does not match its header.")
        words = np.frombuffer(body, dtype="<u4").copy()
        decoder = constriction.stream.queue.RangeDecoder(words)
        y_count = int(np.prod(y_shape))
        z_count = int(np.prod(z_shape))
        z_model = constriction.stream.model.QuantizedGaussian(z_low, z_high)
        z_scales = _numpy_scale(self.model.z_prior.scale(), z_shape)
        z_symbols = decoder.decode(
            z_model,
            np.zeros(z_count, dtype=np.float32),
            z_scales,
        )

        device = next(self.model.parameters()).device
        z_hat = torch.from_numpy(z_symbols.copy()).to(device=device, dtype=torch.float32)
        z_hat = z_hat.reshape(z_shape)
        mean_y, scale_y = self.model.entropy_parameters(z_hat)
        y_model = constriction.stream.model.QuantizedGaussian(y_low, y_high)
        y_symbols = decoder.decode(
            y_model,
            np.zeros(y_count, dtype=np.float32),
            _numpy_scale(scale_y, y_shape),
        )
        y_symbols_tensor = torch.from_numpy(y_symbols.copy()).to(device=device, dtype=torch.float32)
        y_symbols_tensor = y_symbols_tensor.reshape(y_shape)
        reconstruction = self.model.g_s(y_symbols_tensor + mean_y).clamp(0.0, 1.0)

        if tuple(reconstruction.shape[-2:]) != (padded_h, padded_w):
            raise ValueError("Decoded latent shape is inconsistent with the bitstream metadata.")
        return reconstruction[..., :original_h, :original_w]
