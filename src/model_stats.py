"""Đếm tham số và MACs của mô hình LIC (độ phức tạp tính toán, không cần GPU).

Góp ý #6 yêu cầu nêu cả độ chính xác *và* độ phức tạp; ms trên CPU không so sánh
được giữa các máy, nên ở đây đếm MACs (multiply-accumulate) theo đúng kích thước
ảnh đem đánh giá, tách riêng encoder (g_a + h_a) và decoder (h_s + g_s).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn

from src.models import build_model


def count_parameters(module: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in module.parameters()))


class MacCounter:
    """Đếm MACs bằng forward hook cho Conv2d/ConvTranspose2d."""

    def __init__(self) -> None:
        self.macs = 0
        self._handles: list[Any] = []

    def _conv_hook(self, module: nn.Conv2d, inputs, output) -> None:
        out = output
        kernel_ops = module.kernel_size[0] * module.kernel_size[1] * (module.in_channels / module.groups)
        self.macs += int(out.numel() * kernel_ops)

    def _conv_transpose_hook(self, module: nn.ConvTranspose2d, inputs, output) -> None:
        out = output
        kernel_ops = module.kernel_size[0] * module.kernel_size[1] * (module.out_channels / module.groups)
        self.macs += int(out.numel() * kernel_ops)

    def attach(self, module: nn.Module) -> None:
        for sub in module.modules():
            if isinstance(sub, nn.ConvTranspose2d):
                self._handles.append(sub.register_forward_hook(self._conv_transpose_hook))
            elif isinstance(sub, nn.Conv2d):
                self._handles.append(sub.register_forward_hook(self._conv_hook))

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


@torch.no_grad()
def measure(model: nn.Module, height: int, width: int) -> Dict[str, float]:
    model.eval()
    x = torch.zeros(1, 3, height, width)
    counter = MacCounter()
    counter.attach(model)
    try:
        y = model.g_a(x)
        z = model.h_a(y)
        encoder_macs = counter.macs
        counter.macs = 0
        y_hat = torch.zeros(1, model.latent_ch, y.shape[-2], y.shape[-1])
        model.h_s(z)
        model.g_s(y_hat)
        decoder_macs = counter.macs
    finally:
        counter.detach()
    total_params = count_parameters(model)
    trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return {
        "params_total": total_params,
        "params_trainable": trainable,
        "model_weights_mib": round(total_params * 4 / (1024 * 1024), 3),
        "encode_macs_per_image": int(encoder_macs),
        "decode_macs_per_image": int(decoder_macs),
        "encode_gmacs": round(encoder_macs / 1e9, 4),
        "decode_gmacs": round(decoder_macs / 1e9, 4),
        "pixels": int(height * width),
        "macs_per_pixel": round((encoder_macs + decoder_macs) / float(height * width), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Đếm tham số/MACs của checkpoint LIC.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = payload.get("config", {}) if isinstance(payload, dict) else {}
    model_cfg = config.get("model", config) if isinstance(config, dict) else {}
    model = build_model(dict(model_cfg))
    state = payload.get("model_state", payload.get("state_dict", payload))
    model.load_state_dict(state)

    stats = measure(model, args.height, args.width)
    stats["checkpoint"] = args.checkpoint
    stats["checkpoint_file_mib"] = round(
        Path(args.checkpoint).stat().st_size / (1024 * 1024),
        3,
    )
    target = Path(args.out_json)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"OK - params={stats['params_total']:,} "
        f"weights={stats['model_weights_mib']} MiB "
        f"checkpoint={stats['checkpoint_file_mib']} MiB "
        f"enc={stats['encode_gmacs']} GMACs dec={stats['decode_gmacs']} GMACs "
        f"-> {str(target).encode('ascii', 'backslashreplace').decode('ascii')}"
    )


if __name__ == "__main__":
    main()
