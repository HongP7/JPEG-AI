import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ms_ssim


class RateDistortionLoss(nn.Module):
    """
    Hàm mất mát Rate-Distortion thuần PyTorch:
        L = bpp_loss + lambda * distortion

    - bpp_loss: tổng (-log2(likelihood)) chia cho tổng số pixel (B * H * W)
      trên các biến ẩn (ví dụ 'y' và 'z').
    - distortion:
        + loss_type == "mse": MSE(x, x_hat) trên ảnh [0, 1]
          (thang lmbda tham khảo ~0.0016 đến 0.05)
        + loss_type == "msssim": 1 - MS_SSIM(x, x_hat) trên ảnh [0, 1]
          (thang lmbda tham khảo ~2.4 đến 25.0)
    """

    def __init__(
        self,
        loss_type: str = "mse",
        lmbda: float = 0.01,
        eps: float = 1e-9,
    ) -> None:
        super().__init__()
        loss_norm = str(loss_type).lower().strip()
        if loss_norm in {"mse", "l2"}:
            self.loss_type = "mse"
        elif loss_norm in {"msssim", "ms-ssim", "ms_ssim"}:
            self.loss_type = "msssim"
        else:
            raise ValueError(
                f"Unsupported loss_type '{loss_type}'. Expected 'mse' or 'msssim'."
            )
        self.lmbda = float(lmbda)
        self.eps = float(eps)
        if not math.isfinite(self.lmbda) or self.lmbda <= 0:
            raise ValueError(f"lmbda must be finite and positive, got {lmbda}")
        if not math.isfinite(self.eps) or self.eps <= 0:
            raise ValueError(f"eps must be finite and positive, got {eps}")

    def compute_bpp_loss(
        self,
        likelihoods: Dict[str, torch.Tensor],
        num_pixels: int,
    ) -> torch.Tensor:
        if not likelihoods:
            raise ValueError("likelihoods dictionary must not be empty.")
        if num_pixels <= 0:
            raise ValueError(f"num_pixels must be positive, got {num_pixels}")

        first_tensor = next(iter(likelihoods.values()))
        total_bits = torch.zeros((), device=first_tensor.device, dtype=torch.float32)
        for lk in likelihoods.values():
            if not torch.isfinite(lk).all():
                raise ValueError("likelihood tensors must contain only finite values.")
            probs = torch.clamp(lk.float(), min=self.eps, max=1.0)
            total_bits = total_bits + (-torch.log2(probs)).sum()
        return total_bits / float(num_pixels)

    def compute_distortion(self, x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        if x.shape != x_hat.shape:
            raise ValueError(
                f"Shape mismatch between x {tuple(x.shape)} and x_hat {tuple(x_hat.shape)}"
            )
        x_c = torch.clamp(x.float(), 0.0, 1.0)
        x_hat_c = torch.clamp(x_hat.float(), 0.0, 1.0)

        if self.loss_type == "mse":
            return F.mse_loss(x_hat_c, x_c, reduction="mean")

        _, _, h, w = x_c.shape
        min_side = min(h, w)
        if min_side >= 161:
            ssim_val = ms_ssim(x_hat_c, x_c, data_range=1.0, size_average=True)
        else:
            win_size = min(11, min_side if min_side % 2 == 1 else min_side - 1)
            win_size = max(3, win_size)
            ssim_val = ms_ssim(
                x_hat_c,
                x_c,
                data_range=1.0,
                size_average=True,
                win_size=win_size,
            )
        return 1.0 - ssim_val

    def forward(
        self,
        x: torch.Tensor,
        x_hat: torch.Tensor,
        likelihoods: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        b, _, h, w = x.shape
        num_pixels = b * h * w

        bpp_loss = self.compute_bpp_loss(likelihoods, num_pixels=num_pixels)
        distortion = self.compute_distortion(x, x_hat)
        total_loss = bpp_loss + self.lmbda * distortion

        return {
            "loss": total_loss,
            "bpp_loss": bpp_loss,
            "distortion": distortion,
        }
