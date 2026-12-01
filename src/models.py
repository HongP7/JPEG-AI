import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def quantize_ste(x: torch.Tensor, training: bool) -> torch.Tensor:
    """
    Lượng tử hóa trong nén ảnh học sâu:
    - training=True: cộng nhiễu đều U(-0.5, 0.5) để xấp xỉ khả vi.
    - training=False: dùng torch.round với Straight-Through Estimator (STE).
    """
    if training:
        noise = torch.empty_like(x).uniform_(-0.5, 0.5)
        return x + noise
    rounded = torch.round(x)
    return x + (rounded - x).detach()


def gaussian_likelihood(
    x_hat: torch.Tensor,
    mean: torch.Tensor,
    scale: torch.Tensor,
    min_prob: float = 1e-6,
) -> torch.Tensor:
    """
    Ước lượng xác suất (likelihood) của biến ẩn đã lượng tử hóa quanh `x_hat`
    theo phân phối Gaussian N(mean, scale^2) trên bin độ rộng 1:
        p(x_hat) = Phi((x_hat + 0.5 - mean) / scale) - Phi((x_hat - 0.5 - mean) / scale)
    """
    safe_scale = torch.clamp(scale, min=1e-4, max=1e3)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    upper = 0.5 * (1.0 + torch.erf(((x_hat + 0.5 - mean) / safe_scale) * inv_sqrt2))
    lower = 0.5 * (1.0 + torch.erf(((x_hat - 0.5 - mean) / safe_scale) * inv_sqrt2))
    return torch.clamp(upper - lower, min=min_prob, max=1.0)


class FactorizedPrior(nn.Module):
    """Mô hình prior đơn giản cho latent hyperprior z (Gaussian không điều kiện có scale học được)."""

    def __init__(self, channels: int, init_scale: float = 1.5, min_prob: float = 1e-6) -> None:
        super().__init__()
        init_log_scale = math.log(max(1e-3, float(init_scale)))
        self.log_scale = nn.Parameter(torch.full((1, channels, 1, 1), init_log_scale))
        self.min_prob = float(min_prob)

    def scale(self) -> torch.Tensor:
        return torch.exp(torch.clamp(self.log_scale, min=-4.0, max=4.0))

    def forward(self, z_hat: torch.Tensor) -> torch.Tensor:
        scale = self.scale()
        return gaussian_likelihood(
            z_hat, mean=torch.zeros_like(z_hat), scale=scale, min_prob=self.min_prob
        )


class ResidualBlock(nn.Module):
    """Khối residual nhẹ cho nhánh biến đổi hoặc hyperprior."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.conv1(x))
        out = self.conv2(out)
        return self.act(x + out)


class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation (SE) nhẹ để nhấn mạnh kênh đặc trưng quan trọng."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.silu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


class AnalysisTransform(nn.Module):
    """Encoder g_a: giảm mẫu không gian 16x (4 tầng conv stride=2)."""

    def __init__(
        self,
        in_ch: int = 3,
        num_features: int = 64,
        latent_ch: int = 64,
        use_residual: bool = False,
    ) -> None:
        super().__init__()
        b1 = ResidualBlock(num_features) if use_residual else nn.Identity()
        b2 = (
            nn.Sequential(ResidualBlock(num_features), ChannelAttention(num_features))
            if use_residual
            else nn.Identity()
        )
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, num_features, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.2, inplace=True),
            b1,
            nn.Conv2d(num_features, num_features, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.2, inplace=True),
            b2,
            nn.Conv2d(num_features, num_features, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(num_features, latent_ch, kernel_size=5, stride=2, padding=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SynthesisTransform(nn.Module):
    """Decoder g_s: tăng mẫu không gian 16x (4 tầng conv_transpose stride=2)."""

    def __init__(
        self,
        out_ch: int = 3,
        num_features: int = 64,
        latent_ch: int = 64,
        use_residual: bool = False,
    ) -> None:
        super().__init__()
        b1 = (
            nn.Sequential(ResidualBlock(num_features), ChannelAttention(num_features))
            if use_residual
            else nn.Identity()
        )
        b2 = ResidualBlock(num_features) if use_residual else nn.Identity()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_ch, num_features, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            b1,
            nn.ConvTranspose2d(num_features, num_features, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            b2,
            nn.ConvTranspose2d(num_features, num_features, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(num_features, out_ch, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.Sigmoid(),
        )

    def forward(self, y_hat: torch.Tensor) -> torch.Tensor:
        return self.net(y_hat)


class HyperAnalysisTransform(nn.Module):
    """Hyper-encoder h_a: trích xuất hyperprior z từ latent y."""

    def __init__(
        self,
        latent_ch: int = 64,
        hyper_ch: int = 48,
        use_residual: bool = False,
    ) -> None:
        super().__init__()
        res = ResidualBlock(hyper_ch) if use_residual else nn.Identity()
        self.net = nn.Sequential(
            nn.Conv2d(latent_ch, hyper_ch, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            res,
            nn.Conv2d(hyper_ch, hyper_ch, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hyper_ch, hyper_ch, kernel_size=5, stride=2, padding=2),
        )

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        return self.net(y)


class HyperSynthesisTransform(nn.Module):
    """Hyper-decoder h_s: dự đoán tham số phân phối (scale hoặc mean + scale) cho y từ z_hat."""

    def __init__(
        self,
        hyper_ch: int = 48,
        out_ch: int = 64,
        use_residual: bool = False,
    ) -> None:
        super().__init__()
        res = ResidualBlock(out_ch) if use_residual else nn.Identity()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(hyper_ch, hyper_ch, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(hyper_ch, out_ch, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            res,
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, z_hat: torch.Tensor) -> torch.Tensor:
        return self.net(z_hat)


class HyperpriorAutoencoder(nn.Module):
    """
    Mô hình Autoencoder + Hyperprior thuần PyTorch với các biến thể:
    - 'scale_hyperprior': dự đoán scale cho y.
    - 'mean_scale_hyperprior': dự đoán cả mean và scale cho y.
    - 'residual_hyperprior': thêm khối residual + attention vào nhánh biến đổi/hyperprior và dự đoán scale cho y.
    """

    def __init__(
        self,
        variant: str = "scale_hyperprior",
        num_features: int = 64,
        latent_ch: int = 64,
        hyper_ch: int = 48,
    ) -> None:
        super().__init__()
        v = str(variant).lower().strip()
        if v not in {"scale_hyperprior", "mean_scale_hyperprior", "residual_hyperprior"}:
            raise ValueError(
                f"Unsupported hyperprior variant '{variant}'. "
                "Choose 'scale_hyperprior', 'mean_scale_hyperprior', or 'residual_hyperprior'."
            )
        self.variant = v
        self.latent_ch = int(latent_ch)
        self.hyper_ch = int(hyper_ch)

        use_res = self.variant == "residual_hyperprior"
        self.g_a = AnalysisTransform(
            in_ch=3, num_features=num_features, latent_ch=latent_ch, use_residual=use_res
        )
        self.g_s = SynthesisTransform(
            out_ch=3, num_features=num_features, latent_ch=latent_ch, use_residual=use_res
        )
        self.h_a = HyperAnalysisTransform(
            latent_ch=latent_ch, hyper_ch=hyper_ch, use_residual=use_res
        )

        hs_out_ch = latent_ch * 2 if self.variant == "mean_scale_hyperprior" else latent_ch
        self.h_s = HyperSynthesisTransform(
            hyper_ch=hyper_ch, out_ch=hs_out_ch, use_residual=use_res
        )
        self.z_prior = FactorizedPrior(channels=hyper_ch)

    def entropy_parameters(self, z_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hyper_params = self.h_s(z_hat)
        if self.variant == "mean_scale_hyperprior":
            mean_y, raw_scale_y = torch.chunk(hyper_params, chunks=2, dim=1)
        else:
            mean_y = torch.zeros(
                z_hat.shape[0],
                self.latent_ch,
                z_hat.shape[2] * 4,
                z_hat.shape[3] * 4,
                device=z_hat.device,
                dtype=z_hat.dtype,
            )
            raw_scale_y = hyper_params
        scale_y = F.softplus(raw_scale_y) + 0.1
        return mean_y, scale_y

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        y = self.g_a(x)
        z = self.h_a(y)

        z_hat = quantize_ste(z, training=self.training)
        mean_y, scale_y = self.entropy_parameters(z_hat)
        y_centered_hat = quantize_ste(y - mean_y, training=self.training)
        y_hat = y_centered_hat + mean_y
        x_hat = self.g_s(y_hat)

        lk_y = gaussian_likelihood(
            y_centered_hat,
            mean=torch.zeros_like(y_centered_hat),
            scale=scale_y,
        )
        lk_z = self.z_prior(z_hat)

        return {
            "x_hat": x_hat,
            "likelihoods": {
                "y": lk_y,
                "z": lk_z,
            },
            "y_hat": y_hat,
            "y_symbols": y_centered_hat,
            "z_hat": z_hat,
        }


def build_model(cfg: Optional[Dict[str, Any]] = None) -> nn.Module:
    """Khởi tạo mô hình Hyperprior từ dictionary cấu hình `cfg`."""
    cfg = cfg or {}
    model_cfg = cfg.get("model", cfg) if isinstance(cfg.get("model"), dict) else cfg
    arch = str(model_cfg.get("arch", cfg.get("arch", "scale_hyperprior"))).lower().strip()
    num_features = int(model_cfg.get("num_features", 64))
    latent_ch = int(model_cfg.get("latent_channels", model_cfg.get("latent_ch", 64)))
    hyper_ch = int(model_cfg.get("hyper_channels", model_cfg.get("hyper_ch", 48)))

    if arch in {"scale_hyperprior", "custom_hyperprior", "hyperprior"}:
        variant = "scale_hyperprior"
    elif arch in {"mean_scale_hyperprior", "mbt2018_mean", "custom_hyperprior_mean"}:
        variant = "mean_scale_hyperprior"
    elif arch in {"residual_hyperprior", "res_hyperprior", "attention_hyperprior"}:
        variant = "residual_hyperprior"
    else:
        raise ValueError(f"Unsupported arch '{arch}' in build_model.")

    return HyperpriorAutoencoder(
        variant=variant,
        num_features=num_features,
        latent_ch=latent_ch,
        hyper_ch=hyper_ch,
    )
