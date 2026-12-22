import argparse
import csv
import io
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from pytorch_msssim import ms_ssim, ssim

from src.config import load_config
from src.codec import HyperpriorCodec
from src.datasets import EvalImageDataset


SUMMARY_COLUMNS = [
    "exp_name",
    "arch",
    "loss_type",
    "lambda_val",
    "bpp",
    "rate_source",
    "estimated_bpp",
    "actual_bpp",
    "psnr",
    "ms_ssim",
    "inference_ms",
    "enc_ms",
    "dec_ms",
]


def pad_to_multiple(x: torch.Tensor, multiple: int = 64) -> Tuple[torch.Tensor, int, int]:
    """Pad cạnh phải và cạnh dưới của tensor ảnh (B, C, H, W) về bội số của `multiple`."""
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor (B, C, H, W), got shape {tuple(x.shape)}")
    if multiple < 1:
        raise ValueError(f"multiple must be positive, got {multiple}")
    _, _, h, w = x.shape
    pad_h = (multiple - (h % multiple)) % multiple
    pad_w = (multiple - (w % multiple)) % multiple
    if pad_h > 0 or pad_w > 0:
        mode = "reflect" if pad_h < h and pad_w < w else "replicate"
        x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
    return x, h, w


def unpad(x: torch.Tensor, orig_h: int, orig_w: int) -> torch.Tensor:
    """Cắt bỏ phần padding để khôi phục kích thước gốc (orig_h, orig_w)."""
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor (B, C, H, W), got shape {tuple(x.shape)}")
    return x[:, :, :orig_h, :orig_w]


def compute_bpp_from_likelihoods(
    likelihoods: Dict[str, torch.Tensor],
    num_pixels: int,
    eps: float = 1e-9,
) -> float:
    """
    Tính bpp ước lượng theo entropy từ likelihood của các biến ẩn đã lượng tử hóa
    (ví dụ y_hat và z_hat): tổng (-log2(p)) / (H * W).
    """
    if num_pixels <= 0:
        raise ValueError(f"num_pixels must be positive, got {num_pixels}")
    if not likelihoods:
        raise ValueError("likelihoods must not be empty.")
    total_bits = 0.0
    for lk in likelihoods.values():
        if not torch.isfinite(lk).all():
            raise ValueError("likelihood tensors must contain only finite values.")
        probs = torch.clamp(lk.detach().float(), min=eps, max=1.0)
        bits = -torch.log2(probs).sum()
        total_bits += float(bits.item())
    return float(total_bits / num_pixels)


def compute_psnr(x: torch.Tensor, x_hat: torch.Tensor, max_val: float = 1.0) -> float:
    """Tính PSNR (dB) đồng nhất trên hai tensor đã unpad chuẩn hóa về [0, max_val]."""
    x_c = torch.clamp(x.detach().float(), 0.0, max_val)
    x_hat_c = torch.clamp(x_hat.detach().float(), 0.0, max_val)
    mse = F.mse_loss(x_hat_c, x_c).item()
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * torch.log10(torch.tensor((max_val ** 2) / mse)).item())


def compute_ms_ssim(x: torch.Tensor, x_hat: torch.Tensor, data_range: float = 1.0) -> float:
    """Tính MS-SSIM đồng nhất trên hai tensor đã unpad chuẩn hóa về [0, data_range]."""
    x_c = torch.clamp(x.detach().float(), 0.0, data_range)
    x_hat_c = torch.clamp(x_hat.detach().float(), 0.0, data_range)
    _, _, h, w = x_c.shape
    min_side = min(h, w)
    if min_side >= 161:
        val = ms_ssim(x_c, x_hat_c, data_range=data_range, size_average=True)
    else:
        win_size = min(11, min_side if min_side % 2 == 1 else min_side - 1)
        win_size = max(3, win_size)
        val = ssim(x_c, x_hat_c, data_range=data_range, size_average=True, win_size=win_size)
    return float(val.item())


# Codec cổ điển chạy qua Pillow: cùng một khung đo (bpp thật từ số byte, PSNR/MS-SSIM).
PILLOW_CODECS = {"jpeg": "JPEG", "webp": "WEBP", "avif": "AVIF"}
JPEG_MAX_QUALITY = 95


def _pillow_roundtrip_tensor(
    img_chw: torch.Tensor, codec: str, quality: int
) -> Tuple[torch.Tensor, float, float, float]:
    """Mã hóa/giải mã ảnh RGB [0, 1] in-memory qua một codec Pillow.

    Trả về (x_hat_bchw, bpp, enc_ms, dec_ms). bpp tính từ số byte thật của file.
    """
    name = codec.lower()
    if name not in PILLOW_CODECS:
        raise ValueError(f"Unsupported codec '{codec}'. Chọn một trong {sorted(PILLOW_CODECS)}.")
    _, h, w = img_chw.shape
    pil_img = TF.to_pil_image(torch.clamp(img_chw.detach().cpu(), 0.0, 1.0))

    t0 = time.perf_counter()
    buf = io.BytesIO()
    pil_img.save(buf, format=PILLOW_CODECS[name], quality=int(quality))
    enc_ms = (time.perf_counter() - t0) * 1000.0

    raw_bytes = buf.getvalue()
    bpp = (len(raw_bytes) * 8.0) / float(max(1, h * w))

    t1 = time.perf_counter()
    with Image.open(io.BytesIO(raw_bytes)) as dec_img:
        dec_rgb = dec_img.convert("RGB")
        x_hat = TF.to_tensor(dec_rgb).unsqueeze(0)
    dec_ms = (time.perf_counter() - t1) * 1000.0

    return x_hat, float(bpp), float(enc_ms), float(dec_ms)


def _jpeg_roundtrip_tensor(img_chw: torch.Tensor, quality: int) -> Tuple[torch.Tensor, float, float, float]:
    """Giữ API cũ cho JPEG; codec khác dùng ``_pillow_roundtrip_tensor``."""
    return _pillow_roundtrip_tensor(img_chw, "jpeg", quality)


def _save_decoded_image(x_hat: torch.Tensor, stem: str, root: Optional[str], exp_name: str) -> None:
    """Lưu ảnh đã giải mã để đo metric ngữ nghĩa (rank-1/cosine) sau đó."""
    if not root:
        return
    target = Path(root) / exp_name
    target.mkdir(parents=True, exist_ok=True)
    image = TF.to_pil_image(torch.clamp(x_hat.detach().cpu().squeeze(0), 0.0, 1.0))
    image.save(target / f"{Path(stem).stem}.png")
    return None


def _load_config(config_path: Optional[str]) -> Dict[str, Any]:
    return load_config(config_path) if config_path else {}


def _append_summary_csv(rows: List[Dict[str, Any]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    file_exists = out_csv.exists() and out_csv.stat().st_size > 0
    if file_exists:
        with out_csv.open("r", newline="", encoding="utf-8") as existing_file:
            existing_columns = next(csv.reader(existing_file), [])
        if existing_columns != SUMMARY_COLUMNS:
            raise ValueError(
                f"Existing CSV schema in '{out_csv}' does not match this version. "
                "Choose a new --out_csv path instead of mixing result formats."
            )
    with out_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        if not file_exists:
            writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in SUMMARY_COLUMNS})


def _format_console_path(path: str) -> str:
    return path.encode("ascii", errors="backslashreplace").decode("ascii")


def evaluate_dataset(
    data_dir: str = "data/kodak",
    out_csv: str = "runs/summary_metrics_v2.csv",
    exp_name: Optional[str] = None,
    arch: str = "jpeg_baseline",
    loss_type: str = "jpeg_q75",
    lambda_val: str = "q75",
    baseline: str = "jpeg",
    quality: int = 75,
    checkpoint: Optional[str] = None,
    config_path: Optional[str] = None,
    multiple: int = 64,
    codec_mode: str = "estimated",
    save_decoded_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if codec_mode not in {"estimated", "bitstream"}:
        raise ValueError(f"Unsupported codec_mode '{codec_mode}'.")
    if codec_mode == "bitstream" and checkpoint is None:
        raise ValueError("codec_mode='bitstream' requires a learned model checkpoint.")
    cfg = _load_config(config_path)
    checkpoint_payload: Optional[Dict[str, Any]] = None
    checkpoint_config: Dict[str, Any] = {}
    if checkpoint is not None:
        ckpt_path = Path(checkpoint)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy checkpoint: '{checkpoint}'")
        loaded = torch.load(ckpt_path, map_location="cpu")
        if not isinstance(loaded, dict):
            raise ValueError("Checkpoint must contain a state dictionary and optional config.")
        checkpoint_payload = loaded
        checkpoint_config = loaded.get("config", {})
        if not isinstance(checkpoint_config, dict):
            checkpoint_config = {}

    if checkpoint is None:
        resolved_arch = f"{baseline.lower()}_baseline"
        resolved_loss = f"{baseline.lower()}_q{quality}"
        resolved_lambda = f"q{quality}"
    else:
        checkpoint_model_config = checkpoint_config.get("model", checkpoint_config)
        checkpoint_loss_config = checkpoint_config.get("loss", {})
        if not isinstance(checkpoint_model_config, dict):
            checkpoint_model_config = {}
        if not isinstance(checkpoint_loss_config, dict):
            checkpoint_loss_config = {}
        resolved_arch = arch if arch != "jpeg_baseline" else str(
            cfg.get("model", {}).get(
                "arch",
                checkpoint_model_config.get("arch", "scale_hyperprior"),
            )
        )
        resolved_loss = loss_type if loss_type != "jpeg_q75" else str(
            cfg.get("loss", {}).get(
                "type",
                checkpoint_config.get("loss_type", "mse"),
            )
        )
        resolved_lambda = lambda_val if lambda_val != "q75" else str(
            cfg.get("loss", {}).get(
                "lmbda",
                checkpoint_loss_config.get(
                    "lmbda",
                    checkpoint_config.get("lmbda", 0.01),
                ),
            )
        )
    resolved_exp_name = exp_name or str(
        cfg.get("train", {}).get("exp_name")
        or cfg.get("exp_name", f"{resolved_arch}_{resolved_loss}_{resolved_lambda}")
    )

    dataset = EvalImageDataset(data_dir)
    rows: List[Dict[str, Any]] = []

    if checkpoint:
        try:
            from src.models import build_model
        except ImportError as exc:
            raise RuntimeError(
                "Chưa có src.models.build_model (Bước 3.2). Hãy dùng --baseline jpeg cho Bước 2.2 "
                "hoặc hoàn tất Bước 3.2 trước khi đánh giá --checkpoint."
            ) from exc

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = checkpoint_payload
        ckpt_cfg = checkpoint_config
        model_cfg = {**ckpt_cfg, **cfg} if cfg else dict(ckpt_cfg)
        model_cfg['arch'] = resolved_arch
        model = build_model(model_cfg).to(device)
        if isinstance(ckpt, dict):
            state = ckpt.get("model_state", ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)))
        else:
            state = ckpt
        model.load_state_dict(state)
        model.eval()
        codec = HyperpriorCodec(model, pad_multiple=multiple) if codec_mode == "bitstream" else None

        with torch.no_grad():
            for idx in range(len(dataset)):
                img, fname, (orig_h, orig_w) = dataset[idx]
                x = img.unsqueeze(0).to(device)
                x_pad, h_pad, w_pad = pad_to_multiple(x, multiple=multiple)

                if codec is None:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    out = model(x_pad)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    x_hat = unpad(out["x_hat"], h_pad, w_pad)
                    estimated_bpp = compute_bpp_from_likelihoods(
                        out["likelihoods"], num_pixels=orig_h * orig_w
                    )
                    actual_bpp = ""
                    primary_bpp = estimated_bpp
                    rate_source = "estimated_entropy"
                    enc_ms = ""
                    dec_ms = ""
                else:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    bitstream, estimated_bpp = codec.encode_with_estimated_bpp(x)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    enc_ms = (time.perf_counter() - t0) * 1000.0
                    t1 = time.perf_counter()
                    x_hat = codec.decode(bitstream)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    dec_ms = (time.perf_counter() - t1) * 1000.0
                    actual_bpp = len(bitstream) * 8.0 / float(orig_h * orig_w)
                    primary_bpp = actual_bpp
                    rate_source = "actual_entropy_bitstream"
                    elapsed_ms = ""

                _save_decoded_image(x_hat, fname, save_decoded_dir, resolved_exp_name)
                psnr_val = compute_psnr(x, x_hat, max_val=1.0)
                msssim_val = compute_ms_ssim(x, x_hat, data_range=1.0)

                rows.append({
                    "exp_name": resolved_exp_name,
                    "arch": resolved_arch,
                    "loss_type": resolved_loss,
                    "lambda_val": resolved_lambda,
                    "bpp": round(primary_bpp, 6),
                    "rate_source": rate_source,
                    "estimated_bpp": round(estimated_bpp, 6),
                    "actual_bpp": round(actual_bpp, 6) if actual_bpp != "" else "",
                    "psnr": round(psnr_val, 4),
                    "ms_ssim": round(msssim_val, 6),
                    "inference_ms": round(elapsed_ms, 3) if elapsed_ms != "" else "",
                    "enc_ms": round(enc_ms, 3) if enc_ms != "" else "",
                    "dec_ms": round(dec_ms, 3) if dec_ms != "" else "",
                })
    else:
        codec_name = baseline.lower()
        if codec_name not in PILLOW_CODECS:
            raise ValueError(
                f"Unsupported baseline '{baseline}'. Use one of {sorted(PILLOW_CODECS)} "
                "or provide --checkpoint."
            )
        for idx in range(len(dataset)):
            img, fname, (orig_h, orig_w) = dataset[idx]
            x_hat, bpp, enc_ms, dec_ms = _pillow_roundtrip_tensor(img, codec_name, quality=quality)
            x_ref = img.unsqueeze(0)
            _save_decoded_image(x_hat, fname, save_decoded_dir, resolved_exp_name)
            psnr_val = compute_psnr(x_ref, x_hat, max_val=1.0)
            msssim_val = compute_ms_ssim(x_ref, x_hat, data_range=1.0)

            rows.append({
                "exp_name": resolved_exp_name,
                "arch": resolved_arch,
                "loss_type": f"{codec_name}_q{quality}",
                "lambda_val": f"q{quality}",
                "bpp": round(bpp, 6),
                "rate_source": f"actual_{codec_name}_bytes",
                "estimated_bpp": "",
                "actual_bpp": round(bpp, 6),
                "psnr": round(psnr_val, 4),
                "ms_ssim": round(msssim_val, 6),
                "inference_ms": "",
                "enc_ms": round(enc_ms, 3),
                "dec_ms": round(dec_ms, 3),
            })

    _append_summary_csv(rows, Path(out_csv))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Rate-Distortion metrics on an image dataset.")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML configuration file.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Learned model checkpoint (.pt).")
    parser.add_argument(
        "--codec-mode",
        choices=["estimated", "bitstream"],
        default="estimated",
        help="Estimate entropy rate or encode/decode an actual entropy-coded bitstream.",
    )
    parser.add_argument("--arch", type=str, default="jpeg_baseline", help="Model architecture.")
    parser.add_argument("--loss_type", type=str, default="jpeg_q75", help="Loss label or baseline label.")
    parser.add_argument("--lambda_val", type=str, default="q75", help="Lambda value or JPEG quality label.")
    parser.add_argument("--exp_name", type=str, default=None, help="Experiment name stored in the CSV.")
    parser.add_argument(
        "--baseline",
        type=str,
        default="jpeg",
        choices=sorted(PILLOW_CODECS),
        help="Codec cổ điển dùng khi không có --checkpoint.",
    )
    parser.add_argument(
        "--quality", type=int, default=75, help="Chất lượng codec cổ điển (JPEG: 1-95; WebP/AVIF: 1-100)."
    )
    parser.add_argument(
        "--save-decoded-dir",
        type=str,
        default=None,
        help="Lưu ảnh đã giải mã (mỗi exp_name một thư mục) để đo rank-1/cosine.",
    )
    parser.add_argument(
        "--qualities",
        type=int,
        nargs="+",
        default=None,
        help="Evaluate a JPEG quality sweep, e.g. --qualities 30 50 70 85.",
    )
    parser.add_argument(
        "--eval-dir",
        "--data_dir",
        dest="data_dir",
        type=str,
        default="data/kodak",
        help="Evaluation image directory (Kodak, hoặc thư mục ảnh mặt đã align).",
    )
    parser.add_argument("--out_csv", type=str, default="runs/summary_metrics_v2.csv", help="Output summary CSV.")
    parser.add_argument("--multiple", type=int, default=64, help="Image padding multiple.")
    args = parser.parse_args()

    qualities = args.qualities or [args.quality]
    max_quality = JPEG_MAX_QUALITY if args.baseline == "jpeg" else 100
    if any(quality < 1 or quality > max_quality for quality in qualities):
        parser.error(
            f"{args.baseline} quality values must be between 1 and {max_quality}."
        )
    if args.checkpoint and args.qualities:
        parser.error("--qualities is only valid for the JPEG baseline.")
    if args.codec_mode == "bitstream" and not args.checkpoint:
        parser.error("--codec-mode bitstream requires --checkpoint.")
    rows = []
    for quality in qualities:
        sweep_name = args.exp_name
        if sweep_name and len(qualities) > 1:
            sweep_name = f"{sweep_name}_q{quality}"
        rows.extend(
            evaluate_dataset(
                data_dir=args.data_dir,
                out_csv=args.out_csv,
                exp_name=sweep_name,
                arch=args.arch,
                loss_type=args.loss_type,
                lambda_val=args.lambda_val,
                baseline=args.baseline,
                quality=quality,
                checkpoint=args.checkpoint,
                config_path=args.config,
                multiple=args.multiple,
                codec_mode=args.codec_mode,
                save_decoded_dir=args.save_decoded_dir,
            )
        )
    mean_bpp = sum(r["bpp"] for r in rows) / max(1, len(rows))
    mean_psnr = sum(r["psnr"] for r in rows) / max(1, len(rows))
    mean_msssim = sum(r["ms_ssim"] for r in rows) / max(1, len(rows))
    display_path = _format_console_path(str(args.out_csv))
    print(
        f"OK - Evaluated {len(rows)} images -> {display_path} | "
        f"Mean bpp={mean_bpp:.4f}, PSNR={mean_psnr:.2f} dB, MS-SSIM={mean_msssim:.4f}"
    )


if __name__ == "__main__":
    main()
