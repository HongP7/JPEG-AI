import argparse
import csv
import io
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import yaml
from PIL import Image
from pytorch_msssim import ms_ssim, ssim

from src.datasets import EvalImageDataset


SUMMARY_COLUMNS = [
    "exp_name",
    "arch",
    "loss_type",
    "lambda_val",
    "bpp",
    "psnr",
    "ms_ssim",
    "enc_ms",
    "dec_ms",
]


def pad_to_multiple(x: torch.Tensor, multiple: int = 64) -> Tuple[torch.Tensor, int, int]:
    """Pad cạnh phải và cạnh dưới của tensor ảnh (B, C, H, W) về bội số của `multiple`."""
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor (B, C, H, W), got shape {tuple(x.shape)}")
    _, _, h, w = x.shape
    pad_h = (multiple - (h % multiple)) % multiple
    pad_w = (multiple - (w % multiple)) % multiple
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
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
    total_bits = 0.0
    for lk in likelihoods.values():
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


def _jpeg_roundtrip_tensor(img_chw: torch.Tensor, quality: int) -> Tuple[torch.Tensor, float, float, float]:
    """Mã hóa/giải mã ảnh RGB [0, 1] qua JPEG in-memory và trả về (x_hat_bchw, bpp, enc_ms, dec_ms)."""
    _, h, w = img_chw.shape
    pil_img = TF.to_pil_image(torch.clamp(img_chw.detach().cpu(), 0.0, 1.0))

    t0 = time.perf_counter()
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=int(quality))
    enc_ms = (time.perf_counter() - t0) * 1000.0

    raw_bytes = buf.getvalue()
    bpp = (len(raw_bytes) * 8.0) / float(max(1, h * w))

    t1 = time.perf_counter()
    with Image.open(io.BytesIO(raw_bytes)) as dec_img:
        dec_rgb = dec_img.convert("RGB")
        x_hat = TF.to_tensor(dec_rgb).unsqueeze(0)
    dec_ms = (time.perf_counter() - t1) * 1000.0

    return x_hat, float(bpp), float(enc_ms), float(dec_ms)


def _load_config(config_path: Optional[str]) -> Dict[str, Any]:
    if not config_path:
        return {}
    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: '{config_path}'")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def _append_summary_csv(rows: List[Dict[str, Any]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    file_exists = out_csv.exists() and out_csv.stat().st_size > 0
    with out_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        if not file_exists:
            writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in SUMMARY_COLUMNS})


def evaluate_dataset(
    data_dir: str = "data/kodak",
    out_csv: str = "runs/summary_metrics.csv",
    exp_name: Optional[str] = None,
    arch: str = "jpeg_baseline",
    loss_type: str = "jpeg_q75",
    lambda_val: str = "q75",
    baseline: str = "jpeg",
    quality: int = 75,
    checkpoint: Optional[str] = None,
    config_path: Optional[str] = None,
    multiple: int = 64,
) -> List[Dict[str, Any]]:
    cfg = _load_config(config_path)

    resolved_arch = arch if arch != "jpeg_baseline" else str(cfg.get("arch", "jpeg_baseline"))
    resolved_loss = loss_type if loss_type != "jpeg_q75" else str(
        cfg.get("loss", {}).get("type", f"jpeg_q{quality}") if isinstance(cfg.get("loss"), dict) else f"jpeg_q{quality}"
    )
    resolved_lambda = lambda_val if lambda_val != "q75" else str(
        cfg.get("loss", {}).get("lmbda", f"q{quality}") if isinstance(cfg.get("loss"), dict) else f"q{quality}"
    )
    resolved_exp_name = exp_name or str(cfg.get("exp_name", f"{resolved_arch}_{resolved_loss}_{resolved_lambda}"))

    dataset = EvalImageDataset(data_dir)
    rows: List[Dict[str, Any]] = []

    if checkpoint:
        ckpt_path = Path(checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Không tìm thấy checkpoint: '{checkpoint}'")
        try:
            from src.models import build_model
        except ImportError as exc:
            raise RuntimeError(
                "Chưa có src.models.build_model (Bước 3.2). Hãy dùng --baseline jpeg cho Bước 2.2 "
                "hoặc hoàn tất Bước 3.2 trước khi đánh giá --checkpoint."
            ) from exc

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=device)
        ckpt_cfg = ckpt.get('config', {}) if isinstance(ckpt, dict) else {}
        model_cfg = {**ckpt_cfg, **cfg} if isinstance(cfg, dict) else dict(ckpt_cfg)
        model_cfg['arch'] = resolved_arch
        model = build_model(model_cfg).to(device)
        ckpt = torch.load(ckpt_path, map_location=device)
        if isinstance(ckpt, dict):
            state = ckpt.get("model_state", ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)))
        else:
            state = ckpt
        model.load_state_dict(state)
        model.eval()

        with torch.no_grad():
            for idx in range(len(dataset)):
                img, fname, (orig_h, orig_w) = dataset[idx]
                x = img.unsqueeze(0).to(device)
                x_pad, h_pad, w_pad = pad_to_multiple(x, multiple=multiple)

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = model(x_pad)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                x_hat = unpad(out["x_hat"], h_pad, w_pad)
                bpp = compute_bpp_from_likelihoods(out["likelihoods"], num_pixels=orig_h * orig_w)
                psnr_val = compute_psnr(x, x_hat, max_val=1.0)
                msssim_val = compute_ms_ssim(x, x_hat, data_range=1.0)

                rows.append({
                    "exp_name": resolved_exp_name,
                    "arch": resolved_arch,
                    "loss_type": resolved_loss,
                    "lambda_val": resolved_lambda,
                    "bpp": round(bpp, 6),
                    "psnr": round(psnr_val, 4),
                    "ms_ssim": round(msssim_val, 6),
                    "enc_ms": round(elapsed_ms, 3),
                    "dec_ms": 0.0,
                })
    else:
        if baseline.lower() != "jpeg":
            raise ValueError(f"Unsupported baseline '{baseline}'. Use 'jpeg' or provide --checkpoint.")
        for idx in range(len(dataset)):
            img, fname, (orig_h, orig_w) = dataset[idx]
            x_hat, bpp, enc_ms, dec_ms = _jpeg_roundtrip_tensor(img, quality=quality)
            x_ref = img.unsqueeze(0)
            psnr_val = compute_psnr(x_ref, x_hat, max_val=1.0)
            msssim_val = compute_ms_ssim(x_ref, x_hat, data_range=1.0)

            rows.append({
                "exp_name": resolved_exp_name,
                "arch": resolved_arch,
                "loss_type": f"jpeg_q{quality}",
                "lambda_val": f"q{quality}",
                "bpp": round(bpp, 6),
                "psnr": round(psnr_val, 4),
                "ms_ssim": round(msssim_val, 6),
                "enc_ms": round(enc_ms, 3),
                "dec_ms": round(dec_ms, 3),
            })

    _append_summary_csv(rows, Path(out_csv))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá Rate-Distortion trên tập ảnh Kodak.")
    parser.add_argument("--config", type=str, default=None, help="Đường dẫn file cấu hình YAML (tùy chọn).")
    parser.add_argument("--checkpoint", type=str, default=None, help="Đường dẫn file checkpoint mô hình (.pt).")
    parser.add_argument("--arch", type=str, default="jpeg_baseline", help="Tên kiến trúc mô hình.")
    parser.add_argument("--loss_type", type=str, default="jpeg_q75", help="Loại hàm loss hoặc mốc baseline.")
    parser.add_argument("--lambda_val", type=str, default="q75", help="Giá trị lambda hoặc mốc chất lượng.")
    parser.add_argument("--exp_name", type=str, default=None, help="Tên thí nghiệm ghi vào CSV.")
    parser.add_argument("--baseline", type=str, default="jpeg", choices=["jpeg"], help="Baseline khi không dùng --checkpoint.")
    parser.add_argument("--quality", type=int, default=75, help="Chất lượng JPEG (1-95) khi dùng --baseline jpeg.")
    parser.add_argument("--data_dir", type=str, default="data/kodak", help="Thư mục ảnh đánh giá.")
    parser.add_argument("--out_csv", type=str, default="runs/summary_metrics.csv", help="File CSV tổng hợp kết quả.")
    parser.add_argument("--multiple", type=int, default=64, help="Bội số padding.")
    args = parser.parse_args()

    rows = evaluate_dataset(
        data_dir=args.data_dir,
        out_csv=args.out_csv,
        exp_name=args.exp_name,
        arch=args.arch,
        loss_type=args.loss_type,
        lambda_val=args.lambda_val,
        baseline=args.baseline,
        quality=args.quality,
        checkpoint=args.checkpoint,
        config_path=args.config,
        multiple=args.multiple,
    )
    mean_bpp = sum(r["bpp"] for r in rows) / max(1, len(rows))
    mean_psnr = sum(r["psnr"] for r in rows) / max(1, len(rows))
    mean_msssim = sum(r["ms_ssim"] for r in rows) / max(1, len(rows))
    print(
        f"OK - Evaluated {len(rows)} images -> {args.out_csv} | "
        f"Mean bpp={mean_bpp:.4f}, PSNR={mean_psnr:.2f} dB, MS-SSIM={mean_msssim:.4f}"
    )


if __name__ == "__main__":
    main()
