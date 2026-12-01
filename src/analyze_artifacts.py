import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.datasets import EvalImageDataset
from src.eval_rd import compute_bpp_from_likelihoods
from src.models import build_model


def pad_to_multiple(x: torch.Tensor, multiple: int = 64) -> Tuple[torch.Tensor, Tuple[int, int]]:
    _, _, h, w = x.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    return x, (h, w)


def unpad(x: torch.Tensor, orig_hw: Tuple[int, int]) -> torch.Tensor:
    h, w = orig_hw
    return x[..., :h, :w]


def extract_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for k in ("model_state", "model_state_dict", "state_dict", "model"):
            if k in ckpt and isinstance(ckpt[k], dict):
                return ckpt[k]
    if isinstance(ckpt, dict):
        return ckpt
    raise ValueError("Unsupported checkpoint format.")


@torch.no_grad()
def run_model_on_image(
    img: torch.Tensor,
    ckpt_path: Path,
    arch: str,
    device: torch.device,
    multiple: int = 64,
) -> Tuple[np.ndarray, Optional[float]]:
    ckpt = torch.load(ckpt_path, map_location=device)
    ckpt_cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    model_cfg = dict(ckpt_cfg) if isinstance(ckpt_cfg, dict) else {}
    model_cfg["arch"] = arch or model_cfg.get("arch") or "scale_hyperprior"

    model = build_model(model_cfg).to(device)
    model.load_state_dict(extract_state_dict(ckpt))
    model.eval()

    x = img.unsqueeze(0).to(device)
    x_pad, orig_hw = pad_to_multiple(x, multiple=multiple)
    out = model(x_pad)

    if isinstance(out, dict):
        x_hat = out.get("x_hat", out.get("recon", out.get("reconstructed")))
        bpp_val = out.get("bpp", None)
        if isinstance(out.get("likelihoods"), dict):
            _, _, original_h, original_w = x.shape
            bpp_out = compute_bpp_from_likelihoods(
                out["likelihoods"],
                num_pixels=original_h * original_w,
            )
        elif bpp_val is not None and torch.is_tensor(bpp_val):
            bpp_out: Optional[float] = float(bpp_val.mean().item())
        elif isinstance(bpp_val, (int, float)):
            bpp_out = float(bpp_val)
        else:
            bpp_out = None
    elif isinstance(out, (tuple, list)):
        x_hat = out[0]
        bpp_out = float(out[1].mean().item()) if len(out) > 1 and torch.is_tensor(out[1]) else None
    else:
        x_hat = out
        bpp_out = None

    if x_hat is None:
        raise RuntimeError(f"Model output for {ckpt_path} did not contain reconstructed tensor.")

    x_hat = unpad(x_hat, orig_hw).clamp(0.0, 1.0).squeeze(0).detach().cpu()
    return x_hat.permute(1, 2, 0).numpy(), bpp_out


def compute_patch_psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def classify_patch_artifact(
    orig_patch: np.ndarray,
    recon_patch: np.ndarray,
    err_patch: np.ndarray,
) -> str:
    """
    Ph?n lo?i ??nh t?nh heuristic c?c v?ng l?i:
    - color_shift: sai l?ch s?c ??/m?u s?c ??ng k? gi?a 2 k?nh m?u so v?i sai s? ?? s?ng
    - edge_blur_or_ringing: v?ng c? gradient bi?n l?n tr?n ?nh g?c k?m sai s? cao quanh bi?n
    - texture_smoothing: v?ng k?t c?u/chi ti?t m?n nh?ng ?nh t?i t?o m?t ph??ng sai t?n s? cao
    """
    # Sai l?ch k?nh m?u (so s?nh ?? l?ch trung b?nh t?ng k?nh R, G, B)
    ch_diff = np.abs(orig_patch - recon_patch)
    ch_mean = ch_diff.mean(axis=(0, 1))
    color_spread = float(np.max(ch_mean) - np.min(ch_mean))

    # Gradient ?? s?ng tr?n ?nh g?c (x?p x? bi?n/c?nh)
    gray_orig = 0.299 * orig_patch[..., 0] + 0.587 * orig_patch[..., 1] + 0.114 * orig_patch[..., 2]
    gray_recon = 0.299 * recon_patch[..., 0] + 0.587 * recon_patch[..., 1] + 0.114 * recon_patch[..., 2]

    gx_o = np.abs(np.diff(gray_orig, axis=1, prepend=gray_orig[:, :1]))
    gy_o = np.abs(np.diff(gray_orig, axis=0, prepend=gray_orig[:1, :]))
    edge_strength = float(np.mean(np.sqrt(gx_o**2 + gy_o**2)))

    # ?? l?m m??t / m?t chi ti?t t?n s? cao (Laplacian ??n gi?n)
    lap_o = np.abs(
        -4.0 * gray_orig
        + np.roll(gray_orig, 1, axis=0)
        + np.roll(gray_orig, -1, axis=0)
        + np.roll(gray_orig, 1, axis=1)
        + np.roll(gray_orig, -1, axis=1)
    )
    lap_r = np.abs(
        -4.0 * gray_recon
        + np.roll(gray_recon, 1, axis=0)
        + np.roll(gray_recon, -1, axis=0)
        + np.roll(gray_recon, 1, axis=1)
        + np.roll(gray_recon, -1, axis=1)
    )
    hf_loss = float(np.mean(lap_o) - np.mean(lap_r))
    mean_err = float(np.mean(err_patch))

    if color_spread > 0.015 and color_spread > 0.4 * mean_err:
        return "color_shift (sai lech mau sac)"
    if edge_strength > 0.045:
        return "edge_blur_ringing (nhoe/rang cua bien)"
    if hf_loss > 0.015:
        return "texture_smoothing (lam mo ket cau min)"
    return "mixed_low_bitrate (tong hop bitrate thap)"


def select_top_k_patches(
    err_map: np.ndarray,
    patch_size: int,
    top_k: int,
) -> List[Tuple[int, int, float]]:
    if patch_size < 1:
        raise ValueError("patch_size must be positive.")
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    if err_map.ndim != 2 or err_map.size == 0:
        raise ValueError("err_map must be a non-empty 2D array.")
    h, w = err_map.shape
    ps = min(patch_size, h, w)
    t = torch.from_numpy(err_map).float().unsqueeze(0).unsqueeze(0)
    pooled = F.avg_pool2d(t, kernel_size=ps, stride=1).squeeze(0).squeeze(0).numpy()

    ph, pw = pooled.shape
    flat_order = np.argsort(pooled.ravel())[::-1]

    selected: List[Tuple[int, int, float]] = []
    for idx in flat_order:
        y0 = int(idx // pw)
        x0 = int(idx % pw)
        score = float(pooled[y0, x0])
        overlaps = False
        for sy, sx, _ in selected:
            if not (y0 >= sy + ps or sy >= y0 + ps or x0 >= sx + ps or sx >= x0 + ps):
                overlaps = True
                break
        if not overlaps:
            selected.append((y0, x0, score))
            if len(selected) >= top_k:
                break
    return selected


def save_full_triptych(
    stem: str,
    orig: np.ndarray,
    mse_img: np.ndarray,
    msssim_img: np.ndarray,
    err_mse: np.ndarray,
    err_msssim: np.ndarray,
    out_dir: Path,
    mse_label: str,
    msssim_label: str,
) -> None:
    # B?n ?? l?i k?t h?p hi?n th? (?u ti?n sai s? c?a MSE + tham chi?u MS-SSIM)
    combined_err = 0.5 * (err_mse + err_msssim)
    vmax = max(float(np.percentile(combined_err, 99)), 1e-4)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6))
    panels = [
        (orig, "Origin", None),
        (mse_img, f"MSE ({mse_label})", None),
        (msssim_img, f"MS-SSIM ({msssim_label})", None),
        (combined_err, "Error Map |x - x_hat|", vmax),
    ]
    for ax, (img_arr, title, vm) in zip(axes, panels):
        if vm is None:
            ax.imshow(np.clip(img_arr, 0.0, 1.0))
        else:
            im = ax.imshow(img_arr, cmap="inferno", vmin=0.0, vmax=vm)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_dir / f"{stem}_grid_origin_mse_msssim_err.png", dpi=150)
    plt.close(fig)


def save_top_k_patch_crops(
    stem: str,
    orig: np.ndarray,
    mse_img: np.ndarray,
    msssim_img: np.ndarray,
    err_mse: np.ndarray,
    err_msssim: np.ndarray,
    patch_size: int,
    top_k: int,
    out_dir: Path,
    mse_label: str,
    msssim_label: str,
) -> List[str]:
    h, w, _ = orig.shape
    ps = min(patch_size, h, w)
    combined_err = 0.5 * (err_mse + err_msssim)
    top_boxes = select_top_k_patches(combined_err, patch_size=ps, top_k=top_k)

    notes: List[str] = []
    for rank, (y0, x0, score) in enumerate(top_boxes, start=1):
        y1, x1 = y0 + ps, x0 + ps
        o_p = orig[y0:y1, x0:x1]
        m_p = mse_img[y0:y1, x0:x1]
        s_p = msssim_img[y0:y1, x0:x1]
        e_p = combined_err[y0:y1, x0:x1]

        art_type = classify_patch_artifact(o_p, m_p, e_p)
        psnr_m = compute_patch_psnr(o_p, m_p)
        psnr_s = compute_patch_psnr(o_p, s_p)
        vmax = max(float(np.max(e_p)), 1e-4)

        fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
        crop_panels = [
            (o_p, f"Origin [{x0}:{x1}, {y0}:{y1}]", None),
            (m_p, f"{mse_label} (PSNR {psnr_m:.1f}dB)", None),
            (s_p, f"{msssim_label} (PSNR {psnr_s:.1f}dB)", None),
            (e_p, f"Err Mean={score:.4f}", vmax),
        ]
        for ax, (arr, title, vm) in zip(axes, crop_panels):
            if vm is None:
                ax.imshow(np.clip(arr, 0.0, 1.0))
            else:
                im = ax.imshow(arr, cmap="inferno", vmin=0.0, vmax=vm)
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            ax.set_title(title, fontsize=9)
            ax.axis("off")

        fig.suptitle(f"{stem} | Top-{rank} Patch | {art_type}", fontsize=10, fontweight="bold")
        plt.tight_layout()
        crop_name = f"{stem}_top{rank}_y{y0}_x{x0}.png"
        plt.savefig(out_dir / crop_name, dpi=150)
        plt.close(fig)
        notes.append(f"{crop_name}: mean_err={score:.4f}, PSNR_MSE={psnr_m:.2f}dB, PSNR_MSSSIM={psnr_s:.2f}dB -> {art_type}")

    return notes


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze reconstruction quality and artifacts (Step 5.1)")
    parser.add_argument("--data-dir", type=str, default="data/kodak")
    parser.add_argument("--mse-ckpt", type=str, required=True)
    parser.add_argument("--mse-arch", type=str, default="scale_hyperprior")
    parser.add_argument("--mse-label", type=str, default="MSE")
    parser.add_argument("--msssim-ckpt", type=str, required=True)
    parser.add_argument("--msssim-arch", type=str, default="scale_hyperprior")
    parser.add_argument("--msssim-label", type=str, default="MS-SSIM")
    parser.add_argument("--num-images", type=int, default=3)
    parser.add_argument("--images", type=str, nargs="*", default=None, help="Optional specific filenames e.g. kodim01.png")
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--multiple", type=int, default=64)
    parser.add_argument("--out-dir", type=str, default="runs/artifacts_analysis")
    args = parser.parse_args()
    if args.patch_size < 1 or args.top_k < 1:
        parser.error("--patch-size and --top-k must be positive.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mse_ckpt_path = Path(args.mse_ckpt)
    msssim_ckpt_path = Path(args.msssim_ckpt)
    if not mse_ckpt_path.is_file():
        raise FileNotFoundError(f"Missing MSE checkpoint: {mse_ckpt_path}")
    if not msssim_ckpt_path.is_file():
        raise FileNotFoundError(f"Missing MS-SSIM checkpoint: {msssim_ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = EvalImageDataset(args.data_dir)

    target_names = set(args.images) if args.images else None
    indices: List[int] = []
    for i in range(len(dataset)):
        _, fname, _ = dataset[i]
        if target_names is not None:
            if fname in target_names or Path(fname).name in target_names:
                indices.append(i)
        else:
            indices.append(i)
            if len(indices) >= args.num_images:
                break

    if not indices:
        raise FileNotFoundError("No matching evaluation images found.")

    report_lines: List[str] = []
    for idx in indices:
        img, fname, _ = dataset[idx]
        stem = Path(fname).stem
        orig_np = img.permute(1, 2, 0).numpy()

        mse_np, bpp_m = run_model_on_image(img, mse_ckpt_path, args.mse_arch, device, multiple=args.multiple)
        msssim_np, bpp_s = run_model_on_image(img, msssim_ckpt_path, args.msssim_arch, device, multiple=args.multiple)

        err_mse = np.mean(np.abs(orig_np - mse_np), axis=2)
        err_msssim = np.mean(np.abs(orig_np - msssim_np), axis=2)

        save_full_triptych(
            stem=stem,
            orig=orig_np,
            mse_img=mse_np,
            msssim_img=msssim_np,
            err_mse=err_mse,
            err_msssim=err_msssim,
            out_dir=out_dir,
            mse_label=args.mse_label,
            msssim_label=args.msssim_label,
        )
        patch_notes = save_top_k_patch_crops(
            stem=stem,
            orig=orig_np,
            mse_img=mse_np,
            msssim_img=msssim_np,
            err_mse=err_mse,
            err_msssim=err_msssim,
            patch_size=args.patch_size,
            top_k=args.top_k,
            out_dir=out_dir,
            mse_label=args.mse_label,
            msssim_label=args.msssim_label,
        )

        header = (
            f"[{fname}] estimated_bpp_mse={bpp_m} | estimated_bpp_msssim={bpp_s} | "
            f"mean_err_mse={err_mse.mean():.4f} | mean_err_msssim={err_msssim.mean():.4f}"
        )
        print(header)
        report_lines.append(header)
        for pn in patch_notes:
            print("  -", pn)
            report_lines.append("  - " + pn)

    summary_txt = out_dir / "artifact_analysis_report.txt"
    summary_txt.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Saved artifact analysis outputs to {out_dir}")


if __name__ == "__main__":
    main()
