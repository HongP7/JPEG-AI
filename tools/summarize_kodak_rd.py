"""Aggregate the DIV2K-to-Kodak rate-distortion evaluation outputs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("test_evidence/stage_m6/kodak_rd.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("test_evidence/stage_m6"))
    args = parser.parse_args()
    frame = pd.read_csv(args.csv)
    required = {"exp_name", "bpp", "psnr", "ms_ssim"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Evaluation CSV is missing columns: {sorted(missing)}")

    codecs, settings, series = [], [], []
    lic_labels = {
        "div2k_lic_mse": "LIC λ=0.02 (5 ep)",
        "div2k_lic_mse_lam0_2": "LIC λ=0.2 (10 ep)",
    }
    for name in frame["exp_name"].astype(str):
        match = re.fullmatch(r"div2k_(jpeg|webp|avif)_q(\d+)", name)
        if match:
            codec, quality = match.group(1).upper(), int(match.group(2))
            codecs.append(codec)
            settings.append(f"q{quality}")
            series.append(codec)
        elif name in lic_labels:
            codecs.append("LIC")
            settings.append(name)
            series.append(lic_labels[name])
        else:
            raise ValueError(f"Unexpected experiment label in Kodak CSV: {name}")
    frame = frame.copy()
    frame["codec"] = codecs
    frame["setting"] = settings
    frame["series"] = series
    metrics = ["bpp", "psnr", "ms_ssim"]
    summary = (
        frame.groupby(["series", "codec", "setting"], as_index=False)[metrics]
        .mean()
        .sort_values(["codec", "setting"])
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out_dir / "kodak_means.csv", index=False, float_format="%.6f")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for metric, ylabel, filename in (
        ("psnr", "PSNR (dB)", "kodak_rd_curve_psnr.png"),
        ("ms_ssim", "MS-SSIM", "kodak_rd_curve_ms_ssim.png"),
    ):
        fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=160)
        for label, points in summary.groupby("series"):
            points = points.sort_values("bpp")
            ax.plot(points["bpp"], points[metric], marker="o", markersize=4,
                    linewidth=1.5, label=label)
        ax.set_xscale("log")
        ax.set_xlabel("Actual bitrate (bpp, log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"Kodak (24 images): rate–distortion")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(args.out_dir / filename, bbox_inches="tight")
        plt.close(fig)
    print(f"Wrote Kodak means and rate-distortion figures to {args.out_dir}")


if __name__ == "__main__":
    main()
