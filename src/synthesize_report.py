import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


METRIC_COLUMNS = [
    "bpp",
    "estimated_bpp",
    "actual_bpp",
    "psnr",
    "ms_ssim",
    "inference_ms",
    "enc_ms",
    "dec_ms",
]
GROUP_COLUMNS = [
    "exp_name",
    "arch",
    "loss_type",
    "lambda_val",
    "rate_source",
]
BD_COLUMNS = [
    "anchor_arch",
    "arch",
    "exp_name",
    "rate_source",
    "metric",
    "bd_rate_percent",
    "anchor_points",
    "test_points",
    "note",
]
MIN_BD_POINTS = 4
DEFAULT_ANCHOR_ARCH = "jpeg_baseline"


def df_to_markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_Không có dữ liệu đánh giá._"
    columns = [str(column) for column in df.columns]
    rows = []
    for _, row in df.iterrows():
        cells = []
        for column in df.columns:
            value = row[column]
            if pd.isna(value):
                cells.append("")
            elif isinstance(value, float):
                cells.append(f"{value:.4f}")
            else:
                cells.append(str(value))
        rows.append(cells)
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header, separator] + body)


def load_summary(summary_csv: Path) -> pd.DataFrame:
    if not summary_csv.is_file():
        raise FileNotFoundError(f"Missing evaluation summary: {summary_csv}")
    frame = pd.read_csv(summary_csv)
    required = {"exp_name", "arch", "loss_type", "lambda_val", "bpp", "psnr", "ms_ssim"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Summary is missing required columns: {', '.join(sorted(missing))}")

    if "rate_source" not in frame:
        frame["rate_source"] = pd.NA
    missing_rate_source = frame["rate_source"].isna()
    is_jpeg = frame["arch"].astype(str).eq("jpeg_baseline")
    frame.loc[missing_rate_source & is_jpeg, "rate_source"] = "actual_jpeg_bytes"
    frame.loc[missing_rate_source & ~is_jpeg, "rate_source"] = "legacy_rate_unspecified"
    if "estimated_bpp" not in frame:
        frame["estimated_bpp"] = pd.NA
    if "actual_bpp" not in frame:
        frame["actual_bpp"] = pd.NA
    for column in METRIC_COLUMNS:
        if column not in frame:
            frame[column] = pd.NA
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    estimated_mask = frame["rate_source"].astype(str).eq("estimated_entropy")
    actual_mask = frame["rate_source"].astype(str).str.startswith("actual_")
    frame.loc[estimated_mask & frame["estimated_bpp"].isna(), "estimated_bpp"] = frame.loc[
        estimated_mask & frame["estimated_bpp"].isna(), "bpp"
    ]
    frame.loc[actual_mask & frame["actual_bpp"].isna(), "actual_bpp"] = frame.loc[
        actual_mask & frame["actual_bpp"].isna(), "bpp"
    ]
    frame["lambda_num"] = pd.to_numeric(frame["lambda_val"], errors="coerce")
    return frame


def aggregate_rd_points(frame: pd.DataFrame) -> pd.DataFrame:
    """Gộp bảng kết quả thô thành các điểm R–D trung bình cho từng cấu hình."""
    if frame.empty:
        return pd.DataFrame(columns=GROUP_COLUMNS + ["bpp", "psnr", "ms_ssim", "num_images"])
    points = frame.dropna(subset=["bpp", "psnr"]).copy()
    if points.empty:
        return pd.DataFrame(columns=GROUP_COLUMNS + ["bpp", "psnr", "ms_ssim", "num_images"])
    grouped = points.groupby(GROUP_COLUMNS, dropna=False, as_index=False).agg(
        bpp=("bpp", "mean"),
        psnr=("psnr", "mean"),
        ms_ssim=("ms_ssim", "mean"),
        num_images=("bpp", "size"),
    )
    return grouped.sort_values(["arch", "bpp"]).reset_index(drop=True)


def _as_curve(rates: np.ndarray, metrics: np.ndarray, label: str) -> tuple[np.ndarray, np.ndarray]:
    """Chuẩn hóa một đường cong R–D: metric tăng dần, rate dương, đủ điểm."""
    rate_array = np.asarray(rates, dtype=np.float64).reshape(-1)
    metric_array = np.asarray(metrics, dtype=np.float64).reshape(-1)
    if rate_array.size != metric_array.size:
        raise ValueError(f"{label}: rates and metrics must have the same length.")
    finite = np.isfinite(rate_array) & np.isfinite(metric_array)
    rate_array = rate_array[finite]
    metric_array = metric_array[finite]
    if rate_array.size < MIN_BD_POINTS:
        raise ValueError(
            f"{label}: BD-rate needs at least {MIN_BD_POINTS} points, got {rate_array.size}."
        )
    if np.any(rate_array <= 0.0):
        raise ValueError(f"{label}: rates must be positive.")
    order = np.argsort(metric_array)
    rate_array = rate_array[order]
    metric_array = metric_array[order]
    if np.any(np.diff(metric_array) <= 0.0):
        raise ValueError(f"{label}: quality metric must be strictly increasing.")
    return metric_array, rate_array


def _as_curve_by_rate(
    rates: np.ndarray, metrics: np.ndarray, label: str
) -> tuple[np.ndarray, np.ndarray]:
    """Chuẩn hóa đường cong theo rate tăng dần (dùng cho BD-PSNR)."""
    rate_array = np.asarray(rates, dtype=np.float64).reshape(-1)
    metric_array = np.asarray(metrics, dtype=np.float64).reshape(-1)
    if rate_array.size != metric_array.size:
        raise ValueError(f"{label}: rates and metrics must have the same length.")
    finite = np.isfinite(rate_array) & np.isfinite(metric_array)
    rate_array = rate_array[finite]
    metric_array = metric_array[finite]
    if rate_array.size < MIN_BD_POINTS:
        raise ValueError(
            f"{label}: BD-PSNR needs at least {MIN_BD_POINTS} points, got {rate_array.size}."
        )
    if np.any(rate_array <= 0.0):
        raise ValueError(f"{label}: rates must be positive.")
    order = np.argsort(rate_array)
    rate_array = rate_array[order]
    metric_array = metric_array[order]
    if np.any(np.diff(rate_array) <= 0.0):
        raise ValueError(f"{label}: rates must be distinct.")
    return rate_array, metric_array


def _pchip(x: np.ndarray, y: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    """Nội suy Hermite đơn điệu (Fritsch–Carlson), không phụ thuộc scipy."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x_new = np.asarray(x_new, dtype=np.float64)
    if x.size < 2:
        raise ValueError("PCHIP needs at least two knots.")
    h = np.diff(x)
    if np.any(h <= 0.0):
        raise ValueError("PCHIP knots must be strictly increasing.")
    delta = np.diff(y) / h

    slopes = np.zeros_like(y)
    slopes[0] = delta[0]
    slopes[-1] = delta[-1]
    for i in range(1, y.size - 1):
        if delta[i - 1] * delta[i] <= 0.0:
            slopes[i] = 0.0
        else:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            slopes[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])

    index = np.searchsorted(x, x_new, side="right") - 1
    index = np.clip(index, 0, x.size - 2)
    t = (x_new - x[index]) / h[index]
    h00 = 2.0 * t**3 - 3.0 * t**2 + 1.0
    h10 = t**3 - 2.0 * t**2 + t
    h01 = -2.0 * t**3 + 3.0 * t**2
    h11 = t**3 - t**2
    return (
        h00 * y[index]
        + h10 * h[index] * slopes[index]
        + h01 * y[index + 1]
        + h11 * h[index] * slopes[index + 1]
    )


def bd_rate(
    anchor_rates: np.ndarray,
    anchor_metrics: np.ndarray,
    test_rates: np.ndarray,
    test_metrics: np.ndarray,
    *,
    grid_points: int = 256,
) -> float:
    """Bjøntegaard Delta rate (%) của ``test`` so với ``anchor``.

    Âm nghĩa là ``test`` cần ít bit hơn để đạt cùng chất lượng. Áp dụng cho
    metric tăng theo chất lượng (PSNR, MS-SSIM), nội suy log(rate) theo metric.
    """
    if int(grid_points) < 8:
        raise ValueError("grid_points must be at least 8.")
    anchor_metric, anchor_rate = _as_curve(anchor_rates, anchor_metrics, "anchor")
    test_metric, test_rate = _as_curve(test_rates, test_metrics, "test")

    low = max(float(anchor_metric[0]), float(test_metric[0]))
    high = min(float(anchor_metric[-1]), float(test_metric[-1]))
    if not high > low:
        raise ValueError("Anchor and test curves do not overlap in quality.")

    grid = np.linspace(low, high, int(grid_points))
    log_anchor = _pchip(anchor_metric, np.log(anchor_rate), grid)
    log_test = _pchip(test_metric, np.log(test_rate), grid)
    return float((np.exp(np.mean(log_test - log_anchor)) - 1.0) * 100.0)


def bd_psnr(
    anchor_rates: np.ndarray,
    anchor_metrics: np.ndarray,
    test_rates: np.ndarray,
    test_metrics: np.ndarray,
    *,
    grid_points: int = 256,
) -> float:
    """Bjøntegaard Delta chất lượng (dB) của ``test`` so với ``anchor``."""
    if int(grid_points) < 8:
        raise ValueError("grid_points must be at least 8.")
    anchor_rate, anchor_metric = _as_curve_by_rate(anchor_rates, anchor_metrics, "anchor")
    test_rate, test_metric = _as_curve_by_rate(test_rates, test_metrics, "test")

    low = max(float(anchor_rate[0]), float(test_rate[0]))
    high = min(float(anchor_rate[-1]), float(test_rate[-1]))
    if not high > low:
        raise ValueError("Anchor and test curves do not overlap in rate.")

    grid = np.linspace(np.log(low), np.log(high), int(grid_points))
    anchor_interp = _pchip(np.log(anchor_rate), anchor_metric, grid)
    test_interp = _pchip(np.log(test_rate), test_metric, grid)
    return float(np.mean(test_interp - anchor_interp))


def _prune_curve(rates: pd.Series, metrics: pd.Series, *, rate_decimals: int = 6) -> List[int]:
    """Vị trí các điểm giữ lại sau khi gộp những điểm trùng rate.

    Với nhiều cấu hình chồng lấn, cùng một bpp có thể xuất hiện nhiều lần; giữ điểm
    chất lượng cao nhất. Không lọc Pareto: đường R–D đo thật có thể không đơn điệu,
    và lọc Pareto sẽ xoá oan những đường cong hợp lệ (kể cả toàn bộ một đường).
    """
    rate_values = np.round(np.asarray(rates, dtype=np.float64), rate_decimals)
    metric_values = np.asarray(metrics, dtype=np.float64)
    best: Dict[float, int] = {}
    for index, rate in enumerate(rate_values):
        current = best.get(float(rate))
        if current is None or metric_values[index] > metric_values[current]:
            best[float(rate)] = index
    return sorted(best.values())


def compute_bd_table(
    points: pd.DataFrame,
    *,
    anchor_arch: str = DEFAULT_ANCHOR_ARCH,
    grid_points: int = 256,
) -> pd.DataFrame:
    """Tính BD-rate cho từng cấu hình và cho từng kiến trúc so với anchor."""
    if points.empty:
        return pd.DataFrame(columns=BD_COLUMNS)

    arch_series = points["arch"].astype(str)
    anchor_points = points[arch_series == str(anchor_arch)]
    if anchor_points.empty:
        return pd.DataFrame(columns=BD_COLUMNS)

    rows: List[Dict[str, object]] = []

    def add_rows(
        subset: pd.DataFrame,
        *,
        arch_label: str,
        exp_label: str,
        rate_source: object,
        metric: str,
    ) -> None:
        anchor_curve = anchor_points.dropna(subset=["bpp", metric])
        test_curve = subset.dropna(subset=["bpp", metric]).reset_index(drop=True)
        if len(anchor_curve) < MIN_BD_POINTS or len(test_curve) < MIN_BD_POINTS:
            return
        anchor_keep = _prune_curve(anchor_curve["bpp"], anchor_curve[metric])
        anchor_curve = anchor_curve.iloc[anchor_keep].sort_values("bpp")
        test_keep = _prune_curve(test_curve["bpp"], test_curve[metric])
        test_curve = test_curve.iloc[test_keep].sort_values("bpp")
        if len(anchor_curve) < MIN_BD_POINTS or len(test_curve) < MIN_BD_POINTS:
            return
        notes: List[str] = []
        anchor_sources = set(anchor_curve["rate_source"].dropna().astype(str))
        if (
            rate_source is not None
            and not pd.isna(rate_source)
            and str(rate_source) not in anchor_sources
        ):
            notes.append("khác nguồn rate với anchor; chỉ tham khảo")
        note = ""
        try:
            value = bd_rate(
                anchor_curve["bpp"],
                anchor_curve[metric],
                test_curve["bpp"],
                test_curve[metric],
                grid_points=grid_points,
            )
        except ValueError as error:
            value = float("nan")
            note = str(error)
        else:
            note = "; ".join(notes)
        rows.append(
            {
                "anchor_arch": anchor_arch,
                "arch": arch_label,
                "exp_name": exp_label,
                "rate_source": rate_source,
                "metric": metric,
                "bd_rate_percent": value,
                "anchor_points": int(len(anchor_curve)),
                "test_points": int(len(test_curve)),
                "note": note,
            }
        )

    candidates = points[arch_series != str(anchor_arch)]
    for metric in ("psnr", "ms_ssim"):
        for (arch_name, rate_source), arch_points in candidates.groupby(
            ["arch", "rate_source"], dropna=False
        ):
            if arch_points["exp_name"].nunique() < 2:
                continue
            add_rows(
                arch_points,
                arch_label=str(arch_name),
                exp_label="(mọi cấu hình)",
                rate_source=rate_source,
                metric=metric,
            )
        for (exp_name, rate_source), config_points in candidates.groupby(
            ["exp_name", "rate_source"], dropna=False
        ):
            arch_label = str(config_points["arch"].iloc[0])
            add_rows(
                config_points,
                arch_label=arch_label,
                exp_label=str(exp_name),
                rate_source=rate_source,
                metric=metric,
            )

    if not rows:
        return pd.DataFrame(columns=BD_COLUMNS)
    table = pd.DataFrame(rows, columns=BD_COLUMNS)
    return table.sort_values(["metric", "arch", "exp_name"]).reset_index(drop=True)


def plot_rd_curves(points: pd.DataFrame, output_dir: Path) -> Dict[str, Path]:
    """Vẽ đường cong bpp–PSNR và bpp–MS-SSIM (trục bpp log) ra PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    specs = [("psnr", "rd_curve_psnr.png", "PSNR (dB)"), ("ms_ssim", "rd_curve_ms_ssim.png", "MS-SSIM")]
    for metric, filename, ylabel in specs:
        figure, axes = plt.subplots(figsize=(7.0, 4.5), dpi=150)
        subset = points.dropna(subset=[metric]) if not points.empty else points
        subset = subset[subset["bpp"] > 0] if not subset.empty else subset
        if subset.empty:
            axes.text(0.5, 0.5, "Không có dữ liệu R–D.", ha="center", va="center")
        else:
            for (exp_name, rate_source), series in subset.groupby(
                ["exp_name", "rate_source"], dropna=False
            ):
                ordered = series.sort_values("bpp")
                label = str(exp_name)
                if rate_source is not None and not pd.isna(rate_source):
                    label = f"{label} ({rate_source})"
                axes.plot(
                    ordered["bpp"],
                    ordered[metric],
                    marker="o",
                    markersize=3.0,
                    linewidth=1.2,
                    label=label,
                )
            axes.set_xscale("log")
            axes.legend(fontsize=6, frameon=False)
        axes.set_xlabel("bpp (thang log)")
        axes.set_ylabel(ylabel)
        axes.set_title(f"Đường cong Rate–Distortion: bpp – {ylabel}")
        axes.grid(True, which="both", alpha=0.25)
        figure.tight_layout()
        path = output_dir / filename
        figure.savefig(path, bbox_inches="tight")
        plt.close(figure)
        paths[metric] = path
    return paths


def synthesize_report(
    summary_csv: Path,
    output_dir: Path,
    *,
    anchor_arch: str = DEFAULT_ANCHOR_ARCH,
    with_plots: bool = True,
) -> tuple[Path, Path]:
    frame = load_summary(summary_csv)
    grouped = (
        frame.groupby(GROUP_COLUMNS + ["lambda_num"], dropna=False, as_index=False)[METRIC_COLUMNS]
        .mean()
        .sort_values(["rate_source", "arch", "lambda_num", "exp_name"])
    )
    table = grouped.drop(columns=["lambda_num"])
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "final_synthesis_table.csv"
    markdown_path = output_dir / "report_draft_stage7.md"
    table.to_csv(csv_path, index=False)

    points = aggregate_rd_points(frame)
    bd_table = compute_bd_table(points, anchor_arch=anchor_arch)
    bd_path = output_dir / "bd_rate_table.csv"
    bd_table.to_csv(bd_path, index=False)
    plot_paths = plot_rd_curves(points, output_dir) if with_plots else {}

    artifact_reports: List[str] = []
    artifact_roots = [
        summary_csv.parent / "artifacts_analysis",
        summary_csv.parent / "artifacts_analysis_arch",
        summary_csv.parent / "artifacts_analysis_4img",
    ]
    for report_path in artifact_roots:
        report_file = report_path / "artifact_analysis_report.txt"
        if report_file.is_file():
            contents = report_file.read_text(encoding="utf-8").strip()
            if contents:
                artifact_reports.append(
                    f"### Nguồn: {report_file}\n\n```text\n{contents}\n```"
                )

    bd_lines = [
        "## BD-rate so với anchor",
        "",
        f"Anchor: `{anchor_arch}`. BD-rate âm nghĩa là cấu hình cần ít bit hơn để đạt cùng chất lượng; "
        f"cần tối thiểu {MIN_BD_POINTS} điểm trên một đường cong. Bảng đầy đủ: `bd_rate_table.csv`.",
        "",
        df_to_markdown_table(bd_table) if not bd_table.empty else "_Chưa đủ điểm R–D để tính BD-rate._",
        "",
    ]
    if plot_paths:
        bd_lines.extend(
            [
                "## Hình Rate–Distortion",
                "",
                *[f"- `{path.name}`: bpp – {'PSNR' if metric == 'psnr' else 'MS-SSIM'}" for metric, path in plot_paths.items()],
                "",
            ]
        )

    report_lines = [
        "# Tổng hợp kết quả LIC và phân tích artifacts",
        "",
        "## Phân biệt bitrate",
        "",
        "`estimated_entropy` là bitrate ước lượng từ likelihood; `actual_*` là bitrate tính từ số byte đã mã hóa. "
        "Không so sánh hai loại rate như thể chúng cùng nguồn đo.",
        "",
        "## Kết quả trung bình theo cấu hình",
        "",
        df_to_markdown_table(table),
        "",
        *bd_lines,
        "## Phân tích artifacts",
        "",
        "\n\n".join(artifact_reports) if artifact_reports else "Chưa có báo cáo artifacts.",
        "",
    ]
    markdown_path.write_text("\n".join(report_lines), encoding="utf-8")
    return csv_path, markdown_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate LIC evaluation and artifact reports.")
    parser.add_argument("--summary-csv", type=Path, default=Path("runs/summary_metrics_v2.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/final_v2"))
    parser.add_argument("--anchor-arch", type=str, default=DEFAULT_ANCHOR_ARCH)
    parser.add_argument("--no-plots", action="store_true", help="Bỏ qua xuất hình R–D.")
    args = parser.parse_args()
    csv_path, markdown_path = synthesize_report(
        args.summary_csv,
        args.out_dir,
        anchor_arch=args.anchor_arch,
        with_plots=not args.no_plots,
    )
    print(f"Generated {csv_path} and {markdown_path}")


if __name__ == "__main__":
    main()
