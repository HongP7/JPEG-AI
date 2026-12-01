import argparse
from pathlib import Path
from typing import List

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


def synthesize_report(summary_csv: Path, output_dir: Path) -> tuple[Path, Path]:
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
    args = parser.parse_args()
    csv_path, markdown_path = synthesize_report(args.summary_csv, args.out_dir)
    print(f"Generated {csv_path} and {markdown_path}")


if __name__ == "__main__":
    main()
