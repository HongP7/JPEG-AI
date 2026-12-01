import ast
from pathlib import Path
import pandas as pd


def df_to_markdown_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    if not cols:
        return ""
    rows = []
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            val = row[c]
            if pd.isna(val):
                cells.append("")
            elif isinstance(val, float):
                cells.append(f"{val:.4f}")
            else:
                cells.append(str(val))
        rows.append(cells)

    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join([header, sep] + body)


def main() -> None:
    summary_csv = Path("runs/summary_metrics.csv")
    assert summary_csv.exists(), f"Missing {summary_csv}"

    df = pd.read_csv(summary_csv)
    df["lambda_num"] = pd.to_numeric(df["lambda_val"], errors="coerce")

    grouped = (
        df.groupby(["exp_name", "arch", "loss_type", "lambda_val", "lambda_num"], dropna=False, as_index=False)[
            ["bpp", "psnr", "ms_ssim", "enc_ms", "dec_ms"]
        ]
        .mean()
        .sort_values(["loss_type", "arch", "lambda_num", "exp_name"])
    )

    out_df = grouped.drop(columns=["lambda_num"])
    out_csv = Path("runs/final_synthesis_table.csv")
    out_df.to_csv(out_csv, index=False)

    artifact_reports = []
    for rep_path in [
        Path("runs/artifacts_analysis/artifact_analysis_report.txt"),
        Path("runs/artifacts_analysis_arch/artifact_analysis_report.txt"),
        Path("runs/artifacts_analysis_4img/artifact_analysis_report.txt"),
    ]:
        if rep_path.exists():
            txt = rep_path.read_text(encoding="utf-8").strip()
            if txt:
                artifact_reports.append(f"### Nguon: {rep_path}\n\n```text\n{txt}\n```")

    md_lines = [
        "# Tong hop ket qua thuc nghiem & phan tich chat luong (Buoc 5.2)",
        "",
        "## 1. Bang tong hop cac cau hinh danh gia tren tap Kodak",
        "",
        df_to_markdown_table(out_df),
        "",
        "## 2. Tong hop phan tich artifacts (Buoc 5.1)",
        "",
        "\n\n".join(artifact_reports) if artifact_reports else "Chua co bao cao artifacts.",
        "",
    ]

    out_md = Path("runs/report_draft_stage5.md")
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Generated {out_csv} and {out_md}")
    print(out_df[["exp_name", "arch", "loss_type", "lambda_val", "bpp", "psnr", "ms_ssim", "enc_ms"]].to_string(index=False))


if __name__ == "__main__":
    main()
