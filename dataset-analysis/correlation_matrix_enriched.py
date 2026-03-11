"""
Build and visualize correlation matrix for student_minors_enriched.csv.
"""
import os
import argparse

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def build_correlation_matrix(input_csv: str, outdir: str, save_csv: bool = True) -> None:
    df = pd.read_csv(input_csv)

    # Select numeric columns for correlation
    numeric_cols = [
        "major_id_x", "course_id", "type_id", "module", "year",
        "minor_mean", "ten_scale", "dfMark", "isInterested",
        "gpa", "gpa_stream", "gpa_group",
    ]
    # Fallback for student_minors.csv (no gpa columns)
    numeric_cols = [c for c in numeric_cols if c in df.columns]
    if "major_id_x" not in df.columns and "major_id" in df.columns:
        numeric_cols = ["major_id" if c == "major_id_x" else c for c in numeric_cols]

    df_num = df[numeric_cols].copy()
    for col in df_num.columns:
        df_num[col] = pd.to_numeric(df_num[col], errors="coerce")

    corr_df = df_num.corr()

    if save_csv:
        os.makedirs(outdir, exist_ok=True)
        csv_path = os.path.join(outdir, "correlation_matrix_enriched.csv")
        corr_df.round(4).to_csv(csv_path)
        print(f"Correlation matrix saved to {csv_path}")

    # Heatmap
    os.makedirs(outdir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_df,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation matrix (student_minors_enriched)")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    png_path = os.path.join(outdir, "correlation_matrix_enriched.png")
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Heatmap saved to {png_path}")


def main():
    parser = argparse.ArgumentParser(description="Build correlation matrix for student_minors_enriched.csv")
    parser.add_argument(
        "--input", "-i",
        default="dataset-generation/student_minors_enriched.csv",
        help="Path to CSV",
    )
    parser.add_argument(
        "--outdir", "-o",
        default="dataset-analysis/analysis_plots",
        help="Output directory for plots and CSV",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Do not save correlation matrix as CSV",
    )
    args = parser.parse_args()
    build_correlation_matrix(args.input, args.outdir, save_csv=not args.no_csv)


if __name__ == "__main__":
    main()
