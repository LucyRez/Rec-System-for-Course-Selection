import os
import argparse

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def analyze_minors(input_csv: str, outdir: str) -> None:
    os.makedirs(outdir, exist_ok=True)

    df = pd.read_csv(input_csv)

    # ensure numeric types where appropriate
    for col in ["major_id", "course_id", "type_id", "module", "year", "minor_mean", "ten_scale", "isInterested"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 1) 3x3 grid of per-course distributions (courses 1..9)
    sns.set(style="whitegrid")
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    axes = axes.flatten()
    for i, course in enumerate(range(1, 10)):
        ax = axes[i]
        sub = df[df["course_id"] == course]
        if not sub.empty:
            sns.histplot(sub["ten_scale"], bins=20, kde=True, stat="density", ax=ax, color="C0")
        ax.set_title(f"Course {course}", fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("")
    plt.tight_layout()
    fig.savefig(os.path.join(outdir, "courses_grid_distribution.png"), dpi=150)
    plt.close(fig)

    # 2) Correlation matrix between numeric parameters
    numeric_cols = [c for c in ["major_id", "course_id", "type_id", "module", "year", "minor_mean", "ten_scale", "isInterested"] if c in df.columns]
    corr_df = df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax)
    ax.set_title("Correlation matrix")
    plt.tight_layout()
    fig.savefig(os.path.join(outdir, "correlation_matrix.png"), dpi=150)
    plt.close(fig)

    # 3) box-plot: influence of isInterested on ten_scale
    if "isInterested" in df.columns:
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.boxplot(x=df["isInterested"].astype(int), y=df["ten_scale"], ax=ax)
        ax.set_xlabel("isInterested")
        ax.set_ylabel("ten_scale")
        ax.set_title("Box-plot: effect of isInterested on grade")
        plt.tight_layout()
        fig.savefig(os.path.join(outdir, "box_isInterested_ten_scale.png"), dpi=150)
        plt.close(fig)

    # 4) overall distribution of all grades across all courses
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["ten_scale"], bins=40, kde=True, stat="density", ax=ax, color="C2")
    ax.set_title("Overall distribution of ten_scale grades")
    ax.set_xlabel("ten_scale")
    ax.set_ylabel("Density")
    plt.tight_layout()
    fig.savefig(os.path.join(outdir, "overall_ten_scale_distribution.png"), dpi=150)
    plt.close(fig)

    print("Plots saved to:", os.path.abspath(outdir))


def main():
    parser = argparse.ArgumentParser(description="Analyze student minor grades and produce plots")
    parser.add_argument("--input", "-i", default="../dataset-generation/student_minors.csv",
                        help="Path to student_minors.csv")
    parser.add_argument("--outdir", "-o", default="analysis_plots",
                        help="Output directory for plots")
    args = parser.parse_args()
    analyze_minors(args.input, args.outdir)


if __name__ == "__main__":
    main()
