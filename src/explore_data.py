"""
Stage 3A: Explore and visualize the raw dataset before cleaning.

Always look at your data with both numbers and charts BEFORE training an AI model.
This script prints summary statistics and saves two charts into notebooks_or_plots/.
"""

from pathlib import Path
import matplotlib

# Use "Agg" so Matplotlib saves image files directly without opening a popup window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "raw" / "students.csv"
    plots_dir = project_root / "notebooks_or_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load the raw CSV into a Pandas DataFrame.
    df = pd.read_csv(raw_path)

    print("=== RAW DATASET OVERVIEW ===")
    print(f"Shape (rows, columns): {df.shape}")
    print("\nColumn types:")
    print(df.dtypes)

    print("\nSummary statistics (look closely at min and max!):")
    print(df.describe().round(2).to_string())

    print("\nMissing values per column:")
    print(df.isna().sum())
    print(f"\nExact duplicate rows: {df.duplicated().sum()}")

    # 2. Check realistic domain rules to spot impossible values.
    valid_ranges = {
        "hours_studied": (0.0, 16.0),
        "attendance_pct": (0.0, 100.0),
        "sleep_hours": (0.0, 14.0),
        "previous_score": (0.0, 100.0),
        "practice_tests": (0.0, 50.0),
        "final_score": (0.0, 100.0),
    }
    print("\nOut-of-range values found:")
    for col, (low, high) in valid_ranges.items():
        bad_rows = df[(df[col] < low) | (df[col] > high)]
        if not bad_rows.empty:
            print(f"  - {col} (expected {low} to {high}): {bad_rows[col].tolist()}")

    # 3. Chart 1: Histograms of every column (outliers jump out visually!).
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.flatten()
    for ax, col in zip(axes, df.columns):
        ax.hist(df[col].dropna(), bins=20, color="#3b82f6", edgecolor="white")
        ax.set_title(f"{col} (raw)")
        ax.set_ylabel("Number of students")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Raw Dataset Distributions — Spot the Impossible Outliers!", fontsize=14)
    fig.tight_layout()
    dist_path = plots_dir / "raw_distributions.png"
    fig.savefig(dist_path, dpi=120)
    plt.close(fig)

    # 4. Chart 2: Scatter plots of each input feature vs. final_score.
    features = [c for c in df.columns if c != "final_score"]
    # Filter only valid scores for cleaner visual inspection of relationships.
    df_valid_plot = df[
        (df["hours_studied"].between(0, 16))
        & (df["attendance_pct"].between(0, 100))
        & (df["sleep_hours"].between(0, 14))
        & (df["final_score"].between(0, 100))
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.flatten()
    for ax, col in zip(axes, features):
        corr = df_valid_plot[col].corr(df_valid_plot["final_score"])
        ax.scatter(
            df_valid_plot[col],
            df_valid_plot["final_score"],
            alpha=0.6,
            color="#10b981",
            edgecolors="white",
            linewidths=0.4,
        )
        ax.set_title(f"{col} vs final_score (r = {corr:.2f})")
        ax.set_xlabel(col)
        ax.set_ylabel("final_score")
        ax.grid(alpha=0.3)

    # Hide the unused 6th subplot box.
    axes[-1].axis("off")

    fig.suptitle("How Each Feature Relates to Final Exam Score (Correlation r)", fontsize=14)
    fig.tight_layout()
    scatter_path = plots_dir / "feature_vs_score.png"
    fig.savefig(scatter_path, dpi=120)
    plt.close(fig)

    print(f"\nSaved histogram chart to: {dist_path}")
    print(f"Saved scatter chart to:   {scatter_path}")


if __name__ == "__main__":
    main()
