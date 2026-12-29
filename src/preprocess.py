"""
Stage 3B: Clean and preprocess the raw student dataset.

Steps:
1. Remove exact duplicate rows.
2. Remove rows with missing or impossible final_score (we never invent target answers).
3. Replace impossible feature typos (like 135% attendance) with NaN.
4. Fill missing feature values using each column's median (middle value).
5. Verify zero missing values, zero duplicates, and valid ranges, then save.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    print(f"Start rows: {len(df)}")

    # 1. Remove exact duplicate student rows.
    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed exact duplicates: {before - len(df)}")

    # 2. Drop rows where the target (final_score) is missing.
    before = len(df)
    df = df.dropna(subset=["final_score"])
    print(f"Removed rows with missing final_score: {before - len(df)}")

    # 3. Drop rows where the target (final_score) is outside [0, 100].
    before = len(df)
    df = df[df["final_score"].between(0.0, 100.0)]
    print(f"Removed rows with impossible final_score: {before - len(df)}")

    # 4. Mark impossible feature values as NaN so they get repaired properly.
    feature_ranges = {
        "hours_studied": (0.0, 16.0),
        "attendance_pct": (0.0, 100.0),
        "sleep_hours": (0.0, 14.0),
        "previous_score": (0.0, 100.0),
        "practice_tests": (0.0, 50.0),
    }
    for col, (low, high) in feature_ranges.items():
        invalid_mask = (df[col] < low) | (df[col] > high)
        n_invalid = int(invalid_mask.sum())
        if n_invalid > 0:
            print(f"Flagged {n_invalid} impossible value(s) in '{col}' as NaN")
            df.loc[invalid_mask, col] = np.nan

    # 5. Fill missing feature values with the column median (safe against outliers).
    #    (Note: in Stage 4, we'll also talk about fitting imputers inside a Pipeline
    #     on the training set only, which is best practice to avoid data leakage!)
    for col in feature_ranges:
        n_missing = int(df[col].isna().sum())
        if n_missing > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"Filled {n_missing} missing value(s) in '{col}' with median = {median_val:.2f}")

    # 6. Keep practice_tests as clean whole numbers (integers).
    df["practice_tests"] = df["practice_tests"].round().astype(int)

    # 7. Reset row index cleanly (0, 1, 2, ...).
    df = df.reset_index(drop=True)
    return df


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "raw" / "students.csv"
    clean_path = project_root / "data" / "processed" / "students_clean.csv"
    clean_path.parent.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(raw_path)
    print("=== CLEANING DATA ===")
    clean_df = clean_data(raw_df)

    # Verify our cleaned dataset before saving it.
    assert clean_df.isna().sum().sum() == 0, "Cleaned data still has missing values!"
    assert clean_df.duplicated().sum() == 0, "Cleaned data still has duplicates!"

    clean_df.to_csv(clean_path, index=False)

    print("\n=== CLEANED DATASET SUMMARY ===")
    print(f"Saved cleaned dataset to: {clean_path}")
    print(f"Final shape (rows, columns): {clean_df.shape}")
    print(clean_df.describe().round(2).to_string())


if __name__ == "__main__":
    main()
