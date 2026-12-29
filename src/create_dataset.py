"""
Stage 2: Create a realistic starter dataset for the Student Exam Score Predictor.

This script generates 300 student records plus a few intentional real-world
data problems (missing values, duplicates, and impossible typo values) so we
can practice proper data cleaning in Stage 3.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    # 1. Fix the random seed so every run produces the exact same starter data.
    rng = np.random.default_rng(seed=42)

    # 2. Choose how many clean base students to create.
    n_students = 300

    # 3. Generate realistic student habit features (inputs).
    hours_studied = np.round(rng.uniform(0.5, 10.0, size=n_students), 1)
    attendance_pct = np.round(rng.uniform(45.0, 100.0, size=n_students), 1)
    sleep_hours = np.round(rng.uniform(4.0, 10.0, size=n_students), 1)
    previous_score = np.round(rng.uniform(35.0, 98.0, size=n_students), 1)
    practice_tests = rng.integers(0, 13, size=n_students)

    # 4. Generate a realistic final_score (target) from those habits + noise.
    #    - Studying helps, with gentle diminishing returns (power 0.85).
    #    - Sleeping around 7.5-8.5 hrs helps; too little sleep hurts slightly.
    #    - Random noise simulates real life (stress, health, exam luck).
    study_effect = 5.4 * (hours_studied ** 0.85)
    attendance_effect = 0.16 * attendance_pct
    sleep_penalty = -1.7 * np.abs(sleep_hours - 7.8)
    previous_effect = 0.36 * previous_score
    practice_effect = 1.25 * practice_tests
    noise = rng.normal(loc=0.0, scale=3.2, size=n_students)

    raw_score = (
        5.0
        + study_effect
        + attendance_effect
        + sleep_penalty
        + previous_effect
        + practice_effect
        + noise
    )
    # Clamp scores into the valid exam range [0, 100].
    final_score = np.round(np.clip(raw_score, 0.0, 100.0), 1)

    # 5. Put all columns into a Pandas DataFrame (like a spreadsheet in Python).
    df = pd.DataFrame(
        {
            "hours_studied": hours_studied,
            "attendance_pct": attendance_pct,
            "sleep_hours": sleep_hours,
            "previous_score": previous_score,
            "practice_tests": practice_tests,
            "final_score": final_score,
        }
    )

    # 6. Intentionally inject realistic "messy" data issues for Stage 3 practice.
    #    a) Missing values (NaN = "Not a Number", meaning blank cell).
    df.loc[[5, 18, 42, 91, 145], "hours_studied"] = np.nan
    df.loc[[12, 67, 120, 205], "sleep_hours"] = np.nan
    df.loc[[33, 88, 173], "attendance_pct"] = np.nan
    df.loc[[77, 250], "final_score"] = np.nan  # Missing target!

    #    b) Impossible typo / outlier values (bad data entry).
    df.loc[10, "attendance_pct"] = 135.0   # Attendance cannot exceed 100%
    df.loc[25, "hours_studied"] = -2.0     # Cannot study negative hours
    df.loc[60, "sleep_hours"] = 28.0       # A day only has 24 hours
    df.loc[150, "final_score"] = 112.0     # Exam score cannot exceed 100

    #    c) Duplicate rows (same student accidentally recorded twice).
    duplicates = df.iloc[[3, 19, 55, 102, 210]].copy()
    df = pd.concat([df, duplicates], ignore_index=True)

    # 7. Build the output path safely using pathlib (works on Windows/Mac/Linux).
    project_root = Path(__file__).resolve().parent.parent
    output_path = project_root / "data" / "raw" / "students.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 8. Save the DataFrame to CSV without writing Pandas row numbers as a column.
    df.to_csv(output_path, index=False)

    # 9. Print a clear summary so we can verify Stage 2 immediately.
    print(f"Saved raw dataset to: {output_path}")
    print(f"Shape (rows, columns): {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nMissing values per column:")
    print(df.isna().sum())
    print(f"\nExact duplicate rows: {df.duplicated().sum()}")


if __name__ == "__main__":
    main()
