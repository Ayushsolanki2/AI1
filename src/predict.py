"""
Stage 6: Load the saved AI model and make predictions on new students.

Notice we do NOT retrain anything here! We simply load models/model.joblib
once and call .predict(). That is fast, clean, and ready for our FastAPI backend.
"""

import argparse
import json
from pathlib import Path
import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"

FEATURE_COLUMNS = [
    "hours_studied",
    "attendance_pct",
    "sleep_hours",
    "previous_score",
    "practice_tests",
]


def load_model(model_path: Path = DEFAULT_MODEL_PATH):
    """Load the saved Scikit-learn pipeline from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {model_path}. Run src/evaluate.py first."
        )
    return joblib.load(model_path)


def predict_score(
    model,
    hours_studied: float,
    attendance_pct: float,
    sleep_hours: float,
    previous_score: float,
    practice_tests: int,
) -> float:
    """Predict a single student's final exam score (clamped to 0.0 - 100.0)."""
    # Build a 1-row DataFrame with the EXACT same column names used during training.
    input_df = pd.DataFrame(
        [
            {
                "hours_studied": float(hours_studied),
                "attendance_pct": float(attendance_pct),
                "sleep_hours": float(sleep_hours),
                "previous_score": float(previous_score),
                "practice_tests": int(practice_tests),
            }
        ],
        columns=FEATURE_COLUMNS,
    )

    raw_pred = float(model.predict(input_df)[0])
    # Regression models don't automatically know exam scores stop at 0 and 100!
    clamped_pred = max(0.0, min(100.0, raw_pred))
    return round(clamped_pred, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict a student's final exam score.")
    parser.add_argument("--hours", type=float, help="Daily study hours (0 - 16)")
    parser.add_argument("--attendance", type=float, help="Attendance percent (0 - 100)")
    parser.add_argument("--sleep", type=float, help="Average sleep hours (0 - 14)")
    parser.add_argument("--previous", type=float, help="Previous exam score (0 - 100)")
    parser.add_argument("--tests", type=int, help="Practice tests completed (0 - 50)")
    args = parser.parse_args()

    model = load_model()

    # Load model metadata if available so we can print which model is running.
    if DEFAULT_METRICS_PATH.exists():
        meta = json.loads(DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
        print(f"Loaded model: {meta['best_model']} (CV RMSE: {meta['metrics']['cv_rmse']} pts)")

    custom_values = [args.hours, args.attendance, args.sleep, args.previous, args.tests]
    if all(v is not None for v in custom_values):
        score = predict_score(
            model,
            hours_studied=args.hours,
            attendance_pct=args.attendance,
            sleep_hours=args.sleep,
            previous_score=args.previous,
            practice_tests=args.tests,
        )
        print("\n=== CUSTOM STUDENT PREDICTION ===")
        print(
            f"Inputs: hours={args.hours}, attendance={args.attendance}%, "
            f"sleep={args.sleep}h, previous={args.previous}, tests={args.tests}"
        )
        print(f"Predicted Final Exam Score: {score} / 100")
        return

    if any(v is not None for v in custom_values):
        parser.error("Please provide ALL 5 flags (--hours, --attendance, --sleep, --previous, --tests) or none.")

    # Default demo: 3 contrasting student profiles.
    demo_students = [
        ("Needs Support", dict(hours_studied=1.5, attendance_pct=55.0, sleep_hours=5.0, previous_score=48.0, practice_tests=1)),
        ("Average Student", dict(hours_studied=5.0, attendance_pct=75.0, sleep_hours=7.0, previous_score=68.0, practice_tests=6)),
        ("High Achiever", dict(hours_studied=8.5, attendance_pct=94.0, sleep_hours=7.8, previous_score=88.0, practice_tests=11)),
    ]

    print("\n=== DEMO PREDICTIONS (FROM SAVED MODEL) ===")
    for label, inputs in demo_students:
        pred = predict_score(model, **inputs)
        print(f"  {label:16s} | {inputs} -> Predicted Score: {pred:5.1f} / 100")


if __name__ == "__main__":
    main()
