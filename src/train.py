"""
Stage 4: Train our baseline Machine Learning model (Linear Regression).

Concepts taught here:
- Features (X) vs. Target (y)
- Train / Test Split (80% to learn, 20% kept hidden as a fair final exam)
- Linear Regression (learns one weight per feature + a starting intercept)
- Baseline model: start simple first so you have a score to beat later!
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


FEATURE_COLUMNS = [
    "hours_studied",
    "attendance_pct",
    "sleep_hours",
    "previous_score",
    "practice_tests",
]
TARGET_COLUMN = "final_score"


def print_metrics(label: str, y_true: pd.Series, y_pred: np.ndarray) -> None:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    print(f"{label:12s} | MAE: {mae:.2f} pts | RMSE: {rmse:.2f} pts | R²: {r2:.4f}")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "processed" / "students_clean.csv"
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load the cleaned dataset.
    df = pd.read_csv(data_path)

    # 2. Separate inputs (X) from the answer we want to predict (y).
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # 3. Split data: 80% for training (learning), 20% for testing (unseen exam).
    #    random_state=42 guarantees everyone gets the exact same split.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f"Total rows: {len(df)} | Training rows: {len(X_train)} | Test rows: {len(X_test)}")

    # 4. Create the Linear Regression model and TRAIN it using .fit().
    model = LinearRegression()
    model.fit(X_train, y_train)

    # 5. Peek inside the trained model! See the exact formula it learned.
    print("\n=== WHAT THE MODEL LEARNED ===")
    print(f"Intercept (starting baseline score): {model.intercept_:.3f}")
    print("Weights (effect of +1 unit in each feature):")
    for feature, weight in zip(FEATURE_COLUMNS, model.coef_):
        print(f"  {feature:16s}: {weight:+.3f} points")

    # 6. Ask the model to predict scores on BOTH training and unseen test data.
    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)

    print("\n=== BASELINE LINEAR REGRESSION RESULTS ===")
    print_metrics("Train set", y_train, train_preds)
    print_metrics("Test set", y_test, test_preds)

    # 7. Compare 5 real unseen students: actual score vs. model prediction.
    comparison = pd.DataFrame(
        {
            "actual_score": y_test.values[:5],
            "predicted_score": np.round(test_preds[:5], 1),
            "error (pred-act)": np.round(test_preds[:5] - y_test.values[:5], 1),
        }
    )
    print("\n=== SAMPLE PREDICTIONS ON UNSEEN TEST STUDENTS ===")
    print(comparison.to_string(index=False))

    # 8. Save this baseline model checkpoint to disk.
    model_path = models_dir / "baseline_linear.joblib"
    joblib.dump(model, model_path)
    print(f"\nSaved baseline model to: {model_path}")


if __name__ == "__main__":
    main()
