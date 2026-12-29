"""
Stage 5: Evaluate, compare, and improve our ML models.

We compare 4 models fairly using:
1. Train / Test split (same 80/20 split as Stage 4)
2. 5-Fold Cross-Validation (CV) on the training data only — fairer than one lucky split!

We then pick the winner using the BEST CV score (so we don't cheat by peeking at X_test),
generate visual diagnostic charts, and save the winning model + metrics.json.
"""

import json
from pathlib import Path
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor


FEATURE_COLUMNS = [
    "hours_studied",
    "attendance_pct",
    "sleep_hours",
    "previous_score",
    "practice_tests",
]
TARGET_COLUMN = "final_score"


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "processed" / "students_clean.csv"
    plots_dir = project_root / "notebooks_or_plots"
    models_dir = project_root / "models"
    plots_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load cleaned data and use the exact same 80/20 split as Stage 4.
    df = pd.read_csv(data_path)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # 2. Define 4 candidate models (all pure Scikit-learn so they save/load safely anywhere).
    models = {
        "Linear Regression (Baseline)": LinearRegression(),
        "Poly (deg=2) + Ridge": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            StandardScaler(),
            Ridge(alpha=1.0),
        ),
        "Decision Tree (Overfit Demo)": DecisionTreeRegressor(random_state=42),
        "Random Forest (Tuned)": RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=2,
            random_state=42,
        ),
    }

    results = []
    fitted_models = {}

    print("=== COMPARING 4 MODELS (5-Fold CV + Unseen Test Set) ===")
    for name, model in models.items():
        # 5-Fold Cross-Validation on X_train ONLY (measures stability across 5 mini-exams).
        cv_r2_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
        cv_neg_rmse = cross_val_score(
            model, X_train, y_train, cv=5, scoring="neg_root_mean_squared_error"
        )
        cv_r2_mean = float(cv_r2_scores.mean())
        cv_rmse_mean = float(-cv_neg_rmse.mean())

        # Fit on full training split and evaluate on unseen X_test.
        model.fit(X_train, y_train)
        fitted_models[name] = model

        train_preds = model.predict(X_train)
        test_preds = model.predict(X_test)

        train_r2 = float(r2_score(y_train, train_preds))
        test_mae = float(mean_absolute_error(y_test, test_preds))
        test_rmse = float(np.sqrt(mean_squared_error(y_test, test_preds)))
        test_r2 = float(r2_score(y_test, test_preds))

        results.append(
            {
                "model": name,
                "train_r2": round(train_r2, 4),
                "cv_r2": round(cv_r2_mean, 4),
                "cv_rmse": round(cv_rmse_mean, 3),
                "test_mae": round(test_mae, 3),
                "test_rmse": round(test_rmse, 3),
                "test_r2": round(test_r2, 4),
            }
        )

    results_df = pd.DataFrame(results).sort_values("cv_rmse")
    print(results_df.to_string(index=False))

    # 3. Pick the winner using LOWEST 5-Fold CV RMSE (no peeking at X_test!).
    best_row = results_df.iloc[0]
    best_name = str(best_row["model"])
    best_model = fitted_models[best_name]
    baseline_model = fitted_models["Linear Regression (Baseline)"]

    print(f"\n>>> WINNING MODEL (by 5-Fold CV RMSE): {best_name}")
    print(
        f"    CV RMSE: {best_row['cv_rmse']:.3f} pts | "
        f"Test MAE: {best_row['test_mae']:.3f} pts | "
        f"Test RMSE: {best_row['test_rmse']:.3f} pts | "
        f"Test R²: {best_row['test_r2']:.4f}"
    )

    # 4. Chart 1: Compare Train R², 5-Fold CV R², and Test R² (shows overfitting clearly!).
    fig, ax = plt.subplots(figsize=(10, 5))
    plot_df = results_df.sort_values("cv_r2")
    x_pos = np.arange(len(plot_df))
    width = 0.25

    ax.bar(x_pos - width, plot_df["train_r2"], width, label="Train R²", color="#93c5fd")
    ax.bar(x_pos, plot_df["cv_r2"], width, label="5-Fold CV R²", color="#3b82f6")
    ax.bar(x_pos + width, plot_df["test_r2"], width, label="Unseen Test R²", color="#10b981")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(plot_df["model"], rotation=12, ha="right")
    ax.set_ylabel("R² Score (higher = better, max 1.0)")
    ax.set_ylim(0.65, 1.05)
    ax.set_title("Model Comparison — Notice How Decision Tree Overfits!")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    comp_path = plots_dir / "model_comparison.png"
    fig.savefig(comp_path, dpi=120)
    plt.close(fig)

    # 5. Chart 2: Actual vs Predicted (Baseline vs Winner) + Residuals plot.
    base_preds = baseline_model.predict(X_test)
    best_preds = best_model.predict(X_test)
    best_residuals = y_test - best_preds

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left subplot: Actual vs Predicted
    axes[0].scatter(y_test, base_preds, alpha=0.55, color="#94a3b8", label="Baseline Linear")
    axes[0].scatter(y_test, best_preds, alpha=0.80, color="#10b981", label=best_name)
    min_val = float(min(y_test.min(), best_preds.min()))
    max_val = float(max(y_test.max(), best_preds.max()))
    axes[0].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="Perfect Prediction")
    axes[0].set_xlabel("Actual Final Score")
    axes[0].set_ylabel("Predicted Final Score")
    axes[0].set_title("Actual vs. Predicted Scores (Unseen Test Set)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Right subplot: Residuals vs sleep_hours (proves whether we fixed the sleep curve!)
    axes[1].scatter(X_test["sleep_hours"], y_test - base_preds, alpha=0.55, color="#94a3b8", label="Baseline errors")
    axes[1].scatter(X_test["sleep_hours"], best_residuals, alpha=0.80, color="#3b82f6", label=f"{best_name} errors")
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1.2)
    axes[1].set_xlabel("sleep_hours")
    axes[1].set_ylabel("Error (actual - predicted)")
    axes[1].set_title("Error vs. Sleep Hours (Flat near 0 = Better!)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    diag_path = plots_dir / "actual_vs_predicted.png"
    fig.savefig(diag_path, dpi=120)
    plt.close(fig)

    # 6. Save the winning model + metadata JSON for Stage 6 & FastAPI.
    winner_path = models_dir / "model.joblib"
    joblib.dump(best_model, winner_path)

    metrics_payload = {
        "best_model": best_name,
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "metrics": best_row.to_dict(),
        "all_models": results,
    }
    metrics_path = models_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"\nSaved winning model to:  {winner_path}")
    print(f"Saved metrics report to: {metrics_path}")
    print(f"Saved comparison chart:  {comp_path}")
    print(f"Saved diagnostic chart:  {diag_path}")


if __name__ == "__main__":
    main()
