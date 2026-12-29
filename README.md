# Smart Student Exam Score Predictor

A beginner-friendly, end-to-end Machine Learning web app built with **Python, NumPy, Pandas, Matplotlib, Scikit-learn, FastAPI**, and a simple **HTML/CSS/JavaScript** frontend.

Given 5 study-habit inputs, the trained model predicts a student's final exam score (`0–100`), assigns a performance band, and gives a practical study tip.

---

## Model Performance Summary

Trained on `297` cleaned student records (`80%` train / `20%` unseen test, plus `5-fold cross-validation`):

| Model | Train R² | 5-Fold CV R² | CV RMSE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|---:|
| **`Poly (deg=2) + Ridge`** *(Saved winner)* | `0.9281` | **`0.9112`** | **`3.829 pts`** | `3.273 pts` | `4.308 pts` | `0.9000` |
| `Linear Regression (Baseline)` | `0.9178` | `0.9092` | `3.865 pts` | `3.204 pts` | `4.247 pts` | `0.9028` |
| `Random Forest (Tuned)` | `0.9692` | `0.8369` | `5.145 pts` | `4.639 pts` | `5.522 pts` | `0.8357` |
| `Decision Tree (Overfit Demo)` | `1.0000` | `0.6662` | `7.473 pts` | `5.990 pts` | `7.592 pts` | `0.6893` |

---

## Project Structure

```text
AI model/
├── data/
│   ├── raw/students.csv          # Original dataset (never overwritten)
│   └── processed/students_clean.csv
├── notebooks_or_plots/           # Saved Matplotlib charts
├── models/
│   ├── baseline_linear.joblib    # Stage 4 baseline checkpoint
│   ├── model.joblib              # Winning trained model used by the API
│   └── metrics.json              # Model evaluation report
├── src/
│   ├── create_dataset.py         # Generates starter CSV with real-world imperfections
│   ├── explore_data.py           # Prints raw stats and saves exploration charts
│   ├── preprocess.py             # Cleans duplicates, missing values, and typos
│   ├── train.py                  # Trains baseline Linear Regression
│   ├── evaluate.py               # Compares 4 models (5-fold CV) and saves the winner
│   └── predict.py                # Loads model.joblib for terminal predictions
├── api/
│   └── main.py                   # FastAPI backend + serves frontend/
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
├── Procfile                      # Standard cloud startup command
├── render.yaml                   # Render deployment configuration
├── requirements.txt              # Python dependencies
└── .gitignore                    # Excludes .venv/, cache, and OS files
```

---

## Run Locally (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. (Optional) Re-run the full ML pipeline from scratch
python src\create_dataset.py
python src\explore_data.py
python src\preprocess.py
python src\train.py
python src\evaluate.py

# 4. Test a single prediction in the terminal
python src\predict.py --hours 6.5 --attendance 88 --sleep 7.5 --previous 76 --tests 8

# 5. Start the web app + API server
python -m uvicorn api.main:app --reload
```

Open:
- **Web App:** `http://127.0.0.1:8000`
- **Interactive API Docs:** `http://127.0.0.1:8000/docs`

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns server status and whether `model.joblib` is loaded |
| `GET` | `/model-info` | Returns winning model name and evaluation metrics |
| `POST` | `/predict` | Validates student habits JSON and returns predicted score + tip |

Example `POST /predict` body:

```json
{
  "hours_studied": 6.5,
  "attendance_pct": 88,
  "sleep_hours": 7.5,
  "previous_score": 76,
  "practice_tests": 8
}
```

---

## Using Your Own Dataset

1. Replace `data/raw/students.csv` with your own CSV using the same column names:
   `hours_studied, attendance_pct, sleep_hours, previous_score, practice_tests, final_score`
2. Re-run:
   ```powershell
   python src\preprocess.py
   python src\evaluate.py
   ```
3. Restart `uvicorn` — your web app automatically serves the newly trained model!

---

## Deploying to Render (Free Tier Friendly)

1. Push this folder to a **GitHub** repository (make sure `.venv/` is NOT pushed — `.gitignore` already handles this).
2. Create an account at Render (`https://render.com`), click **New → Blueprint** (or **Web Service**), and connect your GitHub repo.
3. Render reads `render.yaml` automatically (`pip install -r requirements.txt` and `uvicorn api.main:app --host 0.0.0.0 --port $PORT`).
4. Note on Python version: this project was built on Python `3.14.4`. If a cloud host defaults to an older Python version where `numpy==2.6.0` or `scikit-learn==1.10.0` isn't available yet, either select Python 3.14 in the host settings or loosen pins in `requirements.txt` (e.g., `numpy>=2.0`, `pandas>=2.2`, `scikit-learn>=1.5`) and retrain `models/model.joblib` on the host during build.
