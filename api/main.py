"""
Stage 7A: FastAPI backend that serves our trained ML model AND the web frontend.

Endpoints:
- GET  /health      -> Confirms the API and model are ready
- GET  /model-info  -> Returns model name and evaluation metrics from metrics.json
- POST /predict     -> Validates inputs with Pydantic and returns a predicted exam score
- GET  /            -> Serves our simple HTML/CSS/JS frontend from frontend/
"""

from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.predict import DEFAULT_METRICS_PATH, DEFAULT_MODEL_PATH, load_model, predict_score


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"

# Store the loaded model in memory once at startup so every request is fast.
app_state: dict[str, Any] = {"model": None, "metrics": None}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    app_state["model"] = load_model(DEFAULT_MODEL_PATH)
    if DEFAULT_METRICS_PATH.exists():
        app_state["metrics"] = json.loads(DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
    yield
    app_state["model"] = None


app = FastAPI(
    title="Smart Student Exam Score Predictor API",
    description="Beginner-friendly ML API powered by Scikit-learn and FastAPI.",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow browser requests during local development (e.g., if opened from another port).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class StudentInput(BaseModel):
    """Pydantic validates incoming JSON automatically before our model sees it."""

    hours_studied: float = Field(..., ge=0.0, le=16.0, description="Daily study hours (0–16)")
    attendance_pct: float = Field(..., ge=0.0, le=100.0, description="Class attendance % (0–100)")
    sleep_hours: float = Field(..., ge=0.0, le=14.0, description="Average nightly sleep hours (0–14)")
    previous_score: float = Field(..., ge=0.0, le=100.0, description="Previous exam score (0–100)")
    practice_tests: int = Field(..., ge=0, le=50, description="Practice tests completed (0–50)")


class PredictionOutput(BaseModel):
    predicted_score: float
    performance_band: str
    study_tip: str
    model_name: str


def build_feedback(data: StudentInput, score: float) -> tuple[str, str]:
    """Turn the numeric score into a human-friendly band and practical study tip."""
    if score >= 85:
        band = "Excellent"
    elif score >= 70:
        band = "Good"
    elif score >= 55:
        band = "Average"
    else:
        band = "Needs Support"

    if data.sleep_hours < 6.0:
        tip = "Try aiming closer to 7–8 hours of sleep — fatigue hurts exam recall."
    elif data.sleep_hours > 9.5:
        tip = "Keep a balanced routine near 7–8 hours of sleep and steady revision."
    elif data.practice_tests < 4:
        tip = "Solving a few more timed practice tests is one of the fastest ways to boost scores."
    elif data.hours_studied < 3.0:
        tip = "Adding even 1–2 focused daily study hours can make a big difference."
    elif data.attendance_pct < 75.0:
        tip = "Higher class attendance helps catch key topics and exam hints early."
    else:
        tip = "Great balance of habits! Keep your consistency up before exam day."

    return band, tip


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": app_state["model"] is not None,
    }


@app.get("/model-info")
def model_info():
    if not app_state["metrics"]:
        raise HTTPException(status_code=404, detail="metrics.json not found. Run src/evaluate.py first.")
    return app_state["metrics"]


@app.post("/predict", response_model=PredictionOutput)
def predict(student: StudentInput):
    model = app_state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    score = predict_score(
        model,
        hours_studied=student.hours_studied,
        attendance_pct=student.attendance_pct,
        sleep_hours=student.sleep_hours,
        previous_score=student.previous_score,
        practice_tests=student.practice_tests,
    )
    band, tip = build_feedback(student, score)
    model_name = (
        app_state["metrics"]["best_model"]
        if app_state["metrics"]
        else "Trained Scikit-learn Model"
    )

    return PredictionOutput(
        predicted_score=score,
        performance_band=band,
        study_tip=tip,
        model_name=model_name,
    )


# Mount the static frontend last so API routes (/health, /predict, /docs) take priority.
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
