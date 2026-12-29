const form = document.getElementById("predict-form");
const submitBtn = document.getElementById("submit-btn");
const errorMsg = document.getElementById("error-msg");
const scoreValue = document.getElementById("score-value");
const meterFill = document.getElementById("meter-fill");
const bandPill = document.getElementById("band-pill");
const tipText = document.getElementById("tip-text");
const modelBadge = document.getElementById("model-badge");
const apiStatus = document.getElementById("api-status");
const cvRmse = document.getElementById("cv-rmse");
const testR2 = document.getElementById("test-r2");

function bandToClass(band) {
  if (band === "Excellent") return "excellent";
  if (band === "Good") return "good";
  if (band === "Average") return "average";
  return "support";
}

async function loadModelInfo() {
  try {
    const [healthRes, infoRes] = await Promise.all([
      fetch("/health"),
      fetch("/model-info"),
    ]);

    if (healthRes.ok) {
      const health = await healthRes.json();
      apiStatus.textContent = health.model_loaded ? "Online (model loaded)" : "Online (no model)";
    } else {
      apiStatus.textContent = "Unavailable";
    }

    if (infoRes.ok) {
      const info = await infoRes.json();
      modelBadge.textContent = `Model: ${info.best_model}`;
      cvRmse.textContent = `${info.metrics.cv_rmse} pts`;
      testR2.textContent = `${info.metrics.test_r2}`;
    } else {
      modelBadge.textContent = "Model Ready";
    }
  } catch {
    apiStatus.textContent = "Offline (start FastAPI server)";
    modelBadge.textContent = "API Not Connected";
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorMsg.hidden = true;
  submitBtn.disabled = true;
  submitBtn.textContent = "Predicting…";

  const payload = {
    hours_studied: Number(document.getElementById("hours_studied").value),
    attendance_pct: Number(document.getElementById("attendance_pct").value),
    sleep_hours: Number(document.getElementById("sleep_hours").value),
    previous_score: Number(document.getElementById("previous_score").value),
    practice_tests: Number(document.getElementById("practice_tests").value),
  };

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await res.json();

    if (!res.ok) {
      const detail = Array.isArray(data.detail)
        ? data.detail.map((d) => `${d.loc.slice(-1)[0]}: ${d.msg}`).join(" | ")
        : data.detail || "Prediction failed.";
      throw new Error(detail);
    }

    scoreValue.textContent = data.predicted_score.toFixed(1);
    meterFill.style.width = `${Math.max(0, Math.min(100, data.predicted_score))}%`;
    bandPill.textContent = data.performance_band;
    bandPill.className = `band-pill ${bandToClass(data.performance_band)}`;
    tipText.textContent = data.study_tip;
  } catch (err) {
    errorMsg.textContent = `Error: ${err.message}`;
    errorMsg.hidden = false;
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Predict Final Score";
  }
});

loadModelInfo();
