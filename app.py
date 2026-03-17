"""
app.py
Bonus — Flask REST API + simple browser UI.

Endpoints:
  GET  /            → demo HTML form
  POST /predict     → single prediction (JSON)
  POST /predict_batch → CSV upload
  GET  /health      → { "status": "ok" }

Usage:
    python app.py
    # then open http://localhost:5000
"""

import os
import sys
import json
import io
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template_string, send_file

from src.preprocessing import DataPreprocessor
from src.models import EmotionalStateModel, IntensityModel
from src.decision_engine import DecisionEngine
from src.uncertainty import compute_batch_confidence

app = Flask(__name__)

# ── Load models once at startup ───────────────────────────────────────────────
_prep: DataPreprocessor | None = None
_state_model: EmotionalStateModel | None = None
_intensity_model: IntensityModel | None = None
_engine = DecisionEngine()


def _load_models():
    global _prep, _state_model, _intensity_model
    if _prep is not None:
        return True
    try:
        _prep = joblib.load("models/preprocessor.pkl")
        _state_model = EmotionalStateModel()
        _state_model.load("models/state_model.pkl")
        _intensity_model = IntensityModel()
        _intensity_model.load("models/intensity_model.pkl")
        return True
    except Exception as e:
        print(f"[app] Could not load models: {e}")
        return False


# ── Prediction helper ─────────────────────────────────────────────────────────
def _predict_df(df: pd.DataFrame) -> pd.DataFrame:
    X_comb, _, _, df_proc = _prep.transform(df)

    pred_states = _state_model.predict(X_comb)
    state_probas = _state_model.predict_proba(X_comb)
    pred_ints = _intensity_model.predict(X_comb)
    int_probas = _intensity_model.predict_proba(X_comb)

    twc = df_proc["cleaned_text"].apply(lambda t: len(str(t).split())).values
    rq = df.get("reflection_quality", pd.Series(["clear"] * len(df))).values

    confs, flags = compute_batch_confidence(
        state_probas, int_probas, twc, rq, df_raw=df
    )

    df_dec = df.copy()
    df_dec["predicted_state"] = pred_states
    df_dec["predicted_intensity"] = pred_ints
    decisions = _engine.decide_batch(df_dec)

    out = pd.DataFrame({
        "id": df.get("id", pd.RangeIndex(len(df))),
        "predicted_state": pred_states,
        "predicted_intensity": pred_ints,
        "confidence": confs,
        "uncertain_flag": flags,
        "what_to_do": decisions["what_to_do"].values,
        "when_to_do": decisions["when_to_do"].values,
        "message": decisions["message"].values,
    })
    return out


# ── HTML template ─────────────────────────────────────────────────────────────
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ArvyaX — Emotional State Advisor</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', sans-serif; background: #f0f4f8; color: #2d3748; }
  header { background: linear-gradient(135deg,#667eea,#764ba2); color:#fff; padding:2rem; text-align:center; }
  header h1 { font-size:2rem; }
  header p  { opacity:.85; margin-top:.4rem; }
  .container { max-width:800px; margin:2rem auto; padding:0 1rem; }
  .card { background:#fff; border-radius:12px; box-shadow:0 2px 12px rgba(0,0,0,.08); padding:2rem; margin-bottom:1.5rem; }
  label { font-weight:600; display:block; margin-bottom:.3rem; }
  input, select, textarea { width:100%; padding:.6rem .8rem; border:1px solid #cbd5e0; border-radius:8px;
         font-size:.95rem; margin-bottom:1rem; }
  textarea { resize:vertical; min-height:100px; }
  button { width:100%; padding:.8rem; background:linear-gradient(135deg,#667eea,#764ba2);
           color:#fff; border:none; border-radius:8px; font-size:1rem; cursor:pointer; }
  button:hover { opacity:.9; }
  #result { display:none; }
  .state-badge { display:inline-block; padding:.3rem .8rem; border-radius:20px; font-weight:700;
                 color:#fff; text-transform:uppercase; font-size:.85rem; }
  .calm        { background:#48bb78; }
  .focused     { background:#4299e1; }
  .neutral     { background:#a0aec0; }
  .restless    { background:#ed8936; }
  .overwhelmed { background:#fc8181; }
  .mixed       { background:#9f7aea; }
  .metric { display:flex; justify-content:space-between; padding:.5rem 0;
            border-bottom:1px solid #edf2f7; font-size:.95rem; }
  .metric:last-child { border-bottom:none; }
  .metric strong { color:#4a5568; }
  .message-box { background:#ebf8ff; border-left:4px solid #4299e1;
                 padding:1rem; border-radius:0 8px 8px 0; margin-top:1rem;
                 font-style:italic; color:#2b6cb0; }
  .conf-bar { height:8px; border-radius:4px; background:#e2e8f0; margin-top:.3rem; }
  .conf-fill { height:100%; border-radius:4px; background:linear-gradient(90deg,#4299e1,#667eea); }
  .uncertain { color:#e53e3e; font-weight:600; }
  .certain   { color:#38a169; font-weight:600; }
  footer { text-align:center; color:#a0aec0; padding:2rem; font-size:.85rem; }
</style>
</head>
<body>
<header>
  <h1>🧠 ArvyaX Emotional Advisor</h1>
  <p>From Understanding Humans → To Guiding Them</p>
</header>

<div class="container">
  <div class="card">
    <form id="form">
      <label>Journal / Reflection Text *</label>
      <textarea name="journal_text" placeholder="How are you feeling after your session? Write freely…" required></textarea>

      <label>Ambience Type</label>
      <select name="ambience_type">
        <option value="ocean">Ocean</option>
        <option value="forest">Forest</option>
        <option value="rain">Rain</option>
        <option value="mountain">Mountain</option>
        <option value="cafe" selected>Café</option>
      </select>

      <label>Time of Day</label>
      <select name="time_of_day">
        <option value="early_morning">Early Morning</option>
        <option value="morning" selected>Morning</option>
        <option value="afternoon">Afternoon</option>
        <option value="evening">Evening</option>
        <option value="night">Night</option>
      </select>

      <label>Previous Day Mood</label>
      <select name="previous_day_mood">
        <option value="calm">Calm</option>
        <option value="focused">Focused</option>
        <option value="neutral" selected>Neutral</option>
        <option value="restless">Restless</option>
        <option value="overwhelmed">Overwhelmed</option>
        <option value="mixed">Mixed</option>
      </select>

      <label>Sleep Hours (last night)</label>
      <input type="number" name="sleep_hours" value="7" min="0" max="12" step="0.5">

      <label>Energy Level (1–5)</label>
      <input type="number" name="energy_level" value="3" min="1" max="5">

      <label>Stress Level (1–5)</label>
      <input type="number" name="stress_level" value="3" min="1" max="5">

      <label>Session Duration (min)</label>
      <input type="number" name="duration_min" value="15" min="1" max="60">

      <label>Reflection Quality</label>
      <select name="reflection_quality">
        <option value="clear" selected>Clear</option>
        <option value="vague">Vague</option>
        <option value="conflicted">Conflicted</option>
      </select>

      <label>Face Emotion Hint (optional)</label>
      <select name="face_emotion_hint">
        <option value="none" selected>– none –</option>
        <option value="calm_face">Calm</option>
        <option value="happy_face">Happy</option>
        <option value="tired_face">Tired</option>
        <option value="neutral_face">Neutral</option>
        <option value="tense_face">Tense</option>
      </select>

      <button type="submit">Analyse my reflection →</button>
    </form>
  </div>

  <div class="card" id="result">
    <h2 style="margin-bottom:1rem">Your Results</h2>

    <div class="metric">
      <strong>Emotional State</strong>
      <span id="state-badge"></span>
    </div>
    <div class="metric">
      <strong>Intensity</strong>
      <span id="intensity"></span>
    </div>
    <div class="metric">
      <strong>Confidence</strong>
      <div style="flex:1;margin-left:1rem">
        <span id="conf-val"></span>
        <div class="conf-bar"><div class="conf-fill" id="conf-fill" style="width:0%"></div></div>
      </div>
    </div>
    <div class="metric">
      <strong>Uncertainty Flag</strong>
      <span id="unc-flag"></span>
    </div>
    <div class="metric">
      <strong>What to Do</strong>
      <span id="what"></span>
    </div>
    <div class="metric">
      <strong>When to Do It</strong>
      <span id="when"></span>
    </div>
    <div class="message-box" id="msg"></div>
  </div>
</div>

<footer>ArvyaX · RevoltronX · ML Internship Assignment</footer>

<script>
document.getElementById('form').addEventListener('submit', async e => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const body = {};
  fd.forEach((v, k) => body[k] = isNaN(v) || v==='' ? v : Number(v));

  const res = await fetch('/predict', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify(body)
  });
  const data = await res.json();
  if (data.error) { alert(data.error); return; }

  const s = data.predicted_state;
  document.getElementById('state-badge').innerHTML =
    `<span class="state-badge ${s}">${s}</span>`;
  document.getElementById('intensity').textContent = data.predicted_intensity + ' / 5';
  const confPct = Math.round(data.confidence * 100);
  document.getElementById('conf-val').textContent = confPct + '%';
  document.getElementById('conf-fill').style.width = confPct + '%';
  const unc = data.uncertain_flag;
  document.getElementById('unc-flag').innerHTML =
    unc ? '<span class="uncertain">⚠ Uncertain</span>' : '<span class="certain">✓ Confident</span>';
  document.getElementById('what').textContent = data.what_to_do.replace(/_/g,' ');
  document.getElementById('when').textContent = data.when_to_do.replace(/_/g,' ');
  document.getElementById('msg').textContent  = data.message;
  document.getElementById('result').style.display = 'block';
  document.getElementById('result').scrollIntoView({behavior:'smooth'});
});
</script>
</body>
</html>
"""


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/health")
def health():
    loaded = _load_models()
    return jsonify({"status": "ok", "models_loaded": loaded})


@app.route("/predict", methods=["POST"])
def predict_single():
    if not _load_models():
        return jsonify({"error": "Models not loaded. Run train.py first."}), 503

    try:
        data = request.get_json(force=True)
        if not data or "journal_text" not in data:
            return jsonify({"error": "Missing 'journal_text' field."}), 400

        df = pd.DataFrame([data])
        # Ensure required columns exist with defaults
        for col, default in [
            ("ambience_type", "ocean"),
            ("time_of_day", "morning"),
            ("previous_day_mood", "neutral"),
            ("face_emotion_hint", "none"),
            ("reflection_quality", "clear"),
            ("duration_min", 15),
            ("sleep_hours", 7.0),
            ("energy_level", 3),
            ("stress_level", 3),
        ]:
            if col not in df.columns:
                df[col] = default
        if "id" not in df.columns:
            df["id"] = 0

        result = _predict_df(df)
        row = result.iloc[0].to_dict()
        # Convert numpy types for JSON serialisation
        row = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
        return jsonify(row)

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    if not _load_models():
        return jsonify({"error": "Models not loaded."}), 503

    try:
        if "file" not in request.files:
            return jsonify({"error": "No file attached. Send a CSV as 'file'."}), 400

        f = request.files["file"]
        df = pd.read_csv(f)
        if "id" not in df.columns:
            df["id"] = range(len(df))

        result = _predict_df(df)
        buf = io.StringIO()
        result.to_csv(buf, index=False)
        buf.seek(0)
        return send_file(
            io.BytesIO(buf.getvalue().encode()),
            mimetype="text/csv",
            as_attachment=True,
            download_name="predictions.csv",
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    _load_models()
    app.run(host="0.0.0.0", port=5000, debug=False)
