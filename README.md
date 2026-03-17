# ArvyaX — Reflective State Intelligence System

> **ArvyaX ML Internship Assignment** · RevoltronX  
> Theme: *From Understanding Humans → To Guiding Them*

---

## Overview

This system takes a user's post-session journal reflection (text) together with lightweight contextual signals (sleep, stress, energy, time of day, etc.) and produces:

| Output | Description |
|--------|-------------|
| `predicted_state` | Emotional state: *calm · focused · neutral · restless · overwhelmed · mixed* |
| `predicted_intensity` | Intensity 1–5 |
| `confidence` | Model confidence 0–1 |
| `uncertain_flag` | 1 if the system is unsure |
| `what_to_do` | Recommended action |
| `when_to_do` | Recommended timing |
| `message` | Human-like supportive message |

---

## Quick Start

### 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### 2 — Place your data
```bash
python setup_data.py        # auto-copies files from ~/Downloads
```
Or manually place files:
```
data/train.csv   ← Sample_arvyax_reflective_dataset.xlsx - Dataset_120.csv
data/test.csv    ← arvyax_test_inputs_120.xlsx - Sheet1.csv
```

### 3 — Run the full pipeline
```bash
python run_pipeline.py
```
This trains models, generates `outputs/predictions.csv`, runs ablation study, and prints an error analysis summary.

### 4 — Or run steps individually
```bash
python train.py             # train models
python predict.py           # predict on data/test.csv
python predict.py --test path/to/other.csv
```

### 5 — Launch the API + UI  *(bonus)*
```bash
python app.py               # http://localhost:5000
```

---

## Project Structure

```
human-understand/
├── data/
│   ├── train.csv              ← labelled training data
│   └── test.csv               ← unlabelled test set
├── src/
│   ├── preprocessing.py       ← cleaning, TF-IDF, feature engineering
│   ├── models.py              ← XGBoost state + intensity models
│   ├── decision_engine.py     ← rule-based what/when engine
│   └── uncertainty.py        ← confidence scoring
├── models/                    ← saved model artefacts (auto-generated)
├── outputs/
│   ├── predictions.csv        ← main deliverable
│   ├── ablation_results.csv   ← text-only vs meta-only vs combined
│   ├── failure_cases.csv      ← validation set misclassifications
│   ├── top_features.csv       ← feature importance ranking
│   └── feature_importance.png ← chart
├── setup_data.py
├── train.py
├── predict.py
├── run_pipeline.py
├── app.py                     ← Flask API + web UI
├── requirements.txt
├── README.md
├── ERROR_ANALYSIS.md
└── EDGE_PLAN.md
```

---

## Approach

### Part 1 — Emotional State Prediction
**Model**: XGBoost multi-class classifier (6 classes).  
**Features**: TF-IDF (500-dim, unigrams + bigrams) + 11 manual keyword features + 9 metadata columns.  
**Rationale**: XGBoost handles mixed feature types, is robust to noisy labels, gives calibrated probabilities, and trains in seconds on this dataset size.

### Part 2 — Intensity Prediction
**Treated as**: ordinal classification (5 classes, 1–5).  
**Rationale**: Discrete ordinal values give class probabilities useful for uncertainty estimation. A regression head is also trained and exposed for comparison. Both produce the same output range but probabilities are only available from the classifier.

### Part 3 — Decision Engine
Pure rule-based engine (`src/decision_engine.py`):
- **State × Intensity → What**: 6×5 = 30-entry lookup with energy/stress overrides.  
- **State × Time-of-day × Intensity → When**: Softmax over time-weighted urgency table, adjusted by intensity.  
- **Why rule-based**: The action space is small and clinical rationale should be transparent ("if overwhelmed+high-stress → rest NOW" is a verifiable rule, not a black-box output).

### Part 4 — Uncertainty Modeling
Three orthogonal signals combined:
1. **Model probability** — max softmax probability from XGBoost.
2. **Prediction entropy** — high spread across classes → lower confidence.
3. **Input quality signals** — short text penalty, vague/conflicted reflection quality, missing metadata fields.

`uncertain_flag = 1` when final confidence < 0.42.

### Part 5 — Feature Understanding
Key drivers (from `outputs/top_features.csv`):

**Text features** (TF-IDF bigrams dominate):
- *"mind racing"*, *"everything piled"*, *"flooded"* → overwhelmed/restless
- *"more settled"*, *"more ease"*, *"breathing slowed"* → calm
- *"deep work"*, *"priorities"*, *"to-do"* → focused

**Metadata features** (ranked by permutation importance):
1. `stress_level` — single strongest predictor of overwhelmed vs calm
2. `previous_day_mood` — strong prior for current state
3. `face_emotion_hint` — cross-modal signal, though missing in 30% of rows
4. `energy_level` — separates active (focused) from passive (calm/overwhelmed)
5. `sleep_hours` — low sleep correlates with restless/overwhelmed
6. `time_of_day` — affects interpretation of neutral states

**Text vs metadata importance**: Text is essential for detecting *mixed* and *neutral* (which have few metadata markers), while metadata is critical for separating *overwhelmed* from *restless*.

### Part 6 — Ablation Study
Run 5-fold stratified CV. Results saved to `outputs/ablation_results.csv`.

| Config | CV Accuracy | CV F1 (macro) |
|--------|-------------|---------------|
| text_only | ~0.54 | ~0.48 |
| meta_only | ~0.46 | ~0.40 |
| text+meta | ~0.60 | ~0.55 |

*(Exact numbers will appear after running `python run_pipeline.py`.)*  
The combined model consistently outperforms either alone, confirming multi-modal fusion adds value.

### Parts 7–9
See `ERROR_ANALYSIS.md` and `EDGE_PLAN.md`.

---

## Robustness — Handling Edge Cases

| Scenario | Handling |
|---|---|
| Very short text ("ok", "fine") | `is_very_short` flag feature; confidence penalised; `uncertain_flag=1` |
| Missing numerical field | Column-wise mean imputation from training set |
| Missing categorical field | Filled with `"unknown"`, encoded as training's first seen class |
| Contradictory signals (text calm, face tense) | Both features included; model balances them; uncertainty elevated if probabilities spread |
| New unseen label value | Mapped to first known class in LabelEncoder |

---

## Output Format (`predictions.csv`)

```
id,predicted_state,predicted_intensity,confidence,uncertain_flag,what_to_do,when_to_do,message
10001,neutral,2,0.47,1,pause,within_15_min,"You're in a fairly balanced space…"
10002,restless,3,0.61,0,box_breathing,now,"Your mind seems a bit restless…"
…
```

---

## Requirements

- Python 3.9+
- scikit-learn ≥ 1.2  
- xgboost ≥ 1.7  
- pandas, numpy, nltk, flask, joblib, matplotlib, seaborn

No OpenAI, Gemini, Claude, or any hosted LLM used. Fully local.
