"""
run_pipeline.py
End-to-end orchestrator:
  1. Setup data
  2. Train models
  3. Predict on test set
  4. Auto-generate error analysis on held-out validation split
  5. Print summary

Usage:
    python run_pipeline.py
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))


# ─────────────────────────────────────────────────────────────────────────────
def banner(msg: str):
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")


# ─────────────────────────────────────────────────────────────────────────────
def step_setup():
    banner("STEP 1 / 5  —  Setup data")
    from setup_data import setup
    setup()


# ─────────────────────────────────────────────────────────────────────────────
def step_train():
    banner("STEP 2 / 5  —  Train models")
    import train as train_module
    train_module.main()


# ─────────────────────────────────────────────────────────────────────────────
def step_predict():
    banner("STEP 3 / 5  —  Generate predictions on test set")
    from predict import run_predict
    return run_predict()


# ─────────────────────────────────────────────────────────────────────────────
def step_error_analysis():
    banner("STEP 4 / 5  —  Error analysis on held-out validation split")

    import joblib
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, accuracy_score
    from src.preprocessing import DataPreprocessor
    from src.models import EmotionalStateModel, IntensityModel

    TRAIN_CSV = "data/train.csv"
    if not os.path.exists(TRAIN_CSV):
        print("  [SKIP] Training data not found.")
        return

    df = pd.read_csv(TRAIN_CSV).dropna(subset=["emotional_state", "intensity"])
    df["intensity"] = df["intensity"].astype(int)

    prep: DataPreprocessor = joblib.load("models/preprocessor.pkl")
    state_model = EmotionalStateModel()
    state_model.load("models/state_model.pkl")
    intensity_model = IntensityModel()
    intensity_model.load("models/intensity_model.pkl")

    # Stratified 80/20 split (mimics training split)
    train_df, val_df = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df["emotional_state"]
    )
    X_val_comb, _, _, val_proc = prep.transform(val_df.copy())

    pred_states = state_model.predict(X_val_comb)
    pred_intensities = intensity_model.predict(X_val_comb)

    true_states = val_df["emotional_state"].values
    true_intensities = val_df["intensity"].values

    state_acc = accuracy_score(true_states, pred_states)
    print(f"\n  Validation state accuracy    : {state_acc:.3f}")
    print(f"  Validation intensity accuracy: {accuracy_score(true_intensities, pred_intensities):.3f}")
    print("\n  State Classification Report:")
    print(classification_report(true_states, pred_states, zero_division=0))

    # Find failure cases
    val_df = val_df.copy()
    val_df["pred_state"] = pred_states
    val_df["pred_intensity"] = pred_intensities
    val_df["state_correct"] = val_df["emotional_state"] == val_df["pred_state"]
    val_df["intensity_correct"] = val_df["intensity"] == val_df["pred_intensity"]

    failures = val_df[~val_df["state_correct"]].copy()
    print(f"\n  State misclassifications: {len(failures)} / {len(val_df)}")

    if len(failures) > 0:
        # Save failure cases
        fail_cols = [
            "id", "journal_text", "emotional_state", "pred_state",
            "intensity", "pred_intensity", "reflection_quality",
            "stress_level", "energy_level", "face_emotion_hint", "time_of_day",
        ]
        avail = [c for c in fail_cols if c in failures.columns]
        failures[avail].to_csv("outputs/failure_cases.csv", index=False)
        print("  Failure cases saved → outputs/failure_cases.csv")

        # Print top 10 failures with analysis
        print("\n  Top 10 Failure Cases:")
        for i, (_, row) in enumerate(failures.head(10).iterrows()):
            print(f"\n  [{i+1}] id={row.get('id', '?')}")
            print(f"       text      : {str(row.get('journal_text', ''))[:80]}…")
            print(f"       true      : {row.get('emotional_state')}  pred: {row.get('pred_state')}")
            qual = row.get("reflection_quality", "?")
            wc   = len(str(row.get("journal_text", "")).split())
            print(f"       quality   : {qual}   words: {wc}")
            print(f"       stress={row.get('stress_level','?')}  energy={row.get('energy_level','?')}")


# ─────────────────────────────────────────────────────────────────────────────
def step_summary(predictions: pd.DataFrame | None):
    banner("STEP 5 / 5  —  Final summary")

    if predictions is None:
        print("  No predictions to summarise.")
        return

    print(f"\n  Test set size         : {len(predictions)}")
    print(f"  States predicted      : {predictions['predicted_state'].nunique()} unique")
    print(f"  Mean confidence       : {predictions['confidence'].mean():.3f}")
    print(f"  Uncertain predictions : {predictions['uncertain_flag'].sum()} ({predictions['uncertain_flag'].mean()*100:.1f}%)")

    print("\n  State distribution:")
    for state, cnt in predictions["predicted_state"].value_counts().items():
        bar = "█" * int(cnt / len(predictions) * 40)
        print(f"    {state:<12} {bar} {cnt}")

    if os.path.exists("outputs/ablation_results.csv"):
        ab = pd.read_csv("outputs/ablation_results.csv")
        print("\n  Ablation study (5-fold CV):")
        print(ab.to_string(index=False))

    print("\n  Outputs generated:")
    for f in ["outputs/predictions.csv", "outputs/ablation_results.csv",
              "outputs/failure_cases.csv", "outputs/top_features.csv",
              "outputs/feature_importance.png"]:
        exists = "✓" if os.path.exists(f) else "✗"
        print(f"    [{exists}] {f}")

    print("\n  Flask API: python app.py   →  http://localhost:5000")
    print("  Done.\n")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)

    step_setup()
    step_train()
    preds = step_predict()
    step_error_analysis()
    step_summary(preds)
