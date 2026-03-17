"""
predict.py
Load trained models and generate predictions on the test set.
Outputs: outputs/predictions.csv

Usage:
    python predict.py
    python predict.py --test path/to/custom_test.csv
"""

import os
import sys
import argparse
import warnings
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(__file__))
from src.preprocessing import DataPreprocessor
from src.models import EmotionalStateModel, IntensityModel
from src.decision_engine import DecisionEngine
from src.uncertainty import compute_batch_confidence

MODELS_DIR = "models"
OUTPUTS_DIR = "outputs"
TEST_CSV = "data/test.csv"


def load_models():
    prep: DataPreprocessor = joblib.load(os.path.join(MODELS_DIR, "preprocessor.pkl"))

    state_model = EmotionalStateModel()
    state_model.load(os.path.join(MODELS_DIR, "state_model.pkl"))

    intensity_model = IntensityModel()
    intensity_model.load(os.path.join(MODELS_DIR, "intensity_model.pkl"))

    return prep, state_model, intensity_model


def run_predict(test_csv: str = TEST_CSV) -> pd.DataFrame:
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    if not os.path.exists(test_csv):
        raise FileNotFoundError(f"Test file not found: {test_csv}")

    print(f"\n[predict] Loading test data from {test_csv}")
    df_test = pd.read_csv(test_csv)
    print(f"  {len(df_test)} rows")

    print("[predict] Loading models …")
    prep, state_model, intensity_model = load_models()

    print("[predict] Transforming features …")
    X_comb, X_text, X_meta, df_proc = prep.transform(df_test)

    print("[predict] Predicting …")
    pred_states = state_model.predict(X_comb)
    state_probas = state_model.predict_proba(X_comb)

    pred_intensities = intensity_model.predict(X_comb)
    intensity_probas = intensity_model.predict_proba(X_comb)

    print("[predict] Computing uncertainty …")
    text_wc = df_proc["cleaned_text"].apply(lambda t: len(str(t).split())).values
    rq = df_test.get("reflection_quality", pd.Series(["clear"] * len(df_test))).values

    confidences, unc_flags = compute_batch_confidence(
        state_probas,
        intensity_probas,
        text_wc,
        rq,
        df_raw=df_test,
    )

    print("[predict] Running decision engine …")
    df_dec = df_test.copy()
    df_dec["predicted_state"] = pred_states
    df_dec["predicted_intensity"] = pred_intensities
    engine = DecisionEngine()
    decisions = engine.decide_batch(df_dec)

    out = pd.DataFrame({
        "id": df_test["id"],
        "predicted_state": pred_states,
        "predicted_intensity": pred_intensities,
        "confidence": confidences,
        "uncertain_flag": unc_flags,
        "what_to_do": decisions["what_to_do"].values,
        "when_to_do": decisions["when_to_do"].values,
        "message": decisions["message"].values,
    })

    out_path = os.path.join(OUTPUTS_DIR, "predictions.csv")
    out.to_csv(out_path, index=False)
    print(f"\n[predict] Saved → {out_path}")

    # Summary
    print("\n=== Prediction Summary ===")
    print(f"\nEmotional State Distribution:\n{out['predicted_state'].value_counts().to_string()}")
    print(f"\nIntensity Distribution:\n{out['predicted_intensity'].value_counts().sort_index().to_string()}")
    print(f"\nMean confidence   : {out['confidence'].mean():.3f}")
    print(f"Uncertain (flag=1): {out['uncertain_flag'].sum()} / {len(out)}")
    print(f"\nWhat-to-do:\n{out['what_to_do'].value_counts().to_string()}")
    print(f"\nWhen-to-do:\n{out['when_to_do'].value_counts().to_string()}")

    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", default=TEST_CSV, help="Path to test CSV")
    args = parser.parse_args()
    result = run_predict(args.test)
    print("\nSample output (first 5 rows):")
    print(result[["id", "predicted_state", "predicted_intensity",
                   "confidence", "uncertain_flag", "what_to_do", "when_to_do"]].head(5).to_string(index=False))
