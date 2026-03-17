"""
train.py
Train emotional-state and intensity models, run ablation study,
and save everything to models/.

Usage:
    python train.py
"""

import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import accuracy_score, f1_score

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(__file__))
from src.preprocessing import DataPreprocessor
from src.models import EmotionalStateModel, IntensityModel

TRAIN_CSV = "data/train.csv"
MODELS_DIR = "models"
OUTPUTS_DIR = "outputs"


# ─────────────────────────────────────────────────────────────────────────────
def load_data() -> pd.DataFrame:
    if not os.path.exists(TRAIN_CSV):
        raise FileNotFoundError(
            f"Training file not found at '{TRAIN_CSV}'. "
            "Run setup_data.py first."
        )
    df = pd.read_csv(TRAIN_CSV)
    # Drop rows without labels
    df = df.dropna(subset=["emotional_state", "intensity"]).reset_index(drop=True)
    df["intensity"] = df["intensity"].astype(int)
    print(f"  Loaded {len(df)} labelled rows.")
    print(f"  Emotional state distribution:\n{df['emotional_state'].value_counts().to_string()}")
    print(f"  Intensity distribution:\n{df['intensity'].value_counts().sort_index().to_string()}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
def run_ablation(
    prep: DataPreprocessor,
    X_comb: np.ndarray,
    X_text: np.ndarray,
    X_meta: np.ndarray,
    y_state: np.ndarray,
) -> pd.DataFrame:
    """Compare text-only vs metadata-only vs combined (5-fold CV).
    Uses a lighter 80-tree XGBoost to keep ablation fast."""
    from sklearn.preprocessing import LabelEncoder

    le = LabelEncoder()
    y_enc = le.fit_transform(y_state)

    # Lightweight model for ablation (fast CV)
    import xgboost as xgb
    def _fast_clf():
        return xgb.XGBClassifier(
            n_estimators=80,
            max_depth=5,
            learning_rate=0.15,
            subsample=0.8,
            colsample_bytree=0.6,
            eval_metric="mlogloss",
            use_label_encoder=False,
            random_state=42,
            n_jobs=-1,
        )

    configs = {
        "text_only": X_text,
        "meta_only": X_meta,
        "text+meta": X_comb,
    }
    records = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, X in configs.items():
        scores = cross_validate(
            _fast_clf(), X, y_enc,
            cv=cv,
            scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
            return_train_score=False,
        )
        records.append({
            "config": name,
            "cv_accuracy_mean": round(scores["test_accuracy"].mean(), 4),
            "cv_accuracy_std":  round(scores["test_accuracy"].std(), 4),
            "cv_f1_macro_mean": round(scores["test_f1_macro"].mean(), 4),
            "cv_f1_macro_std":  round(scores["test_f1_macro"].std(), 4),
        })
        print(
            f"  [{name}]  acc={scores['test_accuracy'].mean():.3f}±{scores['test_accuracy'].std():.3f}"
            f"  f1={scores['test_f1_macro'].mean():.3f}±{scores['test_f1_macro'].std():.3f}"
        )

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
def plot_feature_importance(model: EmotionalStateModel, feat_names, top_n: int = 30):
    imp = model.feature_importances(feat_names)
    top = imp.head(top_n)
    fig, ax = plt.subplots(figsize=(10, 8))
    top[::-1].plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title(f"Top {top_n} Feature Importances (Emotional State Model)")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    path = os.path.join(OUTPUTS_DIR, "feature_importance.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"  Feature importance chart saved → {path}")
    return imp


# ─────────────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    print("\n=== [1/5] Loading data ===")
    df = load_data()

    print("\n=== [2/5] Preprocessing ===")
    prep = DataPreprocessor(tfidf_max_features=300)
    X_comb, X_text, X_meta, df_proc = prep.fit_transform(df)

    y_state = df["emotional_state"].values
    y_intensity = df["intensity"].values

    feat_names = list(X_comb.columns) if hasattr(X_comb, "columns") else None

    print(f"  Combined features : {X_comb.shape}")
    print(f"  Text-only features: {X_text.shape}")
    print(f"  Meta-only features: {X_meta.shape}")

    # ── Train primary models ──────────────────────────────────────────────────
    print("\n=== [3/5] Training primary models (text + metadata) ===")

    state_model = EmotionalStateModel()
    state_model.fit(X_comb, y_state)

    text_only_state_model = EmotionalStateModel()
    text_only_state_model.fit(X_text, y_state)

    intensity_model = IntensityModel(mode="classification")
    intensity_model.fit(X_comb, y_intensity)

    intensity_reg_model = IntensityModel(mode="regression")
    intensity_reg_model.fit(X_comb, y_intensity)

    # CV evaluation for combined model
    import xgboost as xgb
    from sklearn.preprocessing import LabelEncoder
    le_cv = LabelEncoder()
    y_enc_cv = le_cv.fit_transform(y_state)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fast_clf = xgb.XGBClassifier(
        n_estimators=100, max_depth=5, learning_rate=0.12,
        subsample=0.8, colsample_bytree=0.7,
        eval_metric="mlogloss", use_label_encoder=False,
        random_state=42, n_jobs=-1,
    )
    cv_scores = cross_validate(
        fast_clf, X_comb, y_enc_cv,
        cv=cv,
        scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
    )
    print(f"  5-fold CV (combined) acc={cv_scores['test_accuracy'].mean():.3f}"
          f"  f1={cv_scores['test_f1_macro'].mean():.3f}")

    # ── Ablation study ────────────────────────────────────────────────────────
    print("\n=== [4/5] Ablation study (5-fold CV) ===")
    ablation_df = run_ablation(prep, X_comb, X_text, X_meta, y_state)
    ablation_df.to_csv(os.path.join(OUTPUTS_DIR, "ablation_results.csv"), index=False)
    print(f"  Ablation results saved → outputs/ablation_results.csv")
    print(ablation_df.to_string(index=False))

    # ── Feature importance ────────────────────────────────────────────────────
    print("\n=== [5/5] Feature importance & saving ===")
    if feat_names:
        imp = plot_feature_importance(state_model, feat_names)
        imp.head(20).to_csv(os.path.join(OUTPUTS_DIR, "top_features.csv"))

    # Save all artefacts
    joblib.dump(prep, os.path.join(MODELS_DIR, "preprocessor.pkl"))
    state_model.save(os.path.join(MODELS_DIR, "state_model.pkl"))
    text_only_state_model.save(os.path.join(MODELS_DIR, "state_model_text_only.pkl"))
    intensity_model.save(os.path.join(MODELS_DIR, "intensity_model.pkl"))
    intensity_reg_model.save(os.path.join(MODELS_DIR, "intensity_reg_model.pkl"))

    print("\n  Models saved to models/")
    print("\n=== Training complete ===")


if __name__ == "__main__":
    main()
