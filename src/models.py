"""
src/models.py
Emotional state and intensity models using XGBoost.

Part 2 design note – Intensity as Classification:
  We treat intensity (1-5) as a 5-class ordinal classification rather than
  pure regression because:
    • The scale is discrete and bounded.
    • Class probabilities give us free uncertainty estimates.
    • Ordinal relationships are partially captured through the loss function.
  We also expose a regression mode for comparison in the ablation study.
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, accuracy_score, mean_absolute_error, f1_score,
)

try:
    import xgboost as xgb
    _XGB_AVAILABLE = True
except ImportError:
    _XGB_AVAILABLE = False
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

EMOTIONAL_STATES = ["calm", "focused", "mixed", "neutral", "overwhelmed", "restless"]


def _make_state_clf():
    if _XGB_AVAILABLE:
        return xgb.XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.75,
            min_child_weight=2,
            gamma=0.1,
            eval_metric="mlogloss",
            use_label_encoder=False,
            random_state=42,
            n_jobs=-1,
        )
    return GradientBoostingClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42
    )


def _make_intensity_clf():
    if _XGB_AVAILABLE:
        return xgb.XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.75,
            eval_metric="mlogloss",
            use_label_encoder=False,
            random_state=42,
            n_jobs=-1,
        )
    return GradientBoostingClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42
    )


def _make_intensity_reg():
    if _XGB_AVAILABLE:
        return xgb.XGBRegressor(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.8,
            random_state=42,
            n_jobs=-1,
        )
    return GradientBoostingRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42
    )


class EmotionalStateModel:
    """
    Multi-class classifier for emotional_state.
    Classes: calm, focused, mixed, neutral, overwhelmed, restless
    """

    def __init__(self):
        self.model = None
        self.le = LabelEncoder()

    def fit(self, X, y):
        y_enc = self.le.fit_transform(y)
        self.model = _make_state_clf()
        self.model.fit(X, y_enc)

    def predict(self, X) -> np.ndarray:
        return self.le.inverse_transform(self.model.predict(X))

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)

    def confidence(self, X) -> np.ndarray:
        return self.predict_proba(X).max(axis=1)

    def evaluate(self, X, y_true) -> dict:
        y_pred = self.predict(X)
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        print("\n=== Emotional State Report ===")
        print(classification_report(y_true, y_pred, zero_division=0))
        return {"accuracy": acc, "macro_f1": f1}

    def feature_importances(self, feature_names=None) -> pd.Series:
        if self.model is None:
            return pd.Series(dtype=float)
        imp = getattr(self.model, "feature_importances_", None)
        if imp is None:
            return pd.Series(dtype=float)
        idx = feature_names if feature_names is not None else range(len(imp))
        return pd.Series(imp, index=idx).sort_values(ascending=False)

    def save(self, path: str):
        joblib.dump({"model": self.model, "le": self.le}, path)

    def load(self, path: str):
        d = joblib.load(path)
        self.model = d["model"]
        self.le = d["le"]


class IntensityModel:
    """
    Predicts intensity (1-5).
    mode='classification' → 5-class XGBoost, gives probabilities.
    mode='regression'     → continuous XGBoost, clipped to [1,5].
    """

    def __init__(self, mode: str = "classification"):
        assert mode in ("classification", "regression")
        self.mode = mode
        self.model = None

    def fit(self, X, y):
        if self.mode == "regression":
            self.model = _make_intensity_reg()
            self.model.fit(X, y.astype(float))
        else:
            self.model = _make_intensity_clf()
            self.model.fit(X, (y - 1).astype(int))   # shift to 0-indexed

    def predict(self, X) -> np.ndarray:
        if self.mode == "regression":
            raw = self.model.predict(X)
            return np.clip(np.round(raw).astype(int), 1, 5)
        raw = self.model.predict(X)
        return (raw + 1).astype(int)   # shift back to 1-indexed

    def predict_proba(self, X) -> np.ndarray | None:
        if self.mode == "classification":
            return self.model.predict_proba(X)   # shape (n, 5)
        return None

    def confidence(self, X) -> np.ndarray:
        if self.mode == "classification":
            return self.predict_proba(X).max(axis=1)
        # For regression: fixed heuristic (no probabilistic output)
        return np.full(X.shape[0], 0.65)

    def evaluate(self, X, y_true) -> dict:
        y_pred = self.predict(X)
        mae = mean_absolute_error(y_true, y_pred)
        acc = accuracy_score(y_true, y_pred)
        print(f"\n=== Intensity Model Report (mode={self.mode}) ===")
        print(f"MAE : {mae:.3f}   Exact-match accuracy: {acc:.3f}")
        print(classification_report(y_true, y_pred, labels=[1, 2, 3, 4, 5], zero_division=0))
        return {"mae": mae, "accuracy": acc}

    def save(self, path: str):
        joblib.dump({"model": self.model, "mode": self.mode}, path)

    def load(self, path: str):
        d = joblib.load(path)
        self.model = d["model"]
        self.mode = d["mode"]
