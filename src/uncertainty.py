"""
src/uncertainty.py
Part 4 — Uncertainty Modeling.

Confidence is derived from three orthogonal signals:
  1. Model confidence  : max class probability from the state classifier.
  2. Prediction entropy: high entropy → predictions spread across classes → less certain.
  3. Input quality     : short text, vague/conflicted reflection, missing metadata.

uncertain_flag = 1  if final confidence < UNCERTAIN_THRESHOLD
"""

import numpy as np
import pandas as pd

UNCERTAIN_THRESHOLD = 0.42   # below this → flag uncertain

# How much each penalty reduces raw model confidence
_ENTROPY_WEIGHT = 0.25       # entropy contribution
_SHORT_TEXT_PENALTY = 0.12   # words <= 4
_VAGUE_PENALTY = 0.08        # reflection_quality == vague
_CONFLICT_PENALTY = 0.06     # reflection_quality == conflicted
_MISSING_META_PENALTY = 0.05 # per missing numerical field


def _prediction_entropy(proba: np.ndarray) -> float:
    """Normalised Shannon entropy in [0, 1]."""
    proba = np.clip(proba, 1e-10, 1.0)
    raw = -np.sum(proba * np.log(proba))
    max_ent = np.log(len(proba))
    return float(raw / max_ent) if max_ent > 0 else 0.0


def compute_confidence(
    state_proba: np.ndarray,
    intensity_proba: np.ndarray | None = None,
    text_word_count: int = 20,
    reflection_quality: str = "clear",
    missing_fields: int = 0,
) -> tuple[float, int]:
    """
    Returns (confidence: float in [0,1], uncertain_flag: 0|1).
    """
    # Base: model probability
    base_conf = float(np.max(state_proba))

    # Entropy penalty
    entropy = _prediction_entropy(state_proba)
    conf = base_conf - _ENTROPY_WEIGHT * entropy

    # Input quality penalties
    if text_word_count <= 4:
        conf -= _SHORT_TEXT_PENALTY
    elif text_word_count <= 8:
        conf -= _SHORT_TEXT_PENALTY * 0.5

    rq = str(reflection_quality).lower().strip()
    if rq == "vague":
        conf -= _VAGUE_PENALTY
    elif rq == "conflicted":
        conf -= _CONFLICT_PENALTY

    conf -= _MISSING_META_PENALTY * missing_fields

    # Blend with intensity confidence if available
    if intensity_proba is not None:
        i_conf = float(np.max(intensity_proba))
        conf = 0.70 * conf + 0.30 * i_conf

    conf = float(np.clip(conf, 0.05, 0.99))
    flag = int(conf < UNCERTAIN_THRESHOLD)
    return round(conf, 3), flag


def compute_batch_confidence(
    state_probas: np.ndarray,
    intensity_probas: np.ndarray | None = None,
    text_word_counts=None,
    reflection_qualities=None,
    df_raw: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorised wrapper.  Returns (confidences, uncertain_flags).
    """
    n = len(state_probas)
    confidences = np.zeros(n)
    flags = np.zeros(n, dtype=int)

    for i in range(n):
        twc = int(text_word_counts[i]) if text_word_counts is not None else 20
        rq = str(reflection_qualities[i]) if reflection_qualities is not None else "clear"

        # Count missing numerical meta fields for this row
        missing = 0
        if df_raw is not None:
            for col in ("sleep_hours", "energy_level", "stress_level", "duration_min"):
                if col in df_raw.columns and pd.isna(df_raw.iloc[i][col]):
                    missing += 1

        i_proba = intensity_probas[i] if intensity_probas is not None else None
        c, f = compute_confidence(
            state_probas[i], i_proba, twc, rq, missing
        )
        confidences[i] = c
        flags[i] = f

    return confidences, flags
