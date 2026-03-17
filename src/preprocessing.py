"""
src/preprocessing.py
Data cleaning, feature engineering, and transformation pipeline.
"""

import re
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

# Attempt NLTK stopwords; fall back silently
try:
    import nltk
    from nltk.corpus import stopwords
    try:
        _STOP = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        _STOP = set(stopwords.words("english"))
except Exception:
    _STOP = set()

# ── Vocabulary for manual feature extraction ──────────────────────────────────
POSITIVE_WORDS = {
    "calm", "settled", "grounded", "peaceful", "lighter", "clear", "focused",
    "organized", "better", "relax", "relaxed", "ease", "steady", "quiet",
    "breathe", "breathing", "slowed", "soften", "softened", "present",
    "stable", "centered", "refreshed", "reset", "hopeful",
}
NEGATIVE_WORDS = {
    "stressed", "anxious", "restless", "overwhelmed", "heavy", "drained",
    "flooded", "racing", "scattered", "distracted", "tense", "busy", "jumpy",
    "wound", "uneasy", "tired", "exhausted", "overloaded",
    "piled", "loaded", "chaotic", "crowded",
}
NEUTRAL_WORDS = {
    "normal", "same", "okay", "fine", "usual", "ordinary", "fine", "alright",
}
UNCERTAIN_PHRASES = [
    "idk", "not sure", "couldn't tell", "can't tell", "unclear", "unsure",
    "maybe", "not certain", "not really", "don't know",
]
CONTRAST_WORDS = {"but", "however", "though", "yet", "still", "although", "nevertheless"}
IMPROVEMENT_WORDS = {"better", "improved", "clearer", "lighter", "easier", "progressed"}
RACING_WORDS = {"racing", "jumping", "scattered", "flooded", "overwhelmed", "chaotic"}

# ── Typo fix map (derived from dataset inspection) ────────────────────────────
TYPO_MAP = {
    r"\bteh\b": "the",
    r"\banotehr\b": "another",
    r"\btehre\b": "there",
    r"\btehm\b": "them",
    r"\btehn\b": "then",
    r"\bournaling\b": "journaling",
    r"\btehre\b": "there",
}

CATEGORICAL_COLS = [
    "ambience_type", "time_of_day", "previous_day_mood",
    "face_emotion_hint", "reflection_quality",
]
NUMERICAL_COLS = ["duration_min", "sleep_hours", "energy_level", "stress_level"]

NUMERICAL_DEFAULTS = {
    "duration_min": 15.0,
    "sleep_hours": 7.0,
    "energy_level": 3.0,
    "stress_level": 3.0,
}


class DataPreprocessor:
    """
    End-to-end preprocessor handling:
      - text cleaning + TF-IDF (text features)
      - manual keyword features (interpretable text signals)
      - categorical encoding
      - numerical imputation + scaling
    """

    def __init__(self, tfidf_max_features: int = 500):
        self.tfidf = TfidfVectorizer(
            max_features=tfidf_max_features,
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )
        self.label_encoders: dict[str, LabelEncoder] = {}
        self.scaler = StandardScaler()
        self._numerical_means: dict[str, float] = {}
        self.is_fitted = False

    # ── Public API ─────────────────────────────────────────────────────────────

    def fit_transform(self, df: pd.DataFrame):
        """Fit on training data and return (X_combined, X_text_only, df_proc)."""
        df = df.copy()
        df["cleaned_text"] = df["journal_text"].apply(self.clean_text)

        tfidf_df = self._fit_tfidf(df["cleaned_text"])
        text_feat_df = self._manual_text_features(df["cleaned_text"])
        df = self._encode_categoricals(df, fit=True)
        df = self._fill_numericals(df, fit=True)

        meta_df = self._build_meta_df(df, scale=True, fit_scale=True)

        combined = pd.concat(
            [tfidf_df.reset_index(drop=True),
             text_feat_df.reset_index(drop=True),
             meta_df.reset_index(drop=True)],
            axis=1,
        )
        text_only = pd.concat(
            [tfidf_df.reset_index(drop=True),
             text_feat_df.reset_index(drop=True)],
            axis=1,
        )
        meta_only = meta_df.reset_index(drop=True)

        self.is_fitted = True
        return combined, text_only, meta_only, df

    def transform(self, df: pd.DataFrame):
        """Transform unseen data. fit_transform must be called first."""
        if not self.is_fitted:
            raise RuntimeError("Call fit_transform before transform.")
        df = df.copy()
        df["cleaned_text"] = df["journal_text"].apply(self.clean_text)

        tfidf_df = self._transform_tfidf(df["cleaned_text"])
        text_feat_df = self._manual_text_features(df["cleaned_text"])
        df = self._encode_categoricals(df, fit=False)
        df = self._fill_numericals(df, fit=False)

        meta_df = self._build_meta_df(df, scale=True, fit_scale=False)

        combined = pd.concat(
            [tfidf_df.reset_index(drop=True),
             text_feat_df.reset_index(drop=True),
             meta_df.reset_index(drop=True)],
            axis=1,
        )
        text_only = pd.concat(
            [tfidf_df.reset_index(drop=True),
             text_feat_df.reset_index(drop=True)],
            axis=1,
        )
        meta_only = meta_df.reset_index(drop=True)
        return combined, text_only, meta_only, df

    # ── Text helpers ──────────────────────────────────────────────────────────

    def clean_text(self, text) -> str:
        if pd.isna(text) or str(text).strip() == "":
            return "neutral brief session"

        text = str(text).lower().strip()

        for pattern, replacement in TYPO_MAP.items():
            text = re.sub(pattern, replacement, text)

        text = text.replace("...", " ").replace("..", " ")
        text = re.sub(r"[^a-z\s']", " ", text)
        text = re.sub(r"\s+", " ", text).strip()

        if len(text.split()) < 3:
            text = text + " brief session continued"

        return text

    def _fit_tfidf(self, texts: pd.Series) -> pd.DataFrame:
        mat = self.tfidf.fit_transform(texts)
        return pd.DataFrame(
            mat.toarray(),
            columns=[f"tfidf_{i}" for i in range(mat.shape[1])],
        )

    def _transform_tfidf(self, texts: pd.Series) -> pd.DataFrame:
        mat = self.tfidf.transform(texts)
        return pd.DataFrame(
            mat.toarray(),
            columns=[f"tfidf_{i}" for i in range(mat.shape[1])],
        )

    @staticmethod
    def _manual_text_features(texts: pd.Series) -> pd.DataFrame:
        rows = []
        for text in texts:
            words = set(str(text).lower().split())
            text_lower = str(text).lower()
            rows.append({
                "text_word_count": len(text_lower.split()),
                "positive_hits": len(words & POSITIVE_WORDS),
                "negative_hits": len(words & NEGATIVE_WORDS),
                "neutral_hits": len(words & NEUTRAL_WORDS),
                "uncertain_hits": sum(p in text_lower for p in UNCERTAIN_PHRASES),
                "contrast_hits": len(words & CONTRAST_WORDS),
                "improvement_hits": len(words & IMPROVEMENT_WORDS),
                "racing_hits": len(words & RACING_WORDS),
                "is_very_short": int(len(text_lower.split()) <= 5),
                "has_but_still": int("but" in text_lower and "still" in text_lower),
                "net_sentiment": len(words & POSITIVE_WORDS) - len(words & NEGATIVE_WORDS),
            })
        return pd.DataFrame(rows)

    # ── Meta helpers ──────────────────────────────────────────────────────────

    def _encode_categoricals(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        for col in CATEGORICAL_COLS:
            if col not in df.columns:
                df[col] = "unknown"
            df[col] = df[col].fillna("unknown").astype(str)

            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                self.label_encoders[col] = le
            else:
                le = self.label_encoders.get(col)
                if le is None:
                    df[col] = 0
                else:
                    known = set(le.classes_)
                    df[col] = df[col].apply(lambda x: x if x in known else le.classes_[0])
                    df[col] = le.transform(df[col])
        return df

    def _fill_numericals(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        for col in NUMERICAL_COLS:
            if col not in df.columns:
                df[col] = NUMERICAL_DEFAULTS[col]

            df[col] = pd.to_numeric(df[col], errors="coerce")

            if fit:
                mean_val = df[col].mean()
                self._numerical_means[col] = (
                    mean_val if not np.isnan(mean_val) else NUMERICAL_DEFAULTS[col]
                )

            df[col] = df[col].fillna(
                self._numerical_means.get(col, NUMERICAL_DEFAULTS[col])
            )
        return df

    def _build_meta_df(
        self, df: pd.DataFrame, scale: bool, fit_scale: bool
    ) -> pd.DataFrame:
        meta = df[CATEGORICAL_COLS + NUMERICAL_COLS].copy()
        if scale:
            num_data = meta[NUMERICAL_COLS].values.astype(float)
            if fit_scale:
                scaled = self.scaler.fit_transform(num_data)
            else:
                scaled = self.scaler.transform(num_data)
            meta[NUMERICAL_COLS] = scaled
        return meta
