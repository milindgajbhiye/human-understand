"""
src/decision_engine.py
Part 3 — Decision Engine: What to do + When to do it.

Design philosophy:
  • The decision is rule-based + heuristic (no ML needed here; interpretable by design).
  • Inputs: predicted_state, predicted_intensity, stress_level, energy_level, time_of_day.
  • Outputs: what_to_do, when_to_do, supportive_message.

Action catalogue:
  box_breathing  journaling  grounding  deep_work  yoga
  sound_therapy  light_planning  rest  movement  pause
"""

import numpy as np
import pandas as pd

# ── What-to-do matrix  (state, intensity) → action ───────────────────────────
# Rows = emotional state, Columns = intensity 1..5
WHAT_MAP: dict[tuple[str, int], str] = {
    # CALM: already in a good place → harness it
    ("calm", 1): "deep_work",
    ("calm", 2): "deep_work",
    ("calm", 3): "light_planning",
    ("calm", 4): "journaling",
    ("calm", 5): "journaling",

    # FOCUSED: peak state → protect and use it
    ("focused", 1): "deep_work",
    ("focused", 2): "deep_work",
    ("focused", 3): "deep_work",
    ("focused", 4): "light_planning",
    ("focused", 5): "light_planning",

    # NEUTRAL: neither high nor low → gentle nudge
    ("neutral", 1): "pause",
    ("neutral", 2): "pause",
    ("neutral", 3): "light_planning",
    ("neutral", 4): "light_planning",
    ("neutral", 5): "journaling",

    # RESTLESS: agitated → ground first
    ("restless", 1): "movement",
    ("restless", 2): "box_breathing",
    ("restless", 3): "box_breathing",
    ("restless", 4): "box_breathing",
    ("restless", 5): "grounding",

    # OVERWHELMED: flooded → stabilize first
    ("overwhelmed", 1): "box_breathing",
    ("overwhelmed", 2): "box_breathing",
    ("overwhelmed", 3): "grounding",
    ("overwhelmed", 4): "rest",
    ("overwhelmed", 5): "rest",

    # MIXED: conflicted → reflect to surface clarity
    ("mixed", 1): "pause",
    ("mixed", 2): "journaling",
    ("mixed", 3): "journaling",
    ("mixed", 4): "grounding",
    ("mixed", 5): "sound_therapy",
}

# ── When urgency weights by time-of-day ──────────────────────────────────────
# Higher weight = more likely outcome
_WHEN_WEIGHTS: dict[str, dict[str, float]] = {
    "early_morning": {"now": 0.50, "within_15_min": 0.30, "later_today": 0.12, "tonight": 0.05, "tomorrow_morning": 0.03},
    "morning":       {"now": 0.40, "within_15_min": 0.35, "later_today": 0.15, "tonight": 0.06, "tomorrow_morning": 0.04},
    "afternoon":     {"now": 0.25, "within_15_min": 0.40, "later_today": 0.22, "tonight": 0.09, "tomorrow_morning": 0.04},
    "evening":       {"now": 0.15, "within_15_min": 0.25, "later_today": 0.10, "tonight": 0.38, "tomorrow_morning": 0.12},
    "night":         {"now": 0.08, "within_15_min": 0.10, "later_today": 0.04, "tonight": 0.52, "tomorrow_morning": 0.26},
}
_TOD_ALIASES = {
    "early morning": "early_morning",
    "morning": "morning",
    "afternoon": "afternoon",
    "evening": "evening",
    "night": "night",
}


def _normalise_tod(tod: str) -> str:
    tod = str(tod).lower().strip().replace(" ", "_")
    return tod if tod in _WHEN_WEIGHTS else "afternoon"


# ── Core decision functions ───────────────────────────────────────────────────

def get_what(state: str, intensity: int, stress: float = 3, energy: float = 3) -> str:
    """Return recommended action."""
    intensity = int(np.clip(round(intensity), 1, 5))

    # Emergency overrides
    if stress >= 5 and intensity >= 4:
        return "rest"
    if energy <= 1 and intensity >= 4:
        return "rest"
    if state == "overwhelmed" and stress >= 4:
        return "grounding"

    action = WHAT_MAP.get((state, intensity), "pause")

    # Energy-based refinements
    if energy >= 4 and action in ("light_planning", "pause"):
        action = "deep_work" if state in ("calm", "focused") else action
    if energy <= 2 and action == "deep_work":
        action = "light_planning"

    return action


def get_when(
    state: str,
    intensity: int,
    tod: str,
    stress: float = 3,
    energy: float = 3,
) -> str:
    """Return recommended timing."""
    tod_key = _normalise_tod(tod)

    # Urgent rules fired before time weights
    if state in ("overwhelmed", "restless") and intensity >= 4:
        return "now"
    if state == "overwhelmed" and intensity >= 3 and tod_key in ("morning", "early_morning", "afternoon"):
        return "now"
    if state in ("calm", "focused") and intensity <= 2:
        if tod_key in ("night", "evening"):
            return "tonight"
        return "within_15_min"

    weights = dict(_WHEN_WEIGHTS.get(tod_key, _WHEN_WEIGHTS["afternoon"]))

    # Intensity bias: high intensity → sooner
    scale = {
        "now": 1 + 0.5 * (intensity - 3),
        "within_15_min": 1 + 0.2 * (intensity - 3),
        "later_today": 1.0,
        "tonight": 1 - 0.1 * max(intensity - 3, 0),
        "tomorrow_morning": 1 - 0.15 * max(intensity - 3, 0),
    }
    for k in weights:
        weights[k] = max(weights[k] * scale.get(k, 1.0), 0.01)

    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}
    return max(weights, key=weights.get)


# ── Supportive message generator ─────────────────────────────────────────────

_STATE_DESC = {
    "calm": "calm and centered",
    "focused": "mentally sharp",
    "neutral": "fairly balanced",
    "restless": "a bit restless",
    "overwhelmed": "overwhelmed",
    "mixed": "pulled in different directions",
}
_ACTION_DESC = {
    "box_breathing": "a short box-breathing exercise (4-4-4-4)",
    "journaling": "a few minutes of journaling",
    "grounding": "a 5-4-3-2-1 grounding exercise",
    "deep_work": "a focused deep-work block",
    "yoga": "a gentle yoga or stretch session",
    "sound_therapy": "a brief sound-therapy track",
    "light_planning": "some light planning to set priorities",
    "rest": "real rest — step away from the screen",
    "movement": "a short walk or physical movement",
    "pause": "a mindful pause to reset",
}
_WHEN_DESC = {
    "now": "right now",
    "within_15_min": "within the next 15 minutes",
    "later_today": "a bit later today",
    "tonight": "tonight before you sleep",
    "tomorrow_morning": "first thing tomorrow morning",
}
_TEMPLATES = {
    "overwhelmed": (
        "You seem {s}. That's a lot to carry. Take a breath first. "
        "I'd suggest {a} — {w}. You don't have to figure it all out at once."
    ),
    "restless": (
        "Your mind seems {s} right now. "
        "Try {a} {w} — it can help you land before you leap."
    ),
    "calm": (
        "You're feeling {s} — that's a great state to build on. "
        "Use this window for {a} {w}."
    ),
    "focused": (
        "You seem {s}. Protect that clarity — "
        "dive into {a} {w}."
    ),
    "mixed": (
        "You seem {s}. That tension between states is valid. "
        "Try {a} {w} to surface what actually needs attention."
    ),
    "neutral": (
        "You're in a {s} space. A gentle nudge: {a} {w} could help "
        "you move with more intention."
    ),
}


def generate_message(state: str, intensity: int, action: str, when: str) -> str:
    tmpl = _TEMPLATES.get(state, "You seem {s}. Try {a} {w}.")
    s = _STATE_DESC.get(state, state)
    a = _ACTION_DESC.get(action, action)
    w = _WHEN_DESC.get(when, when)
    msg = tmpl.format(s=s, a=a, w=w)
    if intensity >= 4 and state in ("overwhelmed", "restless"):
        msg += " You've got this — one step at a time."
    return msg


# ── Batch engine ──────────────────────────────────────────────────────────────

class DecisionEngine:
    def decide_one(self, row: dict) -> tuple[str, str, str]:
        state = str(row.get("predicted_state", "neutral"))
        intensity = int(row.get("predicted_intensity", 3))
        tod = str(row.get("time_of_day", "afternoon"))
        stress = float(row.get("stress_level", 3) or 3)
        energy = float(row.get("energy_level", 3) or 3)

        action = get_what(state, intensity, stress, energy)
        when = get_when(state, intensity, tod, stress, energy)
        msg = generate_message(state, intensity, action, when)
        return action, when, msg

    def decide_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        results = [self.decide_one(row) for _, row in df.iterrows()]
        actions, whens, msgs = zip(*results)
        return pd.DataFrame({
            "what_to_do": actions,
            "when_to_do": whens,
            "message": msgs,
        })
