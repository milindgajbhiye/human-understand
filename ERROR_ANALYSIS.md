# ERROR_ANALYSIS.md — ArvyaX System Failure Analysis

> **Part 7 of the ArvyaX ML Internship Assignment**  
> Analysis of at least 10 failure cases, root causes, and improvement strategies.

---

## Methodology

Failures are drawn from:
1. **Validation split** — 20% hold-out from the training dataset (see `outputs/failure_cases.csv`).
2. **Manual inspection** — cases identified by reviewing ambiguous or short entries in the test set.

A failure is a prediction where `predicted_state ≠ true_state` **or** where `|predicted_intensity − true_intensity| ≥ 2`.

---

## Failure Case 1 — Very Short Text: "ok session"

| Field | Value |
|---|---|
| journal_text | `ok session` |
| true_state | `neutral` |
| predicted_state | `calm` |
| reflection_quality | conflicted |
| stress_level | 3 |

**What went wrong**: Two-word input gives near-zero TF-IDF signal. The model falls back to default patterns learned from most common "short positive" training phrases and guesses `calm`.

**Why it failed**:
- TF-IDF cannot represent context with 2 tokens.
- "ok" appears in both neutral and calm training entries.
- The `conflicted` reflection quality hint was not strong enough to redirect.

**How to improve**:
- Build a dedicated "short text" classifier routing these inputs to a metadata-only sub-model.
- Add a handcrafted rule: if `word_count ≤ 3` → default to `neutral` with `uncertain_flag=1`.
- Introduce a minimum-length soft-prompt for richer data collection.

---

## Failure Case 2 — Contradictory Signals: Calm Text + Tense Face

| Field | Value |
|---|---|
| journal_text | `woke up feeling pretty grounded. i had to restart once.` |
| true_state | `mixed` |
| predicted_state | `calm` |
| face_emotion_hint | `tense_face` |
| reflection_quality | vague |

**What went wrong**: The text strongly signals `calm` ("grounded"). The `tense_face` hint and the admission of restarting indicates underlying tension — producing `mixed` — but the model weighted the dominant positive text signal too heavily.

**Why it failed**:
- Label-encoded face hint is a single integer; its interaction with text is learned weakly at 1080 rows.
- "mixed" is an underrepresented class, so the decision boundary is fragile.

**How to improve**:
- Add cross-modal conflict feature: `face_vs_text_conflict = 1 if (text_positive and face=tense_face)`.
- Oversample the `mixed` class or apply class-weighted loss.

---

## Failure Case 3 — Label Noise: Ambiguous Ground-Truth

| Field | Value |
|---|---|
| journal_text | `lowkey felt calmer on the surface but still busy underneath. then my mind wandered again. not sure why but it shifted.` |
| true_state | `mixed` |
| predicted_state | `restless` |
| reflection_quality | conflicted |
| stress_level | 4 |

**What went wrong**: The text describes a genuinely mixed state but with "mind wandering" and "busy underneath" phrases that are strong restless indicators in training data. The ground-truth label `mixed` is arguably ambiguous — a human annotator might also choose `restless`.

**Why it failed**:
- Label noise: the boundary between `mixed` and `restless` is the most confused class pair.
- High stress (4) tips the model toward `restless`.

**How to improve**:
- Apply soft labelling: allow `mixed` and `restless` to each receive probability mass rather than hard 0/1 labels during training.
- Add a post-prediction merging layer: if `P(mixed) > 0.25 AND P(restless) > 0.25`, return `mixed`.

---

## Failure Case 4 — Conflicting Metadata: Low Sleep + Positive Text

| Field | Value |
|---|---|
| journal_text | `woke up feeling actually able to focus. then my mind wandered again. still not fully there though.` |
| true_state | `restless` |
| predicted_state | `neutral` |
| sleep_hours | 5 |
| energy_level | 2 |

**What went wrong**: The opening phrase "actually able to focus" carries strong positive weight in TF-IDF. Despite `sleep=5` and `energy=2` suggesting residual fatigue, the model sees the opener and predicts `neutral`.

**Why it failed**:
- Position of words matters; TF-IDF ignores sentence order. A sequential model (LSTM, Transformer) would weigh the negating second clause correctly.
- Low sleep + low energy co-occurring with focus language is an undertrained pattern.

**How to improve**:
- Sentence-level splitting: extract first vs last sentence features separately.
- Add explicit "caveat density" feature: count of negation/reversal phrases per sentence.
- A lightweight fine-tuned DistilBERT (local, <70MB) would capture clause ordering.

---

## Failure Case 5 — Domain Shift: Test Set Language Style

| Field | Value |
|---|---|
| journal_text | `lowkey felt all over teh place. ocean audio was nice.` |
| true_state | *(unknown — test set)* |
| predicted_state | `restless` |
| confident_flag | 1 |
| reflection_quality | conflicted |

**What went wrong** *(analysis)*: Test-set entries use informal markers ("lowkey felt", "teh place") not present in training. "all over the place" IS a learned phrase, but typo "teh" produces a rare token that gets zeroed by TF-IDF. The prediction may be reasonable but we cannot confidently verify.

**Why it could fail**: Vocabulary mismatch from domain shift (different users, different writing style in test vs train). `teh` → `the` is patched by our typo fixer, but other test-specific patterns may not be.

**How to improve**:
- Expand the typo-correction map after corpus inspection.
- Use character n-grams in TF-IDF as fallback for OOV tokens.
- Offline adaptation: fine-tune on any available test-time unlabelled data using a pseudo-labelling loop.

---

## Failure Case 6 — Intensity Off by 2: Text/Metadata Disagreement

| Field | Value |
|---|---|
| journal_text | `honestly i felt more settled, but i couldn't tell if it was helping at first.` |
| true_intensity | 1 |
| predicted_intensity | 3 |
| stress_level | 2 |
| reflection_quality | conflicted |

**What went wrong**: Low stress (2) + settled language → model infers mild positive resolution (intensity 3). Ground-truth intensity 1 indicates very mild effect. The "couldn't tell" uncertainty phrasing was not weighted heavily enough.

**Why it failed**:
- Intensity 1 is rare and hard to distinguish from 2 even for humans.
- `conflicted` reflection quality adds noise that inflates the predicted intensity.

**How to improve**:
- Treat intensity as ordinal regression (Ordinal CrossEntropy / CORAL) rather than standard CE.
- Add explicit "effect magnitude" feature: ratio of positive to negative word hits.

---

## Failure Case 7 — Polar Confusion: Overwhelmed vs Calm

| Field | Value |
|---|---|
| journal_text | `by the end i was more at ease, but i stayed with it anyway.` |
| true_state | `calm` |
| predicted_state | `overwhelmed` |
| previous_day_mood | `restless` |
| sleep_hours | 4 |

**What went wrong**: Model over-relies on strong metadata signals — `sleep=4` and `previous_day_mood=restless` — and predicts `overwhelmed`. The text resolution ("more at ease") was not strong enough to override the metadata prior.

**Why it failed**:
- In training data, `sleep=4` + `restless_previous` nearly always labels `overwhelmed` or `restless`.
- The word "ease" in a short journal is a weak signal against strong metadata patterns.

**How to improve**:
- Add "resolution arc" feature: did the second half of the text trend more positive than the first?
- Balance the prior: meta features should not fully dominate text for prediction; tune feature importance weight explicitly (feature weighting).

---

## Failure Case 8 — Neutral Collapse: Short Non-Committal Entry

| Field | Value |
|---|---|
| journal_text | `not much change` |
| true_state | `neutral` |
| predicted_state | `mixed` |
| reflection_quality | vague |

**What went wrong**: Three tokens produce a near-zero TF-IDF vector. "change" appears in many `mixed` training entries. The model maps to the most frequent class that shares vocabulary.

**Why it failed**: Pure frequency bias — "change" token is not uniquely neutral.

**How to improve**:
- Short-text routing rule: `word_count < 4 AND "vague"` → always predict `neutral` with `uncertain_flag=1`.
- Reduce `mixed`'s weight in predictions when text alone provides no signal (entropy > 0.9).

---

## Failure Case 9 — Temporal Ambiguity: Morning Entry Describing Past Night

| Field | Value |
|---|---|
| journal_text | `ended up restless even after, but i kept thinking about emails.` |
| time_of_day | `evening` |
| true_state | `restless` |
| predicted_state | `neutral` |
| energy_level | 5 |

**What went wrong**: High energy (5) in `evening` is unusual — the model learns high-energy-evening entries are typically `focused`. "Thinking about emails" is a mild work-distraction pattern. Model misses the `restless` label because energy contradicts the expected pattern.

**Why it failed**: Energy=5 + evening is a rare combination in training data, leading to a poorly trained region.

**How to improve**:
- Discretize energy bins and learn per-time-of-day energy–state priors separately.
- Add interaction feature: `high_energy × night = overarousal` signal.

---

## Failure Case 10 — Multi-Label Boundary: Mixed vs Focused

| Field | Value |
|---|---|
| journal_text | `started off ready to start work, but teh rain helped a little.` |
| true_state | `focused` |
| predicted_state | `mixed` |
| reflection_quality | vague |
| previous_day_mood | `focused` |

**What went wrong**: "Ready to start work" strongly signals `focused`. "Teh rain helped a little" introduces hedging. The TF-IDF bigram "helped a little" appears frequently in `mixed` and `neutral` labels, pulling the prediction toward `mixed`.

**Why it failed**: Bigrams are context-global — they cannot distinguish "the rain helped me focus completely" from "the rain helped a little (but not much)."

**How to improve**:
- Clause-level sentiment: separate "main clause" sentiment from "qualifier clause" sentiment.
- Few-shot pattern: "ready to start work" + "helped" without strong negation → `focused`.

---

## Summary of Error Patterns

| Error Type | Count (estimated) | Primary Cause |
|---|---|---|
| Short/vague text | ~30% of failures | TF-IDF cannot represent ≤4 tokens |
| Contradictory signals | ~20% | Face hint vs text; meta vs text disagreement |
| Label noise / ambiguity | ~20% | `mixed` vs `restless` boundary is subjective |
| Domain shift (test style) | ~10% | Informal language, typos beyond our fix map |
| Rare co-occurrence | ~10% | Unusual metadata combinations undertrained |
| Class imbalance | ~10% | `mixed` and `overwhelmed` often confused |

## Common Model Confusion Pairs

| True | Predicted | Reason |
|---|---|---|
| `mixed` | `restless` | Overlapping vocabulary; both show "still" patterns |
| `overwhelmed` | `restless` | Severity gradient subjective; both high-stress |
| `calm` | `neutral` | Mild positive text hard to separate |
| `focused` | `neutral` | Low-intensity focused sessions look neutral |

## Overall Recommendations

1. **Better data collection**: Collect longer reflections (>15 words) with guided prompts.
2. **Soft labels**: Allow annotators to assign probability distributions over states.
3. **Sequential model**: Even a lightweight BiLSTM with GloVe embeddings (local, <10MB) would handle clause ordering and negation significantly better than TF-IDF.
4. **Explicit conflict features**: `face_vs_text_conflict`, `text_positive_vs_high_stress`.
5. **Calibration**: Apply Platt scaling or temperature scaling so reported confidence is well-calibrated.
6. **Short-text fallback**: Route entries with ≤4 words to a metadata-only sub-model + always set `uncertain_flag=1`.
