# EDGE_PLAN.md — Mobile / On-Device Deployment Plan

> **Part 8 of the ArvyaX ML Internship Assignment**  
> How the ArvyaX system would run on mobile or edge devices.

---

## 1 — Current System Footprint

| Component | Size |
|---|---|
| TF-IDF vocabulary (500 features) | ~50 KB |
| XGBoost state classifier (~300 trees) | ~1.5 MB |
| XGBoost intensity classifier (~250 trees) | ~1.2 MB |
| Preprocessor (scalers, encoders) | ~20 KB |
| **Total** | **≈ 3 MB** |

This already fits comfortably on mobile. No server required.

---

## 2 — Deployment Architecture (Mobile)

```
User Input (journal text + metadata)
            │
            ▼
┌───────────────────────────┐
│  On-Device Pipeline       │  ← runs entirely on phone, no internet needed
│                           │
│  1. Text Cleaning         │  lightweight regex (~2 KB)
│  2. TF-IDF Transform      │  pre-fitted vocabulary loaded from disk
│  3. Feature Assembly      │  fast column concat
│  4. XGBoost Inference     │  ONNX or native pkl, <50ms
│  5. Decision Engine       │  pure Python rule table, <1ms
│  6. Uncertainty Score     │  arithmetic, <1ms
│  7. Message Generator     │  template fill, <1ms
└───────────────────────────┘
            │
            ▼
Output displayed in app UI
```

### Platforms

| Platform | Runtime | Integration |
|---|---|---|
| Android | Python (via Chaquopy) or ONNX Runtime for Android | JNI / Kotlin wrapper |
| iOS | Core ML (export XGBoost → CoreML via `coremltools`) | Swift/Obj-C wrapper |
| React Native | ONNX Runtime React-Native | JS + native modules |
| Flutter | ONNX via `flutter_onnx_runtime` plugin | Dart + platform channel |

---

## 3 — Model Optimisation Steps

### Step A — Export to ONNX
```python
# Convert XGBoost → ONNX for cross-platform inference
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
onnx_model = convert_sklearn(state_model.model, initial_types=[('X', FloatTensorType([None, n_features]))])
with open('models/state_model.onnx', 'wb') as f:
    f.write(onnx_model.SerializeToString())
```
ONNX Runtime is available on Android, iOS, and WebAssembly — one export for all.

### Step B — Model Size Reduction
| Technique | Size Impact | Accuracy Impact |
|---|---|---|
| Reduce TF-IDF to 200 features | −60% text vectors | −1–2% accuracy |
| Reduce XGBoost to 100 trees | −65% model | −2–3% accuracy |
| Quantise weights to int8 | −50% ONNX | negligible (<0.5%) |
| Prune low-importance features (top-100) | −40% combined | −1–2% accuracy |

**Target after optimisation**: ~600 KB total — well within app store limits.

### Step C — Vocabulary Compression
Replace full TF-IDF with:
- Hash trick (sklearn `HashingVectorizer`, n=256) — no vocabulary file needed.
- Or ship a static word2idx JSON (~50 KB for top-500 words).

---

## 4 — Latency Budget (on-device)

| Step | Estimated time (mid-range Android, 2024) |
|---|---|
| Text cleaning | < 2 ms |
| TF-IDF transform (500 features) | < 10 ms |
| ONNX inference (100-tree XGBoost) | < 30 ms |
| Decision engine | < 1 ms |
| Uncertainty computation | < 1 ms |
| **Total end-to-end** | **< 45 ms** |

Target UX latency: under 200 ms — easily achieved.

---

## 5 — Offline-First Design

```
App Startup:
  Load models from local storage (first-time download, ~3 MB via app update)
  Initialize TF-IDF vocabulary
  Warm up ONNX session

Session Flow:
  User writes reflection → local inference → result displayed
  If network available: optionally upload encrypted metadata for model improvement
  All personally identifiable text stays on device — never uploaded
```

**Privacy**: Journal text is sensitive. The system is designed so text **never leaves the device**. Only anonymised aggregate patterns (state distribution, not raw text) may be optionally synced.

---

## 6 — Tradeoffs

| Consideration | On-Device | Cloud |
|---|---|---|
| Latency | < 50 ms | 100–500 ms (network) |
| Privacy | ✓ Text stays local | Text sent to server |
| Model updates | App update required | Instant server deploy |
| Model capability | Smaller models only | Unlimited size |
| Offline use | ✓ Works always | ✗ Requires internet |
| Battery | Small drain (~0.1%) | None (offloaded) |
| Personalisation | Hard (no server) | Easy (user history) |

**Decision**: For a mental wellness app, on-device wins on privacy and availability. A hybrid approach — on-device for inference, cloud for periodic model refresh — is the recommended production design.

---

## 7 — Upgrade Path (Future)

| Stage | Model | Size | Notes |
|---|---|---|---|
| V1 (current) | TF-IDF + XGBoost | ~3 MB | Ships now |
| V2 | DistilBERT (quantised) + XGBoost meta head | ~65 MB | Better text understanding |
| V3 | MobileBERT fine-tuned | ~25 MB | Faster than DistilBERT on mobile |
| V4 | On-device SLM (Phi-2 quantised) | ~1.5 GB | Full conversational support |

For V2+, use `transformers.onnx` export with dynamic quantisation:
```bash
python -m transformers.onnx --model distilbert-base-uncased --feature sequence-classification models/onnx/
```

---

## 8 — Model Refresh Strategy

1. **Periodic batch update**: Monthly retrain on new labelled data, push ONNX as app delta update.
2. **On-device fine-tuning** (V2+): Collect 50 explicit feedback signals per user; adapt last layer locally using federated learning (no raw data leaves device).
3. **A/B testing**: Ship two model versions to user cohorts; measure real-world satisfaction metrics.

---

## 9 — Robustness on Edge

| Scenario | Handling |
|---|---|
| Very short text ("ok") | Short-text fallback: metadata-only inference |
| Missing sleep/energy fields | Mean imputation baked into model artefact |
| First-time user (no history) | Default priors; `uncertain_flag=1` on first session |
| Low-memory device (<1 GB RAM) | 200-feature TF-IDF + 100-tree model variant |
| Airplane mode | Fully functional (local inference only) |
| Corrupted model file | Fall back to rule-based-only system (no ML error) |
