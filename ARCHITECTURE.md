# SignBridge Architecture

SignBridge is an assistive two-way communication kiosk bridging Indian Sign Language (ISL) and spoken/text communication with physical robotic hand actuation.

```text
                           ┌──────────────────────────────────────────────┐
                           │          KIOSK PRESENTATION LAYER            │
                           │     React 19 + Vite (SignBridgeKiosk)        │
                           └──────┬────────────────────────────────┬──────┘
                                  │                                │
            126 Landmark Floats   │                                │ Spoken / Typed Text
            (Left + Right Hand)   │                                │
                                  ▼                                ▼
┌──────────────────────────────────────────┐    ┌──────────────────────────────────────────┐
│      PERCEPTION ENGINE (Path 1)          │    │       ACTUATION ENGINE (Path 2)          │
│    Flask (:5000) + WebSocket (:5001)     │    │       LLM Simplifier + Hardware Driver   │
│                                          │    │                                          │
│ 1. Hybrid Alphabet: 0.90 XGB + 0.10 STGCN│    │ 1. LLM Keyword Simplification            │
│ 2. Temporal Conformer (58 ISL Words)     │    │    (Groq -> Gemini -> Local Fallback)    │
│ 3. LLM Refinement (Groq -> Gemini)       │    │ 2. PySerial USB Driver (Arduino 9600b)   │
│ 4. Web Speech API (Audio TTS Output)     │    │ 3. Dual Robotic Hands (10x SG90 Servos)  │
└──────────────────────────────────────────┘    └──────────────────────────────────────────┘
```

---

## 1. Perception Engine (`backend/services/`)

- **Input**: `42` 3D landmarks `(x, y, z)` from MediaPipe Holistic/Hands tracking (`126` normalized float features) plus optional upper-body anchors (`15` floats: nose, shoulders, elbows).
- **Transport**: Bidirectional WebSocket (`ws://127.0.0.1:5001` / `/ws` proxy) with seamless HTTP REST fallback (`POST /api/translate`, `POST /api/translate/word`).
- **Classification Pipeline**:
  1. **Alphabet Classifier** ([translator_model.py](backend/services/translator_model.py)): Calibrated hybrid ensemble blending XGBoost (`208`-D geometric invariants) + Anatomical ST-GCN (`T=0.45`, `0.90 * XGB + 0.10 * ST-GCN`) with per-class `CentroidValidator`, `top_k` ambiguity output, and heuristic fallback.
  2. **Temporal Word Classifier** ([word_recognizer.py](backend/services/word_recognizer.py)): `30`-frame sequence (`252`-D two-stream body-anchored + wrist-centered features) classified by `TemporalConformerWordClassifier` across `58` classes (including `NONE` idle filtering) with vectorized NumPy motion gating.
  3. **Sentence Refinement**: Converts raw gloss strings + `top_k` alternatives into natural spoken English via [llm_provider.py](backend/services/llm_provider.py) (`groq_manager.py` → `gemini_manager.py` → deterministic local fallback).

---

## 2. Presentation Layer (`src/`)

- **Splash & Deferred Mount** ([SignBridgeSplash.jsx](src/components/SignBridgeSplash.jsx), [App.jsx](src/App.jsx)): Uniform `4.0s` compositor-only (`transform` + `opacity`) reveal (`is-lite` simplifies layers on constrained devices without changing duration); `SignBridgeKiosk` mounts underneath at `70%` (`2.8s`) while hidden with `content-visibility: auto`.
- **Tracking & Overlay** ([useHandDetection.js](src/hooks/useHandDetection.js), [HandTrackingOverlay.jsx](src/components/SignLanguageAssistant/HandTrackingOverlay.jsx)): Uses `requestVideoFrameCallback` sync, One-Euro smoothing (`LandmarkSmoother`) with `4`-frame occlusion coasting, and `rawLandmarksRef` zero-lag canvas rendering.
- **State Machine & UI** ([useGestureRecognition.js](src/hooks/useGestureRecognition.js), [HumanPanel.jsx](src/components/HumanPanel.jsx), [RobotPanel.jsx](src/components/RobotPanel.jsx)): Manual Send is default (`autoSendEnabled = false`); live buffer, lazy-loaded `GestureReferenceSheet`, Web Speech TTS, and voice/keyboard inputs.
- **Dev Demo Hotkeys** (`Space`, `H`/`1`, `R`/`2`, `C` in dev or with `Alt`; `F` for fullscreen camera).

---

## 3. Actuation Layer ([arduino_serial.py](backend/services/arduino_serial.py))

- **Communication**: PySerial at `9600` baud sending `10`-element JSON servo angle vectors:
  `[L_thumb, L_index, L_middle, L_ring, L_pinky, R_thumb, R_index, R_middle, R_ring, R_pinky]`
- **Mechanical Bounds**: SG90 micro servos calibrated from `0°` (open/extended) to `180°` (closed/flexed).
- **Execution Flow**: Spoken/typed text → `/api/llm/simplify` keyword glosses → background `/api/robot/sign` actuation.
