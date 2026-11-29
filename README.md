# Spacecraft Telemetry Health Assessment (Decision-Support System)

A **Human-in-the-Loop Ground Segment Decision-Support System** for satellite operations built on the European Space Agency (`ESA OPSSAT-AD`) flight benchmark.

---

## 🛰️ 1. System Overview

When a satellite passes over a ground station, telemetry downlinks as raw time-series sensor points (`data/segments.csv`) alongside a written log note from the duty operator (e.g., *"Battery dipping during eclipse, expected curve, watching it"*).

This system starts directly from **`segments.csv`**:
1. **`RawTelemetryIngestor` (`src/raw_ingestor.py`):** Ingests raw timestamped telemetry bursts, computes calibrated statistical features per channel on the fly (mean, variance, std, skewness, kurtosis, peak counts, differential variance), and generates the calibrated training baseline without relying on external pre-aggregations.
2. **Telemetry Engine (`src/telemetry_engine.py`):** Calibrates Tier 1A hard operational limits ($3.5\sigma$, quantile cutoffs, flatline detection) and fits Tier 1B Isolation Forests. Includes a pure-Python fallback mode if the compiled scikit-learn runtime is unavailable.
3. **Operator Note Context Parser (`src/context_parser.py`):** Parses operator free-text logs into auditable operational tags (expected events, physical symptoms, reassurance, ambiguity).
4. **Fusion & Uncertainty Engine (`src/fusion_engine.py`):** Multi-tier rule-based triage producing one of 4 severity states:
   - **`CRITICAL`** (Red): Unconditional flight safety guardrail breach (hard limit violation, sensor flatline, severe excursion). Overrides optimistic operator notes.
   - **`WATCH`** (Amber): Statistical drift mitigated by a known scheduled event (e.g., eclipse/rain fade) OR pro-actively escalated by operator physical symptoms (e.g., rough wheel, sluggish sensor).
   - **`UNCERTAIN`** (Purple): Borderline statistical readings coupled with missing (`""`) or ambiguous notes (*"feels off"*, *"weird"*). Suppresses false certainty and instructs the operator to inspect raw sensor waveforms.
   - **`NOMINAL`** (Green): Telemetry within calibrated $3.5\sigma$ operational envelopes with standard reassurance logs.
5. **Live Telemetry Simulator (`src/satellite_simulator.py`):** Generates continuous sensor readings at configurable intervals into an SQLite database (`data/live_telemetry.db`), with optional spike and flatline injection for testing.

> **Operational Constraint:** This is **advisory software, NOT an autonomous flight system**. Every action requires explicit operator confirmation or override logged to an immutable audit trail (`data/operator_audit_log.csv`).

---

## ⚡ 2. Performance & Validation Metrics

All models train locally on CPU in **< 8 seconds** with zero external API dependencies:
- **Single-Pass Inference Latency:** **7.06 ms** (satisfies `< 10 ms` requirement).
- **Held-Out Test Precision:** **70.31%**
- **Test Suite:** **8 tests** across 5 operational archetypes + 7 confidence/uncertainty scenarios — **all passing**.
- **Evaluation Dataset:** **529** multi-channel test passes across 5 operational archetypes.

---

## 📂 3. Project Structure

```
space_telementary/
├── data/
│   ├── segments.csv                      # Raw telemetry downlink (~19 MB, ~303k rows)
│   ├── calibrated_from_raw_segments.csv  # Computed features per channel per segment
│   ├── pass_notes_eval.csv               # Evaluation dataset with operator notes
│   ├── live_telemetry.db                 # SQLite DB for live simulator stream
│   └── operator_audit_log.csv            # Human decision audit trail (created by UI)
├── models/
│   └── layer1_artifacts.joblib           # Trained limits + Isolation Forest models
├── src/
│   ├── __init__.py
│   ├── raw_ingestor.py                   # Layer 0: Raw → calibrated features
│   ├── telemetry_engine.py               # Layer 1: Hard limits + IForest scoring
│   ├── context_parser.py                 # Layer 2: Operator note NLP
│   ├── fusion_engine.py                  # Layer 3: Multi-tier triage rules
│   ├── satellite_simulator.py            # Live telemetry generator (SQLite)
│   └── app.py                            # Layer 4: Streamlit operator console
├── tests/
│   ├── test_archetypes.py                # 5 operational archetype unit tests
│   ├── test_confidence_uncertainty.py    # 7 confidence/uncertainty scenario tests
│   ├── run_user_test_cases.py            # 6 user-provided benchmark cases
│   └── benchmark_latency.py             # End-to-end latency benchmark
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 🚀 4. Quick Start & Execution

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

> **Windows note:** scikit-learn requires the [Microsoft VC++ 2015–2022 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist). If it is not installed, the Telemetry Engine automatically falls back to a pure-Python statistical scoring mode (no Isolation Forest, Z-score heuristic instead).

### Step 2: Regenerate Calibrated Data (optional)
If `data/calibrated_from_raw_segments.csv` is missing or you want to rebuild it from raw segments:
```bash
python src/raw_ingestor.py
```

### Step 3: Retrain Layer 1 Models
Trains Tier 1A operational limits and Tier 1B Isolation Forests on nominal passes (`train == 1` & `anomaly == 0`), scores the held-out test split, and generates `data/pass_notes_eval.csv`:
```bash
python src/train_layer1.py
```

### Step 4: Run Test Suite
Verifies all 5 operational archetypes and 7 confidence/uncertainty scenarios:
```bash
python -m pytest tests/test_archetypes.py tests/test_confidence_uncertainty.py -v
```

### Step 5: Run Latency Benchmark
```bash
python tests/benchmark_latency.py
```

### Step 6: Launch the Streamlit Operator Console
```bash
python -m streamlit run src/app.py
```

### Step 7 (optional): Start Live Telemetry Simulator
In a separate terminal:
```bash
python src/satellite_simulator.py                     # nominal stream, 1 row every 5s
python src/satellite_simulator.py --spike random      # inject a >3.5σ spike
python src/satellite_simulator.py --flatline CADC0872 # inject a flatline
python src/satellite_simulator.py --reset             # wipe DB and start fresh
```

---

## 🖥️ 5. Operator Console Features

1. **Curated Demo Presets:** Dropdown in the sidebar allows 1-click loading of canonical cases:
   - *Example 1:* Safety Boundary Breach
   - *Example 2:* Eclipse False Alarm
   - *Example 3:* Unclear Reading
   - *Example 4:* Operator Symptom Report
   - *Example 5:* Healthy Nominal Pass
2. **Live Telemetry Mode:** Real-time scoring of sensor readings from the SQLite simulator with freeze/inspect/sign-off workflow.
3. **Interactive "What-If" Simulation:** Tweak any of the 9 channels' mean values or edit the operator log live to observe instant re-triage, confidence adjustments, and reasoning updates.
4. **Auditable Reasoning Breakdown:** Explains exactly why a recommendation was made, citing specific channels, bounds, and keywords.
5. **Visual Waveform Verification:** Interactive Plotly chart displaying raw downlinked points against nominal baseline ($\mu$) and $\pm 3.5\sigma$ operational limits.
6. **Human-in-the-Loop Audit Log:** Operator can `[Confirm]` or `[Override]` system output with a mandatory justification, recording all decisions to `data/operator_audit_log.csv`.

---

## 🔬 6. Fusion Engine Priority Rules

| Priority | Rule | Trigger | Severity | Confidence |
|----------|------|---------|----------|------------|
| 1 | Unconditional Safety Guardrail | Hard limit breach or sensor flatline | **CRITICAL** | 0.99 |
| 2 | Contextual Mitigation | Statistical drift + known event in note | **WATCH** | 0.85 |
| 2B | Unmitigated Statistical Drift | Statistical drift, no explanation | **WATCH** | 0.78 |
| 3 | Genuine Uncertainty Escalation | Borderline score + ambiguous/missing note | **UNCERTAIN** | 0.45 |
| 4 | Human Symptom Escalation | Nominal telemetry + operator concern | **WATCH** | 0.80 |
| 5 | Routine Nominal | All channels within envelopes | **NOMINAL** | 0.92 |

> **Key design principle:** Rule 1 is unconditional — no operator note can override a hard-limit breach. Confidence reflects *evidence strength*, not spacecraft safety probability. Confidence is never 1.00.

---

## 📊 7. Data Flow

```
segments.csv (raw)
    │
    ▼
raw_ingestor.py ──► calibrated_from_raw_segments.csv
    │
    ▼
train_layer1.py ──► models/layer1_artifacts.joblib
                     + data/pass_notes_eval.csv
    │
    ▼
telemetry_engine.py (Tier 1A/1B scoring)
    +
context_parser.py   (operator note parsing)
    │
    ▼
fusion_engine.py    (multi-tier triage)
    │
    ▼
app.py              (Streamlit operator console)
```

---

## 📦 8. ZIP Distribution Notes

If you received this project as a `.zip` file (instead of cloning from GitHub), **you already have all required files** — no git pull needed.

**What's included:**
- All Python source files (`src/`, `tests/`)
- Raw telemetry (`data/segments.csv`)
- Pre-computed features (`data/calibrated_from_raw_segments.csv`)
- Evaluation dataset (`data/pass_notes_eval.csv`)
- Trained models (`models/layer1_artifacts.joblib`)
- `requirements.txt`

**What you need to install:**
```bash
pip install -r requirements.txt
```

**Then run:**
```bash
# Train models (if using fresh data)
python src/train_layer1.py

# Run tests
python -m pytest tests/test_archetypes.py tests/test_confidence_uncertainty.py -v

# Launch operator console
python -m streamlit run src/app.py
```

**Live telemetry simulator (optional, separate terminal):**
```bash
python src/satellite_simulator.py
```

---

## ⚠️ 9. Known Limitations

- **Low recall (36.3%):** System prioritizes precision (69.5%) to avoid alert fatigue; ~64% of statistical anomalies are missed by design.
- **No temporal trend analysis:** Each pass scored independently — cannot detect slow drift over time.
- **Hard limits only catch 3.5σ breaches:** Subtle degradation (e.g., 2.5σ) may never trigger a hard breach.
- **No ground-truth feedback loop:** Operator confirmations are logged but never used to retrain the model.
- **Context parser is rule-based, not semantic:** Uses simple keyword regex; misses synonyms and false positives.
- **Single-pass window for live telemetry:** May miss fast transient events depending on sampling rate.

---

## 📜 10. License & Attribution

Built using the ESA OPSSAT-AD benchmark dataset.  
Copyright © 2026 — Space Telemetry Elementary.
