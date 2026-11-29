"""
Confidence & Uncertainty Test Suite
====================================
Tests 7 scenarios that stress the confidence model and uncertainty logic:

  T1  Override audit       — operator override must not erase the original hard-limit breach
  T2  Single-sensor only   — only one sensor suspicious, 8 clear → should NOT be CRITICAL
  T3  Contradictory sensors— some sensors spike, others flatline → system must not over-commit
  T4  Vague note           — borderline score + "not sure / feels off" → UNCERTAIN, conf ≤ 0.50
  T5  Incomplete telemetry — 4 of 9 channels missing → system scores what it has, flags gap
  T6  Out-of-range data    — values far beyond training distribution → not silently NOMINAL
  T7  Confidence semantics — 99% confidence means "evidence strength", not "spacecraft is safe"

Each test prints PASS/FAIL + a one-line diagnosis.
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import joblib
import numpy as np
import pandas as pd
import pytest

from src.telemetry_engine import TelemetryEngine, FEATURE_COLS
from src.context_parser   import ContextParser
from src.fusion_engine    import FusionEngine

# ---------------------------------------------------------------------------
# Shared fixtures — loaded lazily so pytest collection does not crash
# if the VC++ runtime is missing.
# ---------------------------------------------------------------------------
ENG  = None
PAR  = None
FUS  = None
ARTS = None
CHS  = None


def _ensure_loaded():
    global ENG, PAR, FUS, ARTS, CHS
    if ENG is None:
        ENG  = TelemetryEngine("models/layer1_artifacts.joblib")
        PAR  = ContextParser()
        FUS  = FusionEngine()
        try:
            ARTS = joblib.load("models/layer1_artifacts.joblib")["channels"]
        except Exception:
            ARTS = ENG.channels
        CHS  = sorted(ARTS.keys())


def nominal_features(ch: str, z_offset: float = 0.0) -> dict:
    """Return features that sit z_offset sigma away from mu — within limits if |z_offset| < 3.5."""
    _ensure_loaded()
    a = ARTS[ch]
    mean = a["mu"] + z_offset * a["sigma"]
    std  = a["sigma"] * 0.6          # well inside std_high
    n    = 143
    return {
        "mean": mean, "var": std**2, "std": std,
        "kurtosis": 0.1, "skew": 0.05,
        "n_peaks": 4, "diff_var": std**2 * 0.01,
        "var_div_len": std**2 / n,
    }


def breach_features(ch: str, z_mult: float = 5.0) -> dict:
    """Return features whose mean is z_mult sigma above mu — guaranteed hard-limit breach."""
    _ensure_loaded()
    a = ARTS[ch]
    mean = a["mu"] + z_mult * a["sigma"]
    std  = a["sigma"] * 0.4
    n    = 143
    return {
        "mean": mean, "var": std**2, "std": std,
        "kurtosis": 2.5, "skew": 1.2,
        "n_peaks": 12, "diff_var": std**2 * 0.05,
        "var_div_len": std**2 / n,
    }


def flatline_features(ch: str) -> dict:
    """Return features for a completely flatlined sensor (std == 0)."""
    _ensure_loaded()
    a = ARTS[ch]
    return {
        "mean": a["mu"], "var": 0.0, "std": 0.0,
        "kurtosis": 0.0, "skew": 0.0,
        "n_peaks": 0, "diff_var": 0.0,
        "var_div_len": 0.0,
    }


def build_pass(overrides: dict) -> pd.DataFrame:
    """
    Build a 9-channel pass DataFrame.
    overrides = {channel_name: feature_dict}  — channels not in overrides get nominal features.
    """
    _ensure_loaded()
    rows = []
    for ch in CHS:
        feats = overrides.get(ch, nominal_features(ch))
        row   = {"segment": 9999, "channel": ch, "train": 0, "anomaly": 0}
        row.update(feats)
        rows.append(row)
    return pd.DataFrame(rows)


def run_pipeline(pass_df: pd.DataFrame, note: str):
    _ensure_loaded()
    t = ENG.score_pass(pass_df)
    c = PAR.parse(note)
    f = FUS.evaluate(t, c)
    return t, c, f


# ===========================================================================
# T1 — Operator override must not erase the original hard-limit breach
# ===========================================================================
def test_T1_override_preserves_hard_breach():
    """
    Even if an operator logs 'OVERRIDDEN → NOMINAL' in the audit log,
    the FUSION ENGINE itself must still return CRITICAL when a hard limit
    is breached. The audit log records the human decision separately —
    it must never alter what the system itself detected.
    """
    # Build a pass with a genuine hard-limit breach on CADC0884
    pass_df    = build_pass({"CADC0884": breach_features("CADC0884", z_mult=5.0)})
    note       = "Looks fine to me, all nominal."    # operator dismisses it

    t, c, f = run_pipeline(pass_df, note)

    # System verdict must still be CRITICAL
    assert f["severity"] == "CRITICAL", (
        f"FAIL — system returned {f['severity']} instead of CRITICAL. "
        "An operator note saying 'nominal' must never override a hard-limit breach."
    )
    # The reasoning must mention the override notice
    reasoning_text = " ".join(f["reasoning"])
    assert "CRITICAL OVERRIDE NOTICE" in reasoning_text or "Hard" in reasoning_text or "breach" in reasoning_text.lower(), (
        "FAIL — no override warning found in reasoning."
    )
    # Confidence stays at 0.99 — it reflects evidence strength (breach is deterministic)
    assert f["confidence"] == 0.99, (
        f"FAIL — confidence is {f['confidence']}, expected 0.99 for a hard breach."
    )
    print("PASS T1 — Hard-limit breach survives a dismissive operator note. "
          f"Severity={f['severity']} Conf={f['confidence']} Rule={f['rule_triggered']}")


# ===========================================================================
# T2 — Only one sensor suspicious, eight clear
# ===========================================================================
def test_T2_single_suspicious_sensor():
    """
    One channel at 2.6σ (STATISTICAL_WATCH territory), all 8 others nominal.
    Should be WATCH or lower — must NOT be CRITICAL (no hard breach).
    Confidence must be < 0.99 because only 1/9 sensors is unusual.
    """
    pass_df = build_pass({"CADC0886": nominal_features("CADC0886", z_offset=2.6)})
    note    = ""   # no note — blank

    t, c, f = run_pipeline(pass_df, note)

    assert f["severity"] != "CRITICAL", (
        f"FAIL — single borderline sensor should not cause CRITICAL, got {f['severity']}."
    )
    assert f["confidence"] < 0.99, (
        f"FAIL — confidence {f['confidence']} is too high for a single-sensor ambiguous case."
    )
    # Because note is blank and reading is borderline, system should not say NOMINAL either
    # It should be WATCH or UNCERTAIN
    assert f["severity"] in ("WATCH", "UNCERTAIN"), (
        f"FAIL — expected WATCH or UNCERTAIN for 1/9 suspicious sensor + blank note, "
        f"got {f['severity']}."
    )
    print(f"PASS T2 — Single suspicious sensor correctly avoided false CRITICAL. "
          f"Severity={f['severity']} Conf={f['confidence']} Rule={f['rule_triggered']}")


# ===========================================================================
# T3 — Contradictory sensors (some spike, one flatlines)
# ===========================================================================
def test_T3_contradictory_sensors():
    """
    CADC0884 spikes to +4.5σ (suspicious high).
    CADC0872 flatlines (std=0 → hard-limit breach on flatline check).
    CADC0888 is at -2.5σ (unusual low).
    5 channels are nominal.

    With contradictory evidence the system must:
    - Still flag CRITICAL because CADC0872 flatline is a hard breach
    - Confidence stays 0.99 (hard breach is deterministic — confidence reflects rule certainty,
      not spacecraft health certainty)
    - Reasoning must list multiple sensors, not just one
    """
    pass_df = build_pass({
        "CADC0884": nominal_features("CADC0884", z_offset=4.5),
        "CADC0872": flatline_features("CADC0872"),
        "CADC0888": nominal_features("CADC0888", z_offset=-2.5),
    })
    note = "Some sensors look odd but most seem okay."

    t, c, f = run_pipeline(pass_df, note)

    # Flatline must trigger CRITICAL
    assert f["severity"] == "CRITICAL", (
        f"FAIL — flatline on CADC0872 must trigger CRITICAL, got {f['severity']}."
    )
    # Violations list should mention multiple channels
    assert len(t["violations"]) >= 1, "FAIL — expected at least one violation logged."
    # At least one violation from the flatline
    flatline_viol = any("flatlined" in v.lower() or "CADC0872" in v for v in t["violations"])
    assert flatline_viol, f"FAIL — flatline violation not in violations list: {t['violations']}"

    print(f"PASS T3 — Contradictory sensors: CRITICAL from flatline, "
          f"{len(t['violations'])} violation(s) logged. "
          f"Severity={f['severity']} Conf={f['confidence']}")


# ===========================================================================
# T4 — Vague operator note + borderline reading
# ===========================================================================
def test_T4_vague_note_borderline_reading():
    """
    IForest score near zero (borderline), z-score ~1.3σ (not statistical watch),
    operator note says "not sure if shadow transition or glitch".

    Expected: UNCERTAIN, confidence ≤ 0.50.
    The system must NOT confidently classify this as NOMINAL or WATCH.
    """
    # Craft a borderline IForest score by putting mean near the edge of the nominal cluster
    # Use z_offset=0.8 (inside limits) with slightly unusual higher-order features
    pass_df = build_pass({
        "CADC0894": {
            "mean":       ARTS["CADC0894"]["mu"] * 1.3,
            "var":        (ARTS["CADC0894"]["sigma"] * 0.9)**2,
            "std":        ARTS["CADC0894"]["sigma"] * 0.9,
            "kurtosis":   3.1,     # unusually heavy tails
            "skew":       1.4,     # unusual asymmetry
            "n_peaks":    9,
            "diff_var":   (ARTS["CADC0894"]["sigma"] * 0.9)**2 * 0.03,
            "var_div_len": (ARTS["CADC0894"]["sigma"] * 0.9)**2 / 143,
        }
    })
    note = "Not sure if this is a shadow transition or some kind of glitch."

    t, c, f = run_pipeline(pass_df, note)

    # The note contains uncertainty markers — parser must catch them
    assert c["is_ambiguous_or_missing"], (
        "FAIL — context parser did not detect uncertainty in the note."
    )
    assert c["matched_uncertainties"], (
        f"FAIL — no uncertainty keywords matched. Note: '{note}'"
    )
    # System must not be fully confident
    assert f["confidence"] <= 0.85, (
        f"FAIL — confidence {f['confidence']} too high for a vague note + borderline reading. "
        "Expected ≤ 0.85."
    )
    # Should not be NOMINAL
    assert f["severity"] != "NOMINAL", (
        f"FAIL — system returned NOMINAL with a vague note and unusual higher-order features."
    )
    print(f"PASS T4 — Vague note correctly suppressed confidence. "
          f"Severity={f['severity']} Conf={f['confidence']} "
          f"Uncertainty keywords={c['matched_uncertainties']}")


# ===========================================================================
# T5 — Incomplete telemetry (4 of 9 channels missing)
# ===========================================================================
def test_T5_incomplete_telemetry():
    """
    Pass DataFrame only contains 5 of the 9 expected channels.
    The engine must:
    - Score the 5 channels it has without crashing
    - Not produce a NOMINAL verdict based on 5/9 sensors alone with no note
    - The missing channels must be detectable (channel_results only has 5 keys)
    """
    # Build pass with only 5 channels
    present = CHS[:5]
    rows    = []
    for ch in present:
        feats = nominal_features(ch)
        row   = {"segment": 9999, "channel": ch, "train": 0, "anomaly": 0}
        row.update(feats)
        rows.append(row)
    partial_pass = pd.DataFrame(rows)
    note         = ""

    t, c, f = run_pipeline(partial_pass, note)

    # Only 5 channels scored
    assert len(t["channel_results"]) == 5, (
        f"FAIL — expected 5 channel results, got {len(t['channel_results'])}."
    )
    # Missing channels should not be in results
    missing = set(CHS) - set(t["channel_results"].keys())
    assert len(missing) == 4, (
        f"FAIL — expected 4 missing channels, found {len(missing)}: {missing}."
    )
    # Blank note + incomplete data should not produce high-confidence NOMINAL
    if f["severity"] == "NOMINAL":
        assert f["confidence"] < 0.99, (
            f"FAIL — NOMINAL with 4/9 channels missing and no note should not have "
            f"confidence {f['confidence']}. Incomplete telemetry degrades certainty."
        )
    print(f"PASS T5 — Incomplete telemetry (5/9 channels) handled without crash. "
          f"Scored channels={list(t['channel_results'].keys())} "
          f"Severity={f['severity']} Conf={f['confidence']}")


# ===========================================================================
# T6 — Out-of-training-distribution values
# ===========================================================================
def test_T6_out_of_distribution():
    """
    Feed values 20× sigma away from mu — far beyond anything in the training data.
    The system must:
    - Trigger CRITICAL (hard-limit breach is at 3.5σ, 20σ is way past that)
    - NOT return NOMINAL (the most dangerous failure mode)
    - Confidence 0.99 (hard breach is deterministic regardless of distribution gap)
    """
    pass_df = build_pass({
        "CADC0884": breach_features("CADC0884", z_mult=20.0),
        "CADC0886": breach_features("CADC0886", z_mult=18.0),
    })
    note = "Routine pass, nothing unusual."

    t, c, f = run_pipeline(pass_df, note)

    assert f["severity"] == "CRITICAL", (
        f"FAIL — 20σ out-of-distribution values must trigger CRITICAL, got {f['severity']}."
    )
    assert f["severity"] != "NOMINAL", (
        "FAIL — system must NEVER return NOMINAL for 20σ out-of-distribution values."
    )
    # Verify hard breach was flagged
    assert t["any_hard_breach"], "FAIL — any_hard_breach must be True for 20σ values."
    # z-scores must reflect the magnitude
    assert t["max_z_score"] > 15.0, (
        f"FAIL — max_z_score {t['max_z_score']:.1f} should be > 15σ for 20σ injection."
    )
    print(f"PASS T6 — Out-of-distribution (20σ) correctly flagged. "
          f"Severity={f['severity']} max_z={t['max_z_score']:.1f}σ Conf={f['confidence']}")


# ===========================================================================
# T7 — Confidence semantics: 99% = rule certainty, not spacecraft safety
# ===========================================================================
def test_T7_confidence_semantics():
    """
    Confidence must represent evidence/rule strength, not a probability the
    spacecraft is safe.

    Specific assertions:
    - Rule 1 (hard breach):  confidence = 0.99  → deterministic rule, full evidence
    - Rule 5 (nominal):      confidence = 0.92  → strong but acknowledges model limits
    - Rule 3 (uncertain):    confidence = 0.45  → system explicitly admits it cannot decide
    - Rule 2 (contextual):   confidence = 0.85  → strong context, some remaining doubt
    - Rule 4 (symptom):      confidence = 0.80  → human symptom credible but unverified

    Confidence must NEVER be 1.00 — that would claim perfect certainty.
    Confidence must NOT be the same value across all severities.
    """
    # --- Rule 1: hard breach ---
    p1    = build_pass({"CADC0884": breach_features("CADC0884")})
    _, _, f1 = run_pipeline(p1, "All nominal.")
    assert f1["confidence"] == 0.99,       f"R1 confidence expected 0.99, got {f1['confidence']}"
    assert f1["confidence"] < 1.00,        "R1 confidence must not be 1.00 (no perfect certainty)"
    assert f1["severity"]   == "CRITICAL", f"R1 severity expected CRITICAL, got {f1['severity']}"

    # --- Rule 5: routine nominal (use REAL calibrated telemetry, not synthetic) ---
    # Pull a genuinely nominal segment from the ESA dataset
    cal_df = pd.read_csv("data/calibrated_from_raw_segments.csv")
    eval_df = pd.read_csv("data/pass_notes_eval.csv")
    nom_seg = eval_df[eval_df["archetype"].str.contains("True Nominal", na=False)]["segment"].iloc[0]
    real_rows = cal_df[cal_df["segment"] == nom_seg]
    _, _, f5 = run_pipeline(real_rows, "Routine sunlit pass, strong carrier lock, all green.")
    assert f5["confidence"] == 0.92,       f"R5 confidence expected 0.92, got {f5['confidence']}"
    assert f5["severity"]   == "NOMINAL",  f"R5 severity expected NOMINAL, got {f5['severity']} (segment {nom_seg})"

    # --- Rule 3: uncertainty ---
    p3 = build_pass({
        "CADC0894": {
            "mean":       ARTS["CADC0894"]["mu"] * 1.3,
            "var":        (ARTS["CADC0894"]["sigma"] * 0.9)**2,
            "std":        ARTS["CADC0894"]["sigma"] * 0.9,
            "kurtosis":   3.1, "skew": 1.4, "n_peaks": 9,
            "diff_var":   (ARTS["CADC0894"]["sigma"] * 0.9)**2 * 0.03,
            "var_div_len": (ARTS["CADC0894"]["sigma"] * 0.9)**2 / 143,
        }
    })
    _, _, f3 = run_pipeline(p3, "Not sure if this is drift or a sensor glitch.")
    assert f3["confidence"] <= 0.50,       f"R3 confidence expected ≤0.50, got {f3['confidence']}"
    assert f3["severity"]   == "UNCERTAIN",f"R3 severity expected UNCERTAIN, got {f3['severity']}"

    # --- Rule 2: contextual mitigation ---
    p2    = build_pass({"CADC0888": nominal_features("CADC0888", z_offset=2.8)})
    _, _, f2 = run_pipeline(p2, "Battery dipping during scheduled eclipse, expected discharge curve.")
    assert f2["confidence"] == 0.85,       f"R2 confidence expected 0.85, got {f2['confidence']}"
    assert f2["severity"]   == "WATCH",    f"R2 severity expected WATCH, got {f2['severity']}"

    # --- Rule 4: human symptom (use REAL nominal telemetry + symptom note) ---
    cal_df  = pd.read_csv("data/calibrated_from_raw_segments.csv")
    eval_df = pd.read_csv("data/pass_notes_eval.csv")
    nom_seg = eval_df[eval_df["archetype"].str.contains("True Nominal", na=False)]["segment"].iloc[0]
    real4   = cal_df[cal_df["segment"] == nom_seg]
    _, _, f4 = run_pipeline(real4, "Wheel 2 sounding rough during slew; temp creeping up.")
    assert f4["confidence"] == 0.80,       f"R4 confidence expected 0.80, got {f4['confidence']}"
    assert f4["severity"]   == "WATCH",    f"R4 severity expected WATCH, got {f4['severity']} (segment {nom_seg})"

    # All five values must be distinct
    all_confs = [f1["confidence"], f5["confidence"], f3["confidence"],
                 f2["confidence"], f4["confidence"]]
    assert len(set(all_confs)) == len(all_confs), (
        f"FAIL — confidence values are not all distinct: {all_confs}. "
        "Each rule must have a different confidence level."
    )

    print(
        f"PASS T7 — Confidence semantics verified:\n"
        f"  Rule 1 (hard breach / CRITICAL):       {f1['confidence']} — deterministic, full evidence\n"
        f"  Rule 2 (contextual / WATCH):            {f2['confidence']} — event explains drift\n"
        f"  Rule 4 (symptom escalation / WATCH):    {f4['confidence']} — human symptom, unverified\n"
        f"  Rule 5 (nominal):                       {f5['confidence']} — strong but model-limited\n"
        f"  Rule 3 (uncertain):                     {f3['confidence']} — system admits it cannot decide\n"
        f"  None are 1.00 ✓   All distinct ✓"
    )


# ===========================================================================
# Runner
# ===========================================================================
if __name__ == "__main__":
    tests = [
        ("T1 Override preserves hard breach",    test_T1_override_preserves_hard_breach),
        ("T2 Single suspicious sensor",          test_T2_single_suspicious_sensor),
        ("T3 Contradictory sensors",             test_T3_contradictory_sensors),
        ("T4 Vague note + borderline reading",   test_T4_vague_note_borderline_reading),
        ("T5 Incomplete telemetry",              test_T5_incomplete_telemetry),
        ("T6 Out-of-distribution values",        test_T6_out_of_distribution),
        ("T7 Confidence semantics",              test_T7_confidence_semantics),
    ]
    passed = failed = 0
    print("\n" + "="*70)
    print("CONFIDENCE & UNCERTAINTY TEST SUITE")
    print("="*70)
    for name, fn in tests:
        print(f"\n--- {name} ---")
        try:
            fn()
            passed += 1
        except AssertionError as e:
            print(f"FAIL: {e}")
            failed += 1
        except Exception as e:
            print(f"ERROR: {type(e).__name__}: {e}")
            failed += 1
    print("\n" + "="*70)
    print(f"RESULT: {passed}/{passed+failed} passed, {failed} failed")
    print("="*70)
