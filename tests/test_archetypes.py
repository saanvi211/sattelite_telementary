"""Unit Tests for Layer 2 (Context Parser) and Layer 3 (Fusion Engine).

Validates all 5 operational archetypes:
1. Hard-Limit Violation (Operator Missed) -> CRITICAL (Rule 1)
2. Contextual False Alarm -> WATCH mitigated (Rule 2)
3. Subtle Degradation / Human Symptom -> WATCH escalated (Rule 3)
4. Genuine Uncertainty -> UNCERTAIN (Rule 4)
5. True Nominal -> NOMINAL (Rule 5)
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.context_parser import ContextParser
from src.fusion_engine import FusionEngine

def test_pipeline():
    cp = ContextParser()
    fe = FusionEngine()
    
    # Archetype 1: Hard-Limit Breach (Operator claims nominal)
    t1 = {
        "status": "HARD_LIMIT_CRITICAL",
        "worst_channel": "CADC0872",
        "worst_iforest_score": -0.15,
        "max_z_score": 4.5,
        "violations": ["[CADC0872] Mean (1.2e-4) above 3.5σ threshold (8.0e-5, +5.2σ)"]
    }
    c1 = cp.parse("Standard pass, looks routine and green.")
    r1 = fe.evaluate(t1, c1)
    assert r1["severity"] == "CRITICAL", f"Expected CRITICAL, got {r1['severity']}"
    assert r1["confidence"] == 0.99
    assert "Rule 1" in r1["rule_triggered"]
    print("[PASS] Archetype 1: Hard-Limit Override verified.")

    # Archetype 2: Contextual False Alarm (Eclipse mitigates statistical deviation)
    t2 = {
        "status": "STATISTICAL_WATCH",
        "worst_channel": "CADC0874",
        "worst_iforest_score": -0.05,
        "max_z_score": 2.6,
        "violations": []
    }
    c2 = cp.parse("Battery dipping during scheduled eclipse, expected discharge curve, watching it.")
    r2 = fe.evaluate(t2, c2)
    assert r2["severity"] == "WATCH", f"Expected WATCH, got {r2['severity']}"
    assert r2["confidence"] == 0.85
    assert "Rule 2" in r2["rule_triggered"]
    print("[PASS] Archetype 2: Contextual Mitigation verified.")

    # Archetype 3: Human Symptom Escalation (Telemetry nominal, operator notes concern)
    t3 = {
        "status": "NUMERIC_NOMINAL",
        "worst_channel": "CADC0872",
        "worst_iforest_score": 0.08,
        "max_z_score": 0.8,
        "violations": []
    }
    c3 = cp.parse("Wheel 2 sounding rough during slew; temp creeping up since last orbit.")
    r3 = fe.evaluate(t3, c3)
    assert r3["severity"] == "WATCH", f"Expected WATCH, got {r3['severity']}"
    assert r3["confidence"] == 0.80
    assert "Rule 4" in r3["rule_triggered"]
    print("[PASS] Archetype 3: Human Symptom Escalation verified.")

    # Archetype 4: Genuine Uncertainty (Borderline score + ambiguous note)
    t4 = {
        "status": "NUMERIC_NOMINAL",
        "worst_channel": "CADC0873",
        "worst_iforest_score": 0.01,
        "max_z_score": 1.4,
        "violations": []
    }
    c4 = cp.parse("Something feels off with sensor readings, not sure if shadow transition or glitch.")
    r4 = fe.evaluate(t4, c4)
    assert r4["severity"] == "UNCERTAIN", f"Expected UNCERTAIN, got {r4['severity']}"
    assert r4["confidence"] == 0.45
    assert "Rule 3" in r4["rule_triggered"]
    print("[PASS] Archetype 4: Genuine Uncertainty verified.")

    # Archetype 5: True Nominal
    t5 = {
        "status": "NUMERIC_NOMINAL",
        "worst_channel": "CADC0872",
        "worst_iforest_score": 0.12,
        "max_z_score": 0.5,
        "violations": []
    }
    c5 = cp.parse("Routine sunlit pass, strong carrier lock, all green.")
    r5 = fe.evaluate(t5, c5)
    assert r5["severity"] == "NOMINAL", f"Expected NOMINAL, got {r5['severity']}"
    assert r5["confidence"] == 0.92
    assert "Rule 5" in r5["rule_triggered"]
    print("[PASS] Archetype 5: True Nominal verified.")

    print("\nALL 5 OPERATIONAL ARCHETYPES PASSED UNIT TESTS CLEANLY!")

if __name__ == "__main__":
    test_pipeline()
