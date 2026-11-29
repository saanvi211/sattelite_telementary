"""Layer 3: Fusion, Severity Triage & Uncertainty Engine.

Fuses Layer 1 numeric metrics (hard limits & Isolation Forest scores) with
Layer 2 parsed operator context into an auditable 4-tier operational health recommendation.

Strict Priority Order of Rules:
1. Unconditional Safety Guardrail (HARD_LIMIT_CRITICAL -> CRITICAL)
2. Contextual Mitigation (STATISTICAL_WATCH + expected_event -> WATCH mitigated)
3. Human Symptom Escalation (NUMERIC_NOMINAL + operator_concern -> WATCH escalated)
4. Genuine Uncertainty Escalation (Borderline + ambiguous/missing note -> UNCERTAIN)
5. Routine Nominal (NOMINAL)
"""

from typing import Dict, Any, List


class FusionEngine:
    def __init__(self):
        pass

    def evaluate(self, telemetry_result: Dict[str, Any], context_result: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate numeric telemetry and context note to produce severity, confidence, and reasoning."""
        status = telemetry_result["status"]
        worst_ch = telemetry_result["worst_channel"]
        worst_ifo = telemetry_result["worst_iforest_score"]
        max_z = telemetry_result["max_z_score"]
        violations = telemetry_result["violations"]

        is_empty = context_result["is_empty"]
        is_ambiguous = context_result["is_ambiguous_or_missing"]
        expected_event = context_result["expected_event"]
        matched_expected = context_result["matched_expected_events"]
        operator_concern = context_result["operator_concern"]
        matched_concerns = context_result["matched_concerns"]
        reassurance = context_result["operator_reassurance"]

        reasoning: List[str] = []

        # =========================================================================
        # RULE 1: Unconditional Safety Guardrail
        # =========================================================================
        if status == "HARD_LIMIT_CRITICAL":
            severity = "CRITICAL"
            confidence = 0.99
            recommended_action = f"Immediate operator intervention required: execute safe-hold diagnostics on channel {worst_ch}."
            
            reasoning.append(f"UNCONDITIONAL SAFETY GUARDRAIL TRIGGERED: Hard operational envelope breached on {len(violations)} check(s).")
            for v in violations[:3]:
                reasoning.append(f"Sensor breach detail: {v}")
            if len(violations) > 3:
                reasoning.append(f"... and {len(violations) - 3} additional parameter limit breaches.")
                
            if reassurance or (not operator_concern and not is_empty):
                reasoning.append("CRITICAL OVERRIDE NOTICE: Operator note indicated nominal/routine conditions, but numeric telemetry actively violated deterministic safety boundaries.")
            return {
                "severity": severity,
                "confidence": confidence,
                "recommended_action": recommended_action,
                "reasoning": reasoning,
                "rule_triggered": "Rule 1: Unconditional Safety Guardrail"
            }

        # =========================================================================
        # RULE 2: Contextual Mitigation
        # =========================================================================
        if status == "STATISTICAL_WATCH" and expected_event and not operator_concern and not is_ambiguous:
            severity = "WATCH"
            confidence = 0.85
            events_str = ", ".join(matched_expected)
            recommended_action = f"Log scheduled event ({events_str}); monitor channel {worst_ch} during next contact for recovery."
            
            reasoning.append(f"CONTEXTUAL MITIGATION APPLIED: Statistical anomaly detected (Isolation Forest score {worst_ifo:.3f}, Max Z {max_z:.1f}σ on {worst_ch}).")
            reasoning.append(f"Operator note provided benign operational context matching: [{events_str}]. Urgency downgraded from critical to advisory watch.")
            return {
                "severity": severity,
                "confidence": confidence,
                "recommended_action": recommended_action,
                "reasoning": reasoning,
                "rule_triggered": "Rule 2: Contextual Mitigation"
            }

        # =========================================================================
        # RULE 2B: Unmitigated Statistical Drift (STATISTICAL_WATCH without expected event)
        # Only fires when the operator note is NOT ambiguous — if it IS ambiguous,
        # Rule 3 (Genuine Uncertainty) takes precedence.
        # =========================================================================
        if status == "STATISTICAL_WATCH" and not expected_event and not operator_concern and not is_ambiguous:
            severity = "WATCH"
            confidence = 0.78
            recommended_action = f"Investigate statistical drift on channel {worst_ch}; review trend over preceding passes."
            
            reasoning.append(f"STATISTICAL DRIFT DETECTED: Unmitigated statistical anomaly (IForest score: {worst_ifo:.3f}, Max Z: {max_z:.1f}σ on {worst_ch}).")
            if is_empty:
                reasoning.append("Operator note is missing; statistical evidence stands without context.")
            else:
                reasoning.append("No mitigating operational event logged; advisory watch initiated.")
            return {
                "severity": severity,
                "confidence": confidence,
                "recommended_action": recommended_action,
                "reasoning": reasoning,
                "rule_triggered": "Rule 2B: Unmitigated Statistical Drift"
            }

        # =========================================================================
        # RULE 3: Genuine Uncertainty Escalation
        # Fires when EITHER:
        #   (a) IForest score is borderline (-0.04 to 0.03) AND note is ambiguous/missing
        #   (b) Statistical drift detected AND note is ambiguous (operator cannot explain it)
        #   (c) Statistical drift detected AND note is completely empty
        # Ambiguity always beats a low-confidence statistical classification.
        # =========================================================================
        is_borderline = (-0.04 <= worst_ifo <= 0.03)
        uncertainty_with_drift = (status == "STATISTICAL_WATCH" and (is_ambiguous or is_empty))
        if (is_borderline and is_ambiguous) or uncertainty_with_drift:
            severity = "UNCERTAIN"
            confidence = 0.45
            recommended_action = f"Inconclusive pass confidence: operator must inspect raw waveform for channel {worst_ch} before clearing."
            
            reasoning.append(f"GENUINE UNCERTAINTY ESCALATED: Telemetry statistical score is borderline (IForest: {worst_ifo:.3f}, Max Z: {max_z:.1f}σ).")
            if is_empty:
                reasoning.append("Operator shift log is blank; context cannot corroborate or refute the statistical drift.")
            else:
                matched_unc = ", ".join(context_result["matched_uncertainties"])
                reasoning.append(f"Operator note expressed operational uncertainty: [{matched_unc}]. Automated confidence suppressed to avoid false certainty.")
            return {
                "severity": severity,
                "confidence": confidence,
                "recommended_action": recommended_action,
                "reasoning": reasoning,
                "rule_triggered": "Rule 3: Genuine Uncertainty Escalation"
            }

        # =========================================================================
        # RULE 4: Human Symptom Escalation
        # =========================================================================
        if status == "NUMERIC_NOMINAL" and operator_concern:
            severity = "WATCH"
            confidence = 0.80
            concerns_str = ", ".join(matched_concerns)
            recommended_action = f"Flag spacecraft for telemetry trend analysis next orbit; track symptom [{concerns_str}]."
            
            reasoning.append(f"HUMAN SYMPTOM ESCALATION: Numeric telemetry features fall within normal statistical baselines (Max Z: {max_z:.1f}σ, IForest: {worst_ifo:.3f}).")
            reasoning.append(f"Duty operator reported physical degradation / symptom markers: [{concerns_str}]. Upgraded to WATCH for proactive tracking.")
            return {
                "severity": severity,
                "confidence": confidence,
                "recommended_action": recommended_action,
                "reasoning": reasoning,
                "rule_triggered": "Rule 4: Human Symptom Escalation"
            }

        # This catch-all should no longer be needed after adding Rule 2B
        # Only reach here if there's an unexpected edge case
        if status == "STATISTICAL_WATCH":
            severity = "WATCH"
            confidence = 0.75
            recommended_action = f"Investigate statistical anomaly on channel {worst_ch}; review preceding passes."
            reasoning.append(f"Statistical anomaly detected (IForest: {worst_ifo:.3f}, Max Z: {max_z:.1f}σ on {worst_ch}).")
            reasoning.append("Edge case: Failed to match any specific rule, defaulting to watch.")
            return {
                "severity": severity,
                "confidence": confidence,
                "recommended_action": recommended_action,
                "reasoning": reasoning,
                "rule_triggered": "Edge Case: Default STATISTICAL_WATCH handler"
            }

        # =========================================================================
        # RULE 5: Routine Nominal
        # =========================================================================
        severity = "NOMINAL"
        confidence = 0.92
        recommended_action = "Spacecraft healthy: sign off pass and archive telemetry."
        reasoning.append("All 9 telemetry channels conform to calibrated operational envelopes and statistical distributions.")
        reasoning.append(f"Peak observed Z-score is {max_z:.1f}σ (nominal <2.2σ); worst-case Isolation Forest score is {worst_ifo:.3f} (> -0.02).")
        if reassurance:
            reasoning.append("Operator note confirms standard telemetry lock and nominal spacecraft state.")
            
        return {
            "severity": severity,
            "confidence": confidence,
            "recommended_action": recommended_action,
            "reasoning": reasoning,
            "rule_triggered": "Rule 5: Routine Nominal"
        }
