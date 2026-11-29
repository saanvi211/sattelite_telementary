"""Layer 2: Operator Note Context Parser.

Extracts structured operational context from free-text operator notes using
deterministic, auditable domain regex patterns and keyword lexicons.
Executes in <0.5ms offline with zero external dependencies.
"""

import re
from typing import Dict, Any, List

# 1. Known benign operational events that justify temporary sensor deviations
EXPECTED_EVENTS_LEXICON = [
    r"\beclipse\b",
    r"\bshadow\b",
    r"\bpenumbra\b",
    r"\bumbra\b",
    r"\brain fade\b",
    r"\bweather\b",
    r"\bmomentum dump\b",
    r"\bdesat\b",
    r"\bcalibration\b",
    r"\bcal pass\b",
    r"\bmaneuver\b",
    r"\bslew\b",
    r"\bscheduled discharge\b",
    r"\bexpected curve\b"
]

# 2. Operator physical concern or observed degradation markers
OPERATOR_CONCERN_LEXICON = [
    r"\brough\b",
    r"\bcreeping\b",
    r"\bspiking\b",
    r"\bstuck\b",
    r"\bexcursion\b",
    r"\bwarning\b",
    r"\bdegrad\w*\b",
    r"\bjitter\b",
    r"\bsluggish\b",
    r"\bdrifting\b",
    r"\bhot\b",
    r"\boverheating\b",
    r"\bglitch\b",
    r"\bbias drift\b"
]

# 3. Routine confirmation / reassurance keywords
OPERATOR_REASSURANCE_LEXICON = [
    r"\bnominal\b",
    r"\bsteady\b",
    r"\ball green\b",
    r"\bexpected\b",
    r"\bsolid\b",
    r"\bclean\b",
    r"\broutine\b",
    r"\block acquired\b",
    r"\bcarrier lock\b",
    r"\bconsistent\b"
]

# 4. Ambiguity / uncertainty markers
UNCERTAINTY_LEXICON = [
    r"\bnot sure\b",
    r"\bunclear\b",
    r"\bfeels off\b",
    r"\bweird\b",
    r"\bhard to tell\b",
    r"\bmaybe\b",
    r"\bsuspected\b",
    r"\bunverified\b",
    r"\bunknown\b",
    r"\bcheck next\b"
]


class ContextParser:
    """Auditable domain regex and lexicon extractor for space telemetry shift notes."""

    def __init__(self):
        self.re_expected = [re.compile(p, re.IGNORECASE) for p in EXPECTED_EVENTS_LEXICON]
        self.re_concern = [re.compile(p, re.IGNORECASE) for p in OPERATOR_CONCERN_LEXICON]
        self.re_reassurance = [re.compile(p, re.IGNORECASE) for p in OPERATOR_REASSURANCE_LEXICON]
        self.re_uncertainty = [re.compile(p, re.IGNORECASE) for p in UNCERTAINTY_LEXICON]

    def parse(self, text: str) -> Dict[str, Any]:
        """Parse raw operator note string into structured operational context."""
        cleaned_text = text.strip() if text else ""
        
        # Missing or blank note check
        if not cleaned_text:
            return {
                "raw_text": "",
                "is_empty": True,
                "is_ambiguous_or_missing": True,
                "expected_event": False,
                "matched_expected_events": [],
                "operator_concern": False,
                "matched_concerns": [],
                "operator_reassurance": False,
                "matched_reassurances": [],
                "matched_uncertainties": ["Empty note / no entry logged"]
            }

        # Match patterns
        matched_expected = [m.pattern.replace(r"\b", "") for m in self.re_expected if m.search(cleaned_text)]
        matched_concerns = [m.pattern.replace(r"\b", "") for m in self.re_concern if m.search(cleaned_text)]
        matched_reassurances = [m.pattern.replace(r"\b", "") for m in self.re_reassurance if m.search(cleaned_text)]
        matched_uncertainties = [m.pattern.replace(r"\b", "") for m in self.re_uncertainty if m.search(cleaned_text)]

        is_ambiguous = bool(matched_uncertainties)
        
        return {
            "raw_text": cleaned_text,
            "is_empty": False,
            "is_ambiguous_or_missing": is_ambiguous,
            "expected_event": len(matched_expected) > 0,
            "matched_expected_events": matched_expected,
            "operator_concern": len(matched_concerns) > 0,
            "matched_concerns": matched_concerns,
            "operator_reassurance": len(matched_reassurances) > 0,
            "matched_reassurances": matched_reassurances,
            "matched_uncertainties": matched_uncertainties
        }
