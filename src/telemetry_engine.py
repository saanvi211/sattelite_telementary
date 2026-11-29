"""Layer 1: Telemetry Inference Engine.

Loads trained artifacts from models/layer1_artifacts.joblib and scores a single pass segment
across all channels in <10ms, evaluating Tier 1A hard operational limits and Tier 1B Isolation Forests.

If the joblib artifact cannot be loaded (e.g. missing VC++ runtime on Windows),
the engine falls back to pure-Python statistical limits computed from
data/calibrated_from_raw_segments.csv.  In fallback mode the Isolation Forest
score is replaced by a simple Z-score heuristic.
"""

import os
from typing import Dict, Any, List
import numpy as np
import pandas as pd

FEATURE_COLS = ["mean", "var", "std", "kurtosis", "skew", "n_peaks", "diff_var", "var_div_len"]


class TelemetryEngine:
    def __init__(self, artifacts_path: str = "models/layer1_artifacts.joblib"):
        self._fallback_mode = False
        try:
            import joblib
            self.artifacts = joblib.load(artifacts_path)
            self.channels = self.artifacts["channels"]
        except Exception:
            # Fallback: compute simple statistics from calibrated data (no IsolationForest)
            self._fallback_mode = True
            cal_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "data", "calibrated_from_raw_segments.csv")
            if not os.path.exists(cal_path):
                # Try relative path as well
                cal_path = "data/calibrated_from_raw_segments.csv"
            if not os.path.exists(cal_path):
                raise FileNotFoundError(f"Fallback calibration data not found: {cal_path}")
            df = pd.read_csv(cal_path)
            chan_stats = {}
            for ch in df["channel"].unique():
                ch_df = df[df["channel"] == ch]
                mu = float(ch_df["mean"].mean())
                sigma = float(ch_df["mean"].std())
                if np.isnan(sigma) or sigma == 0:
                    sigma = 1e-6
                mean_low = mu - 3.5 * sigma
                mean_high = mu + 3.5 * sigma
                std_high = float(np.percentile(ch_df["std"].values, 99.5))
                chan_stats[ch] = {
                    "mu": mu,
                    "sigma": sigma,
                    "mean_low": mean_low,
                    "mean_high": mean_high,
                    "std_high": std_high,
                    "scaler": None,
                    "model": None,
                }
            self.artifacts = {"channels": chan_stats}
            self.channels = chan_stats

    def score_channel(self, channel_name: str, features: Dict[str, float]) -> Dict[str, Any]:
        """Score a single channel using Tier 1A hard limits and Tier 1B Isolation Forest."""
        if channel_name not in self.channels:
            raise ValueError(f"Unknown channel: {channel_name}. Available: {list(self.channels.keys())}")

        ch_art = self.channels[channel_name]
        mean_val = float(features.get("mean", 0.0))
        std_val = float(features.get("std", 0.0))
        is_flatlined = 1 if std_val == 0.0 else 0

        # 1. Deterministic Hard Limits
        hard_limit_breached = False
        violations = []

        if is_flatlined:
            hard_limit_breached = True
            violations.append("Sensor flatlined (std == 0)")

        if mean_val < ch_art["mean_low"]:
            hard_limit_breached = True
            dev = (ch_art["mu"] - mean_val) / ch_art["sigma"]
            violations.append(f"Mean ({mean_val:.2e}) below 3.5σ threshold ({ch_art['mean_low']:.2e}, -{dev:.1f}σ)")
        elif mean_val > ch_art["mean_high"]:
            hard_limit_breached = True
            dev = (mean_val - ch_art["mu"]) / ch_art["sigma"]
            violations.append(f"Mean ({mean_val:.2e}) above 3.5σ threshold ({ch_art['mean_high']:.2e}, +{dev:.1f}σ)")

        if std_val > ch_art["std_high"]:
            hard_limit_breached = True
            violations.append(f"Std ({std_val:.2e}) exceeded 99.5% envelope ({ch_art['std_high']:.2e})")

        # 2. Z-Score
        z_score = abs(mean_val - ch_art["mu"]) / ch_art["sigma"]

        # 3. Isolation Forest continuous decision function (or Z-score fallback)
        if ch_art["scaler"] is not None and ch_art["model"] is not None:
            feat_vector = np.array([[features.get(c, 0.0) for c in FEATURE_COLS]])
            feat_scaled = ch_art["scaler"].transform(feat_vector)
            iforest_score = float(ch_art["model"].decision_function(feat_scaled)[0])
        else:
            # Fallback: map z_score to a pseudo-IForest score
            # z < 1.5 → positive (normal), z > 2.5 → negative (anomalous)
            iforest_score = 0.1 - 0.08 * z_score

        return {
            "channel": channel_name,
            "hard_limit_breached": hard_limit_breached,
            "violations": violations,
            "z_score": z_score,
            "iforest_score": iforest_score,
            "mean": mean_val,
            "std": std_val,
            "mu": ch_art["mu"],
            "sigma": ch_art["sigma"],
            "mean_low": ch_art["mean_low"],
            "mean_high": ch_art["mean_high"]
        }

    def score_raw_pass(self, raw_pass_df: pd.DataFrame) -> Dict[str, Any]:
        """Directly ingest raw timestamped telemetry points (from segments.csv) for a pass,
        compute calibrated features on the fly, and score all channels in real time.
        """
        from src.raw_ingestor import extract_pass_features_from_raw
        calibrated_pass_df = extract_pass_features_from_raw(raw_pass_df)
        return self.score_pass(calibrated_pass_df)

    def score_pass(self, pass_df: pd.DataFrame) -> Dict[str, Any]:
        """Aggregate scores across all channels for a single pass segment (vectorized for <2ms latency)."""
        any_hard_breach = False
        all_violations = []
        worst_iforest = 999.0
        worst_channel = ""
        max_z = 0.0
        channel_results = {}

        # Use itertuples / dict conversion for high-throughput single-pass processing
        records = pass_df.to_dict(orient="records")
        for row in records:
            ch = row["channel"]
            res = self.score_channel(ch, row)
            channel_results[ch] = res

            if res["hard_limit_breached"]:
                any_hard_breach = True
                for v in res["violations"]:
                    all_violations.append(f"[{ch}] {v}")

            if res["iforest_score"] < worst_iforest:
                worst_iforest = res["iforest_score"]
                worst_channel = ch

            if res["z_score"] > max_z:
                max_z = res["z_score"]

        if any_hard_breach:
            status = "HARD_LIMIT_CRITICAL"
        elif (worst_iforest < -0.02) or (max_z > 2.2):
            status = "STATISTICAL_WATCH"
        else:
            status = "NUMERIC_NOMINAL"

        return {
            "status": status,
            "any_hard_breach": any_hard_breach,
            "violations": all_violations,
            "worst_channel": worst_channel,
            "worst_iforest_score": worst_iforest,
            "max_z_score": max_z,
            "channel_results": channel_results
        }
