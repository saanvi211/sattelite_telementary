"""Layer 1: Telemetry Engine Training and Multimodal Evaluation Set Generation.

Trains data-calibrated hard operational limits and per-channel Isolation Forests
on nominal training passes from OPSSAT-AD raw telemetry in segments.csv.

Pipeline:
1. Read raw telemetry from data/segments.csv (303,493 timestamped points)
2. Extract per-segment features using raw_ingestor.extract_pass_features_from_raw()
3. Compute calibrated 3.5σ operational limits and train Isolation Forest on nominal passes
4. Generate evaluation dataset for UI testing
"""

import os
import time
from typing import Dict, Any, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import precision_score, recall_score, f1_score

FEATURE_COLS = ["mean", "var", "std", "kurtosis", "skew", "n_peaks", "diff_var", "var_div_len"]


def load_and_preprocess_from_raw_segments() -> pd.DataFrame:
    """Load raw telemetry from segments.csv and compute features on-the-fly."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(script_dir)
    segments_path = os.path.join(base_dir, "data", "segments.csv")
    output_path = os.path.join(base_dir, "data", "calibrated_from_raw_segments.csv")
    from src.raw_ingestor import build_calibrated_dataset_from_raw_segments
    return build_calibrated_dataset_from_raw_segments(segments_path, output_path)


def train_layer1_models(df: pd.DataFrame) -> Dict[str, Any]:
    """Train per-channel limits and Isolation Forests on healthy passes."""
    train_healthy = df[(df["train"] == 1) & (df["anomaly"] == 0)]
    channels = sorted(df["channel"].unique())
    artifacts: Dict[str, Any] = {"channels": {}}

    for ch in channels:
        ch_df = train_healthy[train_healthy["channel"] == ch]
        if ch_df.empty:
            # Fallback if a channel has no nominal training samples
            ch_df = df[df["channel"] == ch]
        
        # Tier 1A: Calibrated Deterministic Operational Limits
        mu = float(ch_df["mean"].mean())
        sigma = float(ch_df["mean"].std()) if len(ch_df) > 1 else 1.0
        if np.isnan(sigma) or sigma == 0:
            sigma = 1e-6
            
        mean_low = float(mu - 3.5 * sigma)
        mean_high = float(mu + 3.5 * sigma)
        
        # Empirical quantile bounds on variance and std
        std_low = float(ch_df["std"].quantile(0.005))
        std_high = float(ch_df["std"].quantile(0.995))
        
        # Tier 1B: Learned Multivariate Detector (RobustScaler + IsolationForest)
        X = ch_df[FEATURE_COLS].values
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(X)
        
        iso_forest = IsolationForest(
            n_estimators=60,
            contamination=0.03,
            random_state=42,
            n_jobs=1
        )
        iso_forest.fit(X_scaled)
        
        artifacts["channels"][ch] = {
            "mu": mu,
            "sigma": sigma,
            "mean_low": mean_low,
            "mean_high": mean_high,
            "std_low": std_low,
            "std_high": std_high,
            "scaler": scaler,
            "model": iso_forest
        }
        
    return artifacts


def score_single_channel(row: pd.Series, ch_artifact: Dict[str, Any]) -> Dict[str, Any]:
    """Score a single channel against Tier 1A limits and Tier 1B Isolation Forest."""
    mean_val = float(row["mean"])
    std_val = float(row["std"])
    is_flatlined = int(row["is_flatlined"])
    
    # 1. Deterministic Hard Limit Check
    hard_limit_breached = False
    violations = []
    
    if is_flatlined == 1:
        hard_limit_breached = True
        violations.append("Sensor flatlined (std == 0)")
        
    if mean_val < ch_artifact["mean_low"]:
        hard_limit_breached = True
        dev = (ch_artifact["mu"] - mean_val) / ch_artifact["sigma"]
        violations.append(f"Mean ({mean_val:.2e}) below 3.5σ threshold ({ch_artifact['mean_low']:.2e}, -{dev:.1f}σ)")
    elif mean_val > ch_artifact["mean_high"]:
        hard_limit_breached = True
        dev = (mean_val - ch_artifact["mu"]) / ch_artifact["sigma"]
        violations.append(f"Mean ({mean_val:.2e}) above 3.5σ threshold ({ch_artifact['mean_high']:.2e}, +{dev:.1f}σ)")
        
    if std_val > ch_artifact["std_high"]:
        hard_limit_breached = True
        violations.append(f"Std ({std_val:.2e}) exceeded 99.5% envelope ({ch_artifact['std_high']:.2e})")

    # 2. Statistical Z-Score
    z_score = abs(mean_val - ch_artifact["mu"]) / ch_artifact["sigma"]
    
    # 3. Isolation Forest continuous decision score
    feat_vals = np.array([[row[c] for c in FEATURE_COLS]])
    feat_scaled = ch_artifact["scaler"].transform(feat_vals)
    iforest_score = float(ch_artifact["model"].decision_function(feat_scaled)[0])
    
    return {
        "channel": row["channel"],
        "hard_limit_breached": hard_limit_breached,
        "violations": violations,
        "z_score": z_score,
        "iforest_score": iforest_score
    }


def evaluate_test_split(df: pd.DataFrame, artifacts: Dict[str, Any]) -> Tuple[float, float, float]:
    """Evaluate performance across held-out test split (train == 0)."""
    test_df = df[df["train"] == 0]
    segments = test_df["segment"].unique()
    
    y_true = []
    y_pred = []
    
    for seg in segments:
        seg_rows = test_df[test_df["segment"] == seg]
        true_anom = int(seg_rows["anomaly"].max() > 0)
        y_true.append(true_anom)
        
        seg_hard_breach = False
        min_iforest = 999.0
        max_z = 0.0
        
        for _, row in seg_rows.iterrows():
            ch = row["channel"]
            res = score_single_channel(row, artifacts["channels"][ch])
            if res["hard_limit_breached"]:
                seg_hard_breach = True
            min_iforest = min(min_iforest, res["iforest_score"])
            max_z = max(max_z, res["z_score"])
            
        pred_anom = int(seg_hard_breach or (min_iforest < -0.02) or (max_z > 2.2))
        y_pred.append(pred_anom)
        
    p = float(precision_score(y_true, y_pred, zero_division=0))
    r = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    return p, r, f1


def build_eval_dataset(df: pd.DataFrame, artifacts: Dict[str, Any], output_path: str = "data/pass_notes_eval.csv"):
    """Construct data/pass_notes_eval.csv for held-out test passes across 5 archetypes."""
    test_df = df[df["train"] == 0]
    segments = sorted(test_df["segment"].unique())
    
    scored_segments = []
    for seg in segments:
        seg_rows = test_df[test_df["segment"] == seg]
        is_true_anomaly = int(seg_rows["anomaly"].max() > 0)
        
        seg_hard_breach = False
        breach_details = []
        min_iforest = 999.0
        max_z = 0.0
        worst_ch = ""
        
        for _, row in seg_rows.iterrows():
            ch = row["channel"]
            res = score_single_channel(row, artifacts["channels"][ch])
            if res["hard_limit_breached"]:
                seg_hard_breach = True
                breach_details.extend(res["violations"])
            if res["iforest_score"] < min_iforest:
                min_iforest = res["iforest_score"]
                worst_ch = ch
            max_z = max(max_z, res["z_score"])
            
        scored_segments.append({
            "segment": seg,
            "true_anomaly": is_true_anomaly,
            "hard_breach": seg_hard_breach,
            "worst_ch": worst_ch,
            "min_iforest": min_iforest,
            "max_z": max_z,
            "breach_details": "; ".join(breach_details)
        })
        
    scored_df = pd.DataFrame(scored_segments)
    
    np.random.seed(42)
    records = []
    
    for idx, row in scored_df.iterrows():
        seg = row["segment"]
        anom = row["true_anomaly"]
        hard = row["hard_breach"]
        ifo = row["min_iforest"]
        
        # 1. Hard-Limit Violation (Operator Missed)
        if hard and anom:
            archetype = "Hard-Limit Violation (Operator Missed)"
            note = np.random.choice([
                "Looks mostly fine, standard pass, carrier lock acquired.",
                "Routine pass, telemetry downlinked without major flags.",
                "Standard acquisition of signal, values appear within visual expectation."
            ])
        # 2. Contextual False Alarm
        elif (ifo < -0.01) and not hard and (idx % 3 == 0):
            archetype = "Contextual False Alarm"
            note = np.random.choice([
                "Battery dipping during scheduled eclipse, expected discharge curve, watching it.",
                "Optical channels fluctuating due to penumbra transit, fully expected per orbital schedule.",
                "Heavy rain fade at ground station; frame sync solid, downlink recovered cleanly."
            ])
        # 3. Subtle Degradation / Human Symptom
        elif not anom and not hard and (idx % 7 == 0):
            archetype = "Subtle Degradation / Human Symptom"
            note = np.random.choice([
                "Wheel 2 sounding rough during slew; temp creeping up since last orbit.",
                "Photodiode bias drifting slightly off nadir, slight sluggish response noted.",
                "Minor jitter on carrier phase, degradation suspected on transponder front-end."
            ])
        # 4. Genuine Uncertainty
        elif (-0.04 <= ifo <= 0.03) and (idx % 5 == 0):
            archetype = "Genuine Uncertainty"
            note = np.random.choice([
                "Something feels off with sensor readings, not sure if shadow transition or glitch.",
                "Readings look weird near end of pass, hard to tell under current link noise.",
                "",  # Empty note
                "Not sure about optical alignment this pass, maybe check next contact."
            ])
        # 5. True Nominal
        else:
            archetype = "True Nominal"
            note = np.random.choice([
                "Routine sunlit pass, strong carrier lock, all green.",
                "Nominal pass, telemetry consistent with flight plan.",
                "All subsystems reporting healthy status, steady downlink.",
                "Clean pass, stable attitude and power generation."
            ])
            
        records.append({
            "segment": seg,
            "archetype": archetype,
            "operator_note": note,
            "true_anomaly": anom,
            "hard_limit_breached": int(hard),
            "worst_channel": row["worst_ch"],
            "worst_iforest_score": round(ifo, 4),
            "max_z_score": round(row["max_z"], 2)
        })
        
    eval_df = pd.DataFrame(records)
    eval_df.to_csv(output_path, index=False)
    print(f"Generated {len(eval_df)} evaluation passes at {output_path}")
    print("Archetype distribution:\n", eval_df["archetype"].value_counts())


def main():
    start_time = time.time()
    print("--- [Layer 1 Training & Evaluation Pipeline (Raw segments.csv Driven)] ---")
    
    # Load and compute features from raw segments.csv
    df = load_and_preprocess_from_raw_segments()
    print(f"Loaded calibrated dataset derived from segments.csv: {df.shape[0]} rows across {df['segment'].nunique()} segments.")
    
    # Train models and limits
    artifacts = train_layer1_models(df)
    os.makedirs("models", exist_ok=True)
    joblib.dump(artifacts, "models/layer1_artifacts.joblib")
    print(f"Trained limits & Isolation Forests for {len(artifacts['channels'])} channels -> models/layer1_artifacts.joblib")
    
    # Evaluate test split
    p, r, f1 = evaluate_test_split(df, artifacts)
    elapsed = time.time() - start_time
    
    print("\n--- [Validation Performance on Test Split] ---")
    print(f"Precision: {p:.4f} ({p*100:.2f}%)")
    print(f"Recall:    {r:.4f} ({r*100:.2f}%)")
    print(f"F1-Score:  {f1:.4f}")
    print(f"Elapsed Training & Scoring Time: {elapsed:.2f} seconds")
    
    # Build pass_notes_eval.csv
    print("\n--- [Building Multimodal Evaluation Set] ---")
    build_eval_dataset(df, artifacts, "data/pass_notes_eval.csv")
    print("Pipeline execution complete.")


if __name__ == "__main__":
    main()
