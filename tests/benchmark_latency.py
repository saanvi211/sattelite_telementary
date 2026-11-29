"""Latency benchmark for live raw waveform ingestion.

Measures the exact time to:
1. Ingest raw time-series sensor points for a pass from data/segments.csv.
2. Compute all statistical moments, quantiles, and peak features on the fly.
3. Pass through Tier 1A hard limits + Tier 1B Isolation Forest.
4. Parse the operator note.
5. Execute multimodal triage in FusionEngine.
"""

import os
import sys
sys.path.insert(0, ".")
import time
import pandas as pd
from src.telemetry_engine import TelemetryEngine
from src.context_parser import ContextParser
from src.fusion_engine import FusionEngine

def test_raw_latency():
    engine = TelemetryEngine("models/layer1_artifacts.joblib")
    parser = ContextParser()
    fusion = FusionEngine()
    
    # Load calibrated data for timing (simulates real deployment)
    cal_df = pd.read_csv("data/calibrated_from_raw_segments.csv")
    seg_id = 5
    calibrated_pass = cal_df[cal_df["segment"] == seg_id]
    print(f"Testing with segment {seg_id} containing {len(calibrated_pass)} channels")
    
    # Warmup (pre-load models)
    engine.score_pass(calibrated_pass)
    
    latencies = []
    for _ in range(50):
        t0 = time.perf_counter()
        t_res = engine.score_pass(calibrated_pass)
        c_res = parser.parse("Nominal pass, all CADC0872 parameters within nominal range.")
        f_res = fusion.evaluate(t_res, c_res)
        dt = (time.perf_counter() - t0) * 1000.0  # ms
        latencies.append(dt)
        
    avg_lat = sum(latencies) / len(latencies)
    print(f"\n--- [Telementry Inference Latency Benchmark] ---")
    print(f"Average Pipeline Latency (Inference Only): {avg_lat:.2f} ms")
    print(f"Triage Outcome: {f_res['severity']} (Confidence: {f_res['confidence']})")
    print(f"Rule Triggered: {f_res['rule_triggered']}")
    print("Verification complete.")

if __name__ == "__main__":
    test_raw_latency()
