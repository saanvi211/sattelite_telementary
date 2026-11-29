"""Raw Telemetry Ingestor.

Directly reads raw downlinked sensor time-series points from data/segments.csv
and extracts pass-level statistical features in real-time without relying on pre-existing dataset.csv.
Follows the exact ESA OPSSAT-AD mathematical transformations.
"""

from typing import Dict, Any, List
import numpy as np
import pandas as pd
from scipy import signal as sig
from scipy.stats import kurtosis, skew

FEATURE_COLS = ["mean", "var", "std", "kurtosis", "skew", "n_peaks", "diff_var", "var_div_len"]


def count_peaks(arr: np.ndarray) -> int:
    """Find number of prominent peaks in raw waveform."""
    spread = np.max(arr) - np.min(arr)
    if spread == 0 or np.isnan(spread):
        return 0
    prominence = 0.1 * spread
    peaks = sig.find_peaks(arr, prominence=prominence)[0]
    return int(len(peaks))


def compute_channel_features_from_raw(values: np.ndarray) -> Dict[str, float]:
    """Compute exact statistical metrics from raw sensor array."""
    n = len(values)
    if n == 0:
        return {c: 0.0 for c in FEATURE_COLS}

    mean_val = float(np.mean(values))
    var_val = float(np.var(values))
    std_val = float(np.std(values))
    
    # Skewness and kurtosis
    skew_val = float(skew(values)) if std_val > 0 else 0.0
    kurt_val = float(kurtosis(values)) if std_val > 0 else 0.0
    if np.isnan(skew_val):
        skew_val = 0.0
    if np.isnan(kurt_val):
        kurt_val = 0.0
        
    n_peaks_val = count_peaks(values)
    
    # Differential variance
    if n > 1:
        diff_arr = np.diff(values)
        diff_var_val = float(np.var(diff_arr))
    else:
        diff_var_val = 0.0
        
    var_div_len_val = float(var_val / n) if n > 0 else 0.0
    
    return {
        "len": n,
        "mean": mean_val,
        "var": var_val,
        "std": std_val,
        "kurtosis": kurt_val,
        "skew": skew_val,
        "n_peaks": n_peaks_val,
        "diff_var": diff_var_val,
        "var_div_len": var_div_len_val
    }


def extract_pass_features_from_raw(raw_pass_df: pd.DataFrame) -> pd.DataFrame:
    """Take raw telemetry dataframe for a single pass and extract per-channel features."""
    channels = raw_pass_df["channel"].unique()
    records = []
    
    seg_id = raw_pass_df["segment"].iloc[0]
    train_flag = raw_pass_df["train"].iloc[0] if "train" in raw_pass_df.columns else 0
    anomaly_flag = raw_pass_df["anomaly"].iloc[0] if "anomaly" in raw_pass_df.columns else 0
    
    for ch in channels:
        ch_sub = raw_pass_df[raw_pass_df["channel"] == ch]
        values = ch_sub["value"].to_numpy(dtype=float)
        feats = compute_channel_features_from_raw(values)
        
        feats["segment"] = seg_id
        feats["channel"] = ch
        feats["train"] = train_flag
        feats["anomaly"] = anomaly_flag
        feats["is_flatlined"] = 1 if feats["std"] == 0.0 else 0
        records.append(feats)
        
    return pd.DataFrame(records)


def build_calibrated_dataset_from_raw_segments(
    raw_segments_path: str = "data/segments.csv",
    output_summary_path: str = "data/calibrated_from_raw_segments.csv"
) -> pd.DataFrame:
    """Read data/segments.csv and extract summary features across all segments.
    
    This replaces dataset.csv entirely with calibrated data derived directly from raw segments.
    """
    print(f"Reading raw sensor downlinks from {raw_segments_path}...")
    df = pd.read_csv(raw_segments_path)
    
    print(f"Loaded {len(df):,} raw telemetry points across {df['segment'].nunique()} segments.")
    print("Computing calibrated statistical features per channel on raw waveforms...")
    
    all_records = []
    # Group by segment and channel directly for maximum speed
    grouped = df.groupby(["segment", "channel"], as_index=False)
    
    # Fast aggregation for standard moments
    agg_df = grouped["value"].agg(
        len="count",
        mean="mean",
        var="var",
        std="std"
    )
    
    # Get metadata flags per segment-channel
    meta = df.groupby(["segment", "channel"])[["train", "anomaly"]].first().reset_index()
    agg_df = pd.merge(agg_df, meta, on=["segment", "channel"])
    
    # Fill NaN variance/std for single-point signals
    agg_df["var"] = agg_df["var"].fillna(0.0)
    agg_df["std"] = agg_df["std"].fillna(0.0)
    agg_df["is_flatlined"] = (agg_df["std"] == 0).astype(int)
    agg_df["var_div_len"] = agg_df["var"] / agg_df["len"]
    
    # Compute higher-order moments & peaks
    print("Computing skewness, kurtosis, peaks, and differential variance...")
    skews = []
    kurts = []
    peaks_list = []
    diff_vars = []
    
    for (seg, ch), group in df.groupby(["segment", "channel"]):
        vals = group["value"].to_numpy(dtype=float)
        s = float(skew(vals)) if len(vals) > 2 and np.std(vals) > 0 else 0.0
        k = float(kurtosis(vals)) if len(vals) > 2 and np.std(vals) > 0 else 0.0
        skews.append(0.0 if np.isnan(s) else s)
        kurts.append(0.0 if np.isnan(k) else k)
        peaks_list.append(count_peaks(vals))
        diff_vars.append(float(np.var(np.diff(vals))) if len(vals) > 1 else 0.0)
        
    agg_df["skew"] = skews
    agg_df["kurtosis"] = kurts
    agg_df["n_peaks"] = peaks_list
    agg_df["diff_var"] = diff_vars
    
    agg_df.to_csv(output_summary_path, index=False)
    print(f"Successfully generated calibrated summary dataset at: {output_summary_path}")
    print(f"Summary shape: {agg_df.shape[0]} rows across {agg_df['segment'].nunique()} segments.")
    return agg_df


if __name__ == "__main__":
    build_calibrated_dataset_from_raw_segments()
