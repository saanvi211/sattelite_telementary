"""Telemetry Row Generator (auto-repeat, 5-second intervals, SQLite).

Generates ONE row every 5 seconds of randomised sensor readings across all 9 OPSSAT channels
and appends each to data/live_telemetry.db (SQLite database).

Values are different every run because they are drawn fresh from each
channel's calibrated mu/sigma distribution.  The generator also injects
realistic orbital dynamics:
  - Gradual drift patterns (sensor warm-up / thermal cycling)
  - Periodic eclipse transitions (sun sensor drops)
  - Occasional random spikes / noise bursts
  - Mode transitions every ~30-60 rows to keep the feed visually interesting

Anomaly flags (optional CLI args):
  --spike CH      force a >3.5σ spike on channel CH (or "random")
  --flatline CH   force a flatline (std=0) on channel CH (or "random")
  --reset         wipe the database before writing (start fresh)

Usage examples (from project root):
    python src/satellite_simulator.py                     # run forever, 1 row every 5s
    python src/satellite_simulator.py --spike random      # inject a spike on random channel
    python src/satellite_simulator.py --flatline CADC0872 # inject a flatline on that channel
    python src/satellite_simulator.py --reset             # clear DB, then run
    python src/satellite_simulator.py --count 1           # generate exactly 1 row, then exit
    python src/satellite_simulator.py --duration 60       # run for 60 seconds, then exit

Press Ctrl+C to stop the simulator.
"""

import argparse
import math
import os
import random
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sqlite3

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

LIVE_DB = os.path.join("data", "live_telemetry.db")

# Sun sensor channels (affected by eclipse)
SUN_SENSORS = {"CADC0884", "CADC0886", "CADC0888", "CADC0890", "CADC0892", "CADC0894"}
# Magnetometer channels (affected by orbital position)
MAG_SENSORS = {"CADC0872", "CADC0873", "CADC0874"}

# Orbital modes the simulator cycles through
MODES = [
    "SUNLIT_NOMINAL",      # normal sunlit pass
    "ECLIPSE_ENTRY",       # transitioning into shadow
    "ECLIPSE_DEEP",        # deep eclipse
    "ECLIPSE_EXIT",        # transitioning out
    "SUNLIT_NOMINAL",      # back to normal
    "THERMAL_DRIFT",       # gradual thermal drift on magnetometers
    "NOISE_BURST",         # brief noise burst on random channel
    "SUNLIT_NOMINAL",      # calm period
]


def generate_row(channels: list, artifacts: dict, row_index: int,
                 spike_ch: str = None, flatline_ch: str = None) -> dict:
    """
    Build one wide-format sensor row with realistic orbital dynamics.
    - spike_ch:    that channel gets mu +/- (4..6)sigma
    - flatline_ch: that channel gets a constant value (std=0 effect over time)
    - row_index:   used to drive orbital phase and mode transitions
    """
    row = {"timestamp": datetime.now(timezone.utc).isoformat()}

    # Determine current orbital mode (cycle every ~40 rows = ~3.3 minutes)
    mode_idx = (row_index // 5) % len(MODES)
    mode = MODES[mode_idx]

    # Orbital phase for smooth sinusoidal variations (full orbit ~ 200 rows = ~16 min)
    orbital_phase = (row_index % 200) / 200.0 * 2 * math.pi

    for ch in channels:
        a = artifacts["channels"][ch]
        mu = a["mu"]
        sigma = a["sigma"]

        # --- Forced anomalies (CLI flags) override everything ---
        if flatline_ch and ch == flatline_ch:
            row[ch] = float(mu + 1.5 * sigma)
            continue

        if spike_ch and ch == spike_ch:
            amp = random.uniform(4.0, 6.0) * random.choice([-1, 1])
            row[ch] = float(mu + amp * sigma)
            continue

        # --- Base value: clean nominal draw (stays within ±2.0σ most of the time) ---
        noise = random.gauss(0, 0.65) * sigma
        value = mu + noise

        # --- Apply orbital dynamics based on mode ---
        if mode == "ECLIPSE_ENTRY" and ch in SUN_SENSORS:
            # Sun sensors dip moderately (-1.5σ to -2.3σ -> WATCH territory)
            value = mu - random.uniform(1.5, 2.3) * sigma

        elif mode == "ECLIPSE_DEEP" and ch in SUN_SENSORS:
            # Sun sensors dip deeper (-2.4σ to -3.0σ -> sustained WATCH without false CRITICAL)
            value = mu - random.uniform(2.4, 3.0) * sigma

        elif mode == "ECLIPSE_EXIT" and ch in SUN_SENSORS:
            # Recovering (-1.0σ to -1.8σ)
            value = mu - random.uniform(1.0, 1.8) * sigma

        elif mode == "THERMAL_DRIFT" and ch in MAG_SENSORS:
            # Gradual thermal drift on magnetometers (up to ~1.5σ)
            drift = sigma * 1.5 * math.sin(orbital_phase + hash(ch) % 100)
            value = mu + drift + noise * 0.4

        elif mode == "NOISE_BURST":
            # Random noise burst — one random channel gets elevated noise (~2.3σ to 3.0σ)
            if random.random() < 0.15:
                burst = random.choice([-1, 1]) * random.uniform(2.3, 3.0) * sigma
                value = mu + burst

        # Smooth orbital modulation on magnetometers (always applied, gentle 0.5σ)
        if ch in MAG_SENSORS:
            orbital_mod = sigma * 0.5 * math.sin(orbital_phase + hash(ch) % 7)
            value += orbital_mod

        row[ch] = float(value)

    return row


def ensure_table(conn):
    """Create the telemetry table if it doesn't exist."""
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            CADC0872 REAL,
            CADC0873 REAL,
            CADC0874 REAL,
            CADC0884 REAL,
            CADC0886 REAL,
            CADC0888 REAL,
            CADC0890 REAL,
            CADC0892 REAL,
            CADC0894 REAL
        )
    """)
    conn.commit()


def insert_row(conn, row: dict):
    """Insert a single telemetry row."""
    cols = ["timestamp"] + [ch for ch in row.keys() if ch != "timestamp"]
    placeholders = ", ".join("?" * len(cols))
    values = [row.get(c) for c in cols]
    cursor = conn.cursor()
    cursor.execute(f"INSERT INTO telemetry ({', '.join(cols)}) VALUES ({placeholders})", values)
    conn.commit()


def main():
    ap = argparse.ArgumentParser(description="OPSSAT telemetry row generator (5s interval, SQLite)")
    ap.add_argument("--out",      default=LIVE_DB, help="output SQLite database path")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after N seconds (0 = run forever)")
    ap.add_argument("--interval", type=float, default=5.0, help="seconds between rows (default 5)")
    ap.add_argument("--count",    type=int, default=0, help="generate exactly this many rows then exit (0 = run forever)")
    ap.add_argument("--reset",    action="store_true",  help="drop and recreate table before writing")
    ap.add_argument("--spike",    default=None, metavar="CH",
                    help='inject a >3.5σ spike on CH (channel name or "random")')
    ap.add_argument("--flatline", default=None, metavar="CH",
                    help='inject a flatline value on CH (channel name or "random")')
    args = ap.parse_args()

    # Load channel artifacts (with fallback)
    try:
        import joblib
        artifacts = joblib.load("models/layer1_artifacts.joblib")
    except Exception:
        from src.telemetry_engine import TelemetryEngine
        eng = TelemetryEngine("models/layer1_artifacts.joblib")
        artifacts = eng.artifacts
    channels = sorted(artifacts["channels"].keys())

    # Resolve "random" shorthand
    spike_ch    = random.choice(channels) if args.spike    == "random" else args.spike
    flatline_ch = random.choice(channels) if args.flatline == "random" else args.flatline

    if spike_ch and spike_ch not in channels:
        print(f"[sim] Unknown channel '{spike_ch}'. Available: {', '.join(channels)}")
        sys.exit(1)
    if flatline_ch and flatline_ch not in channels:
        print(f"[sim] Unknown channel '{flatline_ch}'. Available: {', '.join(channels)}")
        sys.exit(1)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    conn = sqlite3.connect(args.out)
    if args.reset:
        cursor = conn.cursor()
        cursor.execute("DROP TABLE IF EXISTS telemetry")
        conn.commit()
        print(f"[sim] Database reset: {args.out}")

    ensure_table(conn)

    # Get current row count to continue orbital phase
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM telemetry")
    start_index = cursor.fetchone()[0]

    t0 = time.time()
    total_written = 0

    print(f"[sim] Streaming 1 row every {args.interval}s → {args.out}")
    print(f"[sim] Starting at row index {start_index} (continuing orbital phase)")
    print(f"[sim] Press Ctrl+C to stop.")

    try:
        while True:
            if args.duration > 0 and (time.time() - t0) >= args.duration:
                print(f"[sim] Duration {args.duration}s reached — stopping.")
                break
            if args.count > 0 and total_written >= args.count:
                print(f"[sim] Generated {total_written} rows — stopping.")
                break

            row_idx = start_index + total_written
            row = generate_row(channels, artifacts, row_idx,
                               spike_ch=spike_ch, flatline_ch=flatline_ch)
            insert_row(conn, row)

            # Human-readable confirmation
            ts = row["timestamp"][:19]
            mode_idx = (row_idx // 5) % len(MODES)
            mode = MODES[mode_idx]
            tag = f" | 🌍 {mode}"
            if spike_ch:
                amp = (row[spike_ch] - artifacts["channels"][spike_ch]["mu"]) \
                      / artifacts["channels"][spike_ch]["sigma"]
                tag = f" | 🚨 SPIKE on {spike_ch} ({amp:+.1f}σ)"
            if flatline_ch:
                tag = f" | ⚠️  FLATLINE on {flatline_ch}"

            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM telemetry")
            total = cursor.fetchone()[0]
            print(f"[sim] +1 row → {args.out} (total {total}){tag}  ts={ts} UTC")

            total_written += 1
            time.sleep(args.interval)

    except KeyboardInterrupt:
        print(f"\n[sim] Stopped after {total_written} rows. Database at {args.out}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
