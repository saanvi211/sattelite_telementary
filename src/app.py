"""Layer 4: Human-in-the-Loop Operator Console (Multi-Page: Live, Simulation, History)."""

import os
import sqlite3
from datetime import datetime, timezone
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.telemetry_engine import TelemetryEngine, FEATURE_COLS
from src.context_parser import ContextParser
from src.fusion_engine import FusionEngine
from src.raw_ingestor import compute_channel_features_from_raw

st.set_page_config(
    page_title="Spacecraft Telemetry Health",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

LIVE_DB      = "data/live_telemetry.db"
AUDIT_LOG    = "data/operator_audit_log.csv"
ALL_CHANNELS = None

# Channel names
CHANNEL_NAMES = {
    "CADC0872": "Magnetometer X",
    "CADC0873": "Magnetometer Y",
    "CADC0874": "Magnetometer Z",
    "CADC0884": "Sun Sensor 1",
    "CADC0886": "Sun Sensor 2",
    "CADC0888": "Sun Sensor 3",
    "CADC0890": "Sun Sensor 4",
    "CADC0892": "Sun Sensor 5",
    "CADC0894": "Sun Sensor 6",
}


def ch_label(ch: str) -> str:
    return f"{CHANNEL_NAMES.get(ch, ch)} ({ch})"


def z_to_plain(z: float) -> str:
    if z < 1.0:
        return f"Normal ({z:.1f}×)"
    if z < 2.2:
        return f"Slightly elevated ({z:.1f}×)"
    if z < 3.5:
        return f"Elevated ({z:.1f}×)"
    return f"⚠ Outside safe limit ({z:.1f}×)"


def iforest_to_plain(score: float) -> str:
    if score > 0.05:
        return "✅ AI: Normal"
    if score > -0.02:
        return "🔵 AI: Borderline"
    return "🚨 AI: Flagged"


def sensor_status(z: float, breached: bool) -> str:
    if breached:
        return "🚨 Breach"
    if z >= 3.5:
        return "🚨 Spike"
    if z >= 2.2:
        return "⚠️ Elevated"
    if z >= 1.5:
        return "🔵 Slightly high"
    return "✅ Normal"


# CSS
st.markdown("""
<style>
    #MainMenu { visibility: hidden; }
    header    { visibility: hidden; }
    footer    { visibility: hidden; }
    .banner-critical  { background:#C62828; color:#fff; padding:16px 20px; border-radius:8px; font-weight:bold; font-size:20px; }
    .banner-watch     { background:#E65100; color:#fff; padding:16px 20px; border-radius:8px; font-weight:bold; font-size:20px; }
    .banner-uncertain { background:#6A1B9A; color:#fff; padding:16px 20px; border-radius:8px; font-weight:bold; font-size:20px; }
    .banner-nominal   { background:#1B5E20; color:#fff; padding:16px 20px; border-radius:8px; font-weight:bold; font-size:20px; }
    .banner-critical div,.banner-watch div,.banner-uncertain div,.banner-nominal div { color:#fff !important; }
    .banner-frozen    { background:#1565C0; color:#fff; padding:10px 16px; border-radius:8px; font-weight:bold; font-size:16px; }
    .banner-frozen div { color:#fff !important; }
    .conf-high   { display:inline-block; background:#166534; color:#D1FAE5; padding:4px 12px; border-radius:12px; font-size:13px; font-weight:600; }
    .conf-medium { display:inline-block; background:#78350F; color:#FEF3C7; padding:4px 12px; border-radius:12px; font-size:13px; font-weight:600; }
    .conf-low    { display:inline-block; background:#7C2D12; color:#FEE2E2; padding:4px 12px; border-radius:12px; font-size:13px; font-weight:600; }
    .unc-box  { background:#2D1B4E; border-left:5px solid #A855F7; padding:12px 16px; border-radius:6px; color:#E9D5FF; margin:8px 0; }
    .unc-box strong { color:#D8B4FE; }
    .alert-explain { background:#1C2432; border-left:5px solid #60A5FA; padding:12px 16px; border-radius:6px; color:#CBD5E1; margin:8px 0; font-size:14px; }
    .alert-explain strong { color:#93C5FD; }
    .missing-card { background:#1C1C2E; border:1px dashed #4B5563; padding:14px 18px; border-radius:8px; color:#9CA3AF; text-align:center; margin:6px 0; }
    .archive-banner { background:#1E293B; border-left:5px solid #64748B; padding:10px 16px; border-radius:6px; color:#94A3B8; font-size:13px; margin-bottom:8px; }
    .sim-banner { background:#1E1B4B; border-left:5px solid #818CF8; padding:10px 16px; border-radius:6px; color:#C7D2FE; font-size:13px; margin-bottom:8px; }
</style>
""", unsafe_allow_html=True)

SEVERITY_DISPLAY = {
    "CRITICAL":  "⛔ Status: Critical — Immediate Action Required",
    "WATCH":     "⚠️  Status: Caution — Monitor Closely",
    "UNCERTAIN": "❓ Status: Unclear — Manual Inspection Needed",
    "NOMINAL":   "✅ Status: Healthy — All Clear",
}

CAUSE_DISPLAY = {
    "Rule 1: Unconditional Safety Guardrail":    "A sensor reading crossed the hard safety boundary",
    "Rule 2: Contextual Mitigation":             "Sensor drift explained by a known event (e.g. eclipse)",
    "Rule 2B: Unmitigated Statistical Drift":    "Unusual reading with no explanation in the operator note",
    "Rule 3: Genuine Uncertainty Escalation":    "Borderline reading — operator note too vague to decide",
    "Rule 4: Human Symptom Escalation":          "Operator reported a physical symptom on the spacecraft",
    "Rule 5: Routine Nominal":                   "All sensors reading normally",
    "LIVE: Spike/Envelope Breach":               "A live sensor just crossed the safety boundary",
    "LIVE: Statistical Watch":                   "A live sensor is drifting above normal range",
    "LIVE: Nominal Stream":                      "All live sensors reading normally",
}

ALERT_EXPLANATIONS = {
    "CRITICAL": {
        "what": "A sensor reading went outside the hard safety boundary.",
        "why": "Every sensor has a calibrated safe range built from months of normal flight data. "
               "When a reading goes beyond ±3.5× that range, the system raises Critical "
               "unconditionally — no operator note can override it.",
        "action": "1. Freeze the stream so the chart stops moving.\n"
                  "2. Find the breached sensor in the table below (look for 🚨 Breach).\n"
                  "3. Check the waveform — is it a genuine spike or noise?\n"
                  "4. Run safe-hold diagnostics on that subsystem.\n"
                  "5. Log your decision with a reason before closing this pass.",
    },
    "WATCH": {
        "what": "A sensor reading is drifting — not dangerous yet, but worth watching.",
        "why": "The AI flagged an unusual pattern or the reading exceeded 2.2× the normal range. "
               "This level needs context: a planned eclipse or manoeuvre can cause exactly this "
               "and be completely normal.",
        "action": "1. Check the operator note — does it mention an eclipse, slew, or momentum dump?\n"
                  "2. If yes: confirm and log the event as the explanation.\n"
                  "3. If no: flag for the next contact window and monitor the trend.",
    },
    "UNCERTAIN": {
        "what": "The system cannot make a confident call.",
        "why": "The sensor reading is borderline (not clearly normal, not clearly bad) AND "
               "the operator note is blank or vague. Without both pieces of evidence the "
               "system deliberately refuses to guess.",
        "action": "1. Open the waveform chart and look at the shape of the signal.\n"
                  "2. Add a note describing what you observe.\n"
                  "3. Then either confirm or override — do not close this pass without a manual decision.",
    },
    "NOMINAL": {
        "what": "Everything looks normal.",
        "why": "All 9 sensors are within their calibrated safe ranges and the AI found no "
               "unusual patterns in this contact window.",
        "action": "Approve this pass and save the log. No further action needed.",
    },
}

ACTION_DISPLAY = {
    "Spacecraft healthy: sign off pass and archive telemetry.":
        "Everything looks normal — approve this pass and save the log.",
}

REASONING_REWRITE = {
    "All 9 telemetry channels conform to calibrated operational envelopes and statistical distributions.":
        "All 9 sensors are reading within their normal safe ranges.",
    "Operator note confirms standard telemetry lock and nominal spacecraft state.":
        "Operator confirmed: standard contact, all systems nominal.",
    "UNCONDITIONAL SAFETY GUARDRAIL TRIGGERED:":
        "Hard safety boundary breached —",
    "CONTEXTUAL MITIGATION APPLIED:":
        "Known event explains the drift —",
    "STATISTICAL DRIFT DETECTED:":
        "Unexplained sensor drift —",
    "GENUINE UNCERTAINTY ESCALATED:":
        "Borderline reading, unclear note —",
    "HUMAN SYMPTOM ESCALATION:":
        "Operator reported a physical symptom —",
}

GAUGE_COLORS = {"CRITICAL": "#EF4444", "WATCH": "#F59E0B", "UNCERTAIN": "#A855F7", "NOMINAL": "#22C55E"}

PRESETS = [
    ("Example 1: Safety Boundary Breach", "Hard-Limit"),
    ("Example 2: Eclipse False Alarm", "Contextual"),
    ("Example 3: Unclear Reading", "Uncertainty"),
    ("Example 4: Operator Symptom Report", "Subtle"),
    ("Example 5: Healthy Nominal Pass", "True Nominal"),
]


def human_action(raw: str) -> str:
    return ACTION_DISPLAY.get(raw, raw)


def human_reasoning(raw: str) -> str:
    for k, v in REASONING_REWRITE.items():
        if raw.startswith(k):
            return v + raw[len(k):]
    return raw


def confidence_label(value: float, severity: str):
    if severity == "UNCERTAIN":
        return "conf-low", f"Low confidence ({value*100:.0f}%) — needs operator review"
    if value >= 0.85:
        return "conf-high", f"High confidence ({value*100:.0f}%) — well-supported by sensor data"
    if value >= 0.70:
        return "conf-medium", f"Medium confidence ({value*100:.0f}%) — plausible, but verify manually"
    return "conf-low", f"Low confidence ({value*100:.0f}%) — treat with caution"


def missing_card(msg: str):
    st.markdown(f'<div class="missing-card">📭 {msg}</div>', unsafe_allow_html=True)


def render_uncertainty_callout(c_res: dict, severity: str):
    reasons = []
    if c_res.get("is_empty"):
        reasons.append("No operator note was logged for this pass.")
    elif c_res.get("is_ambiguous_or_missing"):
        matched = c_res.get("matched_uncertainties", [])
        reasons.append("The operator note contains uncertain language: " + ", ".join(f'"{w}"' for w in matched) + ".")
    if severity == "UNCERTAIN":
        reasons.append("Because the reading is borderline AND the note is unclear, the system cannot safely decide.")
    if not reasons:
        return
    bullets = "".join(f"<li>{r}</li>" for r in reasons)
    st.markdown(
        f'<div class="unc-box"><strong>⚠️ The system is unsure — here\'s why</strong>'
        f'<ul style="margin:6px 0 0 0;">{bullets}</ul></div>',
        unsafe_allow_html=True,
    )


def render_explained_alert(severity: str, worst_ch: str, max_z: float):
    exp = ALERT_EXPLANATIONS.get(severity, {})
    if not exp:
        return
    label = ch_label(worst_ch) if worst_ch and worst_ch != "—" else "—"
    plain_z = z_to_plain(max_z) if worst_ch and worst_ch != "—" else "—"
    action_html = exp["action"].replace("\n", "<br>")
    with st.expander(f"ℹ️ Why is this a {severity} alert?", expanded=(severity == "CRITICAL")):
        st.markdown(
            f'<div class="alert-explain">'
            f'<strong>What happened:</strong> {exp["what"]}<br><br>'
            f'<strong>Why the system flagged it:</strong> {exp["why"]}<br><br>'
            f'<strong>Most active sensor:</strong> {label} — {plain_z}<br><br>'
            f'<strong>Steps to take:</strong><br>{action_html}'
            f"</div>",
            unsafe_allow_html=True,
        )


def render_live_signoff(severity: str, audit_rule: str):
    with st.container(border=True):
        st.subheader("🛡️ Sign Off This Alert")
        st.caption("Stream is paused — review the sensor readings and chart above, then log your decision.")

        sa, sb, sc = st.columns([1, 1, 2])
        with sa:
            if st.button("✅ Confirm & Close", use_container_width=True, key="live_confirm"):
                entry = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "segment": "LIVE",
                    "system_severity": severity,
                    "final_severity": severity,
                    "decision": "CONFIRMED",
                    "operator_justification": "Concur with automated assessment.",
                    "rule_triggered": audit_rule,
                }
                pd.DataFrame([entry]).to_csv(AUDIT_LOG, mode="a", header=not os.path.exists(AUDIT_LOG), index=False)
                st.session_state["live_frozen"] = False
                st.success("Logged and stream resumed.")
        with sb:
            override_sev = st.selectbox(
                "Change status to:",
                ["NOMINAL", "WATCH", "UNCERTAIN", "CRITICAL"],
                index=["NOMINAL", "WATCH", "UNCERTAIN", "CRITICAL"].index(severity),
                key="live_override_sev",
            )
        with sc:
            reason = st.text_input("Reason for change (required):", value="", key="live_reason")
            if st.button("⚠️ Override & Close", use_container_width=True, disabled=not bool(reason.strip()), key="live_override"):
                entry = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "segment": "LIVE",
                    "system_severity": severity,
                    "final_severity": override_sev,
                    "decision": "OVERRIDDEN",
                    "operator_justification": reason.strip(),
                    "rule_triggered": audit_rule,
                }
                pd.DataFrame([entry]).to_csv(AUDIT_LOG, mode="a", header=not os.path.exists(AUDIT_LOG), index=False)
                st.session_state["live_frozen"] = False
                st.warning(f"Overridden to {override_sev} and logged. Stream resumed.")


def render_triage_cards(f_res: dict, t_res: dict, c_res: dict, active_note: str, pass_label: str):
    """Shared triage display used by Simulation and History pages."""
    severity = f_res["severity"]
    confidence = f_res["confidence"]
    worst_ch = t_res["worst_channel"]
    max_z = t_res["max_z_score"]
    cause = CAUSE_DISPLAY.get(f_res["rule_triggered"], f_res["rule_triggered"])

    col_banner, col_conf = st.columns([3, 1])
    with col_banner:
        st.markdown(f"""
        <div class="banner-{severity.lower()}">
            {SEVERITY_DISPLAY[severity]}
            <div style="font-size:14px;font-weight:normal;margin-top:6px;">
                {cause} &nbsp;|&nbsp; {pass_label}
            </div>
        </div>""", unsafe_allow_html=True)
    with col_conf:
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(confidence * 100),
            title={"text": "Confidence %", "font": {"size": 13}},
            number={"suffix": "%", "font": {"size": 20}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": GAUGE_COLORS.get(severity, "#3B82F6")},
                "steps": [
                    {"range": [0, 50], "color": "#374151"},
                    {"range": [50, 80], "color": "#2D3748"},
                    {"range": [80, 100], "color": "#1F2937"},
                ],
            },
        ))
        fig_g.update_layout(height=130, margin=dict(l=20, r=20, t=45, b=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_g, use_container_width=True)

    cls, lbl = confidence_label(confidence, severity)
    st.markdown(f'<span class="{cls}">{lbl}</span>', unsafe_allow_html=True)
    st.write("")
    st.info(f"📋 **Recommended Action:** {human_action(f_res['recommended_action'])}")
    render_uncertainty_callout(c_res, severity)
    render_explained_alert(severity, worst_ch, max_z)
    st.write("")

    col_left, col_right = st.columns([1, 1])
    with col_left:
        with st.container(border=True):
            st.subheader("🔍 Why was this decision made?")
            for r in f_res["reasoning"]:
                st.markdown(f"- {human_reasoning(r)}")
        with st.container(border=True):
            st.subheader("📝 Operator Note")
            st.write(f'*"{active_note if active_note else "[No note logged]"}"*')
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Known event?", "YES" if c_res["expected_event"] else "NO")
            c2.metric("Concern?", "YES" if c_res["operator_concern"] else "NO")
            c3.metric("Reassurance?", "YES" if c_res["operator_reassurance"] else "NO")
            c4.metric("Unclear?", "YES" if c_res["is_ambiguous_or_missing"] else "NO")

    with col_right:
        with st.container(border=True):
            st.subheader("📊 All 9 Sensors")
            if max_z > 1.5:
                st.write(f"**Most active:** {ch_label(worst_ch)} — {z_to_plain(max_z)}")
            else:
                st.write("**All channels normal**")
            ch_summary = []
            for ch, data in t_res["channel_results"].items():
                ch_summary.append({
                    "Sensor": ch_label(ch),
                    "Status": sensor_status(data["z_score"], data["hard_limit_breached"]),
                    "Reading": f"{data['mean']:.2e}",
                    "Max deviation": z_to_plain(data["z_score"]),
                    "AI check": iforest_to_plain(data["iforest_score"]),
                })
            st.dataframe(pd.DataFrame(ch_summary), use_container_width=True, height=265)


@st.cache_resource
def load_system():
    return (TelemetryEngine("models/layer1_artifacts.joblib"), ContextParser(), FusionEngine())


@st.cache_data
def load_data():
    eval_df = pd.read_csv("data/pass_notes_eval.csv")
    raw_segments_df = pd.read_csv("data/segments.csv")
    calibrated_path = "data/calibrated_from_raw_segments.csv"
    if os.path.exists(calibrated_path):
        calibrated_df = pd.read_csv(calibrated_path)
    else:
        from src.raw_ingestor import build_calibrated_dataset_from_raw_segments
        calibrated_df = build_calibrated_dataset_from_raw_segments("data/segments.csv", calibrated_path)
    return eval_df, calibrated_df, os.path.exists("data/segments.csv"), raw_segments_df


# Load systems
engine, parser, fusion = load_system()
eval_df, calibrated_df, has_segments, raw_segments_df = load_data()
ALL_CHANNELS = sorted(engine.channels.keys())


# ===========================================================================
# PAGE 1: LIVE FEED
# ===========================================================================
@st.fragment(run_every="1s")
def live_telemetry_panel(window_size: int):
    if not os.path.exists(LIVE_DB):
        missing_card("No live feed found. Start the simulator: <code>python src/satellite_simulator.py</code>")
        return
    try:
        conn = sqlite3.connect(LIVE_DB)
        live_df = pd.read_sql_query("SELECT * FROM telemetry", conn)
        conn.close()
    except Exception as e:
        missing_card(f"Cannot read live feed: {e}")
        return
    if live_df.empty:
        missing_card("Live feed is empty — waiting for first reading...")
        return

    missing_chs = [ch for ch in ALL_CHANNELS if ch not in live_df.columns]
    if missing_chs:
        st.warning(f"Feed missing columns for: {', '.join(missing_chs)} — excluded from scoring.")

    frozen = st.session_state.get("live_frozen", False)
    effective_window = len(live_df) if window_size == 0 else window_size

    _, cb, cc, cd = st.columns([2, 1, 1, 1])
    with cb:
        if frozen:
            if st.button("▶️ Resume Stream", use_container_width=True):
                st.session_state["live_frozen"] = False
                st.rerun()
        else:
            if st.button("⏸️ Freeze to Inspect", use_container_width=True):
                st.session_state["live_frozen"] = True
                st.session_state["live_snapshot"] = live_df.tail(effective_window).copy()
    with cc:
        last_ts = str(live_df["timestamp"].iloc[-1])[:19]
        st.caption(f"{len(live_df)} total readings | {last_ts} UTC")
    with cd:
        st.caption("🔴 Live" if not frozen else "⏸️ Paused")

    if frozen:
        window = st.session_state.get("live_snapshot", live_df.tail(effective_window))
        st.markdown(
            '<div class="banner-frozen">⏸️ Stream paused — data is frozen so you can read it. '
            '<div style="font-size:13px;font-weight:normal;">Sign off below, or press ▶️ to resume without logging.</div></div>',
            unsafe_allow_html=True,
        )
    else:
        window = live_df.tail(effective_window)

    ch_rows, any_breach, any_spike, max_recent_z, worst_ch = [], False, False, 0.0, ""

    for ch in ALL_CHANNELS:
        if ch not in window.columns:
            ch_rows.append({"Sensor": ch_label(ch), "Status": "⚫ No data", "Latest": "—", "Recent Mean": "—", "Recent Max": "—", "AI check": "—"})
            continue
        vals = window[ch].dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            ch_rows.append({"Sensor": ch_label(ch), "Status": "⚫ All blank", "Latest": "—", "Recent Mean": "—", "Recent Max": "—", "AI check": "—"})
            continue
        # Score the most recent 5 readings so old spikes don't lock the live banner forever
        recent = vals[-5:]
        feats = compute_channel_features_from_raw(recent)
        art = engine.channels[ch]
        recent_peak_z = float(np.max(np.abs(recent - art["mu"]) / art["sigma"]))
        latest_z = float(abs(recent[-1] - art["mu"]) / art["sigma"])
        scored = engine.score_channel(ch, feats)

        # Guard: a single initial row (<3 samples) always has std==0, not a real flatline
        breached = scored["hard_limit_breached"]
        if breached and len(recent) < 3 and scored["violations"] == ["Sensor flatlined (std == 0)"]:
            breached = False

        spiked = latest_z > 3.5 or recent_peak_z > 3.5
        any_breach |= breached
        any_spike |= spiked
        if recent_peak_z > max_recent_z:
            max_recent_z, worst_ch = recent_peak_z, ch
        ch_rows.append({
            "Sensor": ch_label(ch),
            "Status": sensor_status(recent_peak_z, breached or spiked),
            "Latest": f"{recent[-1]:.3e} ({latest_z:.1f}σ)",
            "Recent Mean": f"{feats['mean']:.3e}",
            "Recent Max": z_to_plain(recent_peak_z),
            "AI check": iforest_to_plain(scored["iforest_score"]),
        })

    if any_breach or any_spike:
        live_sev, live_rule = "CRITICAL", "LIVE: Spike/Envelope Breach"
    elif max_recent_z > 2.2:
        live_sev, live_rule = "WATCH", "LIVE: Statistical Watch"
    else:
        live_sev, live_rule = "NOMINAL", "LIVE: Nominal Stream"

    cause = CAUSE_DISPLAY.get(live_rule, live_rule)
    worst_label = ch_label(worst_ch) if worst_ch else "—"

    # Only show "Most active" if it's elevated
    if max_recent_z > 1.5:
        most_active_text = f"Most active: {worst_label} ({z_to_plain(max_recent_z)})"
    else:
        most_active_text = "All channels normal"
    
    st.markdown(f"""
    <div class="banner-{live_sev.lower()}">
        {SEVERITY_DISPLAY[live_sev]}
        <div style="font-size:14px;font-weight:normal;margin-top:6px;">
            {cause} &nbsp;|&nbsp; {most_active_text}
        </div>
    </div>""", unsafe_allow_html=True)

    live_conf = {"CRITICAL": 0.97, "WATCH": 0.78, "NOMINAL": 0.92}.get(live_sev, 0.45)
    cls, lbl = confidence_label(live_conf, live_sev)
    st.markdown(f'<span class="{cls}">{lbl}</span>', unsafe_allow_html=True)
    st.write("")

    render_explained_alert(live_sev, worst_ch or "—", max_recent_z)

    st.session_state["live_result"] = {
        "severity": live_sev, "rule": live_rule,
        "worst_channel": worst_ch, "max_peak_z": max_recent_z, "confidence": live_conf,
    }

    with st.container(border=True):
        st.subheader("📊 All 9 Sensors — Current Readings")
        st.caption(f"Based on the last {len(window)} of {len(live_df)} total readings in `data/live_telemetry.db`. Status shows deviation: 🔵 Slightly high, ⚠️ Elevated, 🚨 Spike, 🚨 Breach.")
        st.dataframe(pd.DataFrame(ch_rows), use_container_width=True, height=345)

    with st.container(border=True):
        st.subheader("📈 Sensor Signal Chart")
        st.caption("Y-axis = distance from normal (σ). Red dotted lines = ±3.5σ safety boundary.")
        avail = [ch for ch in ALL_CHANNELS if ch in window.columns]
        default = [worst_ch] if worst_ch in avail else avail[:1]
        sel = st.multiselect("Choose sensors to show:", options=avail, format_func=ch_label, default=default, key="live_chart_channels")
        if sel:
            fig = go.Figure()
            for ch in sel:
                art = engine.channels[ch]
                vals = window[ch].dropna().to_numpy(dtype=float)
                if not len(vals):
                    continue
                z = (vals - art["mu"]) / art["sigma"]
                fig.add_trace(go.Scatter(y=z, mode="lines", name=ch_label(ch), line=dict(width=1.5)))
            fig.add_hline(y=3.5, line_dash="dot", line_color="#EF4444", annotation_text="⚠ Upper limit")
            fig.add_hline(y=-3.5, line_dash="dot", line_color="#EF4444", annotation_text="⚠ Lower limit")
            fig.add_hline(y=0, line_dash="dash", line_color="#10B981", annotation_text="Normal")
            fig.update_layout(
                xaxis_title="Readings (oldest → newest)",
                yaxis_title="Distance from normal (σ)",
                template="plotly_dark",
                height=340,
                margin=dict(l=20, r=20, t=40, b=20),
                legend=dict(orientation="h", y=1.12),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            missing_card("Choose at least one sensor above to see the chart.")

    if frozen:
        st.write("")
        render_live_signoff(live_sev, live_rule)


def render_live_page():
    st.header("🔴 Live Sensor Feed")
    st.caption("Streams continuously from `data/live_telemetry.db`. Run `python src/satellite_simulator.py` to generate new readings every 5s.")

    window_opt = st.sidebar.selectbox(
        "Live window size:",
        [("Last 50 readings", 50), ("Last 100 readings", 100), ("Last 250 readings", 250), ("All readings", 0)],
        index=2,
        format_func=lambda x: x[0],
    )
    window_size = window_opt[1]

    st.sidebar.markdown("---")
    st.sidebar.caption("Simulator commands:")
    st.sidebar.code("python src/satellite_simulator.py", language="bash")
    st.sidebar.code("python src/satellite_simulator.py --spike random", language="bash")
    st.sidebar.code("python src/satellite_simulator.py --flatline CADC0872", language="bash")

    live_telemetry_panel(window_size)


# ===========================================================================
# PAGE 2: SIMULATION
# ===========================================================================
def render_simulation_page():
    st.header("🧪 What-If Telemetry Simulation")
    st.markdown(
        '<div class="sim-banner">🧪 <strong>Interactive Simulation Sandbox</strong> — '
        'tweak sensor offsets, inject flatlines, or edit the operator log to test how the 3-layer '
        'fusion engine responds in real time.</div>',
        unsafe_allow_html=True,
    )

    # Sidebar controls for Simulation
    st.sidebar.subheader("Baseline Pass")
    base_choice = st.sidebar.selectbox(
        "Start from:",
        [p[0] for p in PRESETS] + ["— Browse all 529 passes —"],
        index=4,
        key="sim_base_choice",
    )
    preset_map = dict(PRESETS)
    if base_choice in preset_map:
        sub = eval_df[eval_df["archetype"].str.contains(preset_map[base_choice], na=False)]
        base_seg = int(sub.iloc[0]["segment"]) if not sub.empty else int(eval_df.iloc[0]["segment"])
    else:
        seg_labels = {r["segment"]: f"Pass #{r['segment']} ({r['archetype']})" for _, r in eval_df.iterrows()}
        base_seg = st.sidebar.selectbox("Pass number:", list(seg_labels.keys()), format_func=lambda s: seg_labels[s], key="sim_seg_pick")

    pass_eval_record = eval_df[eval_df["segment"] == base_seg].iloc[0]
    pass_calibrated_rows = calibrated_df[calibrated_df["segment"] == base_seg]

    if pass_calibrated_rows.empty:
        missing_card(f"No data found for Pass #{base_seg}.")
        return

    st.sidebar.markdown("---")
    st.sidebar.subheader("Sensor Perturbations")
    sim_ch = st.sidebar.selectbox("Target sensor:", ALL_CHANNELS, format_func=ch_label, key="sim_ch")
    sim_shift = st.sidebar.slider("Mean shift (σ)", -5.0, 5.0, 0.0, 0.2, key="sim_shift")
    sim_flatline = st.sidebar.checkbox("Simulate flatline (std = 0)", value=False, key="sim_flatline")
    sim_note = st.sidebar.text_area(
        "Operator log note:",
        value=str(pass_eval_record["operator_note"]) if pd.notna(pass_eval_record["operator_note"]) else "",
        height=100,
        key="sim_note",
    )

    if st.sidebar.button("Reset Simulation", use_container_width=True):
        st.rerun()

    # Apply perturbations
    sim_rows = pass_calibrated_rows.copy()
    mask = sim_rows["channel"] == sim_ch
    if mask.any():
        sim_rows.loc[mask, "mean"] += sim_shift * engine.channels[sim_ch]["sigma"]
        if sim_flatline:
            sim_rows.loc[mask, "std"] = 0.0
            sim_rows.loc[mask, "var"] = 0.0
            sim_rows.loc[mask, "is_flatlined"] = 1

    t_res = engine.score_pass(sim_rows)
    c_res = parser.parse(sim_note)
    f_res = fusion.evaluate(t_res, c_res)

    render_triage_cards(f_res, t_res, c_res, sim_note, f"Simulated from Pass #{base_seg}")


# ===========================================================================
# PAGE 3: HISTORY
# ===========================================================================
def render_history_page():
    st.header("📅 Telemetry & Decision History")

    tab_passes, tab_audit = st.tabs([
        f"🛰️ Historical Passes ({len(eval_df)} passes)",
        "📋 Operator Audit Log",
    ])

    with tab_passes:
        st.markdown(
            '<div class="archive-banner">📂 <strong>Historical Pass Archive</strong> — '
            f'browsing all {len(eval_df)} downlinked passes from <code>data/segments.csv</code>. '
            'Select a preset or filter by condition to inspect any pass.</div>',
            unsafe_allow_html=True,
        )

        col_f1, col_f2 = st.columns([1, 2])
        with col_f1:
            cond_map = {
                "All (529 passes)": None,
                "Healthy (True Nominal)": "True Nominal",
                "Warning (Contextual / Symptom / Uncertain)": "Contextual|Subtle|Uncertainty",
                "Anomaly (Hard-Limit Violation)": "Hard-Limit",
            }
            filter_cond = st.selectbox("Filter by condition:", list(cond_map.keys()), key="hist_filter")
            pattern = cond_map[filter_cond]
            fdf = eval_df[eval_df["archetype"].str.contains(pattern, na=False)] if pattern else eval_df

        with col_f2:
            seg_labels = {
                r["segment"]: f"Pass #{r['segment']} — {r['archetype']}"
                for _, r in fdf.iterrows()
            }
            selected_seg = st.selectbox(
                f"Select Pass ({len(fdf)} matching):",
                list(seg_labels.keys()),
                format_func=lambda s: seg_labels[s],
                key="hist_seg",
            )

        dl_c1, dl_c2, dl_c3 = st.columns(3)
        with dl_c1:
            st.download_button(
                label=f"⬇️ Download Filtered Passes ({len(fdf)} rows)",
                data=fdf.to_csv(index=False).encode("utf-8"),
                file_name="historical_passes.csv",
                mime="text/csv",
                use_container_width=True,
                key="dl_filtered_passes",
            )

        pass_eval_record = eval_df[eval_df["segment"] == selected_seg].iloc[0]
        pass_calibrated_rows = calibrated_df[calibrated_df["segment"] == selected_seg]

        with dl_c2:
            st.download_button(
                label=f"⬇️ Download Pass #{selected_seg} Features",
                data=pass_calibrated_rows.to_csv(index=False).encode("utf-8"),
                file_name=f"pass_{selected_seg}_features.csv",
                mime="text/csv",
                disabled=pass_calibrated_rows.empty,
                use_container_width=True,
                key="dl_pass_features",
            )
        with dl_c3:
            raw_pass_rows = raw_segments_df[raw_segments_df["segment"] == selected_seg] if has_segments else pd.DataFrame()
            st.download_button(
                label=f"⬇️ Download Pass #{selected_seg} Raw Waveform",
                data=raw_pass_rows.to_csv(index=False).encode("utf-8"),
                file_name=f"pass_{selected_seg}_raw.csv",
                mime="text/csv",
                disabled=raw_pass_rows.empty,
                use_container_width=True,
                key="dl_pass_raw",
            )

        if pass_calibrated_rows.empty:
            missing_card(f"No data found for Pass #{selected_seg}.")
        else:
            active_note = str(pass_eval_record["operator_note"]) if pd.notna(pass_eval_record["operator_note"]) else ""
            t_res = engine.score_pass(pass_calibrated_rows)
            c_res = parser.parse(active_note)
            f_res = fusion.evaluate(t_res, c_res)

            render_triage_cards(f_res, t_res, c_res, active_note, f"Pass #{selected_seg}")

            st.subheader(f"📈 Raw Waveform — Pass #{selected_seg}")
            st.caption("Y-axis = distance from normal (σ). Red dotted lines = ±3.5σ safety boundary.")
            if has_segments:
                worst_ch = t_res["worst_channel"]
                default_ch = worst_ch if worst_ch in ALL_CHANNELS else ALL_CHANNELS[0]
                selected_chs = st.multiselect(
                    "Choose sensors:", ALL_CHANNELS, format_func=ch_label,
                    default=[default_ch], key="archive_chart_channels",
                )
                if selected_chs:
                    figs, any_data = go.Figure(), False
                    for plot_ch in selected_chs:
                        art = engine.channels[plot_ch]
                        seg_data = raw_segments_df[(raw_segments_df["segment"] == selected_seg) & (raw_segments_df["channel"] == plot_ch)]
                        if seg_data.empty:
                            continue
                        vals = seg_data["value"].dropna().to_numpy(dtype=float)
                        if not len(vals):
                            continue
                        figs.add_trace(go.Scatter(y=(vals - art["mu"]) / art["sigma"], mode="lines", name=ch_label(plot_ch), line=dict(width=1.5)))
                        any_data = True
                    if any_data:
                        figs.add_hline(y=3.5, line_dash="dot", line_color="#EF4444", annotation_text="⚠ Upper limit")
                        figs.add_hline(y=-3.5, line_dash="dot", line_color="#EF4444", annotation_text="⚠ Lower limit")
                        figs.add_hline(y=0, line_dash="dash", line_color="#10B981", annotation_text="Normal")
                        figs.update_layout(
                            xaxis_title="Readings (oldest → newest)",
                            yaxis_title="Distance from normal (σ)",
                            template="plotly_dark",
                            height=320,
                            margin=dict(l=20, r=20, t=40, b=20),
                            legend=dict(orientation="h", y=1.12),
                        )
                        st.plotly_chart(figs, use_container_width=True)
                    else:
                        missing_card(f"No signal data found for the selected sensors on Pass #{selected_seg}.")
                else:
                    missing_card("Choose at least one sensor above to see the chart.")
            else:
                missing_card("`data/segments.csv` not found.")

    with tab_audit:
        st.subheader("📋 Operator Sign-Off & Override Log")
        if not os.path.exists(AUDIT_LOG):
            missing_card("No decisions logged yet. Freeze and sign off an alert in Live Feed mode to record entries here.")
        else:
            log_df = pd.read_csv(AUDIT_LOG)
            if log_df.empty:
                missing_card("Log file exists but has no entries.")
            else:
                log_df["timestamp"] = pd.to_datetime(log_df["timestamp"], utc=True, errors="coerce")
                log_df = log_df.sort_values("timestamp", ascending=False)

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Total Decisions", len(log_df))
                m2.metric("🚨 Critical", int((log_df["final_severity"] == "CRITICAL").sum()))
                m3.metric("✅ Confirmed", int((log_df["decision"] == "CONFIRMED").sum()))
                m4.metric("⚠️ Overridden", int((log_df["decision"] == "OVERRIDDEN").sum()))

                st.download_button(
                    label=f"⬇️ Download Full Audit Log ({len(log_df)} entries)",
                    data=log_df.to_csv(index=False).encode("utf-8"),
                    file_name="operator_audit_log.csv",
                    mime="text/csv",
                    key="dl_audit_log",
                )

                def highlight_critical(row):
                    return ['background-color: #C62828; color: white' if row['Status'] == 'CRITICAL' else '' for _ in row]

                st.dataframe(
                    log_df[["timestamp", "segment", "system_severity", "final_severity", "decision", "operator_justification", "rule_triggered"]]
                    .rename(columns={
                        "timestamp": "When (UTC)",
                        "segment": "Pass",
                        "system_severity": "System Verdict",
                        "final_severity": "Status",
                        "decision": "Decision",
                        "operator_justification": "Operator Reason",
                        "rule_triggered": "Rule",
                    })
                    .style.apply(highlight_critical, axis=1),
                    use_container_width=True,
                    height=420,
                )


# ===========================================================================
# NAVIGATION & SHELL
# ===========================================================================
st.sidebar.title("🛰️ Ground Station Console")
st.sidebar.caption("AI-assisted health assessment — operator sign-off required")

page = st.sidebar.radio(
    "Navigation:",
    ["🔴 Live Feed", "🧪 Simulation", "📅 History"],
    key="nav_page",
)
st.sidebar.markdown("---")

st.title("🛰️ Spacecraft Telemetry Health")
st.caption("AI-assisted check — a human operator must confirm or override every decision")

if page.startswith("🔴"):
    render_live_page()
elif page.startswith("🧪"):
    render_simulation_page()
else:
    render_history_page()
