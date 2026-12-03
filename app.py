"""Streamlit Dashboard for the Drone Security Analyst Agent."""

from __future__ import annotations

import os
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.agent import DroneSecurityAgent, load_feed_file
from src.config import SecurityConfig
from src.frame_renderer import render_frame_hud
from src.models import FrameEventInput

load_dotenv()

FEED_PATH = Path(__file__).parent / "data" / "sample_feed.json"

SEVERITY_COLORS = {
    "CRITICAL": ("#DC2626", "#450A0A"),
    "HIGH": ("#EA580C", "#431407"),
    "MEDIUM": ("#CA8A04", "#422006"),
    "LOW": ("#2563EB", "#172554"),
}


def resolve_gemini_api_key() -> str | None:
    """Resolve optional Gemini API key via st.secrets -> os.getenv -> None (demo mode)."""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
        if secret_key and str(secret_key).strip():
            return str(secret_key).strip()
    except Exception:
        # No secrets.toml configured (safe local / demo fallback)
        pass
    env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    return env_key.strip() if env_key and env_key.strip() else None


def init_session_state() -> None:
    """Initialize agent, simulation feed, and UI state once per browser session."""
    if "feed_events" not in st.session_state:
        st.session_state.feed_events = load_feed_file(FEED_PATH)
    if "session_db_path" not in st.session_state:
        st.session_state.session_db_path = str(
            Path(tempfile.gettempdir()) / f"drone_security_{uuid.uuid4().hex[:10]}.db"
        )
    if "agent" not in st.session_state:
        cfg = SecurityConfig(gemini_api_key=resolve_gemini_api_key())
        ag = DroneSecurityAgent(db_path=st.session_state.session_db_path, config=cfg)
        ag.reset()
        st.session_state.agent = ag
    if "feed_idx" not in st.session_state:
        st.session_state.feed_idx = 0
    if "auto_play" not in st.session_state:
        st.session_state.auto_play = False
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "qa_history" not in st.session_state:
        st.session_state.qa_history = []
    if "custom_counter" not in st.session_state:
        st.session_state.custom_counter = 1


def step_simulation(count: int = 1) -> None:
    """Advance simulation by `count` frames from sample_feed.json."""
    agent: DroneSecurityAgent = st.session_state.agent
    events: list[FrameEventInput] = st.session_state.feed_events
    for _ in range(count):
        if st.session_state.feed_idx >= len(events):
            st.session_state.auto_play = False
            break
        ev = events[st.session_state.feed_idx]
        res = agent.process_frame(ev)
        st.session_state.last_result = res
        st.session_state.feed_idx += 1
    if st.session_state.feed_idx >= len(events):
        st.session_state.auto_play = False


def reset_simulation() -> None:
    """Clear database, FAISS index, and restart patrol feed."""
    st.session_state.agent.reset()
    st.session_state.feed_idx = 0
    st.session_state.auto_play = False
    st.session_state.last_result = None
    st.session_state.qa_history = []
    st.session_state.custom_counter = 1


def run_qa(question: str) -> None:
    """Execute natural-language RAG query and append to chat history."""
    if not question.strip():
        return
    agent: DroneSecurityAgent = st.session_state.agent
    result = agent.answer_query(question.strip(), top_k=6)
    st.session_state.qa_history.append({"question": question.strip(), **result})


def main() -> None:
    st.set_page_config(
        page_title="Drone Security Analyst Agent",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session_state()

    agent: DroneSecurityAgent = st.session_state.agent
    events: list[FrameEventInput] = st.session_state.feed_events
    total_events = len(events)
    processed_count = len(agent.db.get_frames(limit=1000))
    all_alerts = agent.db.get_alerts()
    active_alerts = [a for a in all_alerts if a.status == "ACTIVE"]
    high_active = [a for a in active_alerts if a.severity in ("CRITICAL", "HIGH")]

    # --- Sidebar: Configuration & System Status ---
    with st.sidebar:
        st.header("Patrol Control & Config")
        st.caption(f"Index Backend: `{agent.indexer.backend_name}`")
        st.caption(f"Reasoning Mode: `{agent.llm_mode}`")

        api_key_input = st.text_input(
            "Optional Gemini API Key",
            type="password",
            placeholder="AIza... (blank = deterministic fallback)",
            help="Used for contextual reasoning, Q&A synthesis, and video summary. Falls back safely if blank or rate-limited.",
        )
        if api_key_input:
            agent.set_api_key(api_key_input)

        st.divider()
        st.subheader("Detection Thresholds")
        play_interval = st.slider("Auto-Play Interval (sec)", 0.4, 2.5, 0.9, 0.1)
        agent.config.loitering_dwell_seconds = float(
            st.slider("Midnight Loitering Dwell (sec)", 30, 300, 120, 30)
        )
        gate_limit = float(st.slider("Main Gate Speed Limit (km/h)", 15, 50, 25, 5))
        agent.config.zone_speed_limits["main_gate"] = gate_limit

        st.divider()
        st.subheader("Simulation Progress")
        st.progress(
            min(1.0, st.session_state.feed_idx / max(1, total_events)),
            text=f"Feed Frame {st.session_state.feed_idx} / {total_events}",
        )
        if st.button("Reset Patrol Simulation", width="stretch"):
            reset_simulation()
            st.rerun()

    # --- Header & Playback Bar ---
    st.title("Drone Security Analyst Agent")
    st.caption(
        "Autonomous telemetry + frame analysis, cross-frame entity memory, rule/AI alerts, and SQLite + FAISS event search."
    )

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.2, 1.2, 1.3, 1.3])
    with ctrl1:
        if st.button(
            "Step +1 Frame",
            type="primary",
            disabled=st.session_state.feed_idx >= total_events,
            width="stretch",
        ):
            step_simulation(1)
            st.rerun()
    with ctrl2:
        play_label = "Pause Auto-Play" if st.session_state.auto_play else "Auto-Play Feed"
        if st.button(
            play_label,
            disabled=st.session_state.feed_idx >= total_events and not st.session_state.auto_play,
            width="stretch",
        ):
            st.session_state.auto_play = not st.session_state.auto_play
            st.rerun()
    with ctrl3:
        if st.button(
            "Run Full 24h Feed",
            disabled=st.session_state.feed_idx >= total_events,
            width="stretch",
        ):
            step_simulation(total_events - st.session_state.feed_idx)
            st.rerun()
    with ctrl4:
        if st.button("Reset Feed", width="stretch"):
            reset_simulation()
            st.rerun()

    # --- Highlighted High-Priority Security Banner ---
    if high_active:
        top_alert = high_active[0]
        st.error(
            f"**ACTIVE {top_alert.severity} SECURITY ALERT:** {top_alert.title} — {top_alert.rationale}"
        )

    # --- Top Telemetry KPI Strip ---
    last_res = st.session_state.last_result
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    if last_res is not None:
        fr = last_res.frame
        k1.metric("Mission Clock", fr.timestamp.split("T")[-1])
        k2.metric("Active Zone", fr.zone.replace("_", " ").title())
        k3.metric("Altitude", f"{fr.altitude_m:.1f} m")
        k4.metric("Battery", f"{fr.battery_pct:.0f}%")
    else:
        k1.metric("Mission Clock", "--:--:--")
        k2.metric("Active Zone", "Standby")
        k3.metric("Altitude", "--")
        k4.metric("Battery", "--")
    k5.metric("Frames Indexed", str(processed_count))
    k6.metric("Active Alerts", str(len(active_alerts)), delta=f"{len(high_active)} High/Crit" if high_active else None)

    # --- One-Sentence AI Video Summary Card ---
    summary_text = agent.generate_video_summary()
    st.info(f"**One-Sentence AI Video Summary:** {summary_text}")

    # --- Live Custom Frame & Telemetry Event Injector ---
    with st.expander("Live Custom Event Injector (Test Custom Telemetry + Frame Descriptions)", expanded=False):
        with st.form("custom_event_form", clear_on_submit=False):
            c1, c2, c3, c4 = st.columns(4)
            custom_zone = c1.selectbox(
                "Zone",
                [
                    "main_gate",
                    "loading_bay",
                    "parking_lot",
                    "north_perimeter",
                    "restricted_perimeter",
                ],
            )
            custom_time = c2.text_input("Timestamp (ISO)", value="2026-12-04T00:05:00")
            custom_alt = c3.number_input("Altitude (m)", min_value=5.0, max_value=120.0, value=21.0)
            custom_bat = c4.number_input("Battery (%)", min_value=1.0, max_value=100.0, value=65.0)
            custom_desc = st.text_input(
                "Simulated Frame Description",
                value="Blue Ford F150 pickup truck entering main gate at 20 km/h",
            )
            submitted_custom = st.form_submit_button("Inject & Analyze Live Frame", type="primary")
            if submitted_custom:
                try:
                    datetime.fromisoformat(custom_time.strip())
                    custom_id = f"LIVE-{st.session_state.custom_counter:03d}"
                    st.session_state.custom_counter += 1
                    ev = FrameEventInput(
                        frame_id=custom_id,
                        timestamp=custom_time.strip(),
                        zone=custom_zone,
                        altitude_m=float(custom_alt),
                        battery_pct=float(custom_bat),
                        description=custom_desc.strip(),
                    )
                    res = agent.process_frame(ev)
                    st.session_state.last_result = res
                    st.success(f"Injected {custom_id}: {res.ai_note}")
                    st.rerun()
                except ValueError:
                    st.error("Invalid ISO timestamp format. Use YYYY-MM-DDTHH:MM:SS.")

    # --- Main Split: Live Feed Playback & Active Alerts ---
    left_col, right_col = st.columns([1.35, 1.0], gap="large")

    with left_col:
        st.subheader("Real-Time Telemetry & Frame Feed")
        if last_res is not None:
            hud_bytes = render_frame_hud(
                last_res.frame,
                alerts=last_res.alerts_triggered,
                is_repeat_entry=last_res.is_repeat_entry,
            )
            st.image(hud_bytes, width="stretch")
            st.markdown(f"**Frame `{last_res.frame.frame_id}` Description:** {last_res.frame.description}")
            st.caption(f"Analyst Assessment: {last_res.ai_note}")

            if last_res.entity_contexts:
                badge_parts = []
                for ctx in last_res.entity_contexts:
                    rep = " | REPEAT ENTRY" if ctx.is_repeat_entry else ""
                    dwell = f" | Dwell {ctx.dwell_seconds:.0f}s" if ctx.dwell_seconds > 0 else ""
                    badge_parts.append(
                        f"`{ctx.display_name}` (Visit #{ctx.visit_number}, Seen {ctx.total_sightings_today}x{rep}{dwell})"
                    )
                st.markdown("**Cross-Frame Entity Memory:** " + " · ".join(badge_parts))
        else:
            st.markdown(
                """
                <div style="border: 1px dashed #334155; border-radius: 10px; padding: 48px 24px; text-align: center; color: #94A3B8;">
                    <h4>Drone Feed Standby</h4>
                    <p>Click <b>Step +1 Frame</b>, <b>Auto-Play Feed</b>, or <b>Run Full 24h Feed</b> above to ingest telemetry &amp; frames.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right_col:
        st.subheader(f"Security Alerts Feed ({len(all_alerts)})")
        if not all_alerts:
            st.caption("No security alerts triggered yet.")
        else:
            severity_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
            sorted_alerts = sorted(
                all_alerts,
                key=lambda a: (0 if a.status == "ACTIVE" else 1, severity_order.get(a.severity, 9)),
            )
            for al in sorted_alerts:
                border_col, bg_col = SEVERITY_COLORS.get(al.severity, ("#475569", "#1E293B"))
                status_pill = "ACTIVE" if al.status == "ACTIVE" else "ACKNOWLEDGED"
                st.markdown(
                    f"""
                    <div style="border-left: 4px solid {border_col}; background-color: {bg_col}; padding: 10px 14px; border-radius: 6px; margin-bottom: 8px;">
                        <div style="font-size: 0.78rem; font-weight: 700; color: {border_col};">
                            {al.severity} · {al.rule_id} · {status_pill}
                        </div>
                        <div style="font-size: 0.98rem; font-weight: 600; color: #F8FAFC; margin: 2px 0;">
                            {al.title}
                        </div>
                        <div style="font-size: 0.85rem; color: #CBD5E1;">
                            {al.rationale}
                        </div>
                        <div style="font-size: 0.75rem; color: #94A3B8; margin-top: 4px;">
                            Zone: <code>{al.zone}</code> · Frames: <code>{', '.join(al.evidence_frame_ids)}</code>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if al.status == "ACTIVE":
                    if st.button("Acknowledge", key=f"ack_{al.alert_id}"):
                        agent.db.acknowledge_alert(al.alert_id)
                        st.rerun()

    st.divider()

    # --- Bottom Tabs: Q&A Search, Structured Logs, Entity Memory ---
    tab_qa, tab_logs, tab_entities = st.tabs(
        ["Ask the Drone Agent (FAISS + SQLite)", "Structured Event Logs", "Cross-Frame Entity Memory"]
    )

    with tab_qa:
        st.caption(
            "Query indexed frames using hybrid FAISS vector similarity + SQLite FTS5 keyword search."
        )
        q_cols = st.columns(3)
        if q_cols[0].button("show all truck events", width="stretch"):
            run_qa("show all truck events")
            st.rerun()
        if q_cols[1].button("Blue Ford F150 repeat entries?", width="stretch"):
            run_qa("Blue Ford F150 repeat entries")
            st.rerun()
        if q_cols[2].button("main gate activity after midnight", width="stretch"):
            run_qa("main gate activity after midnight")
            st.rerun()

        with st.form("qa_search_form", clear_on_submit=True):
            qa_in, qa_btn = st.columns([5, 1])
            user_q = qa_in.text_input(
                "Ask the Drone Agent",
                placeholder="e.g., show all truck events or what happened at the main gate at 00:01?",
                label_visibility="collapsed",
            )
            asked = qa_btn.form_submit_button("Ask", type="primary", width="stretch")
            if asked and user_q.strip():
                run_qa(user_q)
                st.rerun()

        for item in reversed(st.session_state.qa_history):
            with st.chat_message("user"):
                st.write(item["question"])
            with st.chat_message("assistant"):
                st.markdown(item["answer"])
                if item["hits"]:
                    with st.expander(f"Retrieved Frame Evidence ({len(item['hits'])} matches)"):
                        hit_rows = [
                            {
                                "Frame": h.frame["frame_id"],
                                "Timestamp": h.frame["timestamp"].replace("T", " "),
                                "Zone": h.frame["zone"],
                                "Description": h.frame["description"],
                                "Repeat": h.frame["is_repeat_entry"],
                                "Match": h.match_reason,
                            }
                            for h in item["hits"]
                        ]
                        st.dataframe(pd.DataFrame(hit_rows), width="stretch", hide_index=True)

    with tab_logs:
        all_frames = agent.db.get_frames(limit=1000)
        if not all_frames:
            st.caption("No frame logs recorded yet.")
        else:
            zones = ["ALL"] + sorted({f["zone"] for f in all_frames})
            f_col1, f_col2 = st.columns([1, 2])
            selected_zone = f_col1.selectbox("Filter by Zone", zones)
            keyword_filter = f_col2.text_input("Quick Keyword Filter", placeholder="e.g., Ford, FedEx, hoodie")

            filtered = [
                f
                for f in all_frames
                if (selected_zone == "ALL" or f["zone"] == selected_zone)
                and (
                    not keyword_filter.strip()
                    or keyword_filter.lower() in f["description"].lower()
                    or keyword_filter.lower() in f.get("entity_tags", "").lower()
                )
            ]
            log_df = pd.DataFrame(
                [
                    {
                        "Frame ID": f["frame_id"],
                        "Timestamp": f["timestamp"].replace("T", " "),
                        "Zone": f["zone"],
                        "Alt (m)": f["altitude_m"],
                        "Battery (%)": f["battery_pct"],
                        "Repeat Entry": f["is_repeat_entry"],
                        "Description": f["description"],
                        "Analyst Note": f.get("ai_note", ""),
                    }
                    for f in filtered
                ]
            )
            st.dataframe(log_df, width="stretch", hide_index=True)
            st.download_button(
                "Export Logs CSV",
                data=log_df.to_csv(index=False).encode("utf-8"),
                file_name="drone_security_logs.csv",
                mime="text/csv",
            )

    with tab_entities:
        ent_rows = agent.db.get_all_entity_summaries()
        if not ent_rows:
            st.caption("No tracked entities yet.")
        else:
            ent_df = pd.DataFrame(
                [
                    {
                        "Entity": r["display_name"],
                        "Type": r["entity_type"],
                        "Canonical Key": r["canonical_key"],
                        "Total Sightings": r["total_sightings"],
                        "Max Visit #": r["max_visit_number"],
                        "Max Dwell (s)": round(float(r["max_dwell_seconds"]), 1),
                        "Zones Visited": r["zones_visited"],
                        "First Seen": r["first_seen_at"].replace("T", " "),
                        "Last Seen": r["last_seen_at"].replace("T", " "),
                    }
                    for r in ent_rows
                ]
            )
            st.dataframe(ent_df, width="stretch", hide_index=True)

    # --- Auto-Play Ticker (after full UI render) ---
    if st.session_state.auto_play and st.session_state.feed_idx < total_events:
        time.sleep(play_interval)
        step_simulation(1)
        st.rerun()


if __name__ == "__main__":
    main()
