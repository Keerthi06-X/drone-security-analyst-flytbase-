"""Drone Security Analyst Agent: cross-frame memory, alerts, Gemini/fallback reasoning, and RAG Q&A."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import SecurityConfig
from src.database import SecurityDatabase
from src.indexer import FrameIndexer, SECURITY_SYNONYMS
from src.models import (
    DetectedEntity,
    EntityMemoryContext,
    EntityType,
    FrameEventInput,
    ProcessedFrameResult,
    SecurityAlert,
)

try:
    from google import genai  # type: ignore

    HAS_GENAI = True
except ImportError:  # pragma: no cover
    genai = None
    HAS_GENAI = False


VEHICLE_WORDS = {
    "truck",
    "pickup",
    "f150",
    "van",
    "sedan",
    "car",
    "suv",
    "charger",
    "camry",
    "ford",
    "toyota",
    "dodge",
    "fedex",
    "dhl",
    "forklift",
    "cart",
    "vehicle",
}
PERSON_WORDS = {"person", "pedestrian", "individual", "man", "woman", "guard", "driver"}
COLOR_WORDS = {"blue", "silver", "white", "black", "red", "yellow", "orange", "green", "gray", "dark"}


def normalize_canonical_key(entity: DetectedEntity) -> str:
    """Create a stable canonical identifier for cross-frame tracking."""
    label = entity.label.strip().lower()
    for prefix in ("same ", "the ", "a ", "an "):
        if label.startswith(prefix):
            label = label[len(prefix) :]
    if entity.entity_type == "vehicle" and entity.color and entity.make and entity.model:
        raw = f"{entity.color}_{entity.make}_{entity.model}".lower()
    else:
        raw = label
    slug = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
    return f"{entity.entity_type}:{slug or 'unknown'}"


def build_entity_tags(entities: list[DetectedEntity], contexts: list[EntityMemoryContext]) -> str:
    """Build enriched searchable tag string including canonical keys and synonyms."""
    tags: list[str] = []
    for ent, ctx in zip(entities, contexts):
        tags.append(ctx.canonical_key)
        tags.append(ent.label.lower())
        if ent.vehicle_class:
            tags.append(ent.vehicle_class.lower())
        if ent.make:
            tags.append(ent.make.lower())
        if ent.model:
            tags.append(ent.model.lower())
        if ent.color:
            tags.append(ent.color.lower())
        for tok in re.findall(r"[a-z0-9]+", ent.label.lower()):
            if tok in SECURITY_SYNONYMS:
                tags.extend(SECURITY_SYNONYMS[tok])
    return " ".join(dict.fromkeys(tags))


def parse_entities_from_description(description: str) -> list[DetectedEntity]:
    """Deterministic fallback entity parser for live custom text events."""
    desc_lower = description.lower()
    entities: list[DetectedEntity] = []

    speed_match = re.search(r"(\d+(?:\.\d+)?)\s*km/h", desc_lower)
    speed_val = float(speed_match.group(1)) if speed_match else None

    # Check known vehicle phrase patterns: e.g., "Blue Ford F150", "Silver Toyota Camry"
    color_found = next((c for c in COLOR_WORDS if re.search(rf"\b{c}\b", desc_lower)), None)
    matched_vehicle_tokens = [w for w in VEHICLE_WORDS if re.search(rf"\b{w}\b", desc_lower)]

    if matched_vehicle_tokens:
        # Try extracting "<Color> <Make> <Model>" or "<Color> <Vehicle>"
        veh_phrase = re.search(
            r"\b(?:blue|silver|white|black|red|yellow|orange|green|gray)\s+[a-z0-9-]+(?:\s+[a-z0-9-]+)?",
            desc_lower,
        )
        if veh_phrase:
            label = veh_phrase.group(0).title()
        else:
            label = f"{(color_found or '').title()} {matched_vehicle_tokens[0].title()}".strip()

        action = None
        for act in ("entering", "re-entering", "exiting", "speeding", "parked", "reversing", "unloading"):
            if act in desc_lower:
                action = act
                break
        vclass = "pickup truck" if "f150" in desc_lower or "pickup" in desc_lower else matched_vehicle_tokens[0]
        entities.append(
            DetectedEntity(
                entity_type="vehicle",
                label=label,
                color=color_found,
                vehicle_class=vclass,
                action=action,
                speed_est_kmh=speed_val,
                confidence=0.88,
            )
        )

    matched_person = [w for w in PERSON_WORDS if re.search(rf"\b{w}\b", desc_lower)]
    if matched_person:
        hoodie = "in dark hoodie" if "hoodie" in desc_lower else ""
        label = f"Person {hoodie}".strip()
        action = None
        for act in ("loitering", "pacing", "standing", "walking", "unloading"):
            if act in desc_lower:
                action = act
                break
        entities.append(
            DetectedEntity(
                entity_type="person",
                label=label,
                color="dark" if "dark" in desc_lower else None,
                action=action,
                confidence=0.86,
            )
        )

    return entities


def load_feed_file(path: str | Path) -> list[FrameEventInput]:
    """Load paired telemetry + frame descriptions from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [FrameEventInput(**item) for item in raw]


class DroneSecurityAgent:
    """Core orchestrator combining memory, rules, Gemini reasoning, SQLite, and FAISS."""

    def __init__(
        self,
        db_path: str | Path = "data/drone_security.db",
        config: SecurityConfig | None = None,
    ) -> None:
        self.config = config or SecurityConfig()
        self.db = SecurityDatabase(db_path=db_path)
        self.indexer = FrameIndexer()
        self.indexer.rebuild_from_db(self.db)
        self._genai_client = self._init_genai_client()

    def _init_genai_client(self) -> Any | None:
        if (
            self.config.use_gemini_if_available
            and HAS_GENAI
            and self.config.gemini_api_key
        ):
            try:
                return genai.Client(api_key=self.config.gemini_api_key)
            except Exception:
                return None
        return None

    def set_api_key(self, api_key: str | None) -> None:
        """Update Gemini API key at runtime (e.g. from Streamlit sidebar)."""
        self.config.gemini_api_key = api_key.strip() if api_key and api_key.strip() else None
        self._genai_client = self._init_genai_client()

    @property
    def llm_mode(self) -> str:
        return (
            f"Gemini ({self.config.gemini_model}) + Rule Fallback"
            if self._genai_client is not None
            else "Deterministic Rule & Retrieval Mode (Offline-Safe)"
        )

    def reset(self) -> None:
        """Clear persisted logs, sightings, alerts, and vector index."""
        self.db.clear_all()
        self.indexer.clear()

    def close(self) -> None:
        self.db.close()

    def process_frame(self, event: FrameEventInput) -> ProcessedFrameResult:
        """Ingest one paired telemetry + frame event through the full pipeline."""
        frame = event.model_copy(deep=True)
        if not frame.entities:
            frame.entities = parse_entities_from_description(frame.description)

        # 1. Cross-Frame Memory Update
        entity_contexts: list[EntityMemoryContext] = []
        any_repeat_entry = False
        for ent in frame.entities:
            ctx = self._update_entity_memory(frame, ent)
            entity_contexts.append(ctx)
            if ctx.is_repeat_entry:
                any_repeat_entry = True

        # 2. Rule-Based + Optional Gemini Alert Evaluation
        alerts_triggered = self._evaluate_rules(frame, entity_contexts)

        # 3. AI Contextual Note (Gemini with deterministic fallback)
        ai_note = self._generate_frame_note(frame, entity_contexts, alerts_triggered)

        # 4. Index in FAISS + Persist in SQLite (FTS5 synced)
        entity_tags = build_entity_tags(frame.entities, entity_contexts)
        faiss_idx = self.indexer.add_frame(
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            zone=frame.zone,
            description=frame.description,
            entity_tags=entity_tags,
            is_repeat_entry=any_repeat_entry,
        )
        self.db.insert_frame(
            frame=frame,
            entity_tags=entity_tags,
            is_repeat_entry=any_repeat_entry,
            ai_note=ai_note,
            faiss_idx=faiss_idx,
        )

        # Persist entity sightings after frame row exists (FK safety)
        for ent, ctx in zip(frame.entities, entity_contexts):
            self.db.insert_entity_sighting(
                canonical_key=ctx.canonical_key,
                display_name=ent.label,
                entity_type=ent.entity_type,
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                zone=frame.zone,
                visit_number=ctx.visit_number,
                dwell_seconds=ctx.dwell_seconds,
            )

        # Persist alerts with cooldown deduplication
        saved_alerts: list[SecurityAlert] = []
        for alert in alerts_triggered:
            saved_alerts.append(
                self.db.upsert_alert(
                    alert, cooldown_minutes=self.config.alert_cooldown_minutes
                )
            )

        return ProcessedFrameResult(
            frame=frame,
            entity_contexts=entity_contexts,
            alerts_triggered=saved_alerts,
            ai_note=ai_note,
            is_repeat_entry=any_repeat_entry,
        )

    def _update_entity_memory(
        self, frame: FrameEventInput, entity: DetectedEntity
    ) -> EntityMemoryContext:
        canonical_key = normalize_canonical_key(entity)
        curr_ts = frame.parsed_timestamp

        # Look up all prior sightings within rolling 24h window
        all_prior = self.db.get_entity_sightings(canonical_key)
        recent_prior = [
            s
            for s in all_prior
            if 0.0
            <= (curr_ts - datetime.fromisoformat(s["timestamp"])).total_seconds()
            <= 86400.0
        ]

        if not recent_prior:
            return EntityMemoryContext(
                canonical_key=canonical_key,
                display_name=entity.label,
                entity_type=entity.entity_type,
                visit_number=1,
                total_sightings_today=1,
                is_repeat_entry=False,
                dwell_seconds=0.0,
                consecutive_frames=1,
            )

        last_sighting = recent_prior[-1]
        last_ts = datetime.fromisoformat(last_sighting["timestamp"])
        gap_seconds = max(0.0, (curr_ts - last_ts).total_seconds())
        gap_minutes = gap_seconds / 60.0

        prev_visit = int(last_sighting["visit_number"])
        action_lower = (entity.action or "").lower()
        desc_lower = frame.description.lower()
        is_exiting = any(kw in f"{action_lower} {desc_lower}" for kw in ("exiting", "leaving", "departing", "outbound"))
        is_entering = (
            not is_exiting
            and any(
                kw in f"{action_lower} {desc_lower}"
                for kw in ("entering", "re-entering", "reentering", "second visit", "arriving")
            )
        )

        # Check if prior sighting exists and enough time elapsed for a new visit
        had_prior_today = len(recent_prior) >= 1 and gap_minutes >= self.config.re_entry_gap_minutes

        is_repeat_entry = False
        visit_number = prev_visit
        if not is_exiting and entity.entity_type == "vehicle" and (
            (is_entering and gap_minutes >= self.config.re_entry_gap_minutes)
            or (had_prior_today and is_entering)
            or (gap_minutes >= 120.0 and "parked" not in f"{action_lower} {desc_lower}")
        ):
            visit_number = prev_visit + 1
            is_repeat_entry = True
        elif not is_exiting and prev_visit >= 2 and is_entering and gap_minutes >= self.config.re_entry_gap_minutes:
            visit_number = prev_visit + 1
            is_repeat_entry = True

        # Dwell / consecutive-frame tracking for same-zone presence
        dwell_seconds = 0.0
        consecutive_frames = 1
        if (
            last_sighting["zone"] == frame.zone
            and gap_seconds <= self.config.dwell_gap_reset_seconds
        ):
            dwell_seconds = float(last_sighting["dwell_seconds"]) + gap_seconds
            # Count consecutive same-zone sightings within dwell gap
            cluster_count = 1
            prev_cluster_ts = curr_ts
            for prev in reversed(recent_prior):
                pts = datetime.fromisoformat(prev["timestamp"])
                if (
                    prev["zone"] == frame.zone
                    and (prev_cluster_ts - pts).total_seconds() <= self.config.dwell_gap_reset_seconds
                ):
                    cluster_count += 1
                    prev_cluster_ts = pts
                else:
                    break
            consecutive_frames = cluster_count

        return EntityMemoryContext(
            canonical_key=canonical_key,
            display_name=entity.label,
            entity_type=entity.entity_type,
            visit_number=visit_number,
            total_sightings_today=len(recent_prior) + 1,
            is_repeat_entry=is_repeat_entry,
            dwell_seconds=round(dwell_seconds, 1),
            consecutive_frames=consecutive_frames,
            prior_timestamps=[s["timestamp"] for s in recent_prior],
            prior_zones=list(dict.fromkeys(s["zone"] for s in recent_prior)),
        )

    def _evaluate_rules(
        self, frame: FrameEventInput, contexts: list[EntityMemoryContext]
    ) -> list[SecurityAlert]:
        alerts: list[SecurityAlert] = []
        ts = frame.parsed_timestamp
        is_quiet = self.config.is_quiet_hour(ts.hour)
        desc_lower = frame.description.lower()

        # Rule 1: Drone telemetry health
        if frame.battery_pct < self.config.low_battery_threshold:
            alerts.append(
                SecurityAlert(
                    alert_id=f"ALT-{uuid.uuid4().hex[:8].upper()}",
                    rule_id="DRONE_TELEMETRY_WARNING",
                    dedup_key=f"DRONE_TELEMETRY_WARNING:{frame.drone_id}",
                    severity="MEDIUM",
                    title="Low Drone Battery Threshold",
                    rationale=(
                        f"{frame.drone_id} battery at {frame.battery_pct:.0f}% "
                        f"(below {self.config.low_battery_threshold:.0f}% reserve); return-to-dock advised."
                    ),
                    zone=frame.zone,
                    canonical_key=None,
                    first_seen_at=frame.timestamp,
                    last_seen_at=frame.timestamp,
                    evidence_frame_ids=[frame.frame_id],
                )
            )

        for ent, ctx in zip(frame.entities, contexts):
            # Rule 2: Midnight / Quiet-hours loitering near main gate or restricted perimeter
            if ent.entity_type == "person" and is_quiet and frame.zone in self.config.sensitive_night_zones:
                explicit_loiter = any(
                    w in f"{desc_lower} {(ent.action or '').lower()}"
                    for w in ("loiter", "pacing", "latch", "lock", "lingering")
                )
                is_sustained = (
                    ctx.dwell_seconds >= self.config.loitering_dwell_seconds
                    or ctx.consecutive_frames >= self.config.loitering_consecutive_frames
                )
                if explicit_loiter or is_sustained:
                    severity = (
                        "CRITICAL"
                        if (ctx.dwell_seconds >= self.config.loitering_dwell_seconds or "loiter" in desc_lower or "lock" in desc_lower)
                        else "HIGH"
                    )
                    alerts.append(
                        SecurityAlert(
                            alert_id=f"ALT-{uuid.uuid4().hex[:8].upper()}",
                            rule_id="MIDNIGHT_LOITERING",
                            dedup_key=f"MIDNIGHT_LOITERING:{frame.zone}:{ctx.canonical_key}",
                            severity=severity,
                            title=f"Midnight Loitering at {frame.zone.replace('_', ' ').title()}",
                            rationale=(
                                f"{ent.label} detected at {frame.zone} during quiet hours ({ts.strftime('%H:%M')}) "
                                f"across {ctx.consecutive_frames} frame(s), dwell {ctx.dwell_seconds:.0f}s."
                            ),
                            zone=frame.zone,
                            canonical_key=ctx.canonical_key,
                            first_seen_at=frame.timestamp,
                            last_seen_at=frame.timestamp,
                            evidence_frame_ids=[frame.frame_id],
                        )
                    )
                else:
                    alerts.append(
                        SecurityAlert(
                            alert_id=f"ALT-{uuid.uuid4().hex[:8].upper()}",
                            rule_id="AFTER_HOURS_PRESENCE",
                            dedup_key=f"MIDNIGHT_LOITERING:{frame.zone}:{ctx.canonical_key}",
                            severity="HIGH",
                            title=f"After-Hours Person at {frame.zone.replace('_', ' ').title()}",
                            rationale=(
                                f"{ent.label} observed at {frame.zone} at {ts.strftime('%H:%M')} "
                                "during quiet hours; tracking dwell duration."
                            ),
                            zone=frame.zone,
                            canonical_key=ctx.canonical_key,
                            first_seen_at=frame.timestamp,
                            last_seen_at=frame.timestamp,
                            evidence_frame_ids=[frame.frame_id],
                        )
                    )

            # Rule 3: Unauthorized vehicle speed or restricted zone entry
            if ent.entity_type == "vehicle":
                limit = self.config.speed_limit_for_zone(frame.zone)
                est_speed = ent.speed_est_kmh or 0.0
                if est_speed > limit or frame.zone in self.config.restricted_zones:
                    alerts.append(
                        SecurityAlert(
                            alert_id=f"ALT-{uuid.uuid4().hex[:8].upper()}",
                            rule_id="UNAUTHORIZED_SPEED_OR_ENTRY",
                            dedup_key=f"UNAUTHORIZED_SPEED_OR_ENTRY:{frame.zone}:{ctx.canonical_key}",
                            severity="HIGH",
                            title=f"Vehicle Speed / Zone Breach: {ent.label}",
                            rationale=(
                                f"{ent.label} clocked at {est_speed:.0f} km/h in {frame.zone} "
                                f"(limit {limit:.0f} km/h): {ent.action or 'unauthorized transit'}."
                            ),
                            zone=frame.zone,
                            canonical_key=ctx.canonical_key,
                            first_seen_at=frame.timestamp,
                            last_seen_at=frame.timestamp,
                            evidence_frame_ids=[frame.frame_id],
                        )
                    )

            # Rule 4: Cross-frame repeat vehicle entry
            if ent.entity_type == "vehicle" and ctx.is_repeat_entry:
                prior_str = ", ".join(t.split("T")[-1][:5] for t in ctx.prior_timestamps[:3])
                alerts.append(
                    SecurityAlert(
                        alert_id=f"ALT-{uuid.uuid4().hex[:8].upper()}",
                        rule_id="REPEAT_VEHICLE_ENTRY",
                        dedup_key=f"REPEAT_VEHICLE_ENTRY:{ctx.canonical_key}:{frame.timestamp[:10]}:{ctx.visit_number}",
                        severity="HIGH" if is_quiet else "MEDIUM",
                        title=f"Repeat Entry (#{ctx.visit_number}): {ent.label}",
                        rationale=(
                            f"{ent.label} entered again at {ts.strftime('%H:%M')} in {frame.zone}. "
                            f"Prior sightings today at {prior_str}."
                        ),
                        zone=frame.zone,
                        canonical_key=ctx.canonical_key,
                        first_seen_at=frame.timestamp,
                        last_seen_at=frame.timestamp,
                        evidence_frame_ids=[frame.frame_id],
                    )
                )

        return alerts

    def _generate_frame_note(
        self,
        frame: FrameEventInput,
        contexts: list[EntityMemoryContext],
        alerts: list[SecurityAlert],
    ) -> str:
        """Use Gemini for contextual reasoning on notable frames, with safe rule fallback."""
        should_call_llm = self._genai_client is not None and (
            bool(alerts) or any(c.is_repeat_entry for c in contexts)
        )
        if should_call_llm:
            prompt = (
                "You are a concise drone security analyst. In 1 short sentence (max 25 words), "
                "state the security assessment for this frame.\n"
                f"Time: {frame.timestamp} | Zone: {frame.zone} | Description: {frame.description}\n"
                f"Memory: {[c.model_dump() for c in contexts]}\n"
                f"Triggered alerts: {[a.title for a in alerts]}"
            )
            text = self._call_gemini(prompt)
            if text:
                return text

        if alerts:
            return " | ".join(f"[{a.severity}] {a.title}" for a in alerts)
        if any(c.is_repeat_entry for c in contexts):
            rep = next(c for c in contexts if c.is_repeat_entry)
            return f"Cross-frame memory matched repeat visit #{rep.visit_number} for {rep.display_name}."
        if frame.entities:
            names = ", ".join(e.label for e in frame.entities)
            return f"Normal logged observation in {frame.zone}: {names}."
        return f"Routine clear sweep in {frame.zone}."

    def generate_video_summary(self) -> str:
        """Generate a single-sentence AI executive summary of all ingested frames & alerts."""
        frames = self.db.get_frames(limit=1000)
        if not frames:
            return "No frames processed yet — press Step or Auto-Play to begin the drone security patrol."

        alerts = self.db.get_alerts()
        entities = self.db.get_all_entity_summaries()
        repeat_entities = [e["display_name"] for e in entities if int(e["max_visit_number"]) >= 2]
        high_alerts = [a for a in alerts if a.severity in ("CRITICAL", "HIGH")]

        if self._genai_client is not None:
            alert_lines = [f"- [{a.severity}] {a.title} ({a.zone} at {a.last_seen_at})" for a in alerts[:8]]
            prompt = (
                "Summarize this drone security patrol session in EXACTLY ONE concise sentence "
                "(20-35 words), highlighting total frames, repeat vehicle entries, and top security alerts.\n"
                f"Total frames: {len(frames)}\n"
                f"Zones patrolled: {sorted({f['zone'] for f in frames})}\n"
                f"Repeat entities: {repeat_entities}\n"
                f"Alerts:\n" + ("\n".join(alert_lines) if alert_lines else "None")
            )
            text = self._call_gemini(prompt)
            if text:
                # Ensure strictly one sentence
                one_line = " ".join(text.strip().splitlines())
                return one_line

        zones_count = len({f["zone"] for f in frames})
        parts = [f"Patrol logged {len(frames)} frames across {zones_count} zones"]
        if repeat_entities:
            parts.append(f"detected repeat entry by {', '.join(repeat_entities)}")
        if high_alerts:
            top = high_alerts[0]
            parts.append(
                f"flagged {len(high_alerts)} high-priority alert(s) led by {top.title} ({top.severity})"
            )
        elif alerts:
            parts.append(f"recorded {len(alerts)} advisory alert(s)")
        else:
            parts.append("recorded zero security anomalies")
        return ", ".join(parts[:-1]) + f", and {parts[-1]}." if len(parts) > 2 else " and ".join(parts) + "."

    def answer_query(self, question: str, top_k: int = 5) -> dict[str, Any]:
        """Answer a natural-language security question grounded in FAISS + SQLite FTS5."""
        hits = self.indexer.hybrid_search(question, self.db, top_k=top_k)
        alerts = self.db.get_alerts()
        entities = self.db.get_all_entity_summaries()

        if not hits and not alerts:
            return {
                "answer": "No matching patrol events have been indexed yet for that query.",
                "hits": [],
                "used_llm": False,
            }

        if self._genai_client is not None and hits:
            evidence_lines = [
                f"- {h.frame['frame_id']} [{h.frame['timestamp']}] ({h.frame['zone']}): "
                f"{h.frame['description']} [repeat={h.frame['is_repeat_entry']}]"
                for h in hits
            ]
            alert_lines = [
                f"- {a.alert_id} [{a.severity}] {a.title}: {a.rationale}"
                for a in alerts[:5]
            ]
            prompt = (
                "You are the Drone Security Analyst Agent. Answer the user's question concisely "
                "using ONLY the retrieved evidence below, citing frame IDs and timestamps.\n"
                f"Question: {question}\n\n"
                "Retrieved Frames:\n" + "\n".join(evidence_lines) + "\n\n"
                "Active/Recent Alerts:\n" + ("\n".join(alert_lines) if alert_lines else "None")
            )
            llm_answer = self._call_gemini(prompt)
            if llm_answer:
                return {"answer": llm_answer, "hits": hits, "used_llm": True}

        # Deterministic grounded synthesis
        if not hits:
            return {
                "answer": f"No frames directly matched '{question}', though {len(alerts)} alert(s) exist in the log.",
                "hits": [],
                "used_llm": False,
            }

        summary_bullets = []
        for h in hits[:4]:
            f = h.frame
            t_short = f["timestamp"].replace("T", " ")
            rep_tag = " [REPEAT ENTRY]" if f.get("is_repeat_entry") else ""
            summary_bullets.append(
                f"• **{f['frame_id']}** ({t_short}, `{f['zone']}`){rep_tag}: {f['description']}"
            )
        repeat_note = ""
        if any(w in question.lower() for w in ("f150", "ford", "truck", "repeat", "twice")):
            rep_rows = [e for e in entities if int(e["max_visit_number"]) >= 2]
            if rep_rows:
                r = rep_rows[0]
                repeat_note = (
                    f"\n\nCross-frame memory confirms **{r['display_name']}** had "
                    f"**{r['max_visit_number']}** distinct entries ({r['total_sightings']} total sightings)."
                )

        answer = (
            f"Found **{len(hits)}** matching frame event(s) for \"{question}\":\n\n"
            + "\n".join(summary_bullets)
            + repeat_note
        )
        return {"answer": answer, "hits": hits, "used_llm": False}

    def _call_gemini(self, prompt: str) -> str | None:
        if self._genai_client is None:
            return None
        try:
            resp = self._genai_client.models.generate_content(
                model=self.config.gemini_model,
                contents=prompt,
            )
            text = getattr(resp, "text", None)
            return text.strip() if text else None
        except Exception:
            # Rate limit (429), invalid key, or transient network error -> clean fallback
            return None
