"""SQLite + FTS5 persistence layer for drone frames, entity sightings, and alerts."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from src.models import FrameEventInput, SecurityAlert


SEVERITY_RANK = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}


class SecurityDatabase:
    """Thread-safe SQLite database with FTS5 full-text search."""

    def __init__(self, db_path: str | Path = "data/drone_security.db") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA foreign_keys=ON;

                CREATE TABLE IF NOT EXISTS frames (
                    frame_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    drone_id TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    lat REAL NOT NULL,
                    lon REAL NOT NULL,
                    altitude_m REAL NOT NULL,
                    speed_kmh REAL NOT NULL,
                    battery_pct REAL NOT NULL,
                    description TEXT NOT NULL,
                    entities_json TEXT NOT NULL,
                    entity_tags TEXT NOT NULL,
                    is_repeat_entry INTEGER NOT NULL DEFAULT 0,
                    ai_note TEXT NOT NULL DEFAULT '',
                    faiss_idx INTEGER
                );

                CREATE INDEX IF NOT EXISTS idx_frames_timestamp ON frames(timestamp);
                CREATE INDEX IF NOT EXISTS idx_frames_zone ON frames(zone);

                CREATE TABLE IF NOT EXISTS entity_sightings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    canonical_key TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    frame_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    visit_number INTEGER NOT NULL,
                    dwell_seconds REAL NOT NULL DEFAULT 0.0,
                    FOREIGN KEY (frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_sightings_key_ts
                    ON entity_sightings(canonical_key, timestamp);

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    rule_id TEXT NOT NULL,
                    dedup_key TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    title TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    canonical_key TEXT,
                    first_seen_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    evidence_frame_ids TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'ACTIVE',
                    source TEXT NOT NULL DEFAULT 'RULE'
                );

                CREATE INDEX IF NOT EXISTS idx_alerts_dedup ON alerts(dedup_key, status);

                CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
                    frame_id UNINDEXED,
                    zone,
                    description,
                    entity_tags
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def clear_all(self) -> None:
        """Reset all tables (useful when restarting a simulation run)."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM entity_sightings")
            cur.execute("DELETE FROM alerts")
            cur.execute("DELETE FROM frames_fts")
            cur.execute("DELETE FROM frames")
            self._conn.commit()

    def insert_frame(
        self,
        frame: FrameEventInput,
        entity_tags: str,
        is_repeat_entry: bool,
        ai_note: str,
        faiss_idx: int,
    ) -> None:
        """Insert or replace a processed frame and update FTS5 index."""
        entities_json = json.dumps([e.model_dump() for e in frame.entities])
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM frames_fts WHERE frame_id = ?", (frame.frame_id,))
            cur.execute(
                """
                INSERT OR REPLACE INTO frames (
                    frame_id, timestamp, drone_id, zone, lat, lon,
                    altitude_m, speed_kmh, battery_pct, description,
                    entities_json, entity_tags, is_repeat_entry, ai_note, faiss_idx
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    frame.frame_id,
                    frame.timestamp,
                    frame.drone_id,
                    frame.zone,
                    frame.lat,
                    frame.lon,
                    frame.altitude_m,
                    frame.speed_kmh,
                    frame.battery_pct,
                    frame.description,
                    entities_json,
                    entity_tags,
                    1 if is_repeat_entry else 0,
                    ai_note,
                    faiss_idx,
                ),
            )
            cur.execute(
                """
                INSERT INTO frames_fts (frame_id, zone, description, entity_tags)
                VALUES (?, ?, ?, ?)
                """,
                (frame.frame_id, frame.zone, frame.description, entity_tags),
            )
            self._conn.commit()

    def insert_entity_sighting(
        self,
        canonical_key: str,
        display_name: str,
        entity_type: str,
        frame_id: str,
        timestamp: str,
        zone: str,
        visit_number: int,
        dwell_seconds: float,
    ) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO entity_sightings (
                    canonical_key, display_name, entity_type, frame_id,
                    timestamp, zone, visit_number, dwell_seconds
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    canonical_key,
                    display_name,
                    entity_type,
                    frame_id,
                    timestamp,
                    zone,
                    visit_number,
                    dwell_seconds,
                ),
            )
            self._conn.commit()

    def get_entity_sightings(
        self, canonical_key: str, date_prefix: str | None = None
    ) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.cursor()
            if date_prefix:
                cur.execute(
                    """
                    SELECT * FROM entity_sightings
                    WHERE canonical_key = ? AND timestamp LIKE ?
                    ORDER BY timestamp ASC
                    """,
                    (canonical_key, f"{date_prefix}%"),
                )
            else:
                cur.execute(
                    """
                    SELECT * FROM entity_sightings
                    WHERE canonical_key = ?
                    ORDER BY timestamp ASC
                    """,
                    (canonical_key,),
                )
            return [dict(r) for r in cur.fetchall()]

    def get_all_entity_summaries(self) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                SELECT
                    canonical_key,
                    MAX(display_name) AS display_name,
                    entity_type,
                    COUNT(*) AS total_sightings,
                    MAX(visit_number) AS max_visit_number,
                    MIN(timestamp) AS first_seen_at,
                    MAX(timestamp) AS last_seen_at,
                    GROUP_CONCAT(DISTINCT zone) AS zones_visited,
                    MAX(dwell_seconds) AS max_dwell_seconds
                FROM entity_sightings
                GROUP BY canonical_key, entity_type
                ORDER BY last_seen_at DESC
                """
            )
            return [dict(r) for r in cur.fetchall()]

    def upsert_alert(
        self, alert: SecurityAlert, cooldown_minutes: float = 15.0
    ) -> SecurityAlert:
        """Insert alert or merge into an active alert within the cooldown window."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                SELECT * FROM alerts
                WHERE dedup_key = ? AND status = 'ACTIVE'
                ORDER BY last_seen_at DESC
                LIMIT 1
                """,
                (alert.dedup_key,),
            )
            existing = cur.fetchone()
            if existing:
                try:
                    prev_ts = datetime.fromisoformat(existing["last_seen_at"])
                    curr_ts = datetime.fromisoformat(alert.last_seen_at)
                    delta_min = abs((curr_ts - prev_ts).total_seconds()) / 60.0
                except ValueError:
                    delta_min = cooldown_minutes + 1.0

                if delta_min <= cooldown_minutes:
                    evidence = json.loads(existing["evidence_frame_ids"])
                    for fid in alert.evidence_frame_ids:
                        if fid not in evidence:
                            evidence.append(fid)

                    use_new_sev = (
                        SEVERITY_RANK.get(alert.severity, 0)
                        >= SEVERITY_RANK.get(existing["severity"], 0)
                    )
                    rule_id = alert.rule_id if use_new_sev else existing["rule_id"]
                    severity = alert.severity if use_new_sev else existing["severity"]
                    title = alert.title if use_new_sev else existing["title"]
                    rationale = alert.rationale if use_new_sev else existing["rationale"]

                    cur.execute(
                        """
                        UPDATE alerts
                        SET rule_id = ?, severity = ?, title = ?, rationale = ?,
                            last_seen_at = ?, evidence_frame_ids = ?, source = ?
                        WHERE alert_id = ?
                        """,
                        (
                            rule_id,
                            severity,
                            title,
                            rationale,
                            alert.last_seen_at,
                            json.dumps(evidence),
                            alert.source,
                            existing["alert_id"],
                        ),
                    )
                    self._conn.commit()
                    return SecurityAlert(
                        alert_id=existing["alert_id"],
                        rule_id=rule_id,
                        dedup_key=existing["dedup_key"],
                        severity=severity,
                        title=title,
                        rationale=rationale,
                        zone=existing["zone"],
                        canonical_key=existing["canonical_key"],
                        first_seen_at=existing["first_seen_at"],
                        last_seen_at=alert.last_seen_at,
                        evidence_frame_ids=evidence,
                        status=existing["status"],
                        source=alert.source,
                    )

            cur.execute(
                """
                INSERT INTO alerts (
                    alert_id, rule_id, dedup_key, severity, title, rationale,
                    zone, canonical_key, first_seen_at, last_seen_at,
                    evidence_frame_ids, status, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert.alert_id,
                    alert.rule_id,
                    alert.dedup_key,
                    alert.severity,
                    alert.title,
                    alert.rationale,
                    alert.zone,
                    alert.canonical_key,
                    alert.first_seen_at,
                    alert.last_seen_at,
                    json.dumps(alert.evidence_frame_ids),
                    alert.status,
                    alert.source,
                ),
            )
            self._conn.commit()
            return alert

    def get_alerts(self, status: str | None = None) -> list[SecurityAlert]:
        with self._lock:
            cur = self._conn.cursor()
            if status:
                cur.execute(
                    "SELECT * FROM alerts WHERE status = ? ORDER BY last_seen_at DESC",
                    (status,),
                )
            else:
                cur.execute("SELECT * FROM alerts ORDER BY last_seen_at DESC")
            rows = cur.fetchall()
        results: list[SecurityAlert] = []
        for r in rows:
            results.append(
                SecurityAlert(
                    alert_id=r["alert_id"],
                    rule_id=r["rule_id"],
                    dedup_key=r["dedup_key"],
                    severity=r["severity"],
                    title=r["title"],
                    rationale=r["rationale"],
                    zone=r["zone"],
                    canonical_key=r["canonical_key"],
                    first_seen_at=r["first_seen_at"],
                    last_seen_at=r["last_seen_at"],
                    evidence_frame_ids=json.loads(r["evidence_frame_ids"]),
                    status=r["status"],
                    source=r["source"],
                )
            )
        return results

    def acknowledge_alert(self, alert_id: str) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE alerts SET status = 'ACKNOWLEDGED' WHERE alert_id = ?",
                (alert_id,),
            )
            self._conn.commit()

    def get_frames(
        self, zone: str | None = None, limit: int = 500
    ) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.cursor()
            if zone and zone != "ALL":
                cur.execute(
                    "SELECT * FROM frames WHERE zone = ? ORDER BY timestamp ASC LIMIT ?",
                    (zone, limit),
                )
            else:
                cur.execute(
                    "SELECT * FROM frames ORDER BY timestamp ASC LIMIT ?",
                    (limit,),
                )
            return [self._row_to_frame_dict(r) for r in cur.fetchall()]

    def get_frames_by_ids(self, frame_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not frame_ids:
            return {}
        placeholders = ",".join("?" for _ in frame_ids)
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                f"SELECT * FROM frames WHERE frame_id IN ({placeholders})",
                frame_ids,
            )
            return {r["frame_id"]: self._row_to_frame_dict(r) for r in cur.fetchall()}

    def get_frame_by_faiss_idx(self, faiss_idx: int) -> dict[str, Any] | None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT * FROM frames WHERE faiss_idx = ? LIMIT 1",
                (faiss_idx,),
            )
            row = cur.fetchone()
            return self._row_to_frame_dict(row) if row else None

    def search_fts(self, query_terms: list[str], limit: int = 10) -> list[dict[str, Any]]:
        """Run FTS5 OR-query with BM25 ranking; falls back to LIKE if needed."""
        clean_tokens = [
            re.sub(r"[^a-zA-Z0-9_]", "", tok).lower()
            for tok in query_terms
            if len(re.sub(r"[^a-zA-Z0-9_]", "", tok)) >= 2
        ]
        if not clean_tokens:
            return []

        fts_expr = " OR ".join(dict.fromkeys(clean_tokens))
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    """
                    SELECT f.*, bm25(frames_fts) AS bm25_score
                    FROM frames_fts
                    JOIN frames f ON f.frame_id = frames_fts.frame_id
                    WHERE frames_fts MATCH ?
                    ORDER BY bm25_score ASC
                    LIMIT ?
                    """,
                    (fts_expr, limit),
                )
                rows = cur.fetchall()
                return [self._row_to_frame_dict(r) for r in rows]
            except sqlite3.OperationalError:
                like_pattern = f"%{clean_tokens[0]}%"
                cur.execute(
                    """
                    SELECT * FROM frames
                    WHERE LOWER(description) LIKE ? OR LOWER(entity_tags) LIKE ? OR LOWER(zone) LIKE ?
                    ORDER BY timestamp DESC
                    LIMIT ?
                    """,
                    (like_pattern, like_pattern, like_pattern, limit),
                )
                return [self._row_to_frame_dict(r) for r in cur.fetchall()]

    @staticmethod
    def _row_to_frame_dict(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["entities"] = json.loads(d.pop("entities_json", "[]"))
        d["is_repeat_entry"] = bool(d.get("is_repeat_entry", 0))
        return d
