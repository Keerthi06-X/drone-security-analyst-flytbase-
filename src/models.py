"""Typed domain schemas for drone telemetry, frame observations, memory, and alerts."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


Severity = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
EntityType = Literal["vehicle", "person", "other"]


class DetectedEntity(BaseModel):
    """Structured object detected inside a video frame."""

    entity_type: EntityType = "other"
    label: str
    color: str | None = None
    make: str | None = None
    model: str | None = None
    vehicle_class: str | None = None
    action: str | None = None
    speed_est_kmh: float | None = None
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)


class FrameEventInput(BaseModel):
    """Paired drone telemetry packet and frame observation."""

    frame_id: str
    timestamp: str
    drone_id: str = "DRONE-ALPHA-01"
    zone: str
    lat: float = 37.4210
    lon: float = -122.0840
    altitude_m: float = 24.0
    speed_kmh: float = 15.0
    battery_pct: float = Field(default=85.0, ge=0.0, le=100.0)
    description: str
    entities: list[DetectedEntity] = Field(default_factory=list)

    @property
    def parsed_timestamp(self) -> datetime:
        """Parse ISO-8601 timestamp into datetime."""
        return datetime.fromisoformat(self.timestamp)


class EntityMemoryContext(BaseModel):
    """Cross-frame tracking context attached to an observed entity."""

    canonical_key: str
    display_name: str
    entity_type: EntityType
    visit_number: int = 1
    total_sightings_today: int = 1
    is_repeat_entry: bool = False
    dwell_seconds: float = 0.0
    consecutive_frames: int = 1
    prior_timestamps: list[str] = Field(default_factory=list)
    prior_zones: list[str] = Field(default_factory=list)


class SecurityAlert(BaseModel):
    """Security anomaly alert triggered by deterministic rules or AI reasoning."""

    alert_id: str
    rule_id: str
    dedup_key: str
    severity: Severity
    title: str
    rationale: str
    zone: str
    canonical_key: str | None = None
    first_seen_at: str
    last_seen_at: str
    evidence_frame_ids: list[str] = Field(default_factory=list)
    status: Literal["ACTIVE", "ACKNOWLEDGED"] = "ACTIVE"
    source: Literal["RULE", "GEMINI", "HYBRID"] = "RULE"


class ProcessedFrameResult(BaseModel):
    """Complete output returned after processing a single telemetry + frame event."""

    frame: FrameEventInput
    entity_contexts: list[EntityMemoryContext] = Field(default_factory=list)
    alerts_triggered: list[SecurityAlert] = Field(default_factory=list)
    ai_note: str = ""
    is_repeat_entry: bool = False
