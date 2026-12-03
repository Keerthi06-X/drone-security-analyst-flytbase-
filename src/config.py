"""Configuration and security thresholds for the Drone Security Analyst Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class SecurityConfig:
    """Configurable operational thresholds and API settings."""

    quiet_hours_start: int = 0
    quiet_hours_end: int = 5
    loitering_dwell_seconds: float = 120.0
    loitering_consecutive_frames: int = 2
    dwell_gap_reset_seconds: float = 180.0
    re_entry_gap_minutes: float = 30.0
    alert_cooldown_minutes: float = 15.0
    low_battery_threshold: float = 20.0
    default_speed_limit_kmh: float = 35.0
    zone_speed_limits: dict[str, float] = field(
        default_factory=lambda: {
            "main_gate": 25.0,
            "loading_bay": 20.0,
            "parking_lot": 25.0,
            "restricted_perimeter": 10.0,
        }
    )
    sensitive_night_zones: set[str] = field(
        default_factory=lambda: {"main_gate", "restricted_perimeter", "loading_bay"}
    )
    restricted_zones: set[str] = field(
        default_factory=lambda: {"restricted_perimeter"}
    )
    gemini_api_key: str | None = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    )
    gemini_model: str = "gemini-2.5-flash"
    use_gemini_if_available: bool = True

    def speed_limit_for_zone(self, zone: str) -> float:
        """Return configured vehicle speed limit in km/h for a zone."""
        return self.zone_speed_limits.get(zone, self.default_speed_limit_kmh)

    def is_quiet_hour(self, hour: int) -> bool:
        """Return True if hour (0-23) falls within configured night/quiet hours."""
        if self.quiet_hours_start <= self.quiet_hours_end:
            return self.quiet_hours_start <= hour < self.quiet_hours_end
        return hour >= self.quiet_hours_start or hour < self.quiet_hours_end
