"""Lightweight Pillow HUD renderer for visual drone frame simulation playback."""

from __future__ import annotations

from io import BytesIO
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont

from src.models import FrameEventInput, SecurityAlert


ZONE_PALETTES = {
    "main_gate": ((15, 23, 42), (56, 189, 248)),
    "loading_bay": ((23, 28, 40), (250, 204, 21)),
    "parking_lot": ((17, 24, 39), (52, 211, 153)),
    "north_perimeter": ((15, 25, 35), (148, 163, 184)),
    "east_perimeter": ((15, 25, 35), (148, 163, 184)),
    "west_perimeter": ((12, 18, 30), (167, 139, 250)),
    "restricted_perimeter": ((45, 10, 15), (248, 113, 113)),
}


def render_frame_hud(
    frame: FrameEventInput,
    alerts: Iterable[SecurityAlert] = (),
    is_repeat_entry: bool = False,
) -> bytes:
    """Render a crisp 760x360 synthetic aerial drone HUD frame as PNG bytes."""
    width, height = 760, 360
    bg_color, accent = ZONE_PALETTES.get(frame.zone, ((15, 23, 42), (56, 189, 248)))
    alert_list = list(alerts)
    has_high = any(a.severity in ("CRITICAL", "HIGH") for a in alert_list)
    if has_high:
        accent = (248, 113, 113)

    # Night darkening based on timestamp hour
    hour = frame.parsed_timestamp.hour
    if hour < 5 or hour >= 20:
        bg_color = (max(6, bg_color[0] - 6), max(10, bg_color[1] - 6), max(18, bg_color[2] - 8))

    img = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    # Grid lines for tactical aerial map feel
    for x in range(0, width, 40):
        draw.line([(x, 0), (x, height)], fill=(30, 41, 59), width=1)
    for y in range(0, height, 40):
        draw.line([(0, y), (width, y)], fill=(30, 41, 59), width=1)

    # Outer tactical frame & corner brackets
    draw.rectangle([(10, 10), (width - 10, height - 10)], outline=accent, width=2)
    # Crosshair at center
    cx, cy = width // 2, height // 2
    draw.ellipse([(cx - 48, cy - 48), (cx + 48, cy + 48)], outline=(71, 85, 105), width=1)
    draw.line([(cx - 18, cy), (cx + 18, cy)], fill=accent, width=1)
    draw.line([(cx, cy - 18), (cx, cy + 18)], fill=accent, width=1)

    # Top telemetry bar
    draw.rectangle([(12, 12), (width - 12, 46)], fill=(10, 15, 28))
    top_text = (
        f"CAM: {frame.drone_id}  |  FRAME: {frame.frame_id}  |  "
        f"ZONE: {frame.zone.upper()}  |  TIME: {frame.timestamp.replace('T', ' ')}"
    )
    draw.text((22, 23), top_text, fill=(226, 232, 240), font=font)

    # Telemetry right corner pills
    telem_text = (
        f"ALT {frame.altitude_m:.1f}m   SPD {frame.speed_kmh:.0f}km/h   "
        f"BAT {frame.battery_pct:.0f}%   GPS ({frame.lat:.4f}, {frame.lon:.4f})"
    )
    draw.text((22, height - 34), telem_text, fill=(148, 163, 184), font=font)

    # Draw simulated bounding boxes for detected entities
    if frame.entities:
        box_w = 210
        start_x = max(40, cx - (len(frame.entities) * (box_w + 20)) // 2)
        for i, ent in enumerate(frame.entities[:3]):
            bx1 = start_x + i * (box_w + 20)
            by1 = 92
            bx2 = min(width - 30, bx1 + box_w)
            by2 = 240
            box_color = (248, 113, 113) if has_high else ((250, 204, 21) if is_repeat_entry else (52, 211, 153))
            draw.rectangle([(bx1, by1), (bx2, by2)], outline=box_color, width=2)
            draw.rectangle([(bx1, by1 - 22), (bx2, by1)], fill=box_color)
            tag = f"{ent.entity_type.upper()}: {ent.label[:24]}"
            draw.text((bx1 + 6, by1 - 16), tag, fill=(15, 23, 42), font=font)

            details = []
            if ent.action:
                details.append(f"Action: {ent.action}")
            if ent.speed_est_kmh is not None:
                details.append(f"Est Speed: {ent.speed_est_kmh:.0f} km/h")
            details.append(f"Conf: {ent.confidence:.0%}")
            for line_idx, line in enumerate(details):
                draw.text((bx1 + 10, by1 + 16 + line_idx * 22), line, fill=(226, 232, 240), font=font)
    else:
        draw.text(
            (cx - 105, cy - 8),
            "SECTOR CLEAR - NO TARGETS",
            fill=(100, 116, 139),
            font=font,
        )

    # Status badge in top-right of HUD
    if has_high:
        badge_bg, badge_fg, badge_txt = (220, 38, 38), (255, 255, 255), "ALERT TRIGGERED"
    elif is_repeat_entry:
        badge_bg, badge_fg, badge_txt = (234, 179, 8), (15, 23, 42), "REPEAT ENTRY DETECTED"
    else:
        badge_bg, badge_fg, badge_txt = (16, 185, 129), (15, 23, 42), "NOMINAL PATROL"

    draw.rectangle([(width - 190, 56), (width - 20, 80)], fill=badge_bg)
    draw.text((width - 180, 62), badge_txt, fill=badge_fg, font=font)

    # Bottom caption strip
    draw.rectangle([(12, height - 66), (width - 12, height - 42)], fill=(15, 23, 42))
    caption = frame.description[:102] + ("..." if len(frame.description) > 102 else "")
    draw.text((22, height - 59), caption, fill=(241, 245, 249), font=font)

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
