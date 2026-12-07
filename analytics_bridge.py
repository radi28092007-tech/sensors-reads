"""
Connects Flask to the heart-rate analytics module and database.
"""

import math
import sys
from datetime import date, timedelta
from pathlib import Path

ANALYTICS_SRC = Path(__file__).resolve().parent / "analytics" / "src"
if not ANALYTICS_SRC.is_dir():
    ANALYTICS_SRC = Path(__file__).resolve().parent.parent / "analytics" / "src"
if not ANALYTICS_SRC.is_dir():
    raise ModuleNotFoundError(
        f"Analytics source directory not found: {ANALYTICS_SRC}"
    )
sys.path.insert(0, str(ANALYTICS_SRC))

import database  # noqa: E402
from heart_rate_summary import (  # noqa: E402
    BASELINE_DAY_MINUTES,
    BASELINE_DAYS,
    BASELINE_MIN_DAYS,
    DEVIATION_PERCENT,
    TIMEZONE_NAME,
    add_baselines,
    clean_readings,
    heart_rate_history,
    minute_medians,
    period_bounds,
    period_summaries,
)

EXTRA_FIELDS = database.READING_FIELDS


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def heart_readings(readings):
    """Select numeric heart-rate readings from the most recently active device."""
    result = []
    for reading in readings:
        if not isinstance(reading, dict) or reading.get("type") != "heart_rate":
            continue
        value = _number(reading.get("value"))
        timestamp = _number(reading.get("ts"))
        if value is None or timestamp is None:
            continue
        clean = {"type": "heart_rate", "value": value, "ts": timestamp}
        for field in EXTRA_FIELDS:
            number = _number(reading.get(field))
            if number is not None:
                clean[field] = int(number)
        result.append(clean)

    if result:
        device = result[-1].get("device_id")
        result = [reading for reading in result if reading.get("device_id") == device]
    return result


HISTORY_RANGES = (1, 15, 60, 1440)
MAX_PERIOD_HOURS = 12
FETCH_BEFORE = 300
FETCH_AFTER = 600


def latest_bracelet_history(user_id, minutes=15):
    """Return recent chart data for the bracelet with the newest sample."""
    device = database.latest_device(user_id)
    readings = database.heart_readings_until_latest(
        user_id,
        device,
        minutes * 60 + 300,
    )
    history = heart_rate_history(readings, minutes)
    history["device_id"] = device
    return history


def check_period(start, end):
    """Validate and return a selected Unix-time period."""
    start, end = _number(start), _number(end)
    if start is None or end is None or start <= 0:
        raise ValueError("start and end must be times in seconds")
    if end - start < 60:
        raise ValueError("the period must be at least one minute long")
    if end - start > MAX_PERIOD_HOURS * 3600:
        raise ValueError(f"the period can be at most {MAX_PERIOD_HOURS} hours long")
    return start, end


def bracelet_history_between(user_id, start, end):
    """Return the latest bracelet's heart-rate history for a selected period."""
    device = database.latest_device(user_id)
    readings = [
        reading
        for reading in database.heart_readings_between(
            user_id, start - FETCH_BEFORE, end + FETCH_AFTER
        )
        if reading.get("device_id") == device
    ]
    history = heart_rate_history(readings, start=start, end=end)
    history["device_id"] = device
    return history


TREND_LIMITS = {"day": 14, "week": 8}


def check_trend_request(unit, last_day, count):
    """Validate daily/weekly trend request values."""
    if unit not in TREND_LIMITS:
        raise ValueError("unit must be day or week")
    try:
        last_day = date.fromisoformat(str(last_day))
    except ValueError:
        raise ValueError("end must be a date like 2026-12-03") from None
    try:
        count = int(count)
    except (TypeError, ValueError):
        raise ValueError("count must be a whole number") from None
    if not 1 <= count <= TREND_LIMITS[unit]:
        raise ValueError(f"count must be between 1 and {TREND_LIMITS[unit]} for {unit}s")
    return unit, last_day, count


def heart_trends(user_id, unit, last_day, count):
    """Build daily/weekly summaries for this account, without mixing devices."""
    bounds = period_bounds(unit, last_day, count)
    first_day = bounds[0][0] - timedelta(days=BASELINE_DAYS)
    final_day = bounds[-1][0] + timedelta(days=0 if unit == "day" else 6)
    day_bounds = period_bounds(
        "day",
        final_day,
        (final_day - first_day).days + 1,
    )
    readings = database.heart_readings_between(
        user_id,
        day_bounds[0][1] - FETCH_BEFORE,
        bounds[-1][2] + FETCH_AFTER,
    )

    by_device = {}
    for reading in readings:
        by_device.setdefault(reading.get("device_id"), []).append(reading)
    best = {}
    for device_readings in by_device.values():
        for row in minute_medians(device_readings):
            previous = best.get(row["minute"])
            if previous is None or row["used"] > previous["used"]:
                best[row["minute"]] = row

    per_minute = [best[minute] for minute in sorted(best)]
    return {
        "unit": unit,
        "timezone": TIMEZONE_NAME,
        "periods": add_baselines(
            period_summaries(per_minute, bounds),
            period_summaries(per_minute, day_bounds),
        ),
        "baseline_rule": {
            "days": BASELINE_DAYS,
            "min_days": BASELINE_MIN_DAYS,
            "day_minutes": BASELINE_DAY_MINUTES,
            "percent": DEVIATION_PERCENT,
        },
    }
