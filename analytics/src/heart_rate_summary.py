import calendar
import struct
import time
from collections import Counter
from datetime import date, timedelta
from itertools import groupby
from statistics import median

MIN_BPM = 30
MAX_BPM = 220
STUCK_AFTER = 30
LATE_AFTER = 5
DUPLICATE_WINDOW = 600
MINUTE_MIN_READINGS = 30   # usable readings a minute needs to get a value

PACKET_FORMAT = "<HIIBIBB"
PACKET_FIELDS = (
    "device_id",
    "sequence",
    "uptime_ms",
    "heart_bpm",
    "heart_lastBeat",
    "batt_lvl",
    "flags",
)
PACKET_SIZE = struct.calcsize(PACKET_FORMAT)

FLAG_BLE_ERROR = 0x01
FLAG_SENSOR_ERROR = 0x02
FLAG_BUFFER_OVERFLOW = 0x04
FLAG_LOW_BATTERY = 0x08
FLAG_POOR_WRIST_CONTACT = 0x10
FLAG_OFFLINE_BUFFERING = 0x20
FLAG_SIMULATION_MODE = 0x40
FLAG_BATTERY_CHARGING = 0x80

UNUSABLE_FLAGS = {
    FLAG_SENSOR_ERROR: "sensor_error",
    FLAG_POOR_WRIST_CONTACT: "poor_contact",
    FLAG_BLE_ERROR: "ble_error",
}

OTHER_NAMES = {
    "value": "heart_bpm",
    "is_test": "isTest",
    "battery": "batt_lvl",
}


def decode_packet(data):
    """Decode one raw 17-byte bracelet packet."""
    if len(data) != PACKET_SIZE:
        raise ValueError(
            f"A packet must be {PACKET_SIZE} bytes, but this one is {len(data)} bytes."
        )
    return dict(zip(PACKET_FIELDS, struct.unpack(PACKET_FORMAT, data)))


def _as_reading(item):
    """Accept a raw packet, a reading dictionary, or a plain heart-rate value."""
    if isinstance(item, (bytes, bytearray)):
        reading = decode_packet(item)
    elif isinstance(item, dict):
        reading = dict(item)
        for other_name, our_name in OTHER_NAMES.items():
            if other_name in reading and our_name not in reading:
                reading[our_name] = reading[other_name]
    else:
        reading = {"heart_bpm": item}

    flags = reading.get("flags") or 0
    if flags & FLAG_SIMULATION_MODE:
        reading["isTest"] = 1
    return reading


def _unusable_reason(flags):
    """Return why a reading is unusable, or None if its flags are acceptable."""
    for flag, reason in UNUSABLE_FLAGS.items():
        if flags & flag:
            return reason
    return None


def estimate_measured_times(readings):
    """Estimate measurement times for delayed readings using bracelet uptime."""
    run, max_uptime, max_sequence = [], None, None

    def finish(current_run):
        if not current_run:
            return
        switched_on = min(
            reading["ts"] - reading["uptime_ms"] / 1000
            for reading in current_run
        )
        for reading in current_run:
            reading["measured_ts"] = (
                switched_on + reading["uptime_ms"] / 1000
            )
            reading["late"] = (
                reading["ts"] - reading["measured_ts"] > LATE_AFTER
                or bool(reading.get("buffered"))
            )

    for reading in readings:
        if reading.get("ts") is None or reading.get("uptime_ms") is None:
            if reading.get("ts") is not None:
                reading["measured_ts"] = reading["ts"]
                reading["late"] = bool(reading.get("buffered"))
            continue

        sequence = reading.get("sequence")
        restarted = (
            max_uptime is not None
            and reading["uptime_ms"] < max_uptime - 60_000
        ) or (
            sequence is not None
            and max_sequence is not None
            and sequence < max_sequence - 60
        )
        if restarted:
            finish(run)
            run, max_uptime, max_sequence = [], None, None

        run.append(reading)
        max_uptime = max(max_uptime or 0, reading["uptime_ms"])
        if sequence is not None:
            max_sequence = max(max_sequence or 0, sequence)

    finish(run)
    return readings


def check_readings(items):
    """Check readings from one bracelet; return checked readings and lost count."""
    readings = [_as_reading(item) for item in items]
    readings = [
        reading
        for reading in readings
        if reading.get("type", "heart_rate") == "heart_rate"
    ]

    devices = {
        reading["device_id"]
        for reading in readings
        if reading.get("device_id") is not None
    }
    if len(devices) > 1:
        raise ValueError(
            "Readings of more than one bracelet were given. "
            "Check each bracelet separately."
        )

    seen = {}
    runs = []

    for reading in readings:
        sequence = reading.get("sequence")
        if sequence is not None:
            packet_id = (sequence, reading.get("uptime_ms"))
            first_ts = seen.get(packet_id)
            ts = reading.get("ts")
            if packet_id in seen and (
                ts is None
                or first_ts is None
                or abs(ts - first_ts) <= DUPLICATE_WINDOW
            ):
                reading["check"] = "duplicate"
                continue
            seen[packet_id] = ts

            if not runs or sequence < max(runs[-1]) - 60:
                runs.append(set())
            runs[-1].add(sequence)

        bpm = reading.get("heart_bpm")
        reason = _unusable_reason(reading.get("flags") or 0)
        if reason:
            reading["check"] = reason
        elif bpm is None or not MIN_BPM <= bpm <= MAX_BPM:
            reading["check"] = "impossible"
        else:
            reading["check"] = "usable"

    candidates = [
        reading for reading in readings if reading["check"] == "usable"
    ]
    for bpm, run in groupby(candidates, key=lambda reading: reading["heart_bpm"]):
        run = list(run)
        if len(run) >= STUCK_AFTER:
            for reading in run:
                reading["check"] = "stuck"

    lost = sum(max(run) - min(run) + 1 - len(run) for run in runs)
    estimate_measured_times(readings)
    return readings, lost


def _clean_checked(checked, lost):
    """Return usable readings and a report from already checked readings."""
    removed = Counter(
        reading["check"]
        for reading in checked
        if reading["check"] != "usable"
    )
    report = {
        "removed": sum(removed.values()),
        "removed_why": dict(removed),
        "lost": lost,
        "late": sum(
            1
            for reading in checked
            if reading["check"] == "usable" and reading.get("late")
        ),
        "test_data": any(reading.get("isTest") for reading in checked),
        "battery": checked[-1].get("batt_lvl") if checked else None,
    }
    return [
        reading for reading in checked if reading["check"] == "usable"
    ], report


def clean_readings(items):
    """Return usable readings and a report of removed, lost, and late data."""
    checked, lost = check_readings(items)
    return _clean_checked(checked, lost)


def _summarise_checked(checked, lost):
    usable, report = _clean_checked(checked, lost)
    values = [reading["heart_bpm"] for reading in usable]

    summary = {
        "enough_data": len(values) > 0,
        "used": len(values),
        "removed": report["removed"],
        "removed_why": report["removed_why"],
        "lost": report["lost"],
        "late": report["late"],
        "test_data": report["test_data"],
    }
    if values:
        summary["latest"] = values[-1]
        summary["average"] = round(sum(values) / len(values))
        summary["min"] = min(values)
        summary["max"] = max(values)
    if report["battery"] is not None:
        summary["battery"] = report["battery"]
    return summary


def summarise_heart_rate(items):
    """Check readings and summarise the usable heart rates."""
    checked, lost = check_readings(items)
    return _summarise_checked(checked, lost)


def _minutes_from_checked(checked):
    """Group checked readings per minute of measurement time and take the median."""
    minutes = {}
    for reading in checked:
        if reading.get("measured_ts") is None:
            continue
        minute = int(reading["measured_ts"] // 60) * 60
        row = minutes.setdefault(minute, {"values": [], "removed": Counter()})
        if reading["check"] == "usable":
            row["values"].append(reading["heart_bpm"])
        else:
            row["removed"][reading["check"]] += 1

    result = []
    for minute in sorted(minutes):
        values = sorted(minutes[minute]["values"])
        enough = len(values) >= MINUTE_MIN_READINGS
        result.append({
            "minute": minute,
            "median": round(median(values), 1) if enough else None,
            "min": values[0] if enough else None,
            "max": values[-1] if enough else None,
            "p25": values[int(len(values) * 0.25)] if enough else None,
            "p75": values[int(len(values) * 0.75) - 1] if enough else None,
            "used": len(values),
            "removed": sum(minutes[minute]["removed"].values()),
            "removed_why": dict(minutes[minute]["removed"]),
        })
    return result


def minute_medians(items):
    """Return one median per minute, or None when a minute has too few readings."""
    checked, _ = check_readings(items)
    return _minutes_from_checked(checked)


def _minute_summary(per_minute):
    """Summarize minute medians for the Insights tiles."""
    values = [row["median"] for row in per_minute if row["median"] is not None]
    if not values:
        return {"minutes_with_value": 0}
    return {
        "minutes_with_value": len(values),
        "latest_minute": values[-1],
        "minute_average": round(sum(values) / len(values), 1),
        "minute_min": min(values),
        "minute_max": max(values),
    }


def heart_rate_history(items, minutes=15, start=None, end=None):
    """Return a summary for a recent window or an explicitly chosen period."""
    chosen = start is not None or end is not None
    if chosen:
        if start is None or end is None or end <= start:
            raise ValueError("start and end must define a valid period")
        minutes = round((end - start) / 60)

    checked, _ = check_readings(items)
    times = [
        reading["measured_ts"]
        for reading in checked
        if reading.get("measured_ts") is not None
    ]
    if not times and not chosen:
        return {
            "minutes": minutes,
            "start": None,
            "end": None,
            "summary": {**_summarise_checked([], 0), **_minute_summary([])},
            "per_minute": [],
            "readings": [],
        }

    if not chosen:
        end = max(times)
        start = end - minutes * 60
    window = [
        reading
        for reading in checked
        if reading.get("measured_ts") is not None
        and start <= reading["measured_ts"] <= end
    ]
    window_checked, lost = check_readings(window)

    per_minute = _minutes_from_checked(window_checked)
    history = {
        "minutes": minutes,
        "start": start,
        "end": end,
        "summary": {
            **_summarise_checked(window_checked, lost),
            **_minute_summary(per_minute),
        },
        "per_minute": per_minute,
        "readings": [],
    }
    if minutes <= 60:
        history["readings"] = [
            {
                "t": round(reading["measured_ts"], 3),
                "bpm": reading.get("heart_bpm"),
                "check": reading["check"],
                "flags": reading.get("flags") or 0,
                "late": bool(reading.get("late")),
            }
            for reading in window_checked
            if reading.get("measured_ts") is not None
        ]
    return history


TIMEZONE_NAME = "Europe/Amsterdam"


def _last_sunday_utc(year, month):
    """Return 01:00 UTC on the last Sunday of a month."""
    last_day = calendar.monthrange(year, month)[1]
    weekday = calendar.weekday(year, month, last_day)
    day = last_day - (weekday + 1) % 7
    return calendar.timegm((year, month, day, 1, 0, 0))


def utc_offset(ts):
    """Return the Europe/Amsterdam UTC offset in seconds for a timestamp."""
    year = time.gmtime(ts).tm_year
    summer = _last_sunday_utc(year, 3) <= ts < _last_sunday_utc(year, 10)
    return 7200 if summer else 3600


def local_midnight(day):
    """Convert a local calendar midnight to Unix seconds."""
    as_if_utc = calendar.timegm(day.timetuple())
    return as_if_utc - utc_offset(as_if_utc - 7200)


def period_bounds(unit, last_day, count):
    """Return local day/week boundaries, oldest period first."""
    if unit == "day":
        firsts = [
            last_day - timedelta(days=i)
            for i in range(count - 1, -1, -1)
        ]
        step = timedelta(days=1)
    else:
        monday = last_day - timedelta(days=last_day.weekday())
        firsts = [
            monday - timedelta(weeks=i)
            for i in range(count - 1, -1, -1)
        ]
        step = timedelta(days=7)
    return [
        (first, local_midnight(first), local_midnight(first + step))
        for first in firsts
    ]


def period_summaries(per_minute, bounds):
    """Summarize minute medians for each day/week without treating gaps as zero."""
    result = []
    for first, start, end in bounds:
        rows = [
            row for row in per_minute
            if start <= row["minute"] < end
        ]
        values = sorted(
            row["median"] for row in rows if row["median"] is not None
        )
        period_minutes = round((end - start) / 60)
        summary = {
            "first_day": first.isoformat(),
            "start": start,
            "end": end,
            "minutes_with_value": len(values),
            "coverage": round(len(values) / period_minutes * 100, 1),
            "used": sum(row["used"] for row in rows),
            "removed": sum(row["removed"] for row in rows),
            "median": round(median(values), 1) if values else None,
            "lowest": values[0] if values else None,
            "highest": values[-1] if values else None,
            "change": None,
        }
        previous = result[-1]["median"] if result else None
        if summary["median"] is not None and previous is not None:
            summary["change"] = round(summary["median"] - previous, 1)
        result.append(summary)
    return result


BASELINE_DAYS = 14
BASELINE_MIN_DAYS = 3
BASELINE_DAY_MINUTES = 60
DEVIATION_PERCENT = 10


def add_baselines(periods, days):
    """Compare each period with qualifying daily medians from the prior 14 days."""
    for period in periods:
        first = date.fromisoformat(period["first_day"])
        baseline_start = local_midnight(first - timedelta(days=BASELINE_DAYS))
        usable = [
            day["median"] for day in days
            if baseline_start <= day["start"] < period["start"]
            and day["median"] is not None
            and day["minutes_with_value"] >= BASELINE_DAY_MINUTES
        ]
        period["baseline_days"] = len(usable)
        period["baseline"] = (
            round(median(usable), 1)
            if len(usable) >= BASELINE_MIN_DAYS
            else None
        )
        period["difference"] = None
        period["difference_percent"] = None

        if period["baseline"] is None:
            period["compared"] = "no baseline"
        elif period["minutes_with_value"] < BASELINE_DAY_MINUTES:
            period["compared"] = "too little data"
        else:
            difference = period["median"] - period["baseline"]
            percent = difference / period["baseline"] * 100
            period["difference"] = round(difference, 1)
            period["difference_percent"] = round(percent, 1)
            period["compared"] = (
                "higher" if percent > DEVIATION_PERCENT
                else "lower" if percent < -DEVIATION_PERCENT
                else "usual"
            )
    return periods
