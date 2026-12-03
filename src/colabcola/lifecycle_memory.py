"""Controller-side interpretation of verified, attempt-bound host telemetry.

These observations are diagnostic evidence, not proof of a workload OOM or
authority to terminate an allocation.
"""
from __future__ import annotations

import json
import math

from .lifecycle_io import LifecycleError, digest, read_regular

TELEMETRY_MEMBER = "runtime/host-telemetry.json"
TELEMETRY_MAX_BYTES = 64 * 1024
OOM_COUNTERS = ("oom", "oom_kill", "oom_group_kill")


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _integer(value):
    return value if type(value) is int and 0 <= value <= 2**63 - 1 else None


def _number(value, lower, upper):
    if type(value) in (int, float) and lower <= value <= upper and math.isfinite(value):
        return value
    return None


def _freshness(poll_seconds):
    interval = _number(poll_seconds, 0.001, 86400)
    return max(120.0, 10.0 * (interval if interval is not None else 5))


def read_host_memory(snapshot, root, attempt, now, poll_seconds=5, previous=None):
    """Return bounded facts from a verified log member, or None for no new sample."""
    commit = _mapping(snapshot.get("commit"))
    if (commit.get("kind") != "logs" or commit.get("schema") != 1
            or type(commit.get("attempt")) is not int or commit["attempt"] != attempt):
        return None
    member = _mapping(_mapping(commit.get("members")).get(TELEMETRY_MEMBER))
    if not member:
        return None
    try:
        raw = read_regular(root, TELEMETRY_MEMBER, TELEMETRY_MAX_BYTES)
        if len(raw) != member.get("bytes") or digest(raw) != member.get("sha256"):
            return None
        value = _mapping(json.loads(raw))
    except (OSError, ValueError, LifecycleError, RecursionError):
        return None
    if type(value.get("schema")) is not int or value["schema"] != 1:
        return None
    at = _number(value.get("observed_at"), 0.001, now + 5)
    previous = _mapping(previous)
    if previous.get("attempt") != attempt:
        previous = {}
    if at is None or at <= previous.get("observed_at", 0):
        return None

    memory = _mapping(value.get("memory_bytes"))
    total = _integer(memory.get("MemTotal"))
    available = _integer(memory.get("MemAvailable"))
    if not total or available is None or available > total:
        total = available = None
    cgroup = _mapping(value.get("cgroup"))
    version = cgroup.get("version")
    version = version if type(version) is int and version in (1, 2) else None
    events = _mapping(cgroup.get("memory_events"))
    counters = {key: count for key in OOM_COUNTERS
                if version == 2 and (count := _integer(events.get(key))) is not None}
    pressure = _mapping(value.get("pressure"))
    psi = {}
    conditions = {}
    ratio = available / total if total is not None else None
    if ratio is not None:
        conditions["available_memory"] = ("critical" if ratio < 0.05 else
                                           "warning" if ratio < 0.10 else "normal")
    for source, prefix in (("memory", "host"), ("cgroup_memory", "cgroup")):
        rows = _mapping(pressure.get(source))
        for kind, threshold in (("some", 10), ("full", 5)):
            reading = _number(_mapping(rows.get(kind)).get("avg10"), 0, 100)
            if reading is not None:
                key = f"{prefix}_psi_{kind}_avg10"
                psi[key] = reading
                conditions[key] = (("critical" if kind == "full" else "warning")
                                   if reading >= threshold else "normal")
    if version == previous.get("cgroup_version"):
        before = _mapping(previous.get("oom_counters"))
        for key, count in counters.items():
            baseline = _integer(before.get(key))
            if baseline is not None and count >= baseline:
                conditions[key] = "critical" if count > baseline else "normal"
    if total is None and not psi and not counters:
        return None
    return {"attempt": attempt, "observed_at": at, "received_at": now,
            "snapshot_sha256": snapshot.get("sha256"),
            "fresh": now - at <= _freshness(poll_seconds),
            "memory_total_bytes": total, "memory_available_bytes": available,
            "available_ratio": ratio, "psi": psi, "cgroup_version": version,
            "oom_counters": counters, "conditions": conditions}


def memory_alert(sample, previous_alert):
    """Return (active alert or None, transition or None).

    Partial observations cannot clear a condition that they did not measure.
    Stale samples remain evidence, but cannot start or end a warning episode.
    """
    previous_alert = _mapping(previous_alert)
    if previous_alert.get("attempt") != sample["attempt"]:
        previous_alert = {}
    if not sample["fresh"]:
        return previous_alert or None, None
    active = dict(_mapping(previous_alert.get("conditions")))
    for key, severity in sample["conditions"].items():
        if severity == "normal":
            active.pop(key, None)
        else:
            active[key] = severity
    level = ("critical" if "critical" in active.values() else
             "warning" if active else None)
    before = previous_alert.get("level")
    alert = None if level is None else {
        "attempt": sample["attempt"], "level": level, "conditions": active,
        "since": previous_alert.get("since", sample["received_at"]),
        "latest_observed_at": sample["observed_at"],
    }
    if level == before:
        return alert, None
    details = {"attempt": sample["attempt"], "level": level or "normal",
               "previous_level": before, "conditions": active,
               "telemetry": sample}
    return alert, ("host_memory_pressure" if level else "host_memory_pressure_cleared", details)
