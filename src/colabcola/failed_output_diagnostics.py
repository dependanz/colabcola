"""Host-side, conservative reconciliation of excluded output observations.

The runtime inventory describes exclusion from the final ZIP, not data loss.
Only local, hash-verified current-attempt completed outputs establish a
recovered version. Logs and checkpoints have separate recovery contracts.
"""
from __future__ import annotations

import fnmatch
from functools import lru_cache
import json
from pathlib import Path
import re

from .lifecycle_io import LifecycleError, digest, encoded, read_regular, relative

SCOPE = "declared_files_excluded_from_final_archive"
RECOVERY_SCOPE = "current_attempt_completed_outputs"
MAX_INVENTORY_FILES = 1024
MAX_INVENTORY_PATH_BYTES = 1024
MAX_INVENTORY_HASH_BYTES = 16 * 1024 * 1024
STATUSES = ("recovered", "not_recovered", "version_uncertain", "unknown")
HASH_STATUSES = frozenset({"verified", "unavailable", "hardlinked", "budget",
                           "deadline", "changed", "error"})
LIMITATIONS = frozenset({
    "deadline", "depth_limit", "entry_limit", "file_limit", "pattern_limit",
    "pattern_limit_or_unsafe", "unsafe_or_long_path", "unsafe_entry",
    "symlink_entry", "reparse_point_entry", "nonregular_entry",
    "mount_boundary", "mount_identity_unavailable", "device_boundary",
    "entry_unreadable_or_changed", "file_changed", "file_unreadable_or_changed",
    "directory_changed_or_unsafe", "directory_unreadable_or_changed",
    "unsafe_job_root", "job_root_unavailable", "job_root_not_verified",
    "finalization_budget", "scan_failed", "scan_did_not_finish",
    "workload_termination_unconfirmed",
})
COMPLETED_OUTPUT_HINT = ("Configure [[outputs.completed]] with immutable completion markers "
                         "to protect finished stages before later steps fail; see docs/RECIPES.md.")
PACKAGE_WARNING = ("Multi-step workload has no [[outputs.completed]] groups. "
                   "A later failure can exclude earlier outputs from the final archive. "
                   + COMPLETED_OUTPUT_HINT)


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _reference(value):
    if (not isinstance(value, dict)
            or not isinstance(value.get("id"), str)
            or re.fullmatch(r"[A-Za-z0-9_-]{1,256}", value["id"]) is None
            or not _sha(value.get("sha256"))
            or type(value.get("bytes")) is not int
            or not 0 < value["bytes"] <= 64 * 1024 * 1024):
        return None
    return {key: value[key] for key in ("id", "sha256", "bytes")}


def snapshot_matches_reference(snapshot, reference):
    return _reference(snapshot) is not None and _reference(snapshot) == _reference(reference)


def snapshot_identity_valid(snapshot, plan, attempt, kind):
    """Rebind the saved commit to its exact immutable reference and attempt."""
    try:
        if type(attempt) is not int or attempt < 1 or _reference(snapshot) is None:
            return False
        commit = snapshot["commit"]
        if (not isinstance(commit, dict)
                or type(commit.get("schema")) is not int or commit["schema"] not in (1, 2)
                or (kind == "artifacts" and commit["schema"] != 2)
                or commit.get("kind") != kind
                or type(commit.get("attempt")) is not int or commit["attempt"] != attempt
                or type(commit.get("step")) is not int or commit["step"] < 0
                or any(commit.get(key) != plan[key] for key in ("run_id", "job_id"))
                or not isinstance(commit.get("members"), dict)):
            return False
        body = encoded(commit)
        return len(body) == snapshot["bytes"] and digest(body) == snapshot["sha256"]
    except (KeyError, TypeError, ValueError):
        return False


def _bound_member(snapshot, name, maximum):
    member = snapshot["commit"]["members"][name]
    root = Path(snapshot["local_directory"])
    if root.is_symlink():
        raise LifecycleError("saved snapshot root is a link")
    raw = read_regular(root, name, maximum)
    if (type(member.get("bytes")) is not int or member["bytes"] != len(raw)
            or digest(raw) != member.get("sha256")):
        raise LifecycleError("saved snapshot member integrity differs")
    return raw


def terminal_completed_receipt(final, plan, attempt):
    """Read the terminal worker's exact completed-output head, when available.

    An absent field is legacy evidence, not proof that no groups were committed.
    A present null means the new worker published no completed-output commit.
    """
    if not plan.get("artifact_groups"):
        return "not_configured", None
    if final is None:
        return "unconfirmed", None
    if not snapshot_identity_valid(final, plan, attempt, "final"):
        return "invalid", None
    if "attempt.json" not in final["commit"]["members"]:
        return "unconfirmed", None
    try:
        value = json.loads(_bound_member(final, "attempt.json", 65536))
        if (not isinstance(value, dict) or type(value.get("attempt")) is not int
                or value["attempt"] != attempt):
            return "invalid", None
        if "completed_artifacts_commit" not in value:
            return "unconfirmed", None
        if value["completed_artifacts_commit"] is None:
            return "none", None
        reference = _reference(value["completed_artifacts_commit"])
        return ("reference", reference) if reference is not None else ("invalid", None)
    except (LifecycleError, OSError, ValueError, TypeError, KeyError, AttributeError):
        return "invalid", None


def _declared_match(path, pattern):
    """Component-wise recursive glob, without implicitly matching hidden paths."""
    parts, patterns = tuple(path.split("/")), tuple(pattern.split("/"))

    @lru_cache(maxsize=None)
    def visit(i, j):
        if j == len(patterns):
            return i == len(parts)
        if i == len(parts):
            # A regular file is not a directory prefix of a trailing /**.
            return False
        component, token = parts[i], patterns[j]
        if token == "**":
            if visit(i, j + 1):
                return True
            if component.startswith("."):
                return False
            if i == len(parts) - 1:
                return all(value == "**" for value in patterns[j:])
            return visit(i + 1, j)
        if component.startswith(".") and not token.startswith("."):
            return False
        return fnmatch.fnmatchcase(component, token) and visit(i + 1, j + 1)

    return visit(0, 0)


def validate_inventory(value, rules=None):
    """Validate the bounded M1 contract before using or displaying its facts."""
    if (not isinstance(value, dict) or type(value.get("schema")) is not int
            or value["schema"] != 1 or value.get("scope") != SCOPE
            or value.get("state") not in ("complete", "partial", "unavailable")):
        return None
    state = value["state"]
    rows, limitations = value.get("files"), value.get("limitations")
    if (not isinstance(rows, list) or len(rows) > MAX_INVENTORY_FILES
            or not isinstance(limitations, list) or len(limitations) > len(LIMITATIONS)
            or any(not isinstance(code, str) or code not in LIMITATIONS for code in limitations)
            or len(set(limitations)) != len(limitations)
            or (state == "complete" and limitations)
            or (state != "complete" and not limitations)
            or (state == "unavailable" and rows)):
        return None
    patterns = None
    if rules is not None:
        if not isinstance(rules, list):
            return None
        patterns = []
        # Match only the same bounded prefix considered by the runtime scanner.
        for rule in rules[:128]:
            if not isinstance(rule, dict) or not isinstance(rule.get("pattern"), str):
                return None
            pattern = rule["pattern"]
            if len(pattern) <= 1024 and len(pattern.split("/")) <= 32:
                patterns.append(pattern)

    files = []
    previous = None
    hashed_bytes = 0
    for row in rows:
        if not isinstance(row, dict):
            return None
        path, size, sha, status = (row.get(key) for key in ("path", "size", "sha256", "hash_status"))
        try:
            relative(path)
            if (not path.isprintable() or len(path.encode("utf-8")) > MAX_INVENTORY_PATH_BYTES
                    or len(path.split("/")) > 33
                    or (previous is not None and previous >= path)
                    or (patterns is not None and not any(_declared_match(path, p) for p in patterns))):
                return None
        except (LifecycleError, TypeError, ValueError, UnicodeError):
            return None
        if (type(size) is not int or not 0 <= size <= 2**63 - 1
                or not isinstance(status, str) or status not in HASH_STATUSES
                or (status == "verified" and not _sha(sha))
                or (status != "verified" and sha is not None)):
            return None
        if sha is not None:
            hashed_bytes += size
        previous = path
        files.append({"path": path, "size": size, "sha256": sha, "hash_status": status})

    totals = {"file_count": len(files), "bytes": sum(f["size"] for f in files),
              "hashed_files": sum(f["sha256"] is not None for f in files)}
    if (hashed_bytes > MAX_INVENTORY_HASH_BYTES
            or any(type(value.get(key)) is not int or value[key] != expected
                   for key, expected in totals.items())):
        return None
    return {"state": state, "limitations": sorted(limitations), "files": files, **totals}


def failed_output_recovery(state, plan, result, *, completed_verified=False):
    """Classify only observed files; missing evidence never means zero loss."""
    attempts = state.get("attempts", [])
    attempt = attempts[-1].get("number") if attempts else None
    final = state.get("final")
    snapshot = state.get("artifacts")
    current = bool(completed_verified and snapshot_identity_valid(snapshot, plan, attempt, "artifacts"))
    members = snapshot["commit"]["members"] if current else {}
    receipt_state, reference = terminal_completed_receipt(final, plan, attempt)
    if receipt_state == "reference":
        evidence_state = ("verified" if current and snapshot_matches_reference(snapshot, reference)
                          else "pending")
    elif receipt_state == "none" and current:
        evidence_state = "invalid"  # Contradictory terminal receipt.
    elif receipt_state == "not_configured" and current:
        evidence_state = "unconfirmed"
    else:
        evidence_state = receipt_state

    report = {"schema": 1, "scope": RECOVERY_SCOPE, "attempt": attempt,
              "inventory_state": "unavailable", "inventory_limitations": [],
              "inventory_reason": None, "completed_output_evidence": evidence_state,
              "observed": None, "by_status": None, "files": []}
    if current:
        report["completed_snapshot_sha256"] = snapshot["sha256"]
    elif completed_verified and isinstance(snapshot, dict):
        commit = snapshot.get("commit", {})
        if (commit.get("run_id") == plan.get("run_id") and commit.get("job_id") == plan.get("job_id")
                and type(commit.get("attempt")) is int and commit["attempt"] != attempt):
            report["other_attempt_completed_snapshot"] = commit["attempt"]

    if result is None:
        report["inventory_reason"] = "final_missing"
        return report
    if result.get("terminal_state") == "success" or "discarded_outputs" not in result:
        report["inventory_reason"] = "inventory_not_recorded"
        return report
    try:
        bound = (snapshot_identity_valid(final, plan, attempt, "final")
                 and json.loads(_bound_member(final, "result.json", 64 * 1024 * 1024)) == result)
    except (LifecycleError, OSError, ValueError, TypeError, KeyError, AttributeError):
        bound = False
    if not bound:
        report.update(inventory_state="invalid", inventory_reason="inventory_source_unverified")
        return report
    inventory = validate_inventory(result["discarded_outputs"], plan.get("artifact_output_rules"))
    if inventory is None or result.get("outputs") != []:
        report.update(inventory_state="invalid", inventory_reason="inventory_contract_invalid")
        return report
    report.update(inventory_state=inventory["state"], inventory_limitations=inventory["limitations"])
    if inventory["state"] == "unavailable":
        report["inventory_reason"] = "runtime_inventory_unavailable"
        return report

    authoritative = evidence_state in ("not_configured", "none", "verified")
    by_status = {name: {"files": 0, "bytes": 0} for name in STATUSES}
    for row in inventory["files"]:
        member = members.get(row["path"])
        item = dict(row)
        if member is not None:
            item["completed_version"] = {"bytes": member["bytes"], "sha256": member["sha256"]}
            if row["sha256"] is not None and row["size"] == member["bytes"] and row["sha256"] == member["sha256"]:
                status, reason = "recovered", "verified_content_match"
            elif row["size"] == member["bytes"] and row["sha256"] is None:
                status, reason = "version_uncertain", "observed_content_not_hashed"
            elif authoritative:
                status, reason = "not_recovered", "different_completed_version"
            else:
                status, reason = "unknown", "completed_head_unconfirmed"
        elif authoritative:
            status, reason = "not_recovered", "no_completed_copy"
        else:
            status, reason = "unknown", "completed_head_unconfirmed"
        item.update(status=status, reason=reason)
        by_status[status]["files"] += 1
        by_status[status]["bytes"] += row["size"]
        report["files"].append(item)
    report.update(observed={"files": inventory["file_count"], "bytes": inventory["bytes"]},
                  by_status=by_status)
    return report
