"""Durable, bounded supervisor for the first unattended Colab lifecycle."""
from __future__ import annotations
import argparse
import contextlib
import hashlib
from datetime import timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import zipfile

from .lifecycle_auth import authorization_health
from .lifecycle_memory import read_host_memory, memory_alert
from .failed_output_diagnostics import (
    snapshot_identity_valid, snapshot_matches_reference, terminal_completed_receipt,
)
from .lifecycle_io import (DriveStore, LifecycleError, DriveAccessUnavailable, RuntimeStatusUnavailable,
                           AllocationRejected, AllocationUnavailable, atomic, digest, encoded,
                           publish, read_regular, recover, relative, snapshots, publish_files, verified_inputs, INPUT_BYTES, ARTIFACT_BYTES, RESULT_METADATA_BYTES,
                           WORKLOAD_EXECUTION_MEMBER, workload_execution_record)

ALLOCATION_WAIT_SECONDS = 600
ALLOCATION_RETRY_SECONDS = 30
MAX_SECONDS = 86400
FINAL_RECONCILIATION_GRACE_SECONDS = 30.0
RUNTIME_STATUS_GRACE_SECONDS = 120.0
COMPLETED_RECONCILIATION_SECONDS = 30.0

TERMINAL = {"completed", "failed", "cancelled", "budget_exhausted"}


def _kernel_worker_failure_signal(observed, plan):
    """Identify authenticated owned-worker terminal evidence; never infer from silence."""
    if plan.get("execution_mode") != "kernel-v1":
        return None
    execution = observed.get("kernel_execution")
    if not isinstance(execution, dict):
        return None
    if execution.get("worker_execution_state") == "failed":
        return "worker_receipt_failed"
    if execution.get("request_state") == "failed":
        return "kernel_reply_failed"
    if execution.get("worker_execution_state") == "finished" and not observed.get("final_commit"):
        return "finished_without_final"
    return None


@contextlib.contextmanager
def run_lock(directory):
    path = Path(directory) / "supervisor.lock"
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            stream.write(b"0")
            stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise LifecycleError("another supervisor owns this run") from None
        else:
            import fcntl
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise LifecycleError("another supervisor owns this run") from None
        yield


def get_token(command):
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
        if result.returncode or len(result.stdout) > 32000:
            raise ValueError()
        token = json.loads(result.stdout)
        if not isinstance(token.get("access_token"), str) or token["expires_at"] <= time.time() + 120:
            raise ValueError()
        return token
    except Exception:
        raise DriveAccessUnavailable("Drive authorization unavailable; initialize the host credential store") from None


def verify_final(root, job_id):
    result = json.loads(read_regular(root, "result.json"))
    if result.get("job_id") != job_id:
        raise LifecycleError("result job identity mismatch")
    with zipfile.ZipFile(Path(root) / "artifacts.zip") as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or len(names) > 4096:
            raise LifecycleError("invalid result archive members")
        output_size = sum(item.file_size for item in archive.infolist() if item.filename != "result.json")
        if output_size > ARTIFACT_BYTES or archive.getinfo("result.json").file_size > RESULT_METADATA_BYTES:
            raise LifecycleError("result exceeds 5 GiB outputs or 64 MiB metadata bound")
        for item in archive.infolist():
            relative(item.filename)
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise LifecycleError("result archive symlink rejected")
        if json.loads(archive.read("result.json")) != result:
            raise LifecycleError("result metadata differs inside archive")
        expected = {"result.json"}
        for item in result["outputs"]:
            name = relative(item["path"])
            with archive.open(name) as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
            if archive.getinfo(name).file_size != item["size"] or sha != item["sha256"]:
                raise LifecycleError("result output integrity failure")
            expected.add(name)
        if set(names) != expected:
            raise LifecycleError("undeclared result archive member")
    return result


def reported_snapshot(store, plan, attempt, reference, kind):
    """Resolve a worker-reported commit without relying on Drive listing visibility."""
    if (not isinstance(reference, dict) or not isinstance(reference.get("id"), str)
            or not reference["id"] or not all(c.isalnum() or c in "_-" for c in reference["id"])
            or type(reference.get("bytes")) is not int or not 0 <= reference["bytes"] <= 64 * 1024 * 1024
            or not isinstance(reference.get("sha256"), str) or len(reference["sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in reference["sha256"])):
        raise LifecycleError("worker " + kind + " commit reference invalid")
    commit = json.loads(store.get(reference))
    if (commit.get("schema") not in (1, 2) or commit.get("kind") != kind
            or commit.get("run_id") != plan["run_id"] or commit.get("job_id") != plan["job_id"]
            or type(commit.get("attempt")) is not int or commit["attempt"] != attempt["number"]
            or type(commit.get("step")) is not int or commit["step"] < 0):
        raise LifecycleError("worker " + kind + " commit identity mismatch")
    return {**reference, "commit": commit}


def reported_final(store, plan, attempt, reference):
    return reported_snapshot(store, plan, attempt, reference, "final")


def _verified_execution_record(snapshot, root, plan, attempt):
    member = snapshot.get("commit", {}).get("members", {}).get(WORKLOAD_EXECUTION_MEMBER)
    if not isinstance(member, dict):
        return None
    raw = read_regular(root, WORKLOAD_EXECUTION_MEMBER, 65536)
    if len(raw) != member.get("bytes") or digest(raw) != member.get("sha256"):
        raise LifecycleError("execution evidence member integrity mismatch")
    try:
        return workload_execution_record(json.loads(raw), plan, attempt["number"])
    except (ValueError, TypeError):
        return None


def _validate_completed_snapshot(snapshot, plan):
    import fnmatch
    members = snapshot["commit"].get("members", {})
    if snapshot["commit"].get("schema") != 2 or sum(m["bytes"] for m in members.values()) > ARTIFACT_BYTES:
        raise LifecycleError("completed artifact snapshot exceeds5GiB or is not chunked")
    rules = plan.get("artifact_output_rules", [])
    if any(not n.startswith("outputs/") or not any(fnmatch.fnmatchcase(n, r["pattern"]) for r in rules) for n in members):
        raise LifecycleError("completed artifact snapshot is outside declared outputs")
    for rule in rules:
        if sum(v["bytes"] for n, v in members.items() if fnmatch.fnmatchcase(n, rule["pattern"])) > rule["maximum_bytes"]:
            raise LifecycleError("completed artifact snapshot exceeds declared output bound")


def _completed_head_extends(previous, latest):
    """An attempt's completed snapshots are cumulative, immutable versions."""
    old, new = previous["commit"], latest["commit"]
    if new["step"] < old["step"]:
        return False
    members = new["members"]
    return all(name in members and all(members[name][k] == member[k] for k in ("bytes", "sha256"))
               for name, member in old["members"].items())


def recover_progress(engine, attempt, *, force_catalog=False, terminal=False, kinds=("logs", "artifacts")):
    """Recover current-attempt progress by exact ref or a fresh, scoped catalogue."""
    worker = engine.state.get("worker", {})
    # After loss of status access, an old worker receipt must not mask newer
    # Drive commits. Keep catalogue mode until a valid status catches up.
    catalogue_pending = bool(attempt.get("progress_catalog_pending"))
    force_catalog = force_catalog or catalogue_pending
    for kind in kinds:
        field = kind
        reference = worker.get(kind + "_commit") if worker.get("attempt") == attempt["number"] else None
        if kind == "artifacts" and not (engine.plan.get("artifact_groups") or reference or engine.state.get(field)):
            continue
        previous = engine.state.get(field, {})
        if force_catalog or not reference:
            candidates = [v for v in snapshots(engine.store, engine.plan, kind)
                          if v["commit"]["attempt"] == attempt["number"]]
            if reference and reference.get("id") not in {v["id"] for v in candidates} and reference.get("id") != previous.get("id"):
                # In catalogue mode the cached receipt is not authoritative.
                # An old, unlisted or deleted receipt must not mask a newer
                # catalogue commit or rewind an already verified current head.
                # If nothing has been recovered yet, retain the exact-ref
                # fallback for a commit whose listing has not caught up.
                if (not catalogue_pending or
                        (not candidates and previous.get("commit", {}).get("attempt") != attempt["number"])):
                    candidates.append(reported_snapshot(engine.store, engine.plan, attempt, reference, kind))
        elif previous.get("id") and all(previous.get(k) == reference.get(k) for k in ("id", "sha256", "bytes")):
            candidates = []
        else:
            candidates = [reported_snapshot(engine.store, engine.plan, attempt, reference, kind)]
        if not candidates:
            continue
        latest = candidates[-1]
        if previous.get("sha256") == latest["sha256"]:
            continue
        previous_commit = previous.get("commit", {})
        comparable = catalogue_pending and previous_commit.get("attempt") == attempt["number"]
        if comparable and latest["commit"]["step"] < previous_commit["step"]:
            continue
        # Catalogue entries can temporarily disappear. At the same step,
        # a later log sample can still establish progress by its timestamp;
        # a same-step completed-output snapshot cannot advance the group count.
        ambiguous_order = (comparable and latest["commit"]["step"] == previous_commit["step"]
                           and previous.get("id") not in {v["id"] for v in candidates})
        if ambiguous_order and kind == "artifacts":
            continue
        if kind == "artifacts":
            _validate_completed_snapshot(latest, engine.plan)
            if snapshot_identity_valid(previous, engine.plan, attempt["number"], "artifacts"):
                if latest["commit"]["step"] < previous_commit["step"]:
                    continue  # A stale listing/receipt must not rewind protected files.
                if not _completed_head_extends(previous, latest):
                    raise LifecycleError("completed artifact head is not cumulative")
        root = recover(engine.store, latest, engine.directory / field / latest["sha256"], previous=previous)
        if kind == "logs" and not terminal and engine.state["phase"] not in TERMINAL:
            engine._record_workload_execution(attempt, _verified_execution_record(latest, root, engine.plan, attempt),
                                              source="verified_logs")
        event = ("late_" if terminal else "") + ("logs_verified" if kind == "logs" else "completed_artifacts_verified")
        if not terminal and engine.state["phase"] not in TERMINAL and "missing_since" in attempt:
            attempt["last_progress_recovered_at"] = engine.clock()
        extra_event = None
        if kind == "logs":
            sample = read_host_memory(latest, root, attempt["number"], engine.clock(),
                                      engine.plan.get("poll_seconds", 5), attempt.get("host_memory"))
            if ambiguous_order and sample is None:
                continue  # No verified newer telemetry to order these equal-step logs.
            if sample is not None and not terminal and engine.state["phase"] not in TERMINAL:
                attempt["host_memory"] = sample
                alert, extra_event = memory_alert(sample, engine.state.get("host_memory_alert"))
                if alert is None:
                    engine.state.pop("host_memory_alert", None)
                else:
                    engine.state["host_memory_alert"] = alert
        # Persist the recovered snapshot, telemetry and warning transition together.
        engine.save(event, extra_event=extra_event,
                    **{field: {**latest, "local_directory": str(root)}})


def _queue_final_completed_reconciliation(engine, attempt):
    """Classify the locally verified terminal receipt without delaying cleanup."""
    if not engine.plan.get("artifact_groups"):
        return
    final = engine.state["final"]
    number = attempt["number"]
    evidence, reference = terminal_completed_receipt(final, engine.plan, number)
    current = engine.state.get("artifacts", {})
    current_valid = snapshot_identity_valid(current, engine.plan, number, "artifacts")
    if evidence == "reference":
        status = "verified" if current_valid and snapshot_matches_reference(current, reference) else "pending"
    elif evidence == "none":
        status = "invalid" if current_valid else "none"
    elif evidence == "unconfirmed":
        status = "pending"  # Legacy worker: try one best-effort catalogue recovery.
    else:
        status = evidence
    engine.state["completed_output_reconciliation"] = {
        "attempt": number, "final_sha256": final["sha256"], "state": status,
        "receipt_state": evidence,
    }


def _completed_reconciliation_pending(state):
    record = state.get("completed_output_reconciliation", {})
    final = state.get("final", {})
    attempts = state.get("attempts", [])
    return bool(attempts and final and record.get("state") == "pending"
                and record.get("attempt") == attempts[-1]["number"]
                and record.get("final_sha256") == final.get("sha256"))


def _recover_final_completed_outputs(engine, attempt):
    """After owned cleanup, reconcile the exact final-bound commit or legacy catalogue.

    No runtime access, allocation, upload or change to the terminal outcome.
    Retryable failures retain the pending marker, so reconnect can recover later.
    """
    if not _completed_reconciliation_pending(engine.state):
        return
    final = engine.state["final"]
    number = attempt["number"]
    receipt_state, reference = terminal_completed_receipt(final, engine.plan, number)
    record = {**engine.state["completed_output_reconciliation"], "receipt_state": receipt_state}
    current = engine.state.get("artifacts", {})
    # Real DriveStore supports request deadlines. Chunk caching allows a later
    # reconnect to continue recovering large snapshots after this read window.
    has_deadline = hasattr(engine.store, "deadline")
    prior_deadline = getattr(engine.store, "deadline", None)
    if has_deadline:
        end = time.time() + COMPLETED_RECONCILIATION_SECONDS
        engine.store.deadline = min(end, prior_deadline) if prior_deadline is not None else end
    try:
        if receipt_state == "reference":
            if (snapshot_identity_valid(current, engine.plan, number, "artifacts")
                    and snapshot_matches_reference(current, reference)):
                record["state"] = "verified"
            else:
                latest = reported_snapshot(engine.store, engine.plan, attempt, reference, "artifacts")
                if not snapshot_identity_valid(latest, engine.plan, number, "artifacts"):
                    raise LifecycleError("terminal completed-output commit integrity mismatch")
                _validate_completed_snapshot(latest, engine.plan)
                if (snapshot_identity_valid(current, engine.plan, number, "artifacts")
                        and not _completed_head_extends(current, latest)):
                    raise LifecycleError("terminal completed-output receipt conflicts with the verified cumulative head")
                root = recover(engine.store, latest, engine.directory / "artifacts" / latest["sha256"])
                engine.state["artifacts"] = {**latest, "local_directory": str(root)}
                record["state"] = "verified"
                record.pop("error_type", None)
                engine.save("late_completed_artifacts_verified",
                            completed_output_reconciliation=record)
                return
        elif receipt_state == "unconfirmed":
            # Older frozen workers did not bind their terminal completed head.
            # The catalogue may be incomplete; recover available copies but
            # never treat absence from that catalogue as conclusive loss.
            recover_progress(engine, attempt, force_catalog=True, terminal=True, kinds=("artifacts",))
            record["state"] = "unconfirmed"
        elif receipt_state == "none":
            record["state"] = ("invalid" if snapshot_identity_valid(current, engine.plan, number, "artifacts")
                               else "none")
        else:
            record["state"] = receipt_state
        record.pop("error_type", None)
        engine.save("completed_output_reconciliation_finished", completed_output_reconciliation=record)
    except Exception as exc:
        record.update(state="pending", error_type=type(exc).__name__)
        if record != engine.state.get("completed_output_reconciliation"):
            engine.save("completed_output_reconciliation_pending", completed_output_reconciliation=record)
    finally:
        if has_deadline:
            engine.store.deadline = prior_deadline


def recover_terminal_published(engine):
    """Read-only Drive recovery; retain terminal outcome and consumed attempt bounds."""
    if engine.state["phase"] not in TERMINAL or not engine.state.get("attempts"):
        return engine.state
    attempt = engine.state["attempts"][-1]
    if engine.state.get("final"):
        _recover_final_completed_outputs(engine, attempt)
        return engine.state
    recover_progress(engine, attempt, force_catalog=True, terminal=True)
    reference = engine.state.get("worker", {}).get("final_commit")
    finals = [f for f in snapshots(engine.store, engine.plan, "final") if f["commit"]["attempt"] == attempt["number"]]
    if reference and reference.get("id") not in {f["id"] for f in finals}:
        finals.append(reported_final(engine.store, engine.plan, attempt, reference))
    if finals:
        final = finals[-1]
        root = recover(engine.store, final, engine.directory / "artifacts" / final["sha256"])
        verify_final(root, engine.plan["job_id"])
        if engine.state.get("execution_diagnostics"):
            engine.state["execution_diagnostics"]["final_artifacts_recovered"] = True
        engine.state["final"] = {**final, "local_directory": str(root)}
        _queue_final_completed_reconciliation(engine, attempt)
        engine.save("late_final_artifacts_verified")
        _recover_final_completed_outputs(engine, attempt)
    return engine.state


def recover_terminal_final(directory, *, store=None, observer=None):
    """Recover late logs/completed outputs/final without constructing a provider."""
    directory = Path(directory)
    with run_lock(directory):
        state = json.loads((directory / "state.json").read_text())
        if (state["phase"] not in TERMINAL or not state.get("attempts")
                or (state.get("final") and not _completed_reconciliation_pending(state))):
            return state
        plan = json.loads((directory / "plan.json").read_text())
        token = lambda: get_token(plan["token_command"])
        store = store if store is not None else DriveStore(plan["parent"], plan["run_id"], lambda: token()["access_token"])
        engine = Supervisor(directory, None, store, token, observer=observer)
        return recover_terminal_published(engine)


class Supervisor:
    def __init__(self, directory, provider, store, token, *, clock=time.time, observer=None):
        self.directory = Path(directory)
        self.plan = json.loads((self.directory / "plan.json").read_text())
        self.state = json.loads((self.directory / "state.json").read_text())
        self.provider, self.store, self.token, self.clock = provider, store, token, clock
        self.observer = observer

    def save(self, event=None, *, event_details=None, extra_event=None, **fields):
        self.state.update(fields)
        events = [(event, event_details)]
        if extra_event is not None:
            events.append(extra_event)
        for name, details in events:
            if not name:
                continue
            row = {"sequence": len(self.state["events"]) + 1,
                   "time": self.clock(), "event": name,
                   "phase": self.state["phase"]}
            if details:
                row.update(details)
            self.state["events"].append(row)
        atomic(self.directory / "state.json", self.state)
        # Journal is the authority; regenerating this projection repairs a crash between writes.
        temporary = self.directory / "events.ndjson.tmp"
        temporary.write_bytes(b"".join(encoded(row) for row in self.state["events"]))
        os.replace(temporary, self.directory / "events.ndjson")
        if self.observer:
            # Verified logs reach the CLI before a later provider request can stall.
            self.observer(self.state)

    def _record_workload_execution(self, attempt, record, *, source):
        record = workload_execution_record(record, self.plan, attempt["number"])
        if record is None or record["at"] > self.clock() + 5:
            return
        if ("workload_timeout_seconds" in self.plan
                and record["execution"]["timeout_seconds"] != self.plan["workload_timeout_seconds"]):
            return
        previous = attempt.get("workload_execution", {})
        rank = {"owned_status": 0, "verified_logs": 1, "verified_final": 2}
        phase_rank = {"failure_observed": 0, "teardown_complete": 1}
        if previous:
            if record["execution"]["reason"] != previous["execution"]["reason"]:
                # The first failure is durable; inconsistent later evidence must
                # not silently rewrite it. A verified final is a separate check.
                return
            if phase_rank[record["phase"]] < phase_rank[previous["phase"]]:
                return
            if record["phase"] == previous["phase"]:
                if rank[source] < rank[previous["source"]] or record["at"] < previous["at"]:
                    return
                if record["execution"] == previous["execution"] and rank[source] <= rank[previous["source"]]:
                    return
        current = {**record, "source": source}
        attempt["workload_execution"] = current
        name = "workload_failure_observed" if not previous else "workload_execution_updated"
        self.save(name, event_details={"attempt": attempt["number"], "execution": record["execution"],
                                      "execution_phase": record["phase"], "source": source})

    def _execution_failure(self):
        attempts = self.state.get("attempts", [])
        return attempts[-1].get("workload_execution") if attempts else None

    def finish(self, outcome, reason=None):
        self.state.pop("pending_final", None)
        failure = self._execution_failure()
        if failure and outcome not in ("completed", "cancelled"):
            original = reason
            reason = failure["execution"]["reason"]
            outcome = "failed"
            self.state["execution_diagnostics"] = {**failure, "stop_trigger": original,
                "final_artifacts_recovered": bool(self.state.get("final"))}
        self.save("cleanup_requested", phase="cleanup", outcome=outcome, reason=reason)
        self.cleanup()

    def cleanup(self):
        for attempt in self.state["attempts"]:
            endpoint = attempt.get("endpoint")
            if not endpoint and not attempt.get("released"):
                # Allocation may have succeeded just before the supervisor died.
                endpoint = self.provider.reconcile(attempt["allocation_id"], self.plan["gpu"])
                if endpoint:
                    attempt["endpoint"] = endpoint
                    self.save("uncertain_allocation_reconciled")
                else:
                    attempt["released"] = True
            if endpoint and not attempt.get("released"):
                release = self.provider.release(endpoint)
                if (self.state.get("reason") in ("runtime_unresponsive", "runtime_status_unavailable")
                        or self.state.get("execution_diagnostics")):
                    # A monitoring failure is not proof of absence. Do not mark
                    # release complete without an exact allocation reconciliation.
                    if self.provider.reconcile(attempt["allocation_id"], self.plan["gpu"]) is not None:
                        raise LifecycleError("owned runtime absence is not confirmed after status failure")
                    if isinstance(release, dict):
                        attempt["release_evidence"] = release
                attempt["released"] = True
                self.save("owned_runtime_released")
        self.save("run_finished", phase=self.state["outcome"])

    def _authorization_due(self):
        return (self.plan.get("authorization_policy") == "renewable-v1"
                and self.state.get("drive_authorization", {}).get("expires_at", float("inf")) <= self.clock() + 120)

    def _runtime_status_failure(self, attempt, signal, *, error=None):
        """Record a bounded inability to observe the owned runtime, not VM death.

        Control-plane uncertainty alone remains subject to the existing wall
        and lease bounds. Repeated owned-status-path failures get a shorter
        monitoring bound; no replacement is initiated on this evidence.
        """
        now = self.clock()
        bounded = {"runtime_proxy_unavailable", "runtime_access_unavailable",
                   "kernel_channel_unavailable", "assignment_listing_inconsistent",
                   "assignment_unavailable", "assignment_absent"}
        if signal not in bounded | {"control_plane_unknown", "status_evidence_invalid",
                                    "worker_heartbeat_stale_with_delivery_failure"}:
            signal = "status_evidence_invalid"
        previous = attempt.get("runtime_status", {})
        new_episode = not previous
        changed = previous.get("signal") != signal
        episode = {"attempt": attempt["number"],
                   "first_seen_at": previous.get("first_seen_at", now),
                   "last_seen_at": now,
                   "observations": previous.get("observations", 0) + 1,
                   "signal": signal,
                   "signal_since": now if changed else previous["signal_since"],
                   "signal_observations": 1 if changed else previous["signal_observations"] + 1,
                   "grace_seconds": RUNTIME_STATUS_GRACE_SECONDS}
        # A preceding control-plane or invalid-evidence outage cannot spend
        # the grace for a newly observed owned-status-path failure.
        if signal in bounded:
            prior_bounded = previous.get("signal") in bounded
            episode["bounded_since"] = previous.get("bounded_since", now) if prior_bounded else now
            episode["bounded_observations"] = previous.get("bounded_observations", 0) + 1 if prior_bounded else 1
        if error is not None:
            from .lifecycle_kernel import sanitized_exception_class
            error_type = sanitized_exception_class(type(error).__name__)
            if error_type:
                episode["error_type"] = error_type
        attempt["runtime_status"] = episode
        attempt["progress_catalog_pending"] = True
        self.save("runtime_status_unavailable_observed" if new_episode or changed else None,
                  event_details=dict(episode), connectivity="unknown",
                  attention="owned runtime status unavailable (" + signal + ")")
        bounded_failure = (signal in bounded and episode["bounded_observations"] >= 2
                           and now - episode["bounded_since"] >= RUNTIME_STATUS_GRACE_SECONDS)
        # The first failed status request may have followed a fresh publication.
        # Reconcile at that boundary and once more before stopping; intermediate
        # ticks already use the durable catalogue mode in recover_progress().
        if (new_episode or bounded_failure or self._authorization_due()) and not self.state.get("drive_recovery_error"):
            try:
                recover_progress(self, attempt, force_catalog=True)
            except Exception as exc:
                self.save("drive_recovery_failed", drive_recovery_error=type(exc).__name__)
        if not bounded_failure and not self._authorization_due():
            return

        # Publication can race the last status request. Honor a verified final
        # if accessible; never promote an unverified reference to success.
        recovery_error = self.state.get("drive_recovery_error")
        if not recovery_error:
            try:
                if self._finish_visible_final(attempt):
                    return
            except Exception as exc:
                if self.state["phase"] != "monitoring":
                    raise
                recovery_error = type(exc).__name__
        now = self.clock()
        sample = attempt.get("host_memory")
        # A new, recent verified telemetry sample proves worker progress even
        # when the runtime proxy cannot be reached. It is not proof of proxy health.
        recent_progress = bool(sample and sample["observed_at"] > episode["first_seen_at"]
                               and -5 <= now - sample["observed_at"] <= RUNTIME_STATUS_GRACE_SECONDS)
        repeated_proxy_failure = (signal == "runtime_proxy_unavailable"
                                  and episode["signal_observations"] >= 2
                                  and now - episode["signal_since"] >= RUNTIME_STATUS_GRACE_SECONDS)
        reason = ("runtime_unresponsive" if repeated_proxy_failure and not recent_progress
                  else "runtime_status_unavailable")
        diagnostics = {**episode, "elapsed_seconds": max(0, now - episode["first_seen_at"]),
                       "stop_trigger": "authorization_margin" if self._authorization_due() else "status_grace",
                       "suspected_cause": "unknown",
                       "recent_verified_worker_progress": recent_progress,
                       "termination_cause": "unknown"}
        if sample:
            diagnostics["last_host_memory"] = {**sample,
                "age_seconds": max(0, now - sample["observed_at"])}
            if (reason == "runtime_unresponsive" and
                    -5 <= episode["first_seen_at"] - sample["observed_at"] <= RUNTIME_STATUS_GRACE_SECONDS
                    and "critical" in sample["conditions"].values()):
                diagnostics["suspected_cause"] = "host_memory_exhaustion"
        worker = self.state.get("worker", {})
        heartbeat = worker.get("heartbeat_at")
        if (worker.get("attempt") == attempt["number"] and type(heartbeat) in (int, float)
                and math.isfinite(heartbeat) and 0 < heartbeat <= now):
            diagnostics["last_worker_heartbeat"] = heartbeat
        auth = self.state.get("drive_authorization", {})
        if auth.get("attempt") in (None, attempt["number"]):
            diagnostics["drive_authorization_state"] = auth.get("state")
            delivery = auth.get("delivery", {})
            if isinstance(delivery, dict):
                diagnostics["authorization_delivery_stage"] = delivery.get("stage")
                diagnostics["authorization_delivery_state"] = delivery.get("state")
        if recovery_error:
            diagnostics["drive_recovery_error"] = recovery_error
        # Persist the terminal reason and cleanup intent in one journal write.
        self.state.pop("pending_final", None)
        failure = self._execution_failure()
        if failure:
            diagnostics["runtime_status_reason"] = reason
            self.state["execution_diagnostics"] = {**failure, "stop_trigger": reason,
                "final_artifacts_recovered": False}
            reason = failure["execution"]["reason"]
        self.save("runtime_status_monitoring_exhausted", event_details=diagnostics,
                  extra_event=("cleanup_requested", None), phase="cleanup",
                  outcome="failed", reason=reason, runtime_diagnostics=diagnostics,
                  last_failure={"cause": reason, "attempt": attempt["number"], "termination_cause": "unknown"})
        self.cleanup()

    def _runtime_status_restored(self, attempt):
        episode = attempt.pop("runtime_status", None)
        if episode:
            attempt["last_runtime_status_episode"] = episode
            self.save("runtime_status_restored", event_details={"attempt": attempt["number"],
                      "elapsed_seconds": max(0, self.clock() - episode["first_seen_at"])})

    def _recover_monitoring_progress(self, attempt):
        if self._finish_visible_final(attempt):
            return True
        checkpoints = snapshots(self.store, self.plan, "checkpoint")
        if checkpoints:
            checkpoint = checkpoints[-1]
            if self.state.get("checkpoint", {}).get("sha256") != checkpoint["sha256"]:
                recover(self.store, checkpoint, self.directory / "checkpoints" / checkpoint["sha256"])
                self.save("checkpoint_verified", checkpoint=checkpoint)
        recover_progress(self, attempt)
        return False

    def runtime_absent(self, attempt, *, booting=False):
        now = self.clock()
        attempt.setdefault("missing_since", now)
        attempt["missing_observations"] = attempt.get("missing_observations", 0) + 1
        self.save("bootstrap_runtime_absent" if booting else "runtime_absence_observed")
        try:
            endpoint = self.provider.reconcile(attempt["allocation_id"], self.plan["gpu"])
        except Exception as exc:
            if booting:
                raise
            self._runtime_status_failure(attempt, "control_plane_unknown", error=exc)
            return
        if endpoint is not None:
            if endpoint != attempt["endpoint"]:
                raise LifecycleError("allocation lookup returned an unexpected endpoint;no replacement allowed")
            # A present direct assignment can coexist with a stale list and worker
            # ref. Keep recovering Drive progress even while status access is lost.
            try:
                recover_progress(self, attempt, force_catalog=True)
            except DriveAccessUnavailable as exc:
                if booting:
                    raise
                self.save(drive_recovery_error=type(exc).__name__)
            attempt.pop("missing_since", None)
            attempt["missing_observations"] = 0
            self.save("assignment_listing_inconsistent")
            if not booting:
                self._runtime_status_failure(attempt, "assignment_listing_inconsistent")
            return
        before = tuple(self.state.get(k, {}).get("sha256") for k in ("logs", "artifacts"))
        try:
            recover_progress(self, attempt, force_catalog=True)
        except DriveAccessUnavailable as exc:
            if booting:
                raise
            self.save(drive_recovery_error=type(exc).__name__)
        after = tuple(self.state.get(k, {}).get("sha256") for k in ("logs", "artifacts"))
        if after != before:
            attempt["last_progress_recovered_at"] = now
        grace = self.plan.get("loss_grace_seconds", 90)
        if self.state.get("fault_pending") or self.state.get("fault_injected"):
            grace = 0  # Deliberate proof stop is already an owned release request.
        since = max(attempt["missing_since"], attempt.get("last_progress_recovered_at", 0))
        if attempt["missing_observations"] < 2 or now - since < grace:
            self.save("runtime_loss_grace", loss_diagnostics={"attempt": attempt["number"],
                "missing_since": attempt["missing_since"], "direct_assignment_absent": True,
                "grace_seconds": grace, "last_worker_heartbeat": self.state.get("worker", {}).get("heartbeat_at")})
            if not booting:
                self._runtime_status_failure(attempt, "assignment_absent")
            return
        # Never mark released solely from two list misses. Exact-owned release must
        # succeed (or return an authenticated404),then direct lookup must agree.
        release = self.provider.release(attempt["endpoint"])
        if self.provider.reconcile(attempt["allocation_id"], self.plan["gpu"]) is not None:
            raise LifecycleError("owned runtime absence is not confirmed after release")
        attempt["released"] = True
        if isinstance(release, dict):
            attempt["release_evidence"] = release
        if self.state.get("fault_pending"):
            self.save("proof_fault_confirmed", fault_injected=True, fault_pending=False)
        failure = {"cause": "runtime_lost", "attempt": attempt["number"], "confirmed_at": self.clock(),
                   "missing_since": attempt["missing_since"], "termination_cause": "unknown"}
        if attempt.get("host_memory"):
            sample = attempt["host_memory"]
            failure["last_host_memory"] = {**sample, "age_seconds": max(0, self.clock() - sample["observed_at"])}
        if attempt.get("workload_execution"):
            self.save("runtime_loss_confirmed", last_failure=failure)
            self.finish("failed", "runtime_lost")
            return
        self.save("runtime_loss_confirmed", phase="recovering", last_failure=failure)

    def _release_failed_worker(self, attempt):
        """Resume-safe release barrier: no replacement until exact-owned absence."""
        if not attempt.get("released"):
            endpoint = attempt["endpoint"]
            release = self.provider.release(endpoint)
            remaining = self.provider.reconcile(attempt["allocation_id"], self.plan["gpu"])
            if remaining is not None:
                if remaining != endpoint:
                    raise LifecycleError("allocation lookup returned an unexpected endpoint;no replacement allowed")
                raise LifecycleError("owned runtime absence is not confirmed after worker failure")
            attempt["released"] = True
            if isinstance(release, dict):
                attempt["release_evidence"] = release
        self.save("worker_failure_release_confirmed")
        if len(self.state["attempts"]) >= self.plan["max_attempts"]:
            self.finish("failed", "worker_failed_attempt_budget_exhausted")
        else:
            self.save("worker_failure_retry_ready", phase="recovering")

    def _worker_failed(self, attempt, observed, signal):
        if attempt.get("workload_execution"):
            self.finish("failed", signal)
            return
        from .lifecycle_kernel import sanitized_exception_class
        kernel = observed["kernel_execution"]
        facts = {"cause": "worker_failed", "attempt": attempt["number"],
                 "signal": signal, "observed_at": observed["observed_at"]}
        error_type = (sanitized_exception_class(kernel.get("worker_error_type"))
                      or sanitized_exception_class(kernel.get("reply_error_type")))
        if error_type:
            facts["error_type"] = error_type
        for key, value in (("finished_at", kernel.get("worker_finished_at")),
                           ("last_heartbeat", observed.get("heartbeat_at"))):
            if type(value) in (int, float) and 0 < value < 253402300800:
                facts[key] = value
        # Persist the failure and its exact owned attempt before releasing.
        # A crash or uncertain release resumes the same release barrier.
        self.state.pop("pending_final", None)
        self.save("worker_failed", event_details=facts,
                  phase="releasing_failed_worker", last_failure=facts)
        self._release_failed_worker(attempt)

    def _observe_worker_heartbeat(self, attempt, observed):
        """Journal stale/resumed heartbeats without terminating compute.

        This is a warning, not proof of worker death. A release requires
        independently verified terminal worker evidence or absent compute.
        """
        now = observed["observed_at"]
        heartbeat = observed.get("heartbeat_at")
        active = self.state.get("worker_stall")
        if active and active.get("attempt") != attempt["number"]:
            active = None
            self.state.pop("worker_stall", None)
        if observed.get("state") != "running":
            self.save()
            return
        # Missing, invalid or future-dated heartbeats are not evidence that a
        # worker has stalled. Keep any existing alert until freshness is known.
        if (type(heartbeat) not in (int, float) or not math.isfinite(heartbeat)
                or heartbeat <= 0 or heartbeat > now):
            self.save()
            return
        interval = self.plan.get("poll_seconds", 5)
        if (type(interval) not in (int, float) or not math.isfinite(interval)
                or interval <= 0):
            interval = 5
        threshold = max(120.0, 10.0 * interval)
        age = now - heartbeat
        if age > threshold:
            if active is None:
                facts = {"attempt": attempt["number"], "heartbeat_age": age,
                         "last_heartbeat": heartbeat, "observed_at": now,
                         "threshold_seconds": threshold}
                self.save("worker_stalled", event_details=facts,
                          worker_stall=facts)
            else:
                self.save()
        elif active is not None:
            self.state.pop("worker_stall", None)
            self.save("worker_stall_cleared", event_details={
                "attempt": attempt["number"], "heartbeat_age": age,
                "last_heartbeat": heartbeat, "observed_at": now})
        else:
            self.save()

    def _journal_kernel_execution_change(self, previous, attempt, observed):
        """Record only changes to bounded, known execution state fields."""
        if self.plan.get("execution_mode") != "kernel-v1":
            return
        fields = {
            "request_state": {"attached", "submitted", "submission_unknown",
                              "busy", "completed", "failed", "kernel_absent",
                              "receipt_missing"},
            "worker_execution_state": {"submitted", "running", "finished", "failed"},
            "execution_state": {"starting", "busy", "idle", "absent"},
        }

        def summary(value):
            if not isinstance(value, dict):
                return {}
            return {k: value[k] for k, allowed in fields.items()
                    if type(value.get(k)) is str and value[k] in allowed}

        current = summary(observed.get("kernel_execution"))
        if not current:
            return
        same_attempt = previous.get("attempt", attempt["number"]) == attempt["number"]
        earlier = summary(previous.get("kernel_execution")) if same_attempt else {}
        if earlier != current:
            self.save("kernel_execution_changed", event_details={
                "attempt": attempt["number"], "observed_at": observed["observed_at"],
                "kernel_execution": current})

    def _observe_kernel_absence(self, attempt, observed):
        """Require repeated exact-kernel absence before owned-runtime release."""
        now = observed["observed_at"]
        previous = self.state.get("kernel_absence")
        if previous is None or previous.get("attempt") != attempt["number"]:
            self.save("kernel_absent_observed", event_details={
                "attempt": attempt["number"], "observed_at": now},
                kernel_absence={"attempt": attempt["number"],
                                "first_seen_at": now, "observations": 1})
            return
        previous["observations"] += 1
        interval = self.plan.get("poll_seconds", 5)
        if type(interval) not in (int, float) or not math.isfinite(interval) or interval <= 0:
            interval = 5
        grace = max(30.0, 3.0 * interval)
        if previous["observations"] >= 2 and now - previous["first_seen_at"] >= grace:
            self.state.pop("kernel_absence", None)
            self._worker_failed(attempt, observed, "kernel_absent_confirmed")
        else:
            self.save()

    def new_attempt(self):
        if len(self.state["attempts"]) >= self.plan["max_attempts"]:
            cause = (self.state.get("last_failure") or {}).get("cause")
            reason = {"runtime_lost": "runtime_lost_attempt_budget_exhausted",
                      "worker_failed": "worker_failed_attempt_budget_exhausted"}.get(
                          cause, "attempt_budget_exhausted")
            self.finish("failed", reason)
            return
        checkpoint = self.state.get("checkpoint")
        if len(self.state["attempts"]) == 1 and self.state.get("fault_injected"):
            # The proof must resume the checkpoint verified before deliberate loss.
            # Later publications from the dying worker must not change that contract.
            checkpoint = self.state.get("proof_checkpoint", checkpoint)
        attempt = {"number": len(self.state["attempts"]) + 1,
                   "allocation_id": str(uuid.uuid4()), "created_at": self.clock(),
                   "deadline": self.state["deadline"], "resume": checkpoint}
        self.state["attempts"].append(attempt)
        self.state.pop("worker_stall", None)  # Alerts belong to one attempt.
        self.state.pop("host_memory_alert", None)
        self.state.pop("drive_recovery_error", None)
        self.state.pop("kernel_absence", None)
        self.state.pop("pending_final", None)
        self.save("allocation_intent", phase="allocating")

    def _finish_visible_final(self, attempt):
        """Verify the current attempt's final commit using the normal completion rules."""
        worker = self.state.get("worker", {})
        reference = worker.get("final_commit") if worker.get("attempt") == attempt["number"] else None
        finals = ([reported_final(self.store, self.plan, attempt, reference)] if reference
                  else snapshots(self.store, self.plan, "final"))
        finals = [f for f in finals if f["commit"]["attempt"] == attempt["number"]]
        if attempt["number"] == 1 and (self.state.get("fault_pending")
                                         or self.state.get("fault_injected")):
            # A late terminal commit cannot finish a proof whose restart is underway.
            finals = []
        if finals:
            final = finals[-1]
            root = recover(self.store, final, self.directory / "artifacts" / final["sha256"])
            result = verify_final(root, self.plan["job_id"])
            self.state["final"] = {**final, "local_directory": str(root)}
            _queue_final_completed_reconciliation(self, attempt)
            if result.get("terminal_state") != "success":
                record = _verified_execution_record(final, root, self.plan, attempt)
                # A final result may survive even when the live journal write
                # failed. Bind its validated failure facts to this verified final.
                if record is None:
                    record = {"schema": 1, "run_id": self.plan["run_id"], "job_id": self.plan["job_id"],
                              "attempt": attempt["number"], "phase": "teardown_complete",
                              "at": self.clock(), "execution": result.get("execution")}
                self._record_workload_execution(attempt, record, source="verified_final")
            elif attempt.get("workload_execution"):
                # Contradictory success cannot erase a durably observed failure.
                self.save("final_artifacts_verified")
                self.finish("failed", "execution_evidence_conflict")
                return True
            if (root / "hardware.json").is_file():
                hardware = json.loads(read_regular(root,"hardware.json",65536))
                if hardware.get("job_id") != self.plan["job_id"]:
                    raise LifecycleError("hardware report job identity mismatch")
                self.state["hardware"] = hardware
            self.state.pop("pending_final", None)
            self.save("final_artifacts_verified")
            if self.plan.get("private_inputs") and result["terminal_state"] == "success":
                from .lifecycle_io import verify_private_input_result
                try:
                    verify_private_input_result(self.plan["private_inputs"], result)
                except LifecycleError:
                    self.finish("failed", "private_input_evidence_invalid")
                    return True
            if self.plan["fault_after_checkpoint"] and result["terminal_state"] == "success":
                evidence = json.loads(read_regular(root, "attempt.json")) if (root / "attempt.json").exists() else {}
                resume = attempt.get("resume") or {}
                restored = evidence.get("restored_step", 0)
                if not (self.state.get("fault_injected") and attempt["number"] > 1
                        and final["commit"]["attempt"] == attempt["number"]
                        and evidence.get("attempt") == attempt["number"]
                        and evidence.get("resume_sha256") == resume.get("sha256")
                        and restored > 0 and restored == resume.get("commit", {}).get("step")
                        and final["commit"]["step"] > restored):
                    self.finish("failed", "recovery_proof_not_demonstrated")
                    return True
                self.save("recovery_proof_verified", restored_step=restored)
            self.finish("completed" if result["terminal_state"] == "success" else "failed",
                        result["terminal_state"])
            return True
        return False

    def _reconcile_finished_worker(self, attempt, observed):
        """A clean kernel receipt can be newer than the worker status and Drive list.

        Recheck after observing completion, then allow bounded, restart-safe
        reconciliation before releasing an owned runtime for a missing final.
        No successful outcome is inferred from a receipt alone.
        """
        if self._finish_visible_final(attempt):
            return
        now = self.clock()
        # Network reconciliation may itself have consumed the remaining budget.
        if self.state.get("deadline") is not None and now >= self.state["deadline"]:
            self.finish("budget_exhausted", "wall_budget_exhausted")
            return
        pending = self.state.get("pending_final")
        if pending is None or pending.get("attempt") != attempt["number"]:
            pending = {"attempt": attempt["number"], "first_seen_at": now,
                       "observations": 1, "grace_seconds": FINAL_RECONCILIATION_GRACE_SECONDS}
            self.save("final_reconciliation_pending", event_details=dict(pending), pending_final=pending)
            return
        pending["observations"] += 1
        if now - pending["first_seen_at"] < FINAL_RECONCILIATION_GRACE_SECONDS:
            self.save()
            return
        self.save("final_reconciliation_exhausted", event_details=dict(pending))
        self._worker_failed(attempt, observed, "finished_without_final")

    def tick(self):
        phase = self.state["phase"]
        if phase in TERMINAL:
            return
        if phase == "cleanup":
            self.cleanup()
            return
        if (self.directory / "cancel.request").exists():
            self.finish("cancelled")
            return
        if self.state.get("deadline") is not None and self.clock() >= self.state["deadline"]:
            self.finish("budget_exhausted", "wall_budget_exhausted")
            return
        if phase == "prepared":
            self.save("staging_started", phase="staging",
                      deadline=self.clock() + self.plan["max_seconds"])
        if self.state["phase"] == "staging":
            if self.plan.get("private_inputs"):
                from .private_inputs import stage_private_inputs
                try:
                    stage_private_inputs(self)
                except (LifecycleError, OSError, ValueError) as exc:
                    self.save("private_input_staging_failed", private_input_error=type(exc).__name__)
                    self.finish("budget_exhausted" if self.clock() >= self.state["deadline"] else "failed",
                                "private_input_staging_failed")
                    return
            if self.plan.get("private_inputs") and self.clock() >= self.state["deadline"]:
                self.finish("budget_exhausted", "wall_budget_exhausted")
                return
            paths = verified_inputs(self.directory, self.plan["files"])
            if self.plan.get("input_transport") == "drive_chunks":
                self.state["input_commit"] = publish_files(self.store, self.plan, "input", paths)
            else:
                inputs = {name: path.read_bytes() for name, path in paths.items()}
                self.state["input_commit"] = publish(self.store, self.plan, "input", inputs)
            self.save("inputs_verified_on_drive")
            if self.plan.get("private_inputs") and self.clock() >= self.state["deadline"]:
                self.finish("budget_exhausted", "wall_budget_exhausted")
                return
            self.new_attempt()
            return
        attempt = self.state["attempts"][-1]
        if phase == "releasing_failed_worker":
            self._release_failed_worker(attempt)
            return
        if phase == "allocating":
            now = self.clock()
            if now >= attempt["created_at"] + ALLOCATION_WAIT_SECONDS:
                self.finish("failed", "allocation_timeout")
                return
            if now < attempt.get("allocation_retry_at", 0):
                return
            try:
                endpoint = self.provider.allocate(attempt["allocation_id"], self.plan["gpu"])
            except AllocationUnavailable as exc:
                now = self.clock()
                attempt["allocation_error"] = str(exc)
                attempt["allocation_retry_at"] = now + ALLOCATION_RETRY_SECONDS
                remaining = max(0, min(attempt["created_at"] + ALLOCATION_WAIT_SECONDS,
                                       self.state["deadline"]) - now)
                self.save("allocation_waiting", event_details={"detail": str(exc),
                          "remaining_seconds": int(remaining)})
                return
            if endpoint in [a.get("endpoint") for a in self.state["attempts"][:-1]]:
                self.finish("failed", "provider_reused_previous_runtime")
                return
            attempt["endpoint"] = endpoint
            attempt["allocated_at"] = self.clock()
            self.save("runtime_allocated", phase="booting")
            return
        if phase == "booting":
            if self.provider.lookup(attempt["endpoint"]) is None:
                self.runtime_absent(attempt, booting=True)
                return
            attempt.pop("missing_since", None)
            attempt["missing_observations"] = 0
            boot_attempt = dict(attempt)
            if self.plan.get("input_transport") == "drive_chunks":
                boot_attempt["input_snapshot"] = self.state["input_commit"]
            if self.plan.get("private_inputs"):
                from .lifecycle_io import private_input_receipts
                boot_attempt["private_input_receipts"] = private_input_receipts(
                    self.plan["private_inputs"], self.state.get("private_input_receipts"))
            access = self.token()
            self.provider.boot(attempt["endpoint"], self.plan, boot_attempt, access)
            if self.plan.get("authorization_policy") == "renewable-v1":
                self.state["drive_authorization"] = {"state": "bootstrapped", "attempt": attempt["number"],
                                                      "expires_at": access["expires_at"]}
            attempt["bootstrapped_at"] = self.clock()
            self.save("runtime_bootstrapped", phase="monitoring")
            return
        if phase == "recovering":
            self.new_attempt()
            return
        if phase != "monitoring":
            raise LifecycleError("unknown supervisor phase")

        # Drive access and owned-runtime status are independent observations.
        # Do not let a failed host credential lookup hide a runtime outage, or
        # let an inaccessible final artifact become a successful result.
        self.state.pop("drive_recovery_error", None)
        try:
            if self._recover_monitoring_progress(attempt):
                return
        except DriveAccessUnavailable as exc:
            if self.state["phase"] != "monitoring":
                raise
            self.save(drive_recovery_error=type(exc).__name__)
        except Exception as exc:
            if self.state["phase"] != "monitoring" or not self._authorization_due():
                raise
            # At the safety margin we must stop even if integrity verification
            # itself failed. Preserve the failed check, never assert recovery.
            self.save("drive_recovery_failed", drive_recovery_error=type(exc).__name__)
        endpoint = attempt["endpoint"]
        try:
            present = self.provider.lookup(endpoint)
        except Exception as exc:
            self._runtime_status_failure(attempt, "control_plane_unknown", error=exc)
            return
        if present is None:
            self.runtime_absent(attempt)
            return
        attempt.pop("missing_since", None)
        attempt["missing_observations"] = 0
        if (self.plan["fault_after_checkpoint"] and not self.state.get("fault_injected")
                and self.state.get("checkpoint") and attempt["number"] == 1
                and not self._authorization_due()):
            # Durable intent makes a timed-out stop retry safe; only this exact owned endpoint.
            self.save("proof_fault_requested", fault_pending=True,
                      proof_checkpoint=self.state.get("proof_checkpoint") or self.state["checkpoint"])
            self.provider.release(endpoint)
            self.save("proof_fault_injected", fault_injected=True, fault_pending=False)
            return
        # Obtain a legacy token outside the observation try block: a host
        # authorization failure is not a runtime-status failure.
        access = None if self.plan.get("authorization_policy") == "renewable-v1" else self.token()
        try:
            observed = self.provider.observe(endpoint, self.plan, attempt, access)
        except RuntimeStatusUnavailable as exc:
            self._runtime_status_failure(attempt, exc.signal, error=exc)
            return
        except Exception as exc:
            self._runtime_status_failure(attempt, "status_evidence_invalid", error=exc)
            return
        if (not isinstance(observed, dict) or
                observed.get("state") not in ("starting", "preparing", "running", "completed", "failed", "persistence_failed")
                or ("attempt" in observed and (type(observed["attempt"]) is not int
                    or observed["attempt"] != attempt["number"]))):
            self._runtime_status_failure(attempt, "status_evidence_invalid")
            return
        self._runtime_status_restored(attempt)
        if attempt.get("progress_catalog_pending"):
            # A readable but stale status file is not enough to revert to
            # exact-receipt mode. Require the observed receipts to agree with
            # the latest verified current-attempt catalogue heads.
            def caught_up(kind):
                head = self.state.get(kind, {})
                reference = observed.get(kind + "_commit")
                if head.get("commit", {}).get("attempt") != attempt["number"]:
                    return not reference
                return isinstance(reference, dict) and all(
                    reference.get(key) == head.get(key) for key in ("id", "sha256", "bytes"))
            if all(caught_up(kind) for kind in ("logs", "artifacts")):
                attempt.pop("progress_catalog_pending", None)
        previous_worker = self.state.get("worker", {})
        # A malformed provider/worker timestamp must never poison the strict
        # JSON journal. Absence of a valid heartbeat is not proof of death.
        heartbeat = observed.get("heartbeat_at")
        if (type(heartbeat) not in (int, float) or not math.isfinite(heartbeat)
                or heartbeat <= 0):
            observed.pop("heartbeat_at", None)
        observed["observed_at"] = self.clock()
        observed = dict(observed)
        execution_record = workload_execution_record(observed.pop("workload_execution", None),
                                                     self.plan, attempt["number"])
        self.state["worker"] = observed
        self._record_workload_execution(attempt, execution_record, source="owned_status")
        self._journal_kernel_execution_change(previous_worker, attempt, observed)
        if observed.get("hardware"):
            self.state["hardware"] = observed["hardware"]
        if self.plan.get("authorization_policy") == "renewable-v1":
            self.state["drive_authorization"] = authorization_health(self.state, now=self.clock())
        failure_signal = _kernel_worker_failure_signal(observed, self.plan)
        if observed.get("final_commit"):
            # A list request above can race publication. Persist the exact ref first;
            # the next tick recovers it even if Drive search has not indexed it yet.
            self.save("terminal_commit_reported")
            if self._authorization_due():
                try:
                    if self._finish_visible_final(attempt):
                        return
                except Exception as exc:
                    if self.state["phase"] != "monitoring":
                        raise
                    self.save("drive_recovery_failed", drive_recovery_error=type(exc).__name__)
                self.finish("failed", "drive_authorization_expiring")
        elif (failure_signal == "finished_without_final"
                and observed.get("state") not in {"failed", "persistence_failed"}):
            if self._authorization_due():
                try:
                    if self._finish_visible_final(attempt):
                        return
                except Exception as exc:
                    if self.state["phase"] != "monitoring":
                        raise
                    self.save("drive_recovery_failed", drive_recovery_error=type(exc).__name__)
                self.finish("failed", "drive_authorization_expiring")
            else:
                self._reconcile_finished_worker(attempt, observed)
        elif attempt.get("workload_execution") and (failure_signal is not None or observed.get("state") in {"failed", "persistence_failed"}):
            if self._authorization_due():
                self.finish("failed", "drive_authorization_expiring")
            else:
                self._reconcile_finished_worker(attempt, observed)
        elif failure_signal is not None:
            self._worker_failed(attempt, observed, failure_signal)
        elif observed.get("state") in {"failed", "persistence_failed"}:
            self.finish("failed", "runtime_" + observed["state"])
        elif self._authorization_due():
            # A readable status file is not necessarily a live worker. A
            # stale heartbeat plus failed token delivery is ambiguous rather
            # than evidence that the credential itself was revoked.
            self._observe_worker_heartbeat(attempt, observed)
            delivery = self.state.get("drive_authorization", {}).get("delivery", {})
            stall = self.state.get("worker_stall", {})
            if (stall.get("attempt") == attempt["number"] and delivery.get("stage") == "delivery"
                    and delivery.get("state") == "retrying"
                    and observed.get("reason") not in ("drive_authorization_expiring", "drive_authorization_unavailable")):
                self._runtime_status_failure(attempt, "worker_heartbeat_stale_with_delivery_failure")
            else:
                self.finish("failed", "drive_authorization_expiring")
        elif (observed.get("state") == "starting"
              and self.clock() - attempt.get("bootstrapped_at", attempt["allocated_at"]) > 180):
            self.finish("failed", "worker_start_timeout")
        elif (isinstance(observed.get("kernel_execution"), dict)
              and observed["kernel_execution"].get("request_state") == "kernel_absent"):
            self._observe_kernel_absence(attempt, observed)
        else:
            if self.state.pop("kernel_absence", None) is not None:
                self.save("kernel_absence_cleared", event_details={
                    "attempt": attempt["number"], "observed_at": observed["observed_at"]})
            self._observe_worker_heartbeat(attempt, observed)
        if self.state["phase"] == "monitoring" and self.state.get("drive_recovery_error"):
            self.save("attention_required", connectivity="unknown",
                      attention="Drive recovery unavailable; owned runtime status responded")

    def advance(self):
        try:
            self.tick()
            monitoring_unavailable = (self.state["phase"] == "monitoring" and
                (self.state["attempts"][-1].get("runtime_status") or self.state.get("drive_recovery_error")))
            if not monitoring_unavailable and self.state.pop("connectivity", None):
                self.state.pop("attention", None)
                self.save("connection_restored")
        except AllocationRejected as exc:
            try:
                self.finish("failed", str(exc))
            except Exception as cleanup_error:
                self.save("attention_required", connectivity="unknown",
                          attention="cleanup pending: " + type(cleanup_error).__name__)
        except LifecycleError as exc:
            # Integrity/configuration/auth errors are actionable, but never silently release
            # an owned runtime based only on inability to communicate with it.
            self.save("attention_required", connectivity="unknown", attention=str(exc))
        except Exception as exc:
            if self.state.get("connectivity") != "unknown":
                self.save("connection_unknown", connectivity="unknown", attention=type(exc).__name__)


def prepare(args):
    from .compiler import compile_invocation
    from .invocation import load_job_invocation
    invocation = load_job_invocation(args.job, getattr(args, "job_args", ()))
    spec = invocation.spec
    backend = getattr(args, "provider_backend", "legacy")
    high_mem = getattr(args, "high_mem", False)
    if backend not in ("legacy", "rest") or type(high_mem) is not bool:
        raise LifecycleError("invalid provider backend or high-memory setting")
    if spec.runtime.version != "latest" and backend != "rest":
        raise LifecycleError("Colab CLI adapter supports runtime.version=latest only; dated selection is unavailable on this path (beta REST requires separate allowlisted access)")
    if spec.managed_recovery is None or spec.durable_checkpoints is not None:
        raise LifecycleError("lifecycle requires managed_recovery and cannot mix the older checkpoint publisher")
    if (spec.resources.accelerator == "cpu") != (args.gpu == "NONE"):
        raise LifecycleError("GPU selection conflicts with JobSpec resources")
    if (type(args.max_attempts) is not int or type(args.max_seconds) is not int
            or not 1 <= args.max_attempts <= 3 or not 60 <= args.max_seconds <= MAX_SECONDS):
        raise LifecycleError("execution limits: 1-3 attempts and 60-86400 total seconds")
    command = json.loads(Path(args.token_command).read_text())
    if not isinstance(command, list) or not command or not all(isinstance(v, str) for v in command):
        raise LifecycleError("token command must be a JSON argv array without credentials")
    directory = Path(args.run_dir).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    compile_options = {"managed_private_inputs": True} if spec.private_inputs else {}
    compiled = compile_invocation(invocation, directory / "notebook.ipynb", **compile_options)
    for name in ("lifecycle_worker.py", "lifecycle_io.py"):
        (directory / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    files = {name: digest(read_regular(directory, name, INPUT_BYTES)) for name in
             ("notebook.ipynb", "lifecycle_worker.py", "lifecycle_io.py")}
    input_size = sum((directory / name).stat().st_size for name in files)
    verified_inputs(directory, files)
    plan = {"schema": 1, "run_id": uuid.uuid4().hex, "job_id": compiled.job_id,
            "directory": str(directory), "parent": args.drive_parent, "gpu": args.gpu,
            "max_attempts": args.max_attempts, "max_seconds": args.max_seconds,
            "workload_timeout_seconds": spec.run.timeout_seconds,
            "finalization_reserve_seconds": min(60, args.max_seconds // 2),
            "provider_backend": backend, "runtime_version": spec.runtime.version, "high_mem": high_mem,
            "authorization_policy": "renewable-v1",
            "fault_after_checkpoint": args.fault_after_checkpoint, "token_command": command,
            "checkpoint_pattern": spec.managed_recovery.checkpoint_pattern,
            "log_patterns": list(spec.managed_recovery.log_patterns), "files": files,
            "loss_grace_seconds": 90, "hardware_policy": "gpu-model-v1"}
    if backend == "legacy":
        plan["execution_mode"] = "kernel-v1"
    if spec.environments:
        manifest = json.loads(compiled.artifact.bundle.canonical_manifest_bytes)
        for key in ("environments", "steps", "environment_manager"):
            plan[key] = manifest[key]
    if spec.private_inputs:
        from .private_inputs import plan_sources
        from .lifecycle_io import private_input_disk_requirements
        manifest = json.loads(compiled.artifact.bundle.canonical_manifest_bytes)
        private_input_disk_requirements(manifest)
        plan["private_inputs"] = manifest["private_inputs"]
        plan["private_input_sources"] = plan_sources(spec)
    # Freeze the declared patterns even without completed groups, so failure
    # inventories can be checked against the approved job on the host.
    plan["artifact_output_rules"] = [{"pattern": o.pattern, "maximum_bytes": o.maximum_bytes} for o in spec.outputs]
    if spec.managed_recovery.artifact_groups:
        plan["artifact_groups"] = [g.mapping() for g in spec.managed_recovery.artifact_groups]
    if input_size > 32 * 1024 * 1024:
        plan["input_transport"] = "drive_chunks"
    DriveStore(plan["parent"], plan["run_id"], lambda: "")  # Local validation only.
    atomic(directory / "plan.json", plan)
    atomic(directory / "state.json", {"phase": "prepared", "attempts": [], "events": []})
    return {"state": "prepared", "run_dir": str(directory), "approval_sha256": digest(encoded(plan)),
            "job_id": compiled.job_id, "limits": {"attempts": args.max_attempts, "seconds": args.max_seconds}}


def supervise(directory, approve, observer=None, *, preflight_only=False, validator=None, allow_active_assignments=()):
    from .lifecycle_provider import provider_for_plan
    from .lifecycle_auth import TokenLease, RenewalPump
    from .preflight import run_preflight
    directory = Path(directory).resolve()
    with run_lock(directory):
        try:
            state = json.loads((directory / "state.json").read_text())
        except (OSError, ValueError):
            # Preserve an unreadable journal rather than resetting it.
            return run_preflight(directory, approve, close_provider=True)[0]
        provider = None
        if state["phase"] == "prepared" or preflight_only:
            report, provider, token = run_preflight(directory, approve, validator=validator,
                allow_active_assignments=allow_active_assignments, observer=observer, close_provider=preflight_only)
            if preflight_only:
                return report
        plan = json.loads((directory / "plan.json").read_text())
        if digest(encoded(plan)) != approve or str(directory) != plan["directory"]:
            raise LifecycleError("approval or run directory differs from prepared plan")
        renewable = plan.get("authorization_policy") == "renewable-v1"
        if state["phase"] in TERMINAL:
            return state
        if provider is None:
            if validator:
                validator(plan)
            token = TokenLease(lambda: get_token(plan["token_command"])) if renewable else lambda: get_token(plan["token_command"])
            provider = provider_for_plan(plan)
        engine = None
        try:
            store = DriveStore(plan["parent"], plan["run_id"], lambda: token()["access_token"])
            engine = Supervisor(directory, provider, store, token, observer=observer)
            if observer:
                observer(engine.state)
            context = RenewalPump(engine, provider, token) if renewable else contextlib.nullcontext()
            with context as renewal:
                while engine.state["phase"] not in TERMINAL:
                    if renewal:
                        engine.state["drive_authorization"] = authorization_health(engine.state, renewal.health)
                        engine.save()
                    engine.advance()
                    if engine.state["phase"] not in TERMINAL:
                        time.sleep(5)
            if (_completed_reconciliation_pending(engine.state)
                    or (not engine.state.get("final") and time.time() < engine.state.get("deadline", 0))):
                try:
                    recover_terminal_published(engine)
                except Exception as exc:
                    engine.save("late_recovery_pending", recovery_attention=type(exc).__name__)
            return engine.state
        finally:
            try:
                provider.close()
            except Exception:
                if engine is not None:
                    engine.save("kernel_connection_cleanup_pending", connection_cleanup="client_close_failed")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="colabcola lifecycle")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("login")
    commands.add_parser("doctor")
    commands.add_parser("drive-token", help=argparse.SUPPRESS)
    p = commands.add_parser("prepare")
    p.add_argument("job")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--drive-parent", required=True)
    p.add_argument("--token-command", required=True)
    p.add_argument("--gpu", choices=("NONE", "T4", "L4", "A100", "H100", "G4"), default="T4")
    p.add_argument("--provider-backend", choices=("legacy", "rest"), default="legacy")
    p.add_argument("--high-mem", action="store_true")
    p.add_argument("--max-attempts", type=int, default=2)
    p.add_argument("--max-seconds", type=int, default=900)
    p.add_argument("--fault-after-checkpoint", action="store_true")
    for name in ("start", "supervise"):
        p = commands.add_parser(name)
        p.add_argument("run_dir")
        p.add_argument("--approve", required=True)
        p.add_argument("--allow-active-assignment", action="append", default=[])
        if name == "supervise":
            p.add_argument("--preflight-only", action="store_true")
    for name in ("status", "logs", "cancel"):
        commands.add_parser(name).add_argument("run_dir")
    args = parser.parse_args(argv)
    try:
        if args.command == "login":
            from .lifecycle_provider import login
            login()
            return 0
        if args.command == "drive-token":
            from .google_drive import _desktop_credentials, load_google_drive_settings
            credential = _desktop_credentials(load_google_drive_settings(), force_authorize=False, interactive=False, minimum_lifetime_seconds=1860)
            expiry = credential.expiry.replace(tzinfo=timezone.utc).timestamp()
            print(json.dumps({"access_token": credential.token, "expires_at": expiry}))
            return 0
        if args.command == "doctor":
            from .lifecycle_provider import dependency_report
            result = {**dependency_report(), "platform": sys.platform,
                      "host_supported": sys.platform.startswith("linux") or sys.platform == "win32",
                      "runtime_selection": "legacy (primary Colab CLI): latest; rest: deferred beta, requires allowlist",
                      "primary_provider_backend": "legacy", "live_provider_verified": False,
                      "credentials_checked": False, "network_accessed": False}
        elif args.command == "prepare":
            result = prepare(args)
        elif args.command == "start":
            root = Path(args.run_dir).resolve()
            plan = json.loads((root / "plan.json").read_text())
            if digest(encoded(plan)) != args.approve:
                raise LifecycleError("approval does not match prepared plan")
            kwargs = {"start_new_session": True} if os.name != "nt" else {
                "creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
            with (root / "supervisor.log").open("ab") as log:
                process = subprocess.Popen([sys.executable, "-m", "colabcola", "lifecycle", "supervise",
                                            str(root), "--approve", args.approve,
                                            *[v for endpoint in args.allow_active_assignment for v in ("--allow-active-assignment", endpoint)]],
                                           stdin=subprocess.DEVNULL, stdout=log, stderr=log, **kwargs)
            result = {"state": "supervisor_spawned", "pid": process.pid, "run_dir": str(root)}
        elif args.command == "supervise":
            result = supervise(args.run_dir, args.approve, preflight_only=args.preflight_only,
                               allow_active_assignments=args.allow_active_assignment)
        elif args.command == "cancel":
            root = Path(args.run_dir)
            atomic(root / "cancel.request", {"at": time.time()})
            result = {"state": "cancellation_requested", "note": "supervisor must be running to release owned compute"}
        else:
            state = json.loads((Path(args.run_dir) / "state.json").read_text())
            if args.command == "logs":
                for event in state["events"]:
                    print(json.dumps(event, sort_keys=True))
                return 0
            result = state
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except Exception as exc:
        # Credential-bearing provider errors must never leak request representations.
        message = str(exc) if isinstance(exc, LifecycleError) else type(exc).__name__
        print(json.dumps({"state": "blocked", "reason": message}), file=sys.stderr)
        return 2
