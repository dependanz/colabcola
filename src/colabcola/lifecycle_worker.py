"""Runtime worker: managed execution, checkpoint/log commits and final Drive publication."""
from __future__ import annotations
import contextlib
import json
import math
import shutil
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import threading

try:
    from .lifecycle_io import DriveStore, LifecycleError, atomic, digest, encoded, publish, read_regular, recover, publish_files, safe_file, verified_inputs, INPUT_BYTES, EnvironmentCacheStorage, NativeWheelCacheStorage, PrivateAssetStorage, private_input_receipts, private_input_disk_requirements, workload_execution_record, WORKLOAD_EXECUTION_MEMBER
except ImportError:
    from lifecycle_io import DriveStore, LifecycleError, atomic, digest, encoded, publish, read_regular, recover, publish_files, safe_file, verified_inputs, INPUT_BYTES, EnvironmentCacheStorage, NativeWheelCacheStorage, PrivateAssetStorage, private_input_receipts, private_input_disk_requirements, workload_execution_record, WORKLOAD_EXECUTION_MEMBER


class AuthorizationEvidence:
    """Public counters from successful Drive operations; token values stay in memory."""
    def __init__(self, clock=time.time):
        self.clock = clock
        self.initial_token = None
        self.last_token = None
        self.value = {"schema": 1, "token_changes": 0, "verified_publications": 0}

    def used(self, token):
        if self.initial_token is None:
            self.initial_token = token["access_token"]
            self.value["initial_expires_at"] = token["expires_at"]
        elif self.last_token != token["access_token"]:
            self.value["token_changes"] += 1
        self.last_token = token["access_token"]
        self.value["latest_expires_at"] = token["expires_at"]

    def published(self, root, kind):
        # publish/put return only after the commit's authenticated readback succeeded.
        now = self.clock()
        self.value["verified_publications"] += 1
        self.value["last_verified_publication"] = {"kind": kind, "at": now}
        if self.last_token != self.initial_token and self.initial_token is not None:
            self.value.setdefault("first_verified_rotated_publication_at", now)
            if now >= self.value["initial_expires_at"] + 120:
                self.value.setdefault("verified_after_initial_expiry_at", now)
        atomic(root / "authorization.json", self.value)


_TOKEN_LOCK = threading.Lock()


def current_token(root, now=None):
    """Validate a pending upload and atomically adopt it outside the busy kernel."""
    now = time.time() if now is None else now
    with _TOKEN_LOCK:
        value = json.loads((root / "drive-token.json").read_text())
        try:
            candidate = json.loads((root / "drive-token.next.json").read_text())
            if (set(candidate) == {"access_token", "expires_at"}
                    and isinstance(candidate["access_token"], str) and candidate["access_token"]
                    and type(candidate["expires_at"]) in (int, float)
                    and math.isfinite(candidate["expires_at"])
                    and candidate["expires_at"] > max(now + 120, value["expires_at"])):
                atomic(root / "drive-token.json", candidate)
                value = candidate
            # Leave pending in place:never unlink a newer concurrent server upload.
        except (OSError, ValueError, TypeError, KeyError):
            pass  # Partial/invalid uploads cannot replace the current lease.
        return value


def token_reader(root, evidence=None):
    def read():
        value = current_token(root)
        if value["expires_at"] <= time.time() + 30:
            raise LifecycleError("runtime Drive authorization expired")
        if evidence is not None:
            evidence.used(value)
        return value["access_token"]
    return read



def stop_reason(config, root, now):
    if now >= config['deadline']:
        return 'wall_budget_exhausted'
    if config.get('authorization_policy') == 'renewable-v1':
        try:
            token = current_token(root, now)
            expiry = token['expires_at']
            if (type(expiry) not in (int, float) or not math.isfinite(expiry)
                    or not expiry > now + 120):
                return 'drive_authorization_expiring'
            if not isinstance(token.get('access_token'), str) or not token['access_token']:
                return 'drive_authorization_unavailable'
        except (OSError, ValueError, KeyError, TypeError):
            return 'drive_authorization_unavailable'
    return None


def _session_member(pid):
    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        return int(fields[2]), int(fields[3]), int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def _signal_execution_session(process, managed=False):
    """Stop the owned executor and its same-session groups, not unrelated sessions."""
    if not managed:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return
    # The executor was created with setsid. Only scan while its original leader
    # is still unreaped; verify session identity and use pidfds, not naked PIDs.
    if process.poll() is not None:
        return
    leader = _session_member(process.pid)
    if not leader or leader[:2] != (process.pid, process.pid):
        raise LifecycleError("owned execution session identity unavailable")
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        # Fail closed to the original exact group on older Linux hosts.
        os.killpg(process.pid, signal.SIGKILL)
        raise LifecycleError("same-session cleanup requires Linux pidfds")
    handles = {}
    try:
        # Stop the verified leader first, then inspect its session.
        fd = os.pidfd_open(process.pid)
        if _session_member(process.pid) != leader:
            os.close(fd)
            raise LifecycleError("execution session leader identity changed")
        handles[process.pid] = fd
        signal.pidfd_send_signal(fd, signal.SIGSTOP)
        # Freeze the executor and then its known descendants. Repeat the scan
        # to catch children created before the stop. This is not a sandbox
        # for workloads that deliberately create detached sessions.
        for _ in range(3):
            for entry in Path("/proc").iterdir():
                if not entry.name.isdigit():
                    continue
                pid = int(entry.name)
                if pid in handles:
                    continue
                before = _session_member(pid)
                if not before or before[1] != process.pid or before[2] < leader[2]:
                    continue
                try:
                    fd = os.pidfd_open(pid)
                except ProcessLookupError:
                    continue
                if _session_member(pid) != before:
                    os.close(fd)
                    continue
                handles[pid] = fd
                try:
                    signal.pidfd_send_signal(fd, signal.SIGSTOP)
                except ProcessLookupError:
                    pass
            if _session_member(process.pid) != leader:
                break
        for pid in sorted(handles, key=lambda p: p == process.pid):
            try:
                signal.pidfd_send_signal(handles[pid], signal.SIGKILL)
            except ProcessLookupError:
                pass
    finally:
        # On a partial scan error, do not leave stopped processes behind.
        for fd in handles.values():
            try:
                signal.pidfd_send_signal(fd, signal.SIGKILL)
            except OSError:
                pass
            finally:
                os.close(fd)
        if process.poll() is None and _session_member(process.pid) == leader:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


class ExecutionWatchdog:
    """Independent of potentially blocked Drive publication in the worker loop."""
    def __init__(self, config, root, process):
        self.config, self.root, self.process = config, root, process
        self.stopped = threading.Event()
        self.reason = None
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stopped.wait(1):
            reason = stop_reason(self.config, self.root, time.time())
            if reason and self.process.poll() is None:
                self.reason = reason
                facts = {'reason': reason, 'at': time.time()}
                try:
                    atomic(self.root / 'watchdog.json', facts)
                except Exception:
                    pass  # Journal failure must not prevent termination.
                try:
                    _signal_execution_session(self.process, bool(self.config.get("finalization_reserve_seconds")))
                except Exception as exc:
                    atomic(self.root / 'watchdog.json', {**facts, "cleanup_error": type(exc).__name__})
                return

    def start(self):
        self.thread.start()

    def stop(self):
        self.stopped.set()
        self.thread.join(timeout=2)

def checkpoint_members(job_root, pattern):
    candidates = []
    for manifest in Path(job_root).glob(pattern):
        raw = read_regular(job_root, manifest.relative_to(job_root).as_posix(), 1024 * 1024)
        value = json.loads(raw)
        if (value.get("schema") not in (1, 2) or type(value.get("step")) is not int
                or value["step"] < 0 or not value.get("file")
                or Path(value["file"]).name != value["file"]
                or "/" in value["file"] or "\\\\" in value["file"]):
            raise LifecycleError("invalid workload checkpoint manifest")
        candidates.append((value["step"], manifest, value, raw))
    if not candidates:
        return []
    step, manifest, value, raw = max(candidates, key=lambda row: row[0])
    state_relative = (manifest.parent / value["file"]).relative_to(job_root).as_posix()
    state = read_regular(job_root, state_relative)
    if len(state) != value["bytes"] or digest(state) != value["sha256"]:
        raise LifecycleError("workload checkpoint integrity mismatch")
    if value["schema"] == 1:
        return [(step, {manifest.name: raw, value["file"]: state})]
    members = {manifest.name: manifest, value["file"]: safe_file(job_root, state_relative)}
    artifacts = value.get("artifacts", {})
    if not isinstance(artifacts, dict) or len(artifacts) > 4000:
        raise LifecycleError("invalid checkpoint artifact catalog")
    for name, record in artifacts.items():
        path = safe_file(manifest.parent, name)
        import hashlib
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != record["bytes"] or sha != record["sha256"]:
            raise LifecycleError("checkpoint artifact mismatch")
        if name in members:
            raise LifecycleError("checkpoint member collision")
        members[name] = path
    return [(step, members)]


def restore_private_inputs(config, manifest, job_root, storage, report=None):
    """Managed-only acquisition, after payload extraction and before any setup."""
    import stat
    entries = manifest.get("private_inputs")
    if entries != config.get("private_inputs"):
        raise LifecycleError("private inputs differ from the frozen job")
    report = {} if report is None else report
    report.update(private_input_disk_requirements(manifest))
    receipts = private_input_receipts(entries, config.get("private_input_receipts"))
    deadline = config["deadline"] - 30.0
    if time.time() >= deadline:
        raise LifecycleError("private inputs have no time before finalization reserve")
    root = Path(job_root).absolute()
    if root.resolve() != root or not root.is_dir():
        raise LifecycleError("private input job root is not a real directory")
    free = shutil.disk_usage(root).free
    required = report["runtime_required_bytes_after_extraction"]
    report.update(runtime_free_bytes=free, runtime_headroom_bytes=free-required)
    if free < required:
        raise LifecycleError("insufficient runtime disk for private inputs and reserve")
    # Validate all target parents before any transfer. Existing directories are
    # allowed, but no link, non-directory ancestor or existing target is allowed.
    destinations = []
    for entry in entries:
        target = root.joinpath(*entry["target"].split("/"))
        for parent in reversed(tuple(p for p in target.parents if p != root and root in p.parents)):
            if os.path.lexists(parent):
                metadata = parent.lstat()
                if (not stat.S_ISDIR(metadata.st_mode)
                        or getattr(metadata, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)):
                    raise LifecycleError("private input target ancestor is not a real directory")
            else:
                parent.mkdir()
        if os.path.lexists(target) or target.resolve() != target:
            raise LifecycleError("private input target already exists or is unsafe")
        destinations.append(target)
    started = time.monotonic()
    restored = []
    for entry, target in zip(entries, destinations, strict=True):
        identity = {k: entry[k] for k in ("bytes", "sha256")}
        facts = storage.restore(identity, target, deadline,
                                reference=receipts[entry["target"]]["reference"])
        if facts != {"state": "restored", **identity}:
            raise LifecycleError("private asset restoration identity differs")
        restored.append({"target": entry["target"], **facts})
        print("[colabcola] Private input verified: " + entry["target"] + " (" + str(entry["bytes"]) + " bytes)", flush=True)
    report.update(state="restored", files=restored, duration_seconds=time.monotonic()-started)
    return report


def execute_notebook(config_path):
    config = json.loads(Path(config_path).read_text())
    root = Path(config["directory"])
    document = read_regular(root, "notebook.ipynb", INPUT_BYTES)
    if digest(document) != config["files"]["notebook.ipynb"]:
        raise LifecycleError("notebook identity mismatch")
    namespace = {"COLABCOLA_CONTENT_ROOT_OVERRIDE": config.get("content_root", "/content"),
                 "COLABCOLA_LIFECYCLE_DEADLINE": config["deadline"],
                 "COLABCOLA_REQUESTED_GPU_TYPE": config.get("gpu"),
                 "COLABCOLA_HARDWARE_POLICY": config.get("hardware_policy"),
                 "COLABCOLA_RUN_ID": config.get("run_id"),
                 "COLABCOLA_ATTEMPT": config.get("attempt"),
                 "COLABCOLA_ALLOCATION_ID": config.get("allocation_id")}
    # A capability in the trusted control namespace, not a credential or an
    # environment variable handed to the workload. No I/O occurs until opt-in.
    if "finalization_reserve_seconds" in config:
        namespace["COLABCOLA_FINALIZE_RESERVE"] = config["finalization_reserve_seconds"]
        namespace["COLABCOLA_MANAGED_SESSION"] = True

        def journal(phase, facts):
            value = {"schema": 1, "run_id": config["run_id"], "job_id": config["job_id"],
                     "attempt": config["attempt"], "phase": phase, "at": time.time(), "execution": facts}
            record = workload_execution_record(value, config, config["attempt"])
            if record is None:
                raise LifecycleError("invalid execution journal record")
            atomic(root / "workload-execution.json", record)

        namespace["COLABCOLA_EXECUTION_JOURNAL"] = journal
    if config.get("parent"):
        namespace["COLABCOLA_ENVIRONMENT_CACHE_STORAGE"] = EnvironmentCacheStorage(
            config["parent"], token_reader(root))
        namespace["COLABCOLA_NATIVE_WHEEL_CACHE_STORAGE"] = NativeWheelCacheStorage(
            config["parent"], token_reader(root))
    if config.get("private_inputs"):
        storage = PrivateAssetStorage(config["parent"], token_reader(root))
        namespace["COLABCOLA_PRIVATE_INPUT_ACQUIRE"] = lambda manifest, job_root, report: restore_private_inputs(
            config, manifest, job_root, storage, report)
    for cell in json.loads(document)["cells"]:
        if cell["cell_type"] == "code":
            exec(cell["source"], namespace)


def acquire_inputs(config, store, root):
    """Recover only the plan-bound input snapshot, before executing any notebook code."""
    snapshot = config.get("input_snapshot")
    if snapshot is None:
        return
    commit = json.loads(store.get(snapshot))
    if (commit != snapshot["commit"] or commit.get("schema") != 2
            or commit.get("kind") != "input" or commit.get("run_id") != config["run_id"]
            or commit.get("job_id") != config["job_id"]
            or set(commit.get("members", {})) != set(config["files"])):
        raise LifecycleError("input snapshot identity mismatch")
    if sum(m["bytes"] for m in commit["members"].values()) > INPUT_BYTES:
        raise LifecycleError("input snapshot exceeds 512 MiB")
    for name, record in commit["members"].items():
        if record["sha256"] != config["files"][name]:
            raise LifecycleError("input snapshot source mismatch")
    recovered = recover(store, snapshot, root / "input")
    verified_inputs(recovered, config["files"])
    import shutil
    shutil.copyfile(recovered / "notebook.ipynb", root / "notebook.ipynb")



_MEMINFO_FIELDS = ("MemTotal", "MemAvailable", "Cached", "Dirty", "Writeback")


def _telemetry_text(path):
    try:
        with Path(path).open("r", encoding="ascii", errors="replace") as stream:
            return stream.read(32768)
    except (OSError, ValueError):
        return ""


def _telemetry_number(text):
    try:
        value = int(text.strip())
        return value if value >= 0 else None
    except (ValueError, AttributeError, TypeError):
        return None


def _telemetry_pressure(text):
    report = {}
    for line in text.splitlines()[:8]:
        values = line.split()
        if not values or values[0] not in ("some", "full"):
            continue
        row = {}
        for field in values[1:]:
            key, sep, raw = field.partition("=")
            if sep and key in ("avg10", "avg60", "avg300", "total"):
                try:
                    value = int(raw) if key == "total" else float(raw)
                    if math.isfinite(value) and value >= 0:
                        row[key] = value
                except ValueError:
                    pass
        if row:
            report[values[0]] = row
    return report


def _telemetry_cgroup_path(proc_root, controller):
    for line in _telemetry_text(proc_root / "self/cgroup").splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        match = (fields[0] == "0" and fields[1] == "") if controller == "v2" else (
            "memory" in fields[1].split(","))
        if not match:
            continue
        value = fields[2]
        pieces = Path(value).parts
        if not value.startswith("/") or ".." in pieces:
            continue
        return Path(*pieces[1:])
    return Path()


def _telemetry_disk_free(path):
    candidate = Path(path)
    try:
        while not candidate.exists() and candidate.parent != candidate:
            candidate = candidate.parent
        return shutil.disk_usage(candidate).free
    except (OSError, ValueError):
        return None


def collect_host_telemetry(control_root, job_root, *,
                           proc_root=Path("/proc"), cgroup_root=Path("/sys/fs/cgroup"),
                           clock=time.time):
    """Bounded, read-only Linux diagnostics. Missing capabilities are reported, not fatal."""
    proc_root, cgroup_root = Path(proc_root), Path(cgroup_root)
    memory = {key: None for key in _MEMINFO_FIELDS}
    for line in _telemetry_text(proc_root / "meminfo").splitlines()[:256]:
        key, sep, tail = line.partition(":")
        if sep and key in memory:
            parts = tail.split()
            if len(parts) == 2 and parts[1] == "kB":
                size = _telemetry_number(parts[0])
                if size is not None:
                    memory[key] = size * 1024

    cgroup = {"version": None, "memory_limit_bytes": None,
              "memory_usage_bytes": None, "memory_events": {}}
    if (cgroup_root / "cgroup.controllers").is_file():
        base = cgroup_root
        selected = base / _telemetry_cgroup_path(proc_root, "v2")
        if not (selected / "memory.current").is_file():
            selected = base
        cgroup["version"] = 2
        cgroup["memory_limit_bytes"] = _telemetry_number(
            _telemetry_text(selected / "memory.max"))
        cgroup["memory_usage_bytes"] = _telemetry_number(
            _telemetry_text(selected / "memory.current"))
        cgroup["memory_events"] = {
            row[0]: value
            for line in _telemetry_text(selected / "memory.events").splitlines()[:64]
            if len(row := line.split()) == 2
            if (value := _telemetry_number(row[1])) is not None
            if row[0] in ("low", "high", "max", "oom", "oom_kill", "oom_group_kill")
        }
    elif (cgroup_root / "memory").is_dir():
        base = cgroup_root / "memory"
        selected = base / _telemetry_cgroup_path(proc_root, "v1")
        if not (selected / "memory.usage_in_bytes").is_file():
            selected = base
        cgroup["version"] = 1
        cgroup["memory_limit_bytes"] = _telemetry_number(
            _telemetry_text(selected / "memory.limit_in_bytes"))
        cgroup["memory_usage_bytes"] = _telemetry_number(
            _telemetry_text(selected / "memory.usage_in_bytes"))
        failcnt = _telemetry_number(_telemetry_text(selected / "memory.failcnt"))
        if failcnt is not None:
            cgroup["memory_events"] = {"failcnt": failcnt}
    pressure = {
        name: _telemetry_pressure(_telemetry_text(proc_root / "pressure" / name))
        for name in ("memory", "io")
    }
    if cgroup["version"] == 2:
        for name in ("memory", "io"):
            contents = _telemetry_text(selected / (name + ".pressure"))
            if contents:
                pressure["cgroup_" + name] = _telemetry_pressure(contents)

    return {
        "schema": 1, "observed_at": clock(),
        "memory_bytes": memory, "cgroup": cgroup, "pressure": pressure,
        "disk_free_bytes": {"job": _telemetry_disk_free(job_root),
                            "control": _telemetry_disk_free(control_root)},
    }


def _execution_log_tail(control_root, limit=65536):
    path = Path(control_root) / "execution.log"
    if not path.exists():
        return None
    # The control directory may hold credentials; do not follow arbitrary links.
    file = safe_file(control_root, "execution.log")
    with file.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        stream.seek(max(0, stream.tell() - limit))
        return stream.read(limit)


def log_members(result_root, job_root, patterns, *, control_root=None):
    logs = {}
    for name in ("stdout.log", "stderr.log", "environment.log", "transfer.log",
                 "storage-assessment.json", "environments.json", "steps.json"):
        if (result_root / name).is_file():
            logs["runtime/" + name] = read_regular(result_root, name, 8 * 1024 * 1024)
    for pattern in patterns:
        for path in job_root.glob(pattern):
            name = path.relative_to(job_root).as_posix()
            logs[name] = read_regular(job_root, name, 8 * 1024 * 1024)
    if control_root is not None:
        # Even quiet jobs publish a bounded telemetry observation periodically.
        logs["runtime/host-telemetry.json"] = encoded(
            collect_host_telemetry(control_root, job_root))
        tail = _execution_log_tail(control_root)
        if tail is not None:
            logs["runtime/execution-tail.log"] = tail
        if (Path(control_root) / "workload-execution.json").is_file():
            logs[WORKLOAD_EXECUTION_MEMBER] = read_regular(control_root, "workload-execution.json", 65536)
    return logs


class CompletedArtifacts:
    """Freeze files only after a declared JSON completion marker matches its condition."""
    def __init__(self, config, job_root, control_root):
        self.config, self.job_root = config, Path(job_root)
        self.root = Path(control_root) / "completed-files"
        self.markers, self.members = {}, {}
        self.dirty = False

    def collect(self):
        import fnmatch
        import shutil
        import hashlib
        for group in self.config.get("artifact_groups", []):
            for marker in sorted(self.job_root.glob(group["marker"])):
                marker_name = marker.relative_to(self.job_root).as_posix()
                raw = read_regular(self.job_root, marker_name, 1024 * 1024)
                marker_hash = digest(raw)
                if marker_name in self.markers:
                    if self.markers[marker_name] != marker_hash:
                        raise LifecycleError("completed artifact marker changed;use a new output path")
                    continue
                try:
                    value = json.loads(raw)
                except ValueError:
                    continue  # A non-atomic writer may still be completing its marker.
                if not isinstance(value, dict) or not all(value.get(k) == v for k, v in group["ready_when"].items()):
                    continue
                sources = {marker_name: safe_file(self.job_root, marker_name)}
                for pattern in group["files"]:
                    matches = [v for v in marker.parent.glob(pattern) if not v.is_dir()]
                    if not matches:
                        raise LifecycleError("completed artifact member missing")
                    for file in matches:
                        name = file.relative_to(self.job_root).as_posix()
                        sources[name] = safe_file(self.job_root, name)
                sizes = {n: v.stat().st_size for n, v in {**self.members, **sources}.items()}
                if len(sizes) > 4096 or sum(sizes.values()) > 5 * 1024**3:
                    raise LifecycleError("completed artifacts exceed 4096 files or5GiB")
                rules = self.config.get("artifact_output_rules", [])
                if any(not any(fnmatch.fnmatchcase(n, r["pattern"]) for r in rules) for n in sources):
                    raise LifecycleError("completed artifact is outside declared outputs")
                for rule in rules:
                    if sum(size for n, size in sizes.items() if fnmatch.fnmatchcase(n, rule["pattern"])) > rule["maximum_bytes"]:
                        raise LifecycleError("completed artifacts exceed declared output bound")
                staged = {}
                for name, source in sources.items():
                    destination = self.root / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    temporary = destination.with_name(destination.name + ".partial")
                    before = source.stat()
                    with source.open("rb") as src, temporary.open("wb") as dst:
                        shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
                    after = source.stat()
                    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                        temporary.unlink()
                        raise LifecycleError("completed artifact changed while freezing")
                    if name in self.members:
                        with temporary.open("rb") as f: new_hash = hashlib.file_digest(f, "sha256").hexdigest()
                        with self.members[name].open("rb") as f: old_hash = hashlib.file_digest(f, "sha256").hexdigest()
                        temporary.unlink()
                        if new_hash != old_hash:
                            raise LifecycleError("completed artifact path collision")
                    else:
                        os.replace(temporary, destination)
                    staged[name] = destination
                if read_regular(self.job_root, marker_name, 1024 * 1024) != raw or staged[marker_name].read_bytes() != raw:
                    raise LifecycleError("completion marker changed while freezing")
                self.members.update(staged)
                self.markers[marker_name] = marker_hash
                self.dirty = True

    def publish(self, store):
        self.collect()
        if not self.dirty:
            return None
        snapshot = publish_files(store, self.config, "artifacts", self.members,
                                 step=len(self.markers), attempt=self.config["attempt"])
        self.dirty = False
        return snapshot


def _stop_execution_child(process, managed=False):
    if process is None:
        return
    _signal_execution_session(process, managed)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        raise LifecycleError("execution leader termination unconfirmed") from None


def run(config_path):
    import fcntl  # Runtime is Linux; the supervisor core has its own portable locking.
    config_path = Path(config_path)
    config = json.loads(config_path.read_text())
    root = Path(config["directory"])
    lock = (root / "worker.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    # Replayed bootstrap must never rerun a completed or crashed attempt.
    if (root / "started.json").exists():
        return
    atomic(root / "started.json", {"pid": os.getpid(), "at": time.time()})
    evidence = AuthorizationEvidence() if config.get("authorization_policy") == "renewable-v1" else None
    store = DriveStore(config["parent"], config["run_id"], token_reader(root, evidence))
    if "finalization_reserve_seconds" in config:
        store.deadline = config["deadline"]
    status = {"state": "preparing", "attempt": config["attempt"], "checkpoint_step": 0}
    atomic(root / "status.json", status)
    process = None
    watchdog = None
    previous_handlers = {}
    received_signal = None
    managed_session = bool(config.get("finalization_reserve_seconds"))

    def record_termination_signal(signum, _frame):
        nonlocal received_signal
        # Python's signal handler has no portable sender-PID information.
        received_signal = {"name": signal.Signals(signum).name, "at": time.time()}
        if signum == signal.SIGINT:
            raise KeyboardInterrupt()
        raise SystemExit(128 + signum)

    try:
        # Signals are delivered to Python's main thread. A worker invoked from
        # another thread cannot install handlers and receives no Python signals.
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGTERM, signal.SIGINT):
                previous_handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, record_termination_signal)
        acquire_inputs(config, store, root)
        verified_inputs(root, config["files"])
        reason = stop_reason(config, root, time.time())
        if reason:
            raise LifecycleError(reason)
        environment = os.environ.copy()
        if config.get("resume"):
            snapshot = config["resume"]
            committed = json.loads(store.get(snapshot))
            if committed != snapshot["commit"]:
                raise LifecycleError("resume commit mismatch")
            restored = recover(store, snapshot, root / "resume")
            manifests = list(restored.glob("*.json"))
            if len(manifests) != 1:
                raise LifecycleError("checkpoint must have one JSON manifest")
            environment["COLABCOLA_RESUME_MANIFEST"] = str(manifests[0])
            status["restored_step"] = snapshot["commit"]["step"]
        reason = stop_reason(config, root, time.time())
        if reason:
            raise LifecycleError(reason)
        runtime_root = Path(config.get("content_root", "/content"))
        job_root = runtime_root / "colabcola/jobs" / config["job_id"]
        result_root = runtime_root / "colabcola/results" / config["job_id"]
        with (root / "execution.log").open("ab") as log:
            process = subprocess.Popen([sys.executable, str(root / "lifecycle_worker.py"),
                                        str(config_path), "--execute"],
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                       env=environment, start_new_session=True)
        watchdog = ExecutionWatchdog(config, root, process)
        watchdog.start()
        status["state"] = "running"
        status["execution_pid"] = process.pid
        completed = CompletedArtifacts(config, job_root, root)
        last_checkpoint, last_logs, last_log_hash, failures = -1, 0, None, 0
        while True:
            hardware_path = result_root / "hardware.json"
            if hardware_path.is_file():
                hardware = json.loads(read_regular(result_root, "hardware.json", 65536))
                if hardware.get("job_id") == config["job_id"]:
                    status["hardware"] = hardware
                    atomic(root / "status.json", status)
            if watchdog.reason:
                status["reason"] = watchdog.reason
            if time.time() >= config["deadline"] and process.poll() is None:
                _stop_execution_child(process, managed_session)
                status["reason"] = "wall_budget_exhausted"
            finished = process.poll() is not None
            if (root / "workload-execution.json").is_file():
                record = workload_execution_record(json.loads(read_regular(root, "workload-execution.json", 65536)),
                                                   config, config["attempt"])
                if record is not None and record != status.get("workload_execution"):
                    status["workload_execution"] = record
                    atomic(root / "status.json", status)
            if managed_session and time.time() >= config["deadline"]:
                status.update(state="persistence_failed", reason="wall_budget_exhausted")
                atomic(root / "status.json", status)
                return
            try:
                artifact_snapshot = completed.publish(store) if job_root.exists() else None
                if artifact_snapshot:
                    if evidence:
                        evidence.published(root, "artifacts")
                    status["artifacts_commit"] = {k: artifact_snapshot[k] for k in ("id", "sha256", "bytes")}
                    status["completed_artifact_groups"] = len(completed.markers)
                    status["completed_artifact_files"] = len(completed.members)
                    # Persist the exact receipt before slower log/checkpoint transfers.
                    atomic(root / "status.json", status)
                candidates = checkpoint_members(job_root, config["checkpoint_pattern"]) if job_root.exists() else []
                if candidates and candidates[-1][0] > last_checkpoint:
                    step, members = candidates[-1]
                    publisher = publish_files if all(isinstance(v, Path) for v in members.values()) else publish
                    snapshot = publisher(store, config, "checkpoint", members,
                                       step=step, attempt=config["attempt"])
                    if evidence:
                        evidence.published(root, "checkpoint")
                    status["checkpoint_step"] = last_checkpoint = step
                    status["checkpoint_commit"] = {k: snapshot[k] for k in ("id", "sha256", "bytes")}
                if time.time() - last_logs >= 5 or finished:
                    logs = log_members(result_root, job_root, config["log_patterns"],
                                       control_root=root)
                    log_hash = digest(encoded({n: digest(b) for n, b in logs.items()}))
                    if logs and log_hash != last_log_hash:
                        snapshot = publish(store, config, "logs", logs, step=max(0, last_checkpoint),
                                           attempt=config["attempt"])
                        status["logs_commit"] = {k: snapshot[k] for k in ("id", "sha256", "bytes")}
                        if evidence:
                            evidence.published(root, "logs")
                        last_log_hash = log_hash
                    last_logs = time.time()
                if finished:
                    members = {name: safe_file(result_root, name)
                               for name in ("result.json", "artifacts.zip")}
                    # Bind terminal logs to the final commit too: fast failures may finish
                    # before the host polls a periodic log snapshot.
                    for name, body in logs.items():
                        path = root / "final-logs" / name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(body)
                        members[name] = path
                    result = json.loads(members["result.json"].read_text())
                    attempt_evidence = {
                        "attempt": config["attempt"], "restored_step": status.get("restored_step", 0),
                        "resume_sha256": (config.get("resume") or {}).get("sha256"),
                        "checkpoint_step": max(0, last_checkpoint),
                    }
                    if config.get("artifact_groups"):
                        # Bind the last verified cumulative completed-output commit to the
                        # final snapshot, including an explicit null when none was published.
                        # Drive listing and the worker's status file can lag the final commit.
                        attempt_evidence["completed_artifacts_commit"] = status.get("artifacts_commit")
                    atomic(root / "attempt.json", attempt_evidence)
                    members["attempt.json"] = root / "attempt.json"
                    if hardware_path.is_file():
                        members["hardware.json"] = hardware_path
                    if evidence:
                        atomic(root / "authorization.json", evidence.value)
                        members["authorization.json"] = root / "authorization.json"
                    final = publish_files(store, config, "final", members,
                                    step=max(0, last_checkpoint), attempt=config["attempt"])
                    if evidence:
                        evidence.published(root, "final")
                        status["authorization"] = dict(evidence.value)
                    status.pop("persistence_error", None)
                    status.update(state="completed" if result["terminal_state"] == "success" else "failed",
                                  final_commit={k: final[k] for k in ("id", "sha256", "bytes")})
                    atomic(root / "status.json", status)
                    return
                failures = 0
                status.pop("persistence_error", None)
            except Exception as exc:
                failures += 1
                # Deliberately avoid serializing exception messages containing credentials/URLs.
                status["persistence_error"] = type(exc).__name__
                if failures >= 3:
                    if process.poll() is None:
                        _stop_execution_child(process, managed_session)
                    status["state"] = "persistence_failed"
                    atomic(root / "status.json", status)
                    return
            if evidence:
                status["authorization"] = dict(evidence.value)
            status["heartbeat_at"] = time.time()
            atomic(root / "status.json", status)
            time.sleep(2 if finished else config.get("poll_seconds", 5))
    except BaseException as exc:
        # Includes KeyboardInterrupt and SystemExit, not just Exception.
        # Stop the owned session before publishing a failed status or re-raising.
        cleanup_error = None
        try:
            _stop_execution_child(process, managed_session)
        except Exception as stop_error:
            cleanup_error = type(stop_error).__name__
        failure_status = {**status, "state": "failed",
                          "reason": type(exc).__name__}
        if cleanup_error:
            failure_status["execution_cleanup_error"] = cleanup_error
        if received_signal is not None:
            failure_status["termination_signal"] = received_signal
        try:
            atomic(root / "status.json", failure_status)
        except Exception:
            # Preserve the original BaseException for the tracked kernel receipt.
            if isinstance(exc, Exception):
                raise
        if not isinstance(exc, Exception):
            raise
    finally:
        try:
            if watchdog:
                watchdog.stop()
            # Also cover normal return paths and failures during status writing.
            _stop_execution_child(process, managed_session)
        finally:
            try:
                for signum, handler in previous_handlers.items():
                    signal.signal(signum, handler)
            finally:
                lock.close()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[2] == "--execute":
        execute_notebook(sys.argv[1])
    else:
        run(sys.argv[1])
