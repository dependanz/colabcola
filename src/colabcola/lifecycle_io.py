"""Bounded immutable Drive objects and hash-bound lifecycle snapshots."""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


class LifecycleError(RuntimeError):
    pass


class DriveAccessUnavailable(LifecycleError):
    """Drive credentials or transport failed; not a snapshot integrity verdict."""


class RuntimeStatusUnavailable(LifecycleError):
    """An owned runtime status path failed, not proof of allocation death."""

    def __init__(self, message, *, signal="runtime_proxy_unavailable"):
        super().__init__(message)
        self.signal = signal


WORKLOAD_EXECUTION_MEMBER = "runtime/workload-execution.json"
WORKLOAD_FAILURE_REASONS = frozenset({
    "workload_timeout", "workload_finalization_reserve", "output_drain_failed",
    "output_drain_timeout", "checkpoint_publication_failed", "checkpoint_teardown_timeout",
    "process_termination_unconfirmed", "execution_interrupted",
})


def workload_execution_record(value, identity, attempt):
    """Project only typed attempt-bound facts from owned status or verified logs."""
    import math
    import re
    if (not isinstance(value, dict) or type(value.get("schema")) is not int or value["schema"] != 1
            or any(value.get(key) != identity[key] for key in ("run_id", "job_id"))
            or type(value.get("attempt")) is not int or value["attempt"] != attempt
            or value.get("phase") not in ("failure_observed", "teardown_complete")):
        return None
    at = value.get("at")
    if type(at) not in (int, float) or not math.isfinite(at) or not 0 < at < 253402300800:
        return None
    facts = value.get("execution")
    if not isinstance(facts, dict) or not isinstance(facts.get("reason"), str) or facts["reason"] not in WORKLOAD_FAILURE_REASONS:
        return None
    timeout = facts.get("timeout_seconds")
    if type(timeout) is not int or not 0 < timeout <= 2**31 - 1:
        return None
    if type(facts.get("timeout_fired")) is not bool or facts["timeout_fired"] != (facts["reason"] == "workload_timeout"):
        return None
    public = {"reason": facts["reason"], "timeout_seconds": timeout, "timeout_fired": facts["timeout_fired"]}
    for key in ("kill_requested", "leader_reaped", "group_kill_sent", "group_absent_at_signal", "leader_kill_sent"):
        if type(facts.get(key)) is bool:
            public[key] = facts[key]
    for key in ("group_kill_error", "leader_wait_error", "journal_error"):
        if isinstance(facts.get(key), str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", facts[key]):
            public[key] = facts[key]
    if facts.get("checkpoint") in ("not_configured", "pending", "completed", "incomplete", "failed", "not_started"):
        public["checkpoint"] = facts["checkpoint"]
    elapsed = facts.get("elapsed_seconds")
    if type(elapsed) in (int, float) and math.isfinite(elapsed) and 0 <= elapsed <= 10**9:
        public["elapsed_seconds"] = elapsed
    for name in ("stdout", "stderr"):
        channel = facts.get(name)
        if not isinstance(channel, dict):
            continue
        detail = {}
        for key in ("reader", "display"):
            if channel.get(key) in ("completed", "failed", "incomplete"):
                detail[key] = channel[key]
        for key in ("reader_error", "display_error"):
            if isinstance(channel.get(key), str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", channel[key]):
                detail[key] = channel[key]
        for key in ("bytes_read", "bytes_captured"):
            if type(channel.get(key)) is int and 0 <= channel[key] <= 2**63 - 1:
                detail[key] = channel[key]
        if type(channel.get("eof")) is bool:
            detail["eof"] = channel["eof"]
        public[name] = detail
    return {"schema": 1, "run_id": identity["run_id"], "job_id": identity["job_id"],
            "attempt": attempt, "phase": value["phase"], "at": at, "execution": public}


class AllocationUnavailable(LifecycleError):
    """Retryable allocation failure with a credential-safe diagnostic."""


class AllocationRejected(LifecycleError):
    """Definitive provider refusal: stop rather than allocate repeatedly."""
    pass


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            stream.write(encoded(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def relative(name):
    if not isinstance(name, str) or not name or "\\" in name or ":" in name or "\0" in name:
        raise LifecycleError("unsafe snapshot path")
    path = PurePosixPath(name)
    if path.is_absolute() or any(p in ("", ".", "..") for p in name.split("/")):
        raise LifecycleError("unsafe snapshot path")
    return name


def read_regular(root, name, maximum=64 * 1024 * 1024):
    root = Path(root).resolve()
    path = root / relative(name)
    if path.is_symlink() or any(p.is_symlink() for p in path.parents if p != root and root in p.parents):
        raise LifecycleError("snapshot symlink rejected")
    path.resolve().relative_to(root)
    if not path.is_file() or path.stat().st_size > maximum:
        raise LifecycleError("snapshot file missing or too large")
    return path.read_bytes()


@contextmanager
def _drive_measure(timings, name):
    if timings is None:
        yield
        return
    started = time.monotonic()
    try:
        yield
    finally:
        timings[name] = timings.get(name, 0.0) + (time.monotonic() - started)


class DriveStore:
    """Only objects beneath an explicitly selected parent and this random run ID."""
    def __init__(self, parent, run_id, token, *, request=None, deadline=None, kind_prefix=""):
        if not parent or not all(c.isalnum() or c in "_-" for c in parent):
            raise LifecycleError("invalid Drive parent")
        if len(run_id) != 32 or any(c not in "0123456789abcdef" for c in run_id):
            raise LifecycleError("invalid run ID")
        self.parent, self.run_id, self.token = parent, run_id, token
        self.request = request or urllib.request.urlopen
        self.deadline = deadline
        self.kind_prefix = kind_prefix
        if kind_prefix not in ("", "environment-cache-v1-", "private-asset-v1-", "native-wheel-cache-v1-"):
            raise LifecycleError("invalid Drive storage namespace")

    def remaining(self):
        if self.deadline is None:
            return 30
        remaining = self.deadline - time.time()
        if remaining <= 0:
            raise TimeoutError("Drive cache transfer exceeded its deadline")
        return min(30, remaining)

    def _read_response(self, response):
        maximum = 70 * 1024 * 1024
        if self.deadline is None:
            return response.read(maximum + 1)
        body = bytearray()
        while True:
            timeout = self.remaining()
            # Apply the remaining budget to each socket read when using the
            # standard urllib HTTP response, rather than permitting trickle reads.
            sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
            if sock is not None:
                sock.settimeout(timeout)
            read = getattr(response, "read1", response.read)
            data = read(min(1024 * 1024, maximum + 1 - len(body)))
            if not data:
                return bytes(body)
            body.extend(data)
            if len(body) > maximum:
                raise LifecycleError("Drive response exceeds proof limit")

    def api(self, method, route, data=None, headers=None):
        for retry in range(3):
            request = urllib.request.Request(
                "https://www.googleapis.com/" + route, data=data, method=method,
                headers={"Authorization": "Bearer " + self.token(), **(headers or {})})
            try:
                with self.request(request, timeout=self.remaining()) as response:
                    body = self._read_response(response)
                    if len(body) > 70 * 1024 * 1024:
                        raise LifecycleError("Drive response exceeds proof limit")
                    return body
            except urllib.error.HTTPError as exc:
                # Never include the request URL, body or credentials in errors.
                if exc.code not in (429, 500, 502, 503, 504) or retry == 2:
                    error = DriveAccessUnavailable if exc.code in (401, 403, 408, 429, 500, 502, 503, 504) else LifecycleError
                    raise error(f"Drive HTTP {exc.code}") from None
            except (TimeoutError, urllib.error.URLError):
                if retry == 2:
                    raise DriveAccessUnavailable("Drive connection unavailable") from None
            time.sleep(min(0.25 * 2**retry, self.remaining()))
        raise LifecycleError("Drive request failed")

    def list(self, kind):
        query = (f"'{self.parent}' in parents and trashed = false and "
                 f"appProperties has {{ key='cc_run' and value='{self.run_id}' }} and "
                 f"appProperties has {{ key='cc_kind' and value='{self.kind_prefix + kind}' }}")
        page, records = None, []
        while True:
            params = {"q": query, "fields": "nextPageToken,incompleteSearch,files(id,name,size,appProperties,createdTime)",
                      "pageSize": 1000}
            if self.kind_prefix in ("private-asset-v1-", "native-wheel-cache-v1-"):
                # Private assets and native-wheel indexes must not adopt shared
                # objects, even if their metadata and content digests match.
                params["fields"] = "nextPageToken,incompleteSearch,files(id,name,size,appProperties,createdTime,parents,ownedByMe,shared,trashed)"
            if page:
                params["pageToken"] = page
            value = json.loads(self.api("GET", "drive/v3/files?" + urllib.parse.urlencode(params)))
            if self.kind_prefix in ("private-asset-v1-", "native-wheel-cache-v1-"):
                for item in value.get("files", []):
                    _private_asset_object_scope(self, item, kind, kind_prefix=self.kind_prefix)
            if value.get("incompleteSearch"):
                raise LifecycleError("Drive listing incomplete")
            records.extend(value.get("files", []))
            if len(records) > 10000:
                raise LifecycleError("Drive proof object limit exceeded")
            page = value.get("nextPageToken")
            if not page:
                return records

    def put(self, kind, name, body, *, timings=None):
        sha = digest(body)
        # Refresh the remote catalog once per store/kind, then index content locally.
        # An uncertain upload can still create a duplicate; every chosen ID is verified.
        if not hasattr(self, "_content_index"):
            self._content_index = {}
        if kind not in self._content_index:
            index = {}
            with _drive_measure(timings, "catalog_seconds"):
                for record in self.list(kind):
                    index.setdefault(record.get("appProperties", {}).get("cc_sha"), []).append(record)
            self._content_index[kind] = index
        matches = self._content_index[kind].get(sha, [])
        if matches:
            # Retried uploads may create duplicates after an uncertain response; bind any
            # exact verified object, never trust a filename or silently delete duplicates.
            record = sorted(matches, key=lambda f: f["id"])[0]
            with _drive_measure(timings, "readback_seconds"):
                if self.get({"id": record["id"], "sha256": sha, "bytes": len(body)}) != body:
                    raise LifecycleError("existing Drive object differs")
            if timings is not None:
                timings["verified_readback_bytes"] = timings.get("verified_readback_bytes", 0) + len(body)
            return {"id": record["id"], "sha256": sha, "bytes": len(body)}
        boundary = "colabcola" + uuid.uuid4().hex
        metadata = {"name": name, "parents": [self.parent],
                    "appProperties": {"cc_run": self.run_id, "cc_kind": self.kind_prefix + kind, "cc_sha": sha}}
        payload = (f"--{boundary}\r\nContent-Type: application/json\r\n\r\n".encode()
                   + encoded(metadata)
                   + f"\r\n--{boundary}\r\nContent-Type: application/octet-stream\r\n\r\n".encode()
                   + body + f"\r\n--{boundary}--\r\n".encode())
        with _drive_measure(timings, "upload_seconds"):
            record = json.loads(self.api("POST", "upload/drive/v3/files?uploadType=multipart&fields=id",
                                         payload, {"Content-Type": "multipart/related; boundary=" + boundary}))
        ref = {"id": record["id"], "sha256": sha, "bytes": len(body)}
        with _drive_measure(timings, "readback_seconds"):
            if self.get(ref) != body:
                raise LifecycleError("Drive readback mismatch")
        if timings is not None:
            timings["verified_upload_bytes"] = timings.get("verified_upload_bytes", 0) + len(body)
            timings["verified_readback_bytes"] = timings.get("verified_readback_bytes", 0) + len(body)
        self._content_index[kind].setdefault(sha, []).append({"id": ref["id"]})
        if self.kind_prefix == PRIVATE_ASSET_KIND_PREFIX and kind == "member":
            self.private_asset_uploaded_bytes = getattr(self, "private_asset_uploaded_bytes", 0) + len(body)
        return ref

    def get(self, ref):
        if not isinstance(ref.get("bytes"), int) or not 0 <= ref["bytes"] <= 64 * 1024 * 1024:
            raise LifecycleError("invalid object size")
        file_id = ref.get("id", "")
        if not file_id or not all(c.isalnum() or c in "_-" for c in file_id):
            raise LifecycleError("invalid Drive object ID")
        body = self.api("GET", f"drive/v3/files/{file_id}?alt=media")
        if len(body) != ref["bytes"] or digest(body) != ref["sha256"]:
            raise LifecycleError("Drive object integrity mismatch")
        return body


def publish(store, identity, kind, members, *, step=0, attempt=0):
    if len(members) > 64 or sum(len(v) for v in members.values()) > 64 * 1024 * 1024:
        raise LifecycleError("snapshot exceeds bounded proof limits")
    # Only the immediately preceding log publication is reused. Every reference
    # entered this cache after put() completed its authenticated hash readback.
    identity_key = (identity["run_id"], identity["job_id"], attempt)
    prior = getattr(store, "_log_member_refs", {}).get(identity_key, {}) if kind == "logs" else {}
    references = {}
    for name, body in sorted(members.items()):
        relative(name)
        old = prior.get(name)
        if old and old[1:] == (digest(body), len(body)):
            references[name] = dict(zip(("id", "sha256", "bytes"), old))
        else:
            references[name] = store.put("member", name.rsplit("/", 1)[-1], body)
    commit = {"schema": 1, "run_id": identity["run_id"], "job_id": identity["job_id"],
              "kind": kind, "step": step, "attempt": attempt, "members": references}
    # The commit marker is published only after every member has passed remote readback.
    ref = store.put(kind, f"colabcola-{kind}-{step}-{attempt}.json", encoded(commit))
    if kind == "logs":
        store._log_member_refs = {identity_key: {name: (r["id"], r["sha256"], r["bytes"])
                                                for name, r in references.items()}}
    return {**ref, "commit": commit}


def snapshots(store, identity, kind):
    found = []
    # Cache only bytes already fetched through store.get's size/SHA-256 check.
    # Include the full identity and reference: changed metadata must be reverified.
    # Decode a fresh object for each caller so returned commits cannot poison it.
    cache = getattr(store, "_snapshot_cache", {})
    store._snapshot_cache = cache
    catalog = store.list(kind)
    current = set()
    for entry in catalog:
        props = entry.get("appProperties", {})
        ref = {"id": entry["id"], "bytes": int(entry["size"]), "sha256": props["cc_sha"]}
        key = (identity["run_id"], identity["job_id"], kind,
               ref["id"], ref["bytes"], ref["sha256"])
        current.add(key)
        body = cache.get(key)
        if body is None:
            body = store.get(ref)
            if len(body) != ref["bytes"] or digest(body) != ref["sha256"]:
                raise LifecycleError("snapshot commit integrity mismatch")
        commit = json.loads(body)
        if (commit.get("schema") not in (1, 2) or commit.get("run_id") != identity["run_id"]
                or commit.get("job_id") != identity["job_id"] or commit.get("kind") != kind):
            raise LifecycleError("snapshot identity mismatch")
        if (type(commit.get("step")) is not int or commit["step"] < 0
                or type(commit.get("attempt")) is not int or commit["attempt"] < 0):
            raise LifecycleError("invalid snapshot step")
        cache[key] = body
        found.append({**ref, "commit": commit, "created_at": entry.get("createdTime", "")})
    # Keep the current catalog only; a vanished/reappearing object is fetched again.
    for key in list(cache):
        if key[:3] == (identity["run_id"], identity["job_id"], kind) and key not in current:
            del cache[key]
    ordered = sorted(found, key=lambda x: (x["commit"]["step"], x["commit"]["attempt"], x["created_at"], x["id"]))
    for snapshot in ordered:
        snapshot.pop("created_at")  # Ordering metadata is not part of the durable reference contract.
    return ordered


def recover(store, snapshot, destination, *, previous=None):
    if snapshot["commit"].get("schema") == 2:
        return recover_files(store, snapshot, destination)
    target = Path(destination)
    members = snapshot["commit"]["members"]
    if not isinstance(members, dict) or not 1 <= len(members) <= 64:
        raise LifecycleError("invalid snapshot members")
    # An unchanged log member may come from the prior local snapshot, but its
    # bytes are hashed again. Never trust a cached pathname or mutable metadata.
    before = (previous or {}).get("commit", {})
    current = snapshot["commit"]
    reuse = (current.get("kind") == before.get("kind") == "logs"
             and current.get("schema") == before.get("schema") == 1
             and all(current.get(k) == before.get(k) for k in ("run_id", "job_id", "attempt"))
             and (previous or {}).get("local_directory"))
    bodies = {}
    for name, ref in members.items():
        relative(name)
        if (reuse and before.get("members", {}).get(name) == ref
                and (Path(previous["local_directory"]) / name).exists()):
            body = read_regular(previous["local_directory"], name)
            if len(body) != ref["bytes"] or digest(body) != ref["sha256"]:
                raise LifecycleError("cached log member integrity mismatch")
        else:
            body = store.get(ref)
        bodies[name] = body
    # Verify every byte before making a directory visible to the caller.
    if sum(len(v) for v in bodies.values()) > 64 * 1024 * 1024:
        raise LifecycleError("snapshot exceeds proof limit")
    if target.exists():
        for name, body in bodies.items():
            if read_regular(target, name) != body:
                raise LifecycleError("existing recovered snapshot differs")
        return target
    temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".partial")
    temporary.mkdir(parents=True)
    for name, body in bodies.items():
        path = temporary / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    os.replace(temporary, target)
    return target


# Schema 2 snapshots transfer files in bounded chunks. Completed immutable files reuse
# their exact remote references; no whole grid archive is loaded into host memory.
CHUNK_BYTES = 8 * 1024 * 1024
ARTIFACT_BYTES = 5 * 1024 * 1024 * 1024
RESULT_METADATA_BYTES = 64 * 1024 * 1024
# Includes ZIP overhead, result/attempt metadata and final logs; output bound is separate.
SNAPSHOT_BYTES = 6 * 1024 * 1024 * 1024
MAX_MEMBERS = 4096


def safe_file(root, name):
    root = Path(root).resolve()
    path = root / relative(name)
    if path.is_symlink() or any(p.is_symlink() for p in path.parents if p != root and root in p.parents):
        raise LifecycleError("snapshot symlink rejected")
    path.resolve().relative_to(root)
    if not path.is_file():
        raise LifecycleError("snapshot member missing")
    return path


def publish_files(store, identity, kind, members, *, step=0, attempt=0):
    if not 1 <= len(members) <= MAX_MEMBERS:
        raise LifecycleError("snapshot file count exceeded")
    sizes = {name: Path(path).stat().st_size for name, path in members.items()}
    total = sum(sizes.values())
    if total > SNAPSHOT_BYTES:
        raise LifecycleError("snapshot exceeds 6 GiB transfer bound")
    cache = getattr(store, "_file_refs", {})
    store._file_refs = cache
    references = {}
    for name, file in sorted(members.items()):
        relative(name)
        path = Path(file)
        if path.is_symlink() or not path.is_file():
            raise LifecycleError("snapshot requires regular files")
        hasher = hashlib.sha256()
        size, hashed = sizes[name], 0
        with path.open("rb") as stream:
            while data := stream.read(CHUNK_BYTES):
                hashed += len(data)
                if hashed > size:
                    raise LifecycleError("snapshot grew during hashing")
                hasher.update(data)
        if hashed != size or path.stat().st_size != size:
            raise LifecycleError("snapshot changed during hashing")
        sha = hasher.hexdigest()
        key = (size, sha)
        if key not in cache:
            chunks = []
            check = hashlib.sha256()
            transferred = 0
            with path.open("rb") as stream:
                while data := stream.read(CHUNK_BYTES):
                    transferred += len(data)
                    if transferred > size:
                        raise LifecycleError("snapshot grew during publication")
                    check.update(data)
                    chunks.append(store.put("member", "chunk-" + digest(data), data))
            if check.hexdigest() != sha or sum(c["bytes"] for c in chunks) != size:
                raise LifecycleError("snapshot changed during publication")
            cache[key] = {"bytes": size, "sha256": sha, "chunks": chunks}
        references[name] = cache[key]
    commit = {"schema": 2, "run_id": identity["run_id"], "job_id": identity["job_id"],
              "kind": kind, "step": step, "attempt": attempt, "members": references}
    body = encoded(commit)
    if len(body) > 4 * 1024 * 1024:
        raise LifecycleError("snapshot manifest exceeds 4 MiB")
    ref = store.put(kind, f"colabcola-{kind}-{step}-{attempt}.json", body)
    return {**ref, "commit": commit}


def recover_files(store, snapshot, destination):
    import shutil
    members = snapshot["commit"]["members"]
    if not isinstance(members, dict) or not 1 <= len(members) <= MAX_MEMBERS:
        raise LifecycleError("invalid snapshot member count")
    total = 0
    for name, record in members.items():
        relative(name)
        size = record.get("bytes")
        chunks = record.get("chunks")
        if type(size) is not int or not 0 <= size <= SNAPSHOT_BYTES or not isinstance(chunks, list):
            raise LifecycleError("invalid chunked member")
        if len(chunks) > SNAPSHOT_BYTES // CHUNK_BYTES + 1:
            raise LifecycleError("too many chunks")
        if any(not isinstance(c, dict) or type(c.get("bytes")) is not int
               or not 0 < c["bytes"] <= CHUNK_BYTES
               or not isinstance(c.get("sha256"), str) or len(c["sha256"]) != 64
               or any(char not in "0123456789abcdef" for char in c["sha256"]) for c in chunks):
            raise LifecycleError("invalid chunk size")
        if sum(c["bytes"] for c in chunks) != size:
            raise LifecycleError("chunk sizes differ from member")
        total += size
    if total > SNAPSHOT_BYTES:
        raise LifecycleError("snapshot exceeds 6 GiB transfer bound")
    target = Path(destination)
    if target.is_symlink():
        raise LifecycleError("recovery destination symlink")
    if target.exists():
        for name, record in members.items():
            path = safe_file(target, name)
            with path.open("rb") as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
            if path.stat().st_size != record["bytes"] or sha != record["sha256"]:
                raise LifecycleError("existing recovered snapshot differs")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(target.parent).free < 3 * total + RESULT_METADATA_BYTES:
        raise LifecycleError("insufficient recovery disk: reserve three times the snapshot size plus 64 MiB (including copy fallback)")
    temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".partial")
    temporary.mkdir(parents=True)
    try:
        for name, record in members.items():
            path = temporary / name
            path.parent.mkdir(parents=True, exist_ok=True)
            sha = record["sha256"]
            if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                raise LifecycleError("invalid member digest")
            cache = target.parent / ".objects"
            if cache.is_symlink():
                raise LifecycleError("recovery cache symlink")
            cache.mkdir(exist_ok=True)
            cached = cache / sha
            if cached.exists():
                if cached.is_symlink() or not cached.is_file():
                    raise LifecycleError("invalid cached object")
                with cached.open("rb") as stream:
                    check = hashlib.file_digest(stream, "sha256").hexdigest()
                if cached.stat().st_size != record["bytes"] or check != sha:
                    raise LifecycleError("cached object integrity mismatch")
                try:
                    os.link(cached, path)
                except OSError:
                    shutil.copyfile(cached, path)
                continue
            hasher = hashlib.sha256()
            with path.open("xb") as stream:
                for ref in record["chunks"]:
                    chunk_root = cache / ".chunks"
                    if chunk_root.is_symlink():
                        raise LifecycleError("chunk cache symlink")
                    chunk_root.mkdir(exist_ok=True)
                    chunk_path = chunk_root / ref["sha256"]
                    if chunk_path.exists():
                        body = read_regular(chunk_root, ref["sha256"], CHUNK_BYTES)
                    else:
                        body = store.get(ref)
                    if len(body) != ref["bytes"] or digest(body) != ref["sha256"]:
                        raise LifecycleError("chunk integrity mismatch")
                    if not chunk_path.exists():
                        pending = chunk_path.with_name(chunk_path.name + "." + uuid.uuid4().hex + ".tmp")
                        try:
                            pending.write_bytes(body)
                            os.replace(pending, chunk_path)
                        finally:
                            pending.unlink(missing_ok=True)
                    stream.write(body)
                    hasher.update(body)
            if hasher.hexdigest() != sha:
                raise LifecycleError("member integrity mismatch")
            try:
                os.link(path, cached)
            except FileExistsError:
                pass
            except OSError:
                shutil.copyfile(path, cached)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return target



# Notebook compilation/execution still materializes JSON, so cap input memory separately.
INPUT_BYTES = 512 * 1024 * 1024
INPUT_NAMES = ("notebook.ipynb", "lifecycle_worker.py", "lifecycle_io.py")

def verified_inputs(root, hashes):
    if set(hashes) != set(INPUT_NAMES):
        raise LifecycleError("unexpected prepared input members")
    paths = {name: safe_file(root, name) for name in INPUT_NAMES}
    if sum(p.stat().st_size for p in paths.values()) > INPUT_BYTES:
        raise LifecycleError("managed inputs exceed 512 MiB bound")
    for name, path in paths.items():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != hashes[name]:
                raise LifecycleError("prepared source changed")
    return paths


# Separate cache scope: a stable namespace under the same explicit private Drive
# parent, not an execution run. The full 256-bit key is also bound in the commit.
ENVIRONMENT_CACHE_KIND_PREFIX = "environment-cache-v1-"
ENVIRONMENT_CACHE_ARCHIVE_BYTES = 4 * 1024**3
ENVIRONMENT_CACHE_MANIFEST_BYTES = 8 * 1024**2
_ENV_CACHE_NAMES = {"environment.ccenv.gz": ENVIRONMENT_CACHE_ARCHIVE_BYTES,
                    "manifest.json": ENVIRONMENT_CACHE_MANIFEST_BYTES}


def environment_cache_namespace(key):
    import re
    if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{64}", key):
        raise LifecycleError("invalid environment cache identity")
    return digest((ENVIRONMENT_CACHE_KIND_PREFIX + key).encode("ascii"))[:32]


def _cache_transfer_remaining(deadline):
    if time.time() >= deadline:
        raise TimeoutError("environment cache transfer exceeded its deadline")


def _cache_ref(ref, maximum):
    import re
    if (not isinstance(ref, dict) or set(ref) != {"id", "bytes", "sha256"}
            or not isinstance(ref["id"], str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", ref["id"])
            or type(ref["bytes"]) is not int or not 0 < ref["bytes"] <= maximum
            or not isinstance(ref["sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", ref["sha256"])):
        raise LifecycleError("invalid environment cache object reference")
    return ref


class EnvironmentCacheStorage:
    """Bounded commit-last, chunked storage using only the worker's Drive lease.

    This is passed as an in-process object to managed notebook control cells.
    It never enters the workload subprocess argv/environment or result metadata.
    """
    def __init__(self, parent, token, *, store_factory=DriveStore):
        self.parent, self.token, self.store_factory = parent, token, store_factory

    def _store(self, key, deadline):
        _cache_transfer_remaining(deadline)
        return self.store_factory(self.parent, environment_cache_namespace(key), self.token,
                                  deadline=deadline, kind_prefix=ENVIRONMENT_CACHE_KIND_PREFIX)

    @staticmethod
    def _catalog(store, kind, maximum):
        records = store.list(kind)
        refs = {}
        for item in records:
            props = item.get("appProperties", {})
            if (props.get("cc_run") != store.run_id
                    or props.get("cc_kind") != ENVIRONMENT_CACHE_KIND_PREFIX + kind):
                raise LifecycleError("environment cache catalog scope mismatch")
            try:
                ref = _cache_ref({"id": item["id"], "bytes": int(item["size"]),
                                  "sha256": props["cc_sha"]}, maximum)
            except (KeyError, TypeError, ValueError) as exc:
                raise LifecycleError("invalid environment cache catalog entry") from exc
            if ref["id"] in refs:
                raise LifecycleError("duplicate environment cache object ID")
            refs[ref["id"]] = (ref, item.get("createdTime", ""))
        return refs

    @staticmethod
    def _read(store, ref):
        body = store.get(ref)
        if len(body) != ref["bytes"] or digest(body) != ref["sha256"]:
            raise LifecycleError("environment cache object integrity mismatch")
        return body

    def load(self, key, destination, deadline, *, timings=None):
        """Read the newest exact-key commit, rejecting out-of-scope member IDs."""
        import shutil
        import tempfile
        store = self._store(key, deadline)
        with _drive_measure(timings, "catalog_seconds"):
            commits = self._catalog(store, "commit", 4 * 1024**2)
        if not commits:
            return False
        ref, _ = max(commits.values(), key=lambda row: (row[1], row[0]["id"]))
        with _drive_measure(timings, "commit_read_verify_seconds"):
            commit = json.loads(self._read(store, ref))
        if (not isinstance(commit, dict) or set(commit) != {"schema", "run_id", "cache_key", "kind", "members"}
                or commit["schema"] != 1 or commit["run_id"] != store.run_id
                or commit["cache_key"] != key or commit["kind"] != "environment-cache-v1"
                or not isinstance(commit["members"], dict) or set(commit["members"]) != set(_ENV_CACHE_NAMES)):
            raise LifecycleError("environment cache commit identity mismatch")
        members = commit["members"]
        with _drive_measure(timings, "catalog_seconds"):
            catalog = self._catalog(store, "member", CHUNK_BYTES)
        total = 0
        for name, member in members.items():
            maximum = _ENV_CACHE_NAMES[name]
            if (not isinstance(member, dict) or set(member) != {"bytes", "sha256", "chunks"}
                    or type(member["bytes"]) is not int or not 0 < member["bytes"] <= maximum
                    or not isinstance(member["sha256"], str) or len(member["sha256"]) != 64
                    or any(c not in "0123456789abcdef" for c in member["sha256"])
                    or not isinstance(member["chunks"], list)
                    or not 1 <= len(member["chunks"]) <= maximum // CHUNK_BYTES + 1):
                raise LifecycleError("invalid environment cache member")
            size = 0
            for chunk in member["chunks"]:
                _cache_ref(chunk, CHUNK_BYTES)
                if chunk["id"] not in catalog or catalog[chunk["id"]][0] != chunk:
                    raise LifecycleError("environment cache member is outside its Drive namespace")
                size += chunk["bytes"]
            if size != member["bytes"]:
                raise LifecycleError("environment cache chunk sizes differ")
            total += size
        destination = Path(destination)
        if os.path.lexists(destination):
            raise LifecycleError("environment cache download destination already exists")
        if shutil.disk_usage(destination.parent).free < total + 128 * 1024**2:
            raise LifecycleError("insufficient environment cache download disk space")
        temporary = Path(tempfile.mkdtemp(prefix=".download-", dir=destination.parent))
        try:
            # Download metadata first to avoid fetching the archive if the full
            # key disagrees. The runtime separately checks the exact identity.
            for name in ("manifest.json", "environment.ccenv.gz"):
                member = members[name]
                check = hashlib.sha256()
                with (temporary / name).open("xb") as stream:
                    for chunk in member["chunks"]:
                        _cache_transfer_remaining(deadline)
                        with _drive_measure(timings, "member_read_verify_seconds"):
                            body = self._read(store, chunk)
                        stream.write(body)
                        check.update(body)
                if check.hexdigest() != member["sha256"]:
                    raise LifecycleError("environment cache member SHA-256 mismatch")
                if name == "manifest.json":
                    meta = json.loads((temporary / name).read_bytes())
                    if (not isinstance(meta, dict) or meta.get("key") != key
                            or not isinstance(meta.get("archive"), dict)
                            or meta["archive"].get("sha256") != members["environment.ccenv.gz"]["sha256"]
                            or meta["archive"].get("bytes") != members["environment.ccenv.gz"]["bytes"]):
                        raise LifecycleError("environment cache manifest disagrees with commit")
            _cache_transfer_remaining(deadline)
            if os.path.lexists(destination):
                raise LifecycleError("environment cache download destination already exists")
            os.rename(temporary, destination)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        if timings is not None:
            timings["verified_download_member_bytes"] = total
        return True

    def save(self, key, source, deadline, *, timings=None):
        """Publish immutable verified members, and publish the commit last."""
        store = self._store(key, deadline)
        source = Path(source)
        metadata_path = safe_file(source, "manifest.json")
        if metadata_path.stat().st_size > ENVIRONMENT_CACHE_MANIFEST_BYTES:
            raise LifecycleError("environment cache manifest exceeds its bound")
        meta = json.loads(metadata_path.read_bytes())
        if not isinstance(meta, dict) or meta.get("key") != key or not isinstance(meta.get("archive"), dict):
            raise LifecycleError("environment cache manifest identity mismatch")
        members = {}
        for name in ("environment.ccenv.gz", "manifest.json"):
            path = safe_file(source, name)
            size = path.stat().st_size
            if not 0 < size <= _ENV_CACHE_NAMES[name]:
                raise LifecycleError("environment cache file exceeds its bound")
            check = hashlib.sha256()
            chunks, total = [], 0
            with path.open("rb") as stream:
                while True:
                    _cache_transfer_remaining(deadline)
                    body = stream.read(CHUNK_BYTES)
                    if not body:
                        break
                    total += len(body)
                    if total > size:
                        raise LifecycleError("environment cache file grew during publication")
                    check.update(body)
                    sha = digest(body)
                    ref = _cache_ref(store.put("member", "environment-cache-chunk-" + sha, body,
                                               timings=timings), CHUNK_BYTES)
                    # DriveStore.put itself reads the remote object back before returning.
                    if ref["bytes"] != len(body) or ref["sha256"] != sha:
                        raise LifecycleError("environment cache chunk publication mismatch")
                    chunks.append(ref)
            if total != size or path.stat().st_size != size:
                raise LifecycleError("environment cache file changed during publication")
            members[name] = {"bytes": total, "sha256": check.hexdigest(), "chunks": chunks}
        archive = members["environment.ccenv.gz"]
        if meta["archive"].get("bytes") != archive["bytes"] or meta["archive"].get("sha256") != archive["sha256"]:
            raise LifecycleError("environment cache archive changed during publication")
        commit = {"schema": 1, "run_id": store.run_id, "cache_key": key,
                  "kind": "environment-cache-v1", "members": members}
        body = encoded(commit)
        _cache_transfer_remaining(deadline)
        if len(body) > 4 * 1024**2:
            raise LifecycleError("environment cache commit exceeds its bound")
        ref = _cache_ref(store.put("commit", "environment-cache-" + key + ".json", body,
                                   timings=timings), 4 * 1024**2)
        if ref["bytes"] != len(body) or ref["sha256"] != digest(body):
            raise LifecycleError("environment cache commit publication mismatch")
        return ref


# Private assets are not prepared notebook members. A content-addressed namespace
# is stable across runs but separated from both run snapshots and environment
# caches. Keep all transfer buffers at CHUNK_BYTES, never the asset's size.
PRIVATE_ASSET_KIND_PREFIX = "private-asset-v1-"
PRIVATE_ASSET_BYTES = 4 * 1024**3
PRIVATE_ASSET_COMMIT_BYTES = 4 * 1024**2
PRIVATE_ASSET_DISK_RESERVE = 128 * 1024**2


PRIVATE_INPUT_COUNT = 64
PRIVATE_INPUT_TOTAL_BYTES = 8 * 1024**3


def private_input_entries(entries):
    """Validate the portable identity list at each managed trust boundary."""
    if not isinstance(entries, list) or not 1 <= len(entries) <= PRIVATE_INPUT_COUNT:
        raise LifecycleError("invalid private input count")
    seen = set()
    total = 0
    reserved = {"con", "prn", "aux", "nul"} | {f"{p}{i}" for p in ("com", "lpt") for i in range(1, 10)}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"target", "bytes", "sha256"}:
            raise LifecycleError("invalid private input identity record")
        target = relative(entry["target"])
        parts = target.split("/")
        if (parts[0].casefold() in {"_colabcola", "outputs"}
                or any(p.rstrip(" .") != p or p.split(".")[0].casefold() in reserved
                       or any(ord(c) < 32 or c in '<>"|?*' for c in p) for p in parts)):
            raise LifecycleError("invalid private input target")
        key = target.casefold()
        if any(key == prior or key.startswith(prior + "/") or prior.startswith(key + "/") for prior in seen):
            raise LifecycleError("private input targets collide")
        seen.add(key)
        total += private_asset_identity(entry["bytes"], entry["sha256"])["bytes"]
    if total > PRIVATE_INPUT_TOTAL_BYTES:
        raise LifecycleError("private input aggregate exceeds 8 GiB")
    return total


def private_input_disk_requirements(manifest):
    entries = manifest["private_inputs"]
    total = private_input_entries(entries)
    remote = manifest.get("remote_inputs", [])
    # Public remote input acquisition also needs disk and a 1 GiB margin.
    remote_total = sum(e["bytes"] for e in remote)
    margin = max(PRIVATE_ASSET_DISK_RESERVE, 1024**3 if remote else 0)
    occupied = [e["path"] for e in manifest.get("files", [])]
    occupied += [e["target"] for e in remote]
    occupied += [e["target"] + ".partial" for e in remote]
    for entry in entries:
        key = entry["target"].casefold()
        if any(key == p.casefold() or key.startswith(p.casefold() + "/")
               or p.casefold().startswith(key + "/") for p in occupied):
            raise LifecycleError("private input collides with bundled or remote input path")
    return {"count": len(entries), "total_bytes": total, "per_file_limit_bytes": PRIVATE_ASSET_BYTES,
            "total_limit_bytes": PRIVATE_INPUT_TOTAL_BYTES, "remote_input_bytes": remote_total,
            "runtime_required_bytes_after_extraction": total + remote_total + margin,
            "runtime_reserve_bytes": margin}


def private_input_receipts(entries, receipts):
    """Bind an exact commit ref to every frozen target; never pass host sources."""
    private_input_entries(entries)
    if not isinstance(receipts, dict) or set(receipts) != {e["target"] for e in entries}:
        raise LifecycleError("private input receipt set differs from frozen targets")
    for entry in entries:
        record = receipts[entry["target"]]
        if (not isinstance(record, dict) or set(record) != {"bytes", "sha256", "reference"}
                or type(record["bytes"]) is not int or record["bytes"] != entry["bytes"]
                or record["sha256"] != entry["sha256"]):
            raise LifecycleError("private input receipt identity differs from frozen target")
        _private_asset_ref(record["reference"], PRIVATE_ASSET_COMMIT_BYTES)
    return receipts


def verify_private_input_result(entries, result):
    """Successful managed completion requires the frozen per-target evidence."""
    total = private_input_entries(entries)
    transport = result.get("transport")
    facts = transport.get("private_inputs", {}) if isinstance(transport, dict) else {}
    expected = [{**entry, "state": "restored"} for entry in entries]
    if (not isinstance(facts, dict) or facts.get("state") != "restored"
            or facts.get("count") != len(entries) or facts.get("total_bytes") != total
            or facts.get("files") != expected
            or type(facts.get("runtime_free_bytes")) is not int
            or type(facts.get("runtime_required_bytes_after_extraction")) is not int
            or type(facts.get("runtime_headroom_bytes")) is not int
            or facts["runtime_required_bytes_after_extraction"] < total + PRIVATE_ASSET_DISK_RESERVE
            or facts["runtime_headroom_bytes"] < 0
            or facts["runtime_headroom_bytes"] != facts["runtime_free_bytes"] - facts["runtime_required_bytes_after_extraction"]):
        raise LifecycleError("private input result evidence differs from frozen job")


def private_asset_identity(size, sha256):
    import re
    if (type(size) is not int or not 0 < size <= PRIVATE_ASSET_BYTES
            or not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256)):
        raise LifecycleError("invalid private asset size or SHA-256")
    return {"bytes": size, "sha256": sha256}


def private_asset_namespace(identity):
    if not isinstance(identity, dict) or set(identity) != {"bytes", "sha256"}:
        raise LifecycleError("invalid private asset identity")
    identity = private_asset_identity(identity["bytes"], identity["sha256"])
    return digest(PRIVATE_ASSET_KIND_PREFIX.encode("ascii") + encoded(identity))[:32]


def _private_asset_remaining(deadline):
    import math
    if type(deadline) not in (int, float) or not math.isfinite(deadline):
        raise LifecycleError("private asset transfer requires a finite deadline")
    if time.time() >= deadline:
        raise TimeoutError("private asset transfer exceeded its deadline")


def _private_asset_object_scope(store, item, kind, *, kind_prefix=PRIVATE_ASSET_KIND_PREFIX):
    if not isinstance(item, dict):
        raise LifecycleError("invalid private asset catalog entry")
    props = item.get("appProperties")
    if (item.get("parents") != [store.parent] or item.get("ownedByMe") is not True
            or item.get("shared") is not False or item.get("trashed") is not False
            or not isinstance(props, dict) or props.get("cc_run") != store.run_id
            or props.get("cc_kind") != kind_prefix + kind):
        raise LifecycleError("private asset object is not owned, unshared and in scope")


def _private_asset_ref(ref, maximum):
    import re
    if (not isinstance(ref, dict) or set(ref) != {"id", "bytes", "sha256"}
            or not isinstance(ref.get("id"), str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", ref["id"])
            or type(ref.get("bytes")) is not int or not 0 < ref["bytes"] <= maximum
            or not isinstance(ref.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", ref["sha256"])):
        raise LifecycleError("invalid private asset object reference")
    return ref


class PrivateAssetStorage:
    """Commit-last private asset transport; no permission mutations or public URLs.

    A caller supplies the already frozen size and SHA-256, a selected owned and
    unshared Drive folder, and a bounded authorization lease. The host can reuse
    an existing commit without uploading or downloading its asset bytes. Restore
    verifies each chunk and the full asset before atomically exposing a file.
    """
    def __init__(self, parent, token, *, store_factory=DriveStore):
        self.parent, self.token, self.store_factory = parent, token, store_factory

    def _store(self, identity, deadline):
        _private_asset_remaining(deadline)
        store = self.store_factory(self.parent, private_asset_namespace(identity), self.token,
                                   deadline=deadline, kind_prefix=PRIVATE_ASSET_KIND_PREFIX)
        self._check_parent(store)
        return store

    @staticmethod
    def _check_parent(store):
        fields = "id,mimeType,ownedByMe,shared,trashed,capabilities(canAddChildren)"
        value = json.loads(store.api("GET", "drive/v3/files/" + store.parent + "?" +
                                    urllib.parse.urlencode({"fields": fields})))
        if (not isinstance(value, dict) or value.get("id") != store.parent
                or value.get("mimeType") != "application/vnd.google-apps.folder"
                or value.get("ownedByMe") is not True or value.get("shared") is not False
                or value.get("trashed") is not False
                or value.get("capabilities", {}).get("canAddChildren") is not True):
            raise LifecycleError("private asset storage requires an owned, unshared, writable Drive folder")

    @staticmethod
    def _catalog(store, kind, maximum, *, kind_prefix=PRIVATE_ASSET_KIND_PREFIX):
        refs = {}
        for item in store.list(kind):
            _private_asset_object_scope(store, item, kind, kind_prefix=kind_prefix)
            try:
                ref = _private_asset_ref({"id": item["id"], "bytes": int(item["size"]),
                                          "sha256": item["appProperties"]["cc_sha"]}, maximum)
            except (KeyError, TypeError, ValueError) as exc:
                raise LifecycleError("invalid private asset catalog entry") from exc
            if ref["id"] in refs:
                raise LifecycleError("duplicate private asset catalog object")
            created = item.get("createdTime", "")
            if not isinstance(created, str):
                raise LifecycleError("invalid private asset creation time")
            refs[ref["id"]] = (ref, created)
        return refs

    @staticmethod
    def _read(store, ref):
        body = store.get(ref)
        if len(body) != ref["bytes"] or digest(body) != ref["sha256"]:
            raise LifecycleError("private asset object integrity mismatch")
        return body

    @staticmethod
    def _check_reference(store, kind, ref, *, kind_prefix=PRIVATE_ASSET_KIND_PREFIX):
        # A plan-bound receipt can predate Drive search indexing. Verify the
        # exact object's metadata rather than interpreting catalogue lag as loss.
        fields = "id,size,appProperties,parents,ownedByMe,shared,trashed"
        try:
            item = json.loads(store.api("GET", "drive/v3/files/" + ref["id"] + "?" +
                                        urllib.parse.urlencode({"fields": fields})))
            _private_asset_object_scope(store, item, kind, kind_prefix=kind_prefix)
            if (item.get("id") != ref["id"] or int(item["size"]) != ref["bytes"]
                    or item["appProperties"]["cc_sha"] != ref["sha256"]):
                raise LifecycleError("private asset reference identity differs")
        except (LifecycleError, KeyError, TypeError, ValueError) as exc:
            raise LifecycleError("private asset reference is outside its scope or invalid") from exc

    def _find(self, store, identity, reference=None):
        exact = reference is not None
        if exact:
            reference = _private_asset_ref(reference, PRIVATE_ASSET_COMMIT_BYTES)
            self._check_reference(store, "commit", reference)
        else:
            commits = self._catalog(store, "commit", PRIVATE_ASSET_COMMIT_BYTES)
            if not commits:
                return None
            reference, _ = max(commits.values(), key=lambda row: (row[1], row[0]["id"]))
        commit = json.loads(self._read(store, reference))
        if (not isinstance(commit, dict) or set(commit) != {"schema", "kind", "run_id", "asset", "chunks"}
                or type(commit["schema"]) is not int or commit["schema"] != 1
                or commit["kind"] != "private-asset-v1" or commit["run_id"] != store.run_id
                or not isinstance(commit["asset"], dict) or type(commit["asset"].get("bytes")) is not int
                or commit["asset"] != identity or not isinstance(commit["chunks"], list)
                or len(commit["chunks"]) != (identity["bytes"] + CHUNK_BYTES - 1) // CHUNK_BYTES):
            raise LifecycleError("private asset commit identity mismatch")
        members = self._catalog(store, "member", CHUNK_BYTES)
        remaining = identity["bytes"]
        for chunk in commit["chunks"]:
            _private_asset_ref(chunk, CHUNK_BYTES)
            if chunk["bytes"] != min(remaining, CHUNK_BYTES):
                raise LifecycleError("private asset chunk is invalid or outside its scope")
            if chunk["id"] not in members and exact:
                self._check_reference(store, "member", chunk)
            elif chunk["id"] not in members or members[chunk["id"]][0] != chunk:
                raise LifecycleError("private asset chunk is invalid or outside its scope")
            remaining -= chunk["bytes"]
        if remaining:
            raise LifecycleError("private asset chunk sizes differ")
        return {"reference": reference, "commit": commit}

    def inspect(self, identity, deadline, *, reference=None):
        """Return verified commit/catalog evidence, not a full content readback."""
        return self._find(self._store(identity, deadline), identity, reference)

    def ensure(self, source, identity, deadline):
        """Reuse an exact committed asset, or stream source and publish last.

        On a hit the frozen asset, not mutable local source bytes, is reused.
        The caller is responsible for freezing local source identity in its plan.
        A malformed/corrupt existing commit is an error, not silently replaced.
        """
        import stat
        store = self._store(identity, deadline)
        existing = self._find(store, identity)
        if existing is not None:
            return {"state": "reused", "confirmed_uploaded_bytes": 0, **existing}
        if source is None:
            raise LifecycleError("private asset is not committed and no local source is available")
        # A prior interrupted publication may have left chunks. Refuse any
        # shared or foreign catalog entries before deduplicating them.
        self._catalog(store, "member", CHUNK_BYTES)
        path = Path(source)
        if path.is_symlink() or not path.is_file():
            raise LifecycleError("private asset source must be a regular file")
        chunks, total = [], 0
        check = hashlib.sha256()
        with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) |
                              getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)), "rb") as stream:
            initial = os.fstat(stream.fileno())
            if not stat.S_ISREG(initial.st_mode) or initial.st_size != identity["bytes"]:
                raise LifecycleError("private asset source size differs from frozen identity")
            # Do not upload a known-mismatched local file. Hash once before any
            # writes and again during transfer to detect concurrent changes.
            hashed = 0
            while hashed < identity["bytes"]:
                _private_asset_remaining(deadline)
                body = stream.read(min(CHUNK_BYTES, identity["bytes"] - hashed))
                if not body:
                    raise LifecycleError("private asset source truncated during verification")
                check.update(body)
                hashed += len(body)
            if stream.read(1) or check.hexdigest() != identity["sha256"]:
                raise LifecycleError("private asset source differs from frozen identity")
            stream.seek(0)
            check = hashlib.sha256()
            while total < identity["bytes"]:
                _private_asset_remaining(deadline)
                expected = min(CHUNK_BYTES, identity["bytes"] - total)
                body = stream.read(expected)
                if len(body) != expected:
                    raise LifecycleError("private asset source truncated during publication")
                total += len(body)
                check.update(body)
                sha = digest(body)
                ref = _private_asset_ref(store.put("member", "private-asset-chunk-" + sha, body), CHUNK_BYTES)
                if ref["bytes"] != len(body) or ref["sha256"] != sha:
                    raise LifecycleError("private asset chunk publication mismatch")
                chunks.append(ref)
            if stream.read(1) or os.fstat(stream.fileno()).st_size != initial.st_size or check.hexdigest() != identity["sha256"]:
                raise LifecycleError("private asset source differs from frozen identity")
        _private_asset_remaining(deadline)
        self._check_parent(store)
        commit = {"schema": 1, "kind": "private-asset-v1", "run_id": store.run_id,
                  "asset": dict(identity), "chunks": chunks}
        body = encoded(commit)
        if len(body) > PRIVATE_ASSET_COMMIT_BYTES:
            raise LifecycleError("private asset commit exceeds its bound")
        reference = _private_asset_ref(store.put("commit", "private-asset-" + identity["sha256"] + ".json", body),
                                       PRIVATE_ASSET_COMMIT_BYTES)
        if reference["bytes"] != len(body) or reference["sha256"] != digest(body):
            raise LifecycleError("private asset commit publication mismatch")
        snapshot = self._find(store, identity, reference)
        if snapshot["commit"] != commit:
            raise LifecycleError("published private asset commit differs")
        return {"state": "published", **snapshot,
                "confirmed_uploaded_bytes": getattr(store, "private_asset_uploaded_bytes", 0)}

    def restore(self, identity, destination, deadline, *, reference=None):
        """Restore the exact asset to a new file; never overwrite a target."""
        import shutil
        import tempfile
        store = self._store(identity, deadline)
        snapshot = self._find(store, identity, reference)
        if snapshot is None:
            raise LifecycleError("private asset commit is unavailable")
        destination = Path(destination)
        if (os.path.lexists(destination) or not destination.parent.is_dir()
                or destination.parent.is_symlink()):
            raise LifecycleError("private asset destination must be new in a real directory")
        if shutil.disk_usage(destination.parent).free < identity["bytes"] + PRIVATE_ASSET_DISK_RESERVE:
            raise LifecycleError("insufficient private asset restoration disk space")
        fd, temporary = tempfile.mkstemp(prefix=".private-asset-", dir=destination.parent)
        temporary = Path(temporary)
        try:
            check = hashlib.sha256()
            total = 0
            with os.fdopen(fd, "wb") as output:
                for chunk in snapshot["commit"]["chunks"]:
                    _private_asset_remaining(deadline)
                    body = self._read(store, chunk)
                    output.write(body)
                    total += len(body)
                    check.update(body)
                if total != identity["bytes"] or check.hexdigest() != identity["sha256"]:
                    raise LifecycleError("private asset SHA-256 or size mismatch")
                output.flush()
                os.fsync(output.fileno())
            _private_asset_remaining(deadline)
            # An atomic exclusive link exposes only verified bytes, even if a
            # competing writer creates the destination after the initial check.
            # No overwrite fallback on filesystems lacking hardlink support.
            os.link(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return {"state": "restored", "bytes": total, "sha256": check.hexdigest()}


# Native wheel lookup is independent of the full-prefix cache. Wheel bytes use
# the already verified content-addressed private asset protocol; only the small
# build-key index has a new namespace. Do not mix the index with run snapshots.
NATIVE_WHEEL_CACHE_KIND_PREFIX = "native-wheel-cache-v1-"
NATIVE_WHEEL_CACHE_BYTES = 256 * 1024**2
NATIVE_WHEEL_CACHE_INDEX_BYTES = 16 * 1024


def native_wheel_cache_namespace(key):
    import re
    if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key):
        raise LifecycleError("invalid native wheel build key")
    return digest((NATIVE_WHEEL_CACHE_KIND_PREFIX + key).encode("ascii"))[:32]


def native_wheel_identity(value):
    import re
    if not isinstance(value, dict) or set(value) != {"filename", "bytes", "sha256"}:
        raise LifecycleError("invalid native wheel identity")
    filename = value["filename"]
    # This boundary validates only a safe basename and structural wheel name.
    # Actual distribution/version/tags and archive contents must be checked
    # independently against the named interpreter before installing anything.
    if (not isinstance(filename, str) or len(filename) > 240
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*\.whl", filename)
            or len(filename[:-4].split("-")) not in (5, 6)
            or any(not part for part in filename[:-4].split("-"))
            or re.fullmatch(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])",
                            filename.split(".", 1)[0], re.IGNORECASE)):
        raise LifecycleError("invalid native wheel filename")
    if type(value["bytes"]) is not int or not 0 < value["bytes"] <= NATIVE_WHEEL_CACHE_BYTES:
        raise LifecycleError("native wheel exceeds its byte bound")
    return {"filename": filename, **private_asset_identity(value["bytes"], value["sha256"])}


def _native_wheel_build_seconds(value):
    import math
    if type(value) not in (int, float) or not 0 <= value <= 86400 or not math.isfinite(value):
        raise LifecycleError("invalid native wheel build duration")
    return value


def _native_wheel_stat_identity(info, *, cross_api=False, windows=None):
    # Windows CPython path stat and descriptor fstat can expose different
    # meanings for ctime. Compare creation time across those APIs, and retain
    # ctime when comparing successive observations from the SAME API.
    # See https://github.com/python/cpython/issues/157671.
    windows = os.name == "nt" if windows is None else windows
    stamp = getattr(info, "st_birthtime_ns", None) if windows and cross_api else info.st_ctime_ns
    if stamp is None or not info.st_ino:
        raise LifecycleError("native wheel source identity unavailable")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, stamp)


def _native_wheel_verify_source(source, wheel, deadline):
    import stat
    source = Path(source)
    _private_asset_remaining(deadline)
    def regular(info):
        return (stat.S_ISREG(info.st_mode) and
                not (getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)))
    if source.name != wheel["filename"]:
        raise LifecycleError("native wheel source must be a matching regular file")
    before = source.lstat()
    if not regular(before):
        raise LifecycleError("native wheel source must be a matching regular file")
    with os.fdopen(os.open(source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) |
                          getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)), "rb") as stream:
        initial = os.fstat(stream.fileno())
        if (not regular(initial) or initial.st_size != wheel["bytes"]
                or _native_wheel_stat_identity(initial, cross_api=True) != _native_wheel_stat_identity(before, cross_api=True)):
            raise LifecycleError("native wheel source size, type or identity differs")
        remaining = wheel["bytes"]
        check = hashlib.sha256()
        while remaining:
            _private_asset_remaining(deadline)
            block = stream.read(min(remaining, CHUNK_BYTES))
            if not block:
                raise LifecycleError("native wheel source truncated")
            remaining -= len(block)
            check.update(block)
        final = os.fstat(stream.fileno())
        current = source.lstat()
        if (stream.read(1) or check.hexdigest() != wheel["sha256"]
                or not regular(current)
                or _native_wheel_stat_identity(final) != _native_wheel_stat_identity(initial)
                or _native_wheel_stat_identity(current) != _native_wheel_stat_identity(before)
                or _native_wheel_stat_identity(current, cross_api=True) != _native_wheel_stat_identity(final, cross_api=True)):
            raise LifecycleError("native wheel source differs from verified identity")
    _private_asset_remaining(deadline)


class NativeWheelCacheStorage:
    """Private build-key index and content-addressed wheel payload transport.

    No build or install occurs here. The caller computes a compatibility-bound
    key and verifies wheel format, interpreter tags and ABI before installation.
    All operations use the same explicit owned, unshared parent and lease.
    """

    def __init__(self, parent, token, *, store_factory=DriveStore):
        self.parent, self.token, self.store_factory = parent, token, store_factory
        self.assets = PrivateAssetStorage(parent, token, store_factory=store_factory)

    def _store(self, key, deadline):
        _private_asset_remaining(deadline)
        store = self.store_factory(self.parent, native_wheel_cache_namespace(key), self.token,
                                   deadline=deadline, kind_prefix=NATIVE_WHEEL_CACHE_KIND_PREFIX)
        PrivateAssetStorage._check_parent(store)
        return store

    @staticmethod
    def _asset_identity(wheel):
        return {name: wheel[name] for name in ("bytes", "sha256")}

    def _index(self, store, key, reference=None):
        if reference is None:
            rows = PrivateAssetStorage._catalog(store, "commit", NATIVE_WHEEL_CACHE_INDEX_BYTES,
                                                kind_prefix=NATIVE_WHEEL_CACHE_KIND_PREFIX)
            if not rows:
                return None
            reference, _ = max(rows.values(), key=lambda row: (row[1], row[0]["id"]))
        reference = _private_asset_ref(reference, NATIVE_WHEEL_CACHE_INDEX_BYTES)
        # Recheck the exact object, including when a new commit has not yet
        # appeared in the eventually consistent catalogue.
        PrivateAssetStorage._check_reference(store, "commit", reference,
                                             kind_prefix=NATIVE_WHEEL_CACHE_KIND_PREFIX)
        try:
            commit = json.loads(PrivateAssetStorage._read(store, reference))
        except (ValueError, RecursionError) as exc:
            raise LifecycleError("invalid native wheel index document") from exc
        if (not isinstance(commit, dict)
                or set(commit) != {"schema", "kind", "run_id", "key", "wheel", "asset_reference", "build_seconds"}
                or type(commit["schema"]) is not int or commit["schema"] != 1
                or commit["kind"] != "native-wheel-cache-v1" or commit["run_id"] != store.run_id
                or commit["key"] != key):
            raise LifecycleError("native wheel index identity mismatch")
        native_wheel_identity(commit["wheel"])
        _private_asset_ref(commit["asset_reference"], PRIVATE_ASSET_COMMIT_BYTES)
        _native_wheel_build_seconds(commit["build_seconds"])
        return {"reference": reference, "commit": commit}

    def inspect(self, key, deadline):
        """Return scoped index/asset metadata, not evidence of downloaded bytes."""
        row = self._index(self._store(key, deadline), key)
        if row is not None:
            commit = row["commit"]
            self.assets.inspect(self._asset_identity(commit["wheel"]), deadline,
                                reference=commit["asset_reference"])
        return row

    def restore(self, key, directory, deadline):
        """Restore verified wheel bytes under a new name in an owned directory."""
        directory = Path(directory)
        if not directory.is_dir() or directory.is_symlink():
            raise LifecycleError("native wheel restoration requires a real directory")
        row = self._index(self._store(key, deadline), key)
        if row is None:
            return None
        commit = row["commit"]
        wheel = commit["wheel"]
        result = self.assets.restore(self._asset_identity(wheel), directory / wheel["filename"],
                                     deadline, reference=commit["asset_reference"])
        if result != {"state": "restored", **self._asset_identity(wheel)}:
            raise LifecycleError("native wheel restoration identity differs")
        return {"state": "restored", **row}

    def publish(self, key, source, wheel, build_seconds, deadline):
        """Verify source, commit exact payload, then publish the small index last."""
        import tempfile
        wheel = native_wheel_identity(wheel)
        _native_wheel_build_seconds(build_seconds)
        _native_wheel_verify_source(source, wheel, deadline)
        store = self._store(key, deadline)
        existing = self._index(store, key)
        identity = self._asset_identity(wheel)
        if existing is not None:
            commit = existing["commit"]
            if commit["wheel"] != wheel:
                raise LifecycleError("native wheel build key already indexes a different artifact")
            # Existing index metadata alone does not prove its wheel bytes
            # remain readable. Reverify the complete payload before reuse.
            with tempfile.TemporaryDirectory(prefix=".native-wheel-check-", dir=Path(source).parent) as tmp:
                self.assets.restore(identity, Path(tmp) / wheel["filename"], deadline,
                                    reference=commit["asset_reference"])
            return {"state": "already_published", "confirmed_uploaded_bytes": 0, **existing}
        asset = self.assets.ensure(source, identity, deadline)
        if asset["state"] == "reused":
            # A reused asset's catalogue is not proof that its content remains
            # readable. Verify the complete existing bytes before indexing it.
            with tempfile.TemporaryDirectory(prefix=".native-wheel-check-", dir=Path(source).parent) as tmp:
                self.assets.restore(identity, Path(tmp) / wheel["filename"], deadline,
                                    reference=asset["reference"])
        elif asset["state"] != "published":
            raise LifecycleError("native wheel asset publication was not verified")
        commit = {"schema": 1, "kind": "native-wheel-cache-v1", "run_id": store.run_id,
                  "key": key, "wheel": wheel, "asset_reference": asset["reference"],
                  "build_seconds": build_seconds}
        body = encoded(commit)
        _private_asset_remaining(deadline)
        if len(body) > NATIVE_WHEEL_CACHE_INDEX_BYTES:
            raise LifecycleError("native wheel index exceeds its bound")
        PrivateAssetStorage._check_parent(store)
        reference = _private_asset_ref(store.put("commit", "native-wheel-" + key + ".json", body),
                                       NATIVE_WHEEL_CACHE_INDEX_BYTES)
        if reference["bytes"] != len(body) or reference["sha256"] != digest(body):
            raise LifecycleError("native wheel index publication mismatch")
        verified = self._index(store, key, reference)
        if verified["commit"] != commit:
            raise LifecycleError("published native wheel index differs")
        return {"state": "published", "confirmed_uploaded_bytes": asset["confirmed_uploaded_bytes"],
                **verified}
