"""Bounded metadata-only recovery inventory for failed jobs, embedded in notebooks."""
import fnmatch
import hashlib
import os
import stat
import sys
import threading
import time

_COLABCOLA_INVENTORY_SECONDS = 2.0
_COLABCOLA_INVENTORY_ENTRIES = 16384
_COLABCOLA_INVENTORY_FILES = 1024
_COLABCOLA_INVENTORY_HASH_BYTES = 16 * 1024 * 1024
_COLABCOLA_INVENTORY_PATH_BYTES = 1024
_COLABCOLA_INVENTORY_DEPTH = 32
_COLABCOLA_INVENTORY_PATTERNS = 128


def _colabcola_inventory_result(state, files=(), limitations=()):
    files = sorted(files, key=lambda item: item["path"])
    return {"schema": 1, "scope": "declared_files_excluded_from_final_archive",
            "state": state, "file_count": len(files), "bytes": sum(f["size"] for f in files),
            "hashed_files": sum(f["sha256"] is not None for f in files),
            "files": files, "limitations": sorted(set(limitations))}


def _colabcola_inventory_mount_id(fd):
    """Linux mount identity of an open descriptor, not the inode's device ID."""
    try:
        with open("/proc/self/fdinfo/" + str(fd), "rb") as stream:
            data = stream.read(4097)
        if len(data) <= 4096:
            for line in data.splitlines():
                key, sep, value = line.partition(b":")
                if key == b"mnt_id" and sep and value.strip().isdigit():
                    number = int(value.strip())
                    if number > 0:
                        return number
    except (OSError, ValueError):
        pass
    return None


def _colabcola_inventory_scan(root, declarations, deadline, *,
                              max_entries=_COLABCOLA_INVENTORY_ENTRIES,
                              max_files=_COLABCOLA_INVENTORY_FILES,
                              hash_bytes=_COLABCOLA_INVENTORY_HASH_BYTES,
                              root_identity=None):
    """Walk only matching prefixes; never recurse through links or reparse points."""
    files, limitations = [], set()
    entries = 0
    budget = hash_bytes
    fd_mode = (os.scandir in os.supports_fd and os.open in os.supports_dir_fd
               and os.stat in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW")
               and hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NONBLOCK"))
    mount_mode = fd_mode and sys.platform.startswith("linux") and hasattr(os, "O_PATH")
    root_mount = None

    def unsafe_reason(info):
        if stat.S_ISLNK(info.st_mode):
            return "symlink_entry"
        if getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400):
            return "reparse_point_entry"
        return None

    def reject(reason):
        # Retain the historical aggregate code as well as a specific reason.
        limitations.update(("unsafe_entry", reason))

    def same_boundary(fd, info):
        if mount_mode:
            mount = _colabcola_inventory_mount_id(fd)
            if mount is None or root_mount is None:
                reject("mount_identity_unavailable")
                return False
            if mount != root_mount:
                reject("mount_boundary")
                return False
            # Overlayfs can expose differing st_dev for non-directory inodes
            # on the SAME mount. Device/inode still bind each object's identity.
            return True
        if info.st_dev != root_info.st_dev:
            reject("device_boundary")
            return False
        return True

    def identity(info):
        return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
                info.st_mtime_ns, info.st_ctime_ns, info.st_nlink)

    def expired():
        if time.monotonic() >= deadline:
            limitations.add("deadline")
            return True
        return False

    def expand(states):
        # '**' consumes zero or more non-hidden path components. Keep states
        # deduplicated, including for overlapping declarations.
        expanded = set(states)
        for parts in states:
            while parts and parts[0] == "**":
                parts = parts[1:]
                expanded.add(parts)
        return expanded

    def advance(states, name):
        matched, file_match = set(), False
        for parts in states:
            if not parts or (name.startswith(".") and not parts[0].startswith(".")):
                continue
            if parts[0] == "**":
                matched.add(parts)
                file_match = file_match or all(part == "**" for part in parts)
            elif fnmatch.fnmatch(name, parts[0]):
                matched.add(parts[1:])
                file_match = file_match or len(parts) == 1
        # Zero-length recursive suffixes apply to directories, not a file
        # matched as the prefix of a pattern such as 'regular-file/**'.
        return expand(matched), file_match

    def content_hash(parent_fd, name, info, pinned=None):
        nonlocal budget
        if not fd_mode:
            return None, "unavailable"
        if info.st_nlink != 1:
            return None, "hardlinked"
        if info.st_size > budget:
            return None, "budget"
        if expired():
            return None, "deadline"
        fd = None
        try:
            # On Linux, reopen only the already-pinned, verified regular file;
            # a pathname race cannot substitute a device or FIFO at this point.
            if pinned is not None:
                fd = os.open("/proc/self/fd/" + str(pinned), os.O_RDONLY | os.O_NONBLOCK)
            else:
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
            before = os.fstat(fd)
            if unsafe_reason(before) or not stat.S_ISREG(before.st_mode) or identity(before) != identity(info):
                limitations.add("file_changed")
                return None, "changed"
            if not same_boundary(fd, before):
                return None, "error"
            hasher = hashlib.sha256()
            remaining = info.st_size
            while remaining:
                if expired():
                    return None, "deadline"
                block = os.read(fd, min(256 * 1024, remaining))
                budget -= len(block)
                if not block:
                    limitations.add("file_changed")
                    return None, "changed"
                hasher.update(block)
                remaining -= len(block)
            after = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            if identity(os.fstat(fd)) != identity(info) or identity(after) != identity(info):
                limitations.add("file_changed")
                return None, "changed"
            return hasher.hexdigest(), "verified"
        except OSError:
            limitations.add("file_unreadable_or_changed")
            return None, "error"
        finally:
            if fd is not None:
                os.close(fd)

    def walk(directory, prefix, states, parent_fd, name, expected, depth):
        nonlocal entries, root_mount
        if expired():
            return
        if depth > _COLABCOLA_INVENTORY_DEPTH:
            limitations.add("depth_limit")
            return
        handle = None
        try:
            if fd_mode:
                flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK
                handle = os.open(name if parent_fd is not None else directory, flags, dir_fd=parent_fd)
                before = os.fstat(handle)
            else:
                before = os.lstat(directory)
            if unsafe_reason(before) or not stat.S_ISDIR(before.st_mode) or identity(before) != identity(expected):
                limitations.add("directory_changed_or_unsafe")
                return
            if mount_mode and depth == 0:
                root_mount = _colabcola_inventory_mount_id(handle)
            if not same_boundary(handle, before):
                return
            with os.scandir(handle if fd_mode else directory) as children:
                for entry in children:
                    if expired():
                        break
                    if entries >= max_entries:
                        limitations.add("entry_limit")
                        break
                    entries += 1
                    following, file_match = advance(states, entry.name)
                    if not following:
                        continue
                    relative = prefix + entry.name
                    if (not entry.name.isprintable() or ":" in entry.name or "\\" in entry.name
                            or len(relative.encode("utf-8", errors="surrogatepass")) > _COLABCOLA_INVENTORY_PATH_BYTES):
                        limitations.add("unsafe_or_long_path")
                        continue
                    try:
                        info = (os.stat(entry.name, dir_fd=handle, follow_symlinks=False)
                                if fd_mode else os.lstat(entry.path))
                    except OSError:
                        limitations.add("entry_unreadable_or_changed")
                        continue
                    reason = unsafe_reason(info)
                    if reason:
                        reject(reason)
                        continue
                    if not mount_mode and not same_boundary(None, info):
                        continue
                    if stat.S_ISDIR(info.st_mode):
                        deeper = {parts for parts in following if parts}
                        if deeper:
                            walk(directory / entry.name, relative + "/", deeper, handle, entry.name, info, depth + 1)
                    elif file_match:
                        if not stat.S_ISREG(info.st_mode):
                            reject("nonregular_entry")
                            continue
                        if len(files) >= max_files:
                            limitations.add("file_limit")
                            break
                        pinned = None
                        try:
                            if mount_mode:
                                # O_PATH does not open the object for reading, including
                                # when a malicious replacement has become a special file.
                                pinned = os.open(entry.name, os.O_PATH | os.O_NOFOLLOW, dir_fd=handle)
                                actual = os.fstat(pinned)
                                if unsafe_reason(actual) or not stat.S_ISREG(actual.st_mode) or identity(actual) != identity(info):
                                    limitations.add("file_changed")
                                    continue
                                if not same_boundary(pinned, actual):
                                    continue
                            sha, status = content_hash(handle, entry.name, info, pinned)
                            files.append({"path": relative, "size": info.st_size,
                                          "sha256": sha, "hash_status": status})
                        except OSError:
                            limitations.add("entry_unreadable_or_changed")
                        finally:
                            if pinned is not None:
                                os.close(pinned)
                    if "entry_limit" in limitations or "file_limit" in limitations:
                        break
            current = (os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
                       if fd_mode and parent_fd is not None else os.lstat(directory))
            if identity(current) != identity(expected) or (fd_mode and identity(os.fstat(handle)) != identity(expected)):
                limitations.add("directory_changed_or_unsafe")
        except OSError:
            limitations.add("directory_unreadable_or_changed")
        finally:
            if handle is not None:
                os.close(handle)

    if not declarations:
        return _colabcola_inventory_result("complete")
    if expired():
        return _colabcola_inventory_result("unavailable", limitations=limitations)
    states = set()
    if len(declarations) > _COLABCOLA_INVENTORY_PATTERNS:
        limitations.add("pattern_limit")
    for declaration in declarations[:_COLABCOLA_INVENTORY_PATTERNS]:
        pattern = declaration["pattern"]
        if len(pattern) > _COLABCOLA_INVENTORY_PATH_BYTES:
            limitations.add("pattern_limit_or_unsafe")
            continue
        parts = tuple(pattern.split("/"))
        if (len(parts) > _COLABCOLA_INVENTORY_DEPTH
                or any(part in ("", ".", "..") or "\\" in part or ":" in part for part in parts)):
            limitations.add("pattern_limit_or_unsafe")
            continue
        states.add(parts)
    try:
        root_info = os.lstat(root)
        if (unsafe_reason(root_info) or not stat.S_ISDIR(root_info.st_mode)
                or (root_identity is not None and (root_info.st_dev, root_info.st_ino) != root_identity)):
            return _colabcola_inventory_result("unavailable", limitations={"unsafe_job_root"})
    except OSError:
        return _colabcola_inventory_result("unavailable", limitations={"job_root_unavailable"})
    if states:
        walk(root, "", expand(states), None, None, root_info, 0)
    return _colabcola_inventory_result("partial" if limitations else "complete", files, limitations)


def _colabcola_discarded_outputs(root, declarations, *, root_identity, lifecycle_deadline=None,
                                 execution_facts=None):
    if not declarations:
        return _colabcola_inventory_result("complete")
    if root_identity is None:
        return _colabcola_inventory_result("unavailable", limitations={"job_root_not_verified"})
    allowance = _COLABCOLA_INVENTORY_SECONDS
    if lifecycle_deadline is not None:
        allowance = min(allowance, lifecycle_deadline - time.time() - 10)
    if allowance <= 0:
        return _colabcola_inventory_result("unavailable", limitations={"finalization_budget"})
    deadline = time.monotonic() + allowance
    result = []

    def collect():
        try:
            result.append(_colabcola_inventory_scan(root, declarations, deadline,
                                                    root_identity=root_identity))
        except Exception:
            # Inventory is advisory and cannot replace the primary failure.
            result.append(_colabcola_inventory_result("unavailable", limitations={"scan_failed"}))

    try:
        thread = threading.Thread(target=collect, daemon=True, name="colabcola-failed-output-inventory")
        thread.start()
        thread.join(timeout=max(0.0, deadline - time.monotonic()))
    except Exception:
        return _colabcola_inventory_result("unavailable", limitations={"scan_failed"})
    if thread.is_alive() or not result:
        # A stuck OS operation cannot consume the rest of finalization.
        return _colabcola_inventory_result("unavailable", limitations={"scan_did_not_finish"})
    value = result[0]
    facts = execution_facts or {}
    if facts.get("kill_requested") and (not facts.get("leader_reaped") or facts.get("group_kill_error")):
        value["limitations"] = sorted(set(value["limitations"] + ["workload_termination_unconfirmed"]))
        if value["state"] == "complete":
            value["state"] = "partial"
    return value
