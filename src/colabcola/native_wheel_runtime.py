"""Selective native-wheel admission and provisioning for named environments.

Only standard-library code executes in the trusted control interpreter.
The probe strings run with the actual selected environment's Python -I,
not the controller's interpreter. No Drive capability enters a subprocess.
"""
import base64
import contextlib
import csv
import email.parser
import hashlib
import io
import json
import os
import pathlib
import re
import stat
import struct
import shutil
import time
import zipfile


_CC_NATIVE_WHEEL_BYTES = 256 * 1024**2
_CC_NATIVE_EXPANDED_BYTES = 1024**3
_CC_NATIVE_WHEEL_ENTRIES = 20_000
_CC_NATIVE_DIRECTORY_BYTES = 16 * 1024**2
_CC_NATIVE_METADATA_BYTES = 8 * 1024**2
_CC_NATIVE_BLOCK = 1024**2


class NativeWheelAdmissionError(RuntimeError):
    """A wheel or compatibility observation does not establish safe reuse."""


def _cc_native_require(condition, message):
    if not condition:
        raise NativeWheelAdmissionError(message)


def _cc_native_remaining(deadline):
    _cc_native_require(type(deadline) in (int, float) and 0 < deadline < 253402300800,
                       "native wheel requires a finite absolute deadline")
    remaining = deadline - time.time()
    if remaining <= 0:
        raise TimeoutError("native wheel admission exceeded its deadline")
    return remaining


def _cc_native_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _cc_native_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def _cc_native_key_digest(value):
    return hashlib.sha256(_cc_native_json(value)).hexdigest()


def _cc_native_cpu_models(cpuinfo):
    """Identify every visible CPU model and flags, without CPU serials/IDs.

    Do not assume the intersection of flags alone identifies -march=native
    code generation. Core counts and clocks are not ABI evidence.
    """
    _cc_native_require(isinstance(cpuinfo, str) and len(cpuinfo) <= 4 * 1024**2,
                       "native wheel CPU inventory exceeds its bound")
    models = {}
    for block in re.split(r"\n\s*\n", cpuinfo.strip()):
        row = {}
        for line in block.splitlines():
            name, sep, value = line.partition(":")
            if sep and name.strip() in {"processor", "vendor_id", "cpu family", "model", "stepping", "flags"}:
                name = name.strip()
                _cc_native_require(name not in row, "ambiguous CPU inventory")
                row[name] = value.strip()
        if not row:
            continue
        _cc_native_require(set(row) == {"processor", "vendor_id", "cpu family", "model", "stepping", "flags"}
                           and re.fullmatch(r"\d+", row["processor"]) is not None
                           and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", row["vendor_id"]) is not None
                           and all(re.fullmatch(r"\d{1,6}", row[name]) is not None
                                   for name in ("cpu family", "model", "stepping")),
                           "incomplete native wheel CPU identity")
        flags = sorted(set(row["flags"].split()))
        _cc_native_require(bool(flags) and len(flags) <= 4096
                           and all(re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", flag) for flag in flags),
                           "invalid native wheel CPU flags")
        model = {"vendor": row["vendor_id"], "family": int(row["cpu family"]),
                 "model": int(row["model"]), "stepping": int(row["stepping"]), "flags": flags}
        models[_cc_native_json(model)] = model
    _cc_native_require(bool(models) and len(models) <= 128, "native wheel CPU identity unavailable")
    return [models[key] for key in sorted(models)]


def _cc_native_source_target(source):
    _cc_native_require(isinstance(source, str) and source.startswith("./") and 2 < len(source) <= 1024,
                       "native wheel build source must be a packaged ./directory")
    target = source[2:]
    _cc_native_require("\\" not in target and ":" not in target
                       and all(c >= " " and c != "\x7f" for c in target)
                       and all(part not in ("", ".", "..") and not part.endswith((" ", "."))
                               for part in target.split("/"))
                       and target.split("/")[0].casefold() not in {"_colabcola", "outputs"},
                       "invalid native wheel source directory")
    return target


def _cc_native_verify_source_tree(job_root, source, manifest, deadline, *, copy_to=None):
    """Check the selected directory against frozen member bytes before lookup.

    Do not treat a generated build directory, symlink, or later acquired input
    inside the source tree as a cacheable frozen member.
    """
    _cc_native_remaining(deadline)
    target = _cc_native_source_target(source)
    root = pathlib.Path(job_root).resolve(strict=True)
    selected = root
    for part in target.split("/"):
        selected /= part
        _cc_native_require(selected.is_dir() and not selected.is_symlink()
                           and not (getattr(selected.lstat(), "st_file_attributes", 0)
                                    & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)),
                           "native build source is not a real packaged directory")
    records = {row["path"]: row for row in manifest["files"] if row["path"].startswith(target + "/")}
    _cc_native_require(0 < len(records) <= 20_000
                       and all(type(row.get("size")) is int and row["size"] >= 0
                               and _cc_native_digest(row.get("sha256")) for row in records.values())
                       and sum(row["size"] for row in records.values()) <= 512 * 1024**2
                       and any(name in records and records[name]["role"] == "source"
                               for name in (target + "/setup.py", target + "/pyproject.toml")),
                       "native build source has no bounded frozen identity")
    directories = set()
    for name in records:
        _cc_native_remaining(deadline)
        parts = name.split("/")
        for depth in range(target.count("/") + 2, len(parts)):
            directories.add("/".join(parts[:depth]))
            _cc_native_require(len(directories) <= 40_000, "native build source directory bound exceeded")
    destination = pathlib.Path(copy_to) if copy_to is not None else None
    if destination is not None:
        destination.mkdir(exist_ok=False)
        (destination / target).mkdir(parents=True)
    seen = set()
    stack = [selected]
    entries = 0
    while stack:
        _cc_native_remaining(deadline)
        with os.scandir(stack.pop()) as children:
            for child in children:
                _cc_native_remaining(deadline)
                entries += 1
                _cc_native_require(entries <= 40_000, "native build source tree exceeds its entry bound")
                path = pathlib.Path(child.path)
                # Windows DirEntry.stat may omit st_dev/st_ino. Use the
                # same path-stat API as the subsequent identity check.
                info = path.lstat()
                name = path.relative_to(root).as_posix()
                _cc_native_require(not (getattr(info, "st_file_attributes", 0)
                                         & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)),
                                   "native build source contains a reparse point")
                if stat.S_ISDIR(info.st_mode):
                    _cc_native_require(name in directories, "unexpected native build source directory")
                    if destination is not None:
                        (destination / name).mkdir(exist_ok=False)
                    stack.append(path)
                    continue
                _cc_native_require(stat.S_ISREG(info.st_mode) and name in records and name not in seen,
                                   "unexpected or unsafe native build source member")
                row = records[name]
                _cc_native_require(info.st_size == row["size"], "native build source size changed")
                fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                             | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
                with os.fdopen(fd, "rb") as stream:
                    initial = os.fstat(stream.fileno())
                    _cc_native_require(_cc_native_regular(initial)
                                       and _cc_native_file_identity(info) == _cc_native_file_identity(initial),
                                       "native build source identity changed")
                    if os.name == "nt":
                        _cc_native_require(getattr(info, "st_birthtime_ns", None) is not None
                                           and info.st_birthtime_ns == getattr(initial, "st_birthtime_ns", None),
                                           "native build source creation identity changed")
                    else:
                        _cc_native_require(info.st_ctime_ns == initial.st_ctime_ns,
                                           "native build source identity changed")
                    remaining = row["size"]
                    check = hashlib.sha256()
                    output_path = destination / name if destination is not None else None
                    with (output_path.open("xb") if output_path is not None
                          else contextlib.nullcontext(None)) as output:
                        while remaining:
                            _cc_native_remaining(deadline)
                            block = stream.read(min(remaining, _CC_NATIVE_BLOCK))
                            _cc_native_require(bool(block), "native build source truncated")
                            check.update(block)
                            if output is not None:
                                output.write(block)
                            remaining -= len(block)
                    final = os.fstat(stream.fileno())
                    current = path.lstat()
                    _cc_native_require(not stream.read(1) and check.hexdigest() == row["sha256"]
                                       and _cc_native_regular(current)
                                       and _cc_native_file_identity(final) == _cc_native_file_identity(initial)
                                       and final.st_ctime_ns == initial.st_ctime_ns
                                       and _cc_native_file_identity(current) == _cc_native_file_identity(info)
                                       and current.st_ctime_ns == info.st_ctime_ns,
                                       "native build source bytes or identity changed")
                    if output_path is not None:
                        output_path.chmod(0o644 | (initial.st_mode & 0o111))
                seen.add(name)
    _cc_native_require(seen == set(records), "native build source is missing frozen members")
    _cc_native_remaining(deadline)
    return destination / target if destination is not None else selected


def _cc_native_build_identity(name, source, manifest, runtime, cpu_models,
                              descriptor, probe, conda_packages, implementation, previous_wheels=()):
    """Return conservative compatibility identity; do not use mutable run IDs.

    Exact frozen job identity deliberately prevents reuse across changed recipes
    or data. The interpreter probe and resolved conda inventory distinguish
    mutable index resolution; package metadata is evidence, not proof of a
    hermetic or reproducible arbitrary build.
    """
    target = _cc_native_source_target(source)
    _cc_native_require(_cc_native_digest(manifest.get("job_id")) and _cc_native_digest(implementation),
                       "native wheel job or implementation identity unavailable")
    definition = manifest.get("environments", {}).get(name)
    _cc_native_require(isinstance(definition, dict) and descriptor.get("name") == name
                       and descriptor.get("definition") == definition
                       and source in definition.get("pip", {}).get("cached_builds", [])
                       and definition.get("cache") is not True,
                       "native wheel declaration identity differs")
    files = {item["path"]: item for item in manifest.get("files", []) if isinstance(item, dict) and "path" in item}
    selected = [record for path, record in files.items() if path.startswith(target + "/")]
    _cc_native_require(bool(selected)
                       and any(record["path"] in (target + "/setup.py", target + "/pyproject.toml")
                               and record.get("role") == "source" for record in selected)
                       and all(type(record.get("size")) is int and record["size"] >= 0
                               and _cc_native_digest(record.get("sha256")) for record in selected),
                       "native wheel build source is not frozen")
    _cc_native_require(isinstance(runtime, dict)
                       and runtime.get("system") == "Linux" and runtime.get("architecture") == "x86_64"
                       and isinstance(runtime.get("release"), str) and bool(runtime["release"])
                       and isinstance(runtime.get("kernel"), str) and bool(runtime["kernel"])
                       and isinstance(runtime.get("libc"), list) and len(runtime["libc"]) == 2
                       and all(isinstance(x, str) and x for x in runtime["libc"])
                       and set(runtime.get("host_files", {})) == {"/etc/os-release", "/var/lib/dpkg/status"}
                       and all(_cc_native_digest(x) for x in runtime["host_files"].values())
                       and isinstance(runtime.get("cpu_flags"), list) and bool(runtime["cpu_flags"])
                       and isinstance(cpu_models, list) and bool(cpu_models)
                       and isinstance(runtime.get("gpus"), list),
                       "native wheel host compatibility identity unavailable")
    _cc_native_require(all(isinstance(model, dict) and set(model) == {"vendor", "family", "model", "stepping", "flags"}
                           and isinstance(model["vendor"], str)
                           and all(type(model[key]) is int for key in ("family", "model", "stepping"))
                           and isinstance(model["flags"], list) and bool(model["flags"]) for model in cpu_models)
                       and sorted(set.intersection(*(set(m["flags"]) for m in cpu_models))) == runtime["cpu_flags"],
                       "native wheel CPU identities disagree")
    gpu_requested = manifest.get("resources", {}).get("accelerator") == "gpu"
    _cc_native_require(not gpu_requested or bool(runtime["gpus"]), "native wheel GPU identity unavailable")
    for gpu in runtime["gpus"]:
        _cc_native_require(isinstance(gpu, dict) and set(gpu) == {"name", "compute_capability", "driver"}
                           and isinstance(gpu["name"], str) and bool(gpu["name"])
                           and re.fullmatch(r"\d+\.\d+", gpu.get("compute_capability", "")) is not None
                           and re.fullmatch(r"\d+(?:\.\d+)+", gpu.get("driver", "")) is not None,
                           "invalid native wheel GPU identity")
    prefix = descriptor.get("prefix")
    _cc_native_require(isinstance(prefix, str) and pathlib.PurePosixPath(prefix).is_absolute()
                       and isinstance(probe, dict) and probe.get("schema") == 1
                       and probe.get("prefix") == prefix and probe.get("conda_prefix") == prefix
                       and probe.get("implementation") == "cpython"
                       and isinstance(probe.get("python"), str)
                       and isinstance(probe.get("soabi"), str) and bool(probe["soabi"])
                       and isinstance(probe.get("extension_suffix"), str) and bool(probe["extension_suffix"])
                       and isinstance(probe.get("interpreter"), dict)
                       and _cc_native_digest(probe["interpreter"].get("sha256")),
                       "native wheel interpreter ABI identity unavailable")
    requested = definition["python"]
    _cc_native_require(probe["python"] == requested if requested.count(".") == 2 else
                       probe["python"].rsplit(".", 1)[0] == requested,
                       "native wheel interpreter version differs")
    distributions = probe.get("distributions")
    _cc_native_require(isinstance(distributions, list) and bool(distributions)
                       and len(distributions) <= 4096
                       and all(isinstance(row, dict) and isinstance(row.get("name"), str)
                               and isinstance(row.get("version"), str)
                               and isinstance(row.get("metadata"), dict)
                               and len({"METADATA", "PKG-INFO"} & row["metadata"].keys()) == 1
                               and all(_cc_native_digest(value) for value in row["metadata"].values())
                               for row in distributions),
                       "native wheel build dependency identity unavailable")
    names = [row["name"] for row in distributions]
    _cc_native_require(names == sorted(set(names)), "duplicate or unordered native wheel build dependency")
    _cc_native_require(isinstance(conda_packages, list) and bool(conda_packages)
                       and len(conda_packages) <= 8192
                       and all(isinstance(row, dict) and isinstance(row.get("name"), str)
                               and isinstance(row.get("version"), str)
                               and isinstance(row.get("build_string"), str)
                               and _cc_native_digest(row.get("sha256")) for row in conda_packages),
                       "native wheel conda package identity unavailable")
    # Legacy metadata and distributions without RECORD must be tied to an
    # exact Conda package through the metadata file's recorded ownership.
    conda_hashes = {row["sha256"] for row in conda_packages}
    for row in distributions:
        _cc_native_require(row.get("conda_owner_sha256") in conda_hashes
                           or {"METADATA", "RECORD"} <= row["metadata"].keys(),
                           "native wheel dependency lacks wheel RECORD or verified conda ownership")
    compilers = probe.get("compilers")
    _cc_native_require(isinstance(compilers, dict) and "cxx" in compilers
                       and all(isinstance(row, dict) and _cc_native_digest(row.get("sha256"))
                               and isinstance(row.get("path"), str) for row in compilers.values()),
                       "native wheel compiler identity unavailable")
    if definition.get("cuda"):
        _cc_native_require("nvcc" in compilers and bool(runtime["gpus"]),
                           "native wheel CUDA compiler or GPU identity unavailable")
        if "torch" in names:
            torch = probe.get("torch")
            arch = probe.get("torch_cuda_arch_list")
            _cc_native_require(isinstance(torch, dict) and torch.get("cuda") == definition["cuda"]
                               and isinstance(torch.get("version"), str)
                               and type(torch.get("cxx11_abi")) is bool
                               and _cc_native_digest(torch.get("config_sha256"))
                               and isinstance(arch, str) and bool(arch)
                               and arch == definition.get("env", {}).get("TORCH_CUDA_ARCH_LIST"),
                               "native wheel torch CUDA ABI or explicit architecture identity unavailable")
    manager = manifest.get("environment_manager")
    _cc_native_require(isinstance(manager, dict) and _cc_native_digest(manager.get("sha256")),
                       "native wheel environment manager identity unavailable")
    prior = list(previous_wheels)
    _cc_native_require(len(prior) <= 8 and all(isinstance(row, dict)
                       and set(row) == {"filename", "bytes", "sha256"}
                       and isinstance(row["filename"], str) and type(row["bytes"]) is int
                       and 0 < row["bytes"] <= _CC_NATIVE_WHEEL_BYTES and _cc_native_digest(row["sha256"])
                       for row in prior), "earlier native wheel identity unavailable")
    value = {"format": 1, "implementation": implementation, "job_id": manifest["job_id"],
             "environment": name, "source": source, "definition": definition, "manager": manager,
             "prefix": prefix, "runtime": runtime, "cpu_models": cpu_models,
             "interpreter": probe, "conda_packages": sorted(conda_packages, key=_cc_native_json),
             "earlier_wheels": prior}
    # Bound compatibility evidence independently of the wheel/prefix size.
    _cc_native_require(len(_cc_native_json(value)) <= 8 * 1024**2, "native wheel build identity exceeds its bound")
    return value


# Executed by the selected environment, with -I and the existing clean
# activation environment. Metadata contents are hashed, not printed.
_CC_NATIVE_BUILD_PROBE = r'''
import hashlib, importlib.metadata as metadata, json, os, pathlib, platform, re, shlex, shutil, sys, sysconfig
from pip._vendor.packaging.utils import canonicalize_name

prefix = pathlib.Path(sys.prefix).resolve()
def inside(path, root):
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False
def within(path):
    path = pathlib.Path(path).resolve(strict=True)
    if not inside(path, prefix):
        raise RuntimeError("dependency escaped selected environment")
    return path
def filehash(path, maximum):
    path = pathlib.Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > maximum:
        raise RuntimeError("dependency fingerprint file is unsafe or too large")
    sha = hashlib.sha256()
    total = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            total += len(block)
            if total > maximum:
                raise RuntimeError("dependency fingerprint exceeded bound")
            sha.update(block)
    if total != path.stat().st_size:
        raise RuntimeError("dependency fingerprint file changed")
    return sha.hexdigest()
def conda_owners():
    owners = {}
    inventory = []
    root = prefix / "conda-meta"
    paths = list(root.glob("*.json"))
    if len(paths) > 8192:
        raise RuntimeError("conda metadata count exceeded bound")
    for path in paths:
        path = within(path)
        if path.stat().st_size > 16*1024**2:
            raise RuntimeError("conda metadata exceeded bound")
        record = json.loads(path.read_bytes())
        sha = record.get("sha256")
        inventory.append({"name":record.get("name"),"version":record.get("version"),
                          "build_string":record.get("build"),"sha256":sha})
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            continue
        for item in record.get("files", []):
            if isinstance(item, str) and item.endswith((".dist-info/METADATA", ".egg-info/PKG-INFO", ".egg-info")):
                if item in owners and owners[item] != sha:
                    raise RuntimeError("ambiguous conda distribution ownership")
                owners[item] = sha
    return owners, sorted(inventory, key=lambda row: json.dumps(row, sort_keys=True))
owners, conda_packages = conda_owners()
distributions = []
seen = set()
for dist in metadata.distributions():
    name = canonicalize_name(dist.metadata["Name"])
    if name in seen or len(seen) >= 4096:
        raise RuntimeError("duplicate or excessive installed distribution")
    seen.add(name)
    location = within(dist._path)
    primary_label = "METADATA"
    primary_path = location / primary_label
    if not (primary_path.exists() or primary_path.is_symlink()):
        if not location.name.endswith(".egg-info"):
            raise RuntimeError("unsupported installed distribution metadata for " + repr(name[:160]))
        primary_label = "PKG-INFO"
        primary_path = location / primary_label if location.is_dir() else location
    owner = owners.get(primary_path.relative_to(prefix).as_posix())
    hashes = {primary_label: filehash(primary_path, 32*1024**2)}
    for label in ("WHEEL", "RECORD", "direct_url.json", "INSTALLER"):
        path = location / label
        if path.exists() or path.is_symlink():
            hashes[label] = filehash(path, 32*1024**2)
    if owner is None and (primary_label == "PKG-INFO" or "RECORD" not in hashes):
        raise RuntimeError("unidentified installed distribution " + repr(name[:160]))
    row = {"name": name, "version": dist.version, "metadata": hashes}
    if owner is not None:
        row["conda_owner_sha256"] = owner
    distributions.append(row)
compilers = {}
for label, variable, default in (("cc","CC","cc"), ("cxx","CXX","c++"), ("nvcc","CUDACXX","nvcc"),
                                  ("cuda_host","CUDAHOSTCXX",None)):
    command = os.environ.get(variable, default)
    if not command:
        continue
    words = shlex.split(command)
    if len(words) != 1:
        raise RuntimeError("unsupported compiler command for cache identity")
    path = shutil.which(words[0])
    if path:
        path = pathlib.Path(path).resolve(strict=True)
        if not inside(path, prefix) and not inside(path, pathlib.Path("/usr/bin")):
            raise RuntimeError("compiler escaped selected environment or system toolchain")
        compilers[label] = {"path": str(path), "sha256": filehash(path, 128*1024**2)}
interpreter = within(sys.executable)
value = {"schema":1, "prefix":str(prefix), "conda_prefix":os.environ.get("CONDA_PREFIX"),
         "python":platform.python_version(), "implementation":sys.implementation.name,
         "soabi":sysconfig.get_config_var("SOABI"), "extension_suffix":sysconfig.get_config_var("EXT_SUFFIX"),
         "interpreter":{"path":str(interpreter),"sha256":filehash(interpreter,128*1024**2)},
         "distributions":sorted(distributions,key=lambda x:x["name"]), "compilers":compilers,
         "conda_packages":conda_packages}
if "torch" in seen:
    import torch
    value["torch"] = {"version":str(torch.__version__),"cuda":torch.version.cuda,
                      "cxx11_abi":bool(torch._C._GLIBCXX_USE_CXX11_ABI),
                      "config_sha256":hashlib.sha256(torch.__config__.show().encode()).hexdigest()}
    value["torch_cuda_arch_list"] = os.environ.get("TORCH_CUDA_ARCH_LIST")
print(json.dumps(value,sort_keys=True,allow_nan=False))
'''


def _cc_native_member_path(name):
    _cc_native_require(isinstance(name, str) and 0 < len(name) <= 1024
                       and not name.startswith("/") and "\\" not in name and ":" not in name
                       and all(c >= " " and c != "\x7f" for c in name),
                       "unsafe native wheel member path")
    parts = name.removesuffix("/").split("/")
    _cc_native_require(all(part not in ("", ".", "..") and not part.endswith((" ", "."))
                           and not re.fullmatch(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])",
                                               part.split(".", 1)[0], re.I) for part in parts),
                       "unsafe native wheel member path")
    return "/".join(parts)


def _cc_native_zip_end(stream, size):
    """Bound the central directory BEFORE ZipFile allocates its entries."""
    tail_bytes = min(size, 65535 + 22)
    stream.seek(size - tail_bytes)
    tail = stream.read(tail_bytes)
    index = tail.rfind(b"PK\x05\x06")
    _cc_native_require(index >= 0 and len(tail) - index >= 22, "native wheel ZIP end record unavailable")
    _, disk, start_disk, on_disk, total, length, offset, comment = struct.unpack_from("<4s4H2LH", tail, index)
    _cc_native_require(disk == start_disk == 0 and on_disk == total
                       and 0 < total <= _CC_NATIVE_WHEEL_ENTRIES
                       and 0 < length <= _CC_NATIVE_DIRECTORY_BYTES
                       and offset + length == size - tail_bytes + index
                       and index + 22 + comment == len(tail),
                       "native wheel ZIP directory exceeds its bounds or uses unsupported layout")
    return total


def _cc_native_regular(info):
    return (stat.S_ISREG(info.st_mode)
            and not (getattr(info, "st_file_attributes", 0)
                     & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)))


def _cc_native_file_identity(info):
    # Compare same-API timestamps separately on Windows (see M1).
    _cc_native_require(bool(info.st_ino), "native wheel filesystem identity unavailable")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def _cc_native_verify_wheel(path, deadline, expected=None):
    """Verify exact wheel bytes, safe ZIP layout and every RECORD member.

    The returned metadata still requires the target-interpreter tag probe.
    This deliberately narrow v1 accepts platform-specific x86_64 ELF wheels
    built by standard Python tooling, not arbitrary platform archives.
    """
    _cc_native_remaining(deadline)
    path = pathlib.Path(path)
    _cc_native_require(len(path.name) <= 240
                       and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*\.whl", path.name) is not None
                       and len(path.name[:-4].split("-")) in (5, 6)
                       and all(path.name[:-4].split("-"))
                       and not re.fullmatch(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])",
                                            path.name.split(".", 1)[0], re.I),
                       "invalid native wheel filename")
    before = path.lstat()
    _cc_native_require(_cc_native_regular(before) and 0 < before.st_size <= _CC_NATIVE_WHEEL_BYTES,
                       "native wheel is not a bounded regular file")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
                 | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "rb") as stream:
        initial = os.fstat(stream.fileno())
        _cc_native_require(_cc_native_regular(initial)
                           and _cc_native_file_identity(initial) == _cc_native_file_identity(before),
                           "native wheel source identity changed")
        if os.name == "nt":
            _cc_native_require(getattr(before, "st_birthtime_ns", None) is not None
                               and before.st_birthtime_ns == getattr(initial, "st_birthtime_ns", None),
                               "native wheel source creation identity changed")
        else:
            _cc_native_require(before.st_ctime_ns == initial.st_ctime_ns,
                               "native wheel source identity changed")
        sha = hashlib.sha256()
        count = 0
        while True:
            _cc_native_remaining(deadline)
            block = stream.read(_CC_NATIVE_BLOCK)
            if not block:
                break
            count += len(block)
            _cc_native_require(count <= initial.st_size, "native wheel grew during verification")
            sha.update(block)
        identity = {"filename": path.name, "bytes": count, "sha256": sha.hexdigest()}
        _cc_native_require(count == initial.st_size and (expected is None or identity == expected),
                           "native wheel differs from exact expected bytes")
        total_entries = _cc_native_zip_end(stream, count)
        with zipfile.ZipFile(stream, "r") as archive:
            infos = archive.infolist()
            _cc_native_require(len(infos) == total_entries, "native wheel ZIP entry count differs")
            members = {}
            folded = {}
            expanded = 0
            for info in infos:
                _cc_native_remaining(deadline)
                name = _cc_native_member_path(info.orig_filename)
                _cc_native_require(info.orig_filename == info.filename
                                   and name.casefold() not in folded
                                   and not (info.flag_bits & 1)
                                   and info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
                                   "duplicate, encrypted or unsupported native wheel member")
                mode = stat.S_IFMT(info.external_attr >> 16)
                _cc_native_require(mode in (0, stat.S_IFDIR if info.is_dir() else stat.S_IFREG)
                                   and (not info.is_dir() or info.file_size == 0),
                                   "special or linked native wheel member")
                folded[name.casefold()] = (name, info.is_dir())
                expanded += info.file_size
                _cc_native_require(expanded <= _CC_NATIVE_EXPANDED_BYTES,
                                   "native wheel expanded size exceeds its bound")
                if not info.is_dir():
                    members[name] = info
            for name, _ in folded.values():
                parts = name.split("/")
                for length in range(1, len(parts)):
                    parent = "/".join(parts[:length])
                    found = folded.get(parent.casefold())
                    _cc_native_require(found is None or found == (parent, True),
                                       "native wheel file/directory collision")
            # Reject ambiguous implicit directory casing as well as explicit entries.
            implicit = {}
            for name in members:
                parts = name.split("/")
                for length in range(1, len(parts)):
                    parent = "/".join(parts[:length])
                    previous = implicit.setdefault(parent.casefold(), parent)
                    _cc_native_require(previous == parent, "native wheel implicit directory collision")
            roots = {name.split("/")[0] for name in members if name.split("/")[0].endswith(".dist-info")}
            _cc_native_require(len(roots) == 1, "native wheel requires one distribution metadata directory")
            root = next(iter(roots))
            required = {root + "/" + name for name in ("METADATA", "WHEEL", "RECORD")}
            _cc_native_require(required.issubset(members), "native wheel distribution metadata incomplete")
            _cc_native_require(not any(name.endswith(("/RECORD.jws", "/RECORD.p7s")) for name in members),
                               "signed wheel RECORD variants are not supported in v1")
            # Restrict .data destinations to library installs; scripts and
            # arbitrary data/header relocation are outside the initial contract.
            for name in members:
                parts = name.split("/")
                if parts[0].endswith(".data"):
                    _cc_native_require(parts[0] == root.removesuffix(".dist-info") + ".data"
                                       and len(parts) >= 3 and parts[1] in ("purelib", "platlib"),
                                       "unsupported native wheel relocation scheme")
            installed = {}
            for name in members:
                if name.startswith(root.removesuffix(".dist-info") + ".data/"):
                    projected = "/".join(name.split("/")[2:])
                else:
                    projected = name
                _cc_native_require(projected.casefold() not in installed,
                                   "native wheel relocated member collision")
                installed[projected.casefold()] = projected
            implicit = {}
            for projected in installed.values():
                parts = projected.split("/")
                for length in range(1, len(parts)):
                    parent = "/".join(parts[:length])
                    previous = implicit.setdefault(parent.casefold(), parent)
                    _cc_native_require(parent.casefold() not in installed and previous == parent,
                                       "native wheel relocated file/directory collision")
            for name in required:
                _cc_native_require(members[name].file_size <= _CC_NATIVE_METADATA_BYTES,
                                   "native wheel metadata exceeds its bound")
            record_name = root + "/RECORD"
            record_bytes = archive.read(members[record_name])
            records = {}
            for row in csv.reader(io.StringIO(record_bytes.decode("utf-8"), newline=""), strict=True):
                _cc_native_remaining(deadline)
                _cc_native_require(len(row) == 3 and row[0] in members and row[0] not in records,
                                   "invalid native wheel RECORD member")
                records[row[0]] = (row[1], row[2])
            _cc_native_require(set(records) == set(members) and records[record_name] == ("", ""),
                               "native wheel RECORD coverage differs")
            native_members = 0
            native_files = []
            for name, info in members.items():
                _cc_native_remaining(deadline)
                if name == record_name:
                    continue
                check = hashlib.sha256()
                observed = 0
                header = b""
                with archive.open(info) as member:
                    while True:
                        _cc_native_remaining(deadline)
                        block = member.read(_CC_NATIVE_BLOCK)
                        if not block:
                            break
                        if not header:
                            header = block[:64]
                        observed += len(block)
                        _cc_native_require(observed <= info.file_size,
                                           "native wheel member expanded beyond its declared size")
                        check.update(block)
                encoded = "sha256=" + base64.urlsafe_b64encode(check.digest()).decode("ascii").rstrip("=")
                _cc_native_require(observed == info.file_size and records[name] == (encoded, str(observed)),
                                   "native wheel RECORD hash or size differs")
                # Count actual x86_64 ELF objects, not merely .so suffixes.
                if header.startswith(b"\x7fELF") or re.search(r"\.so(?:\.\d+)*$", name):
                    _cc_native_require(len(header) >= 64 and header[:7] == b"\x7fELF\x02\x01\x01"
                                       and struct.unpack_from("<H", header, 18)[0] == 62
                                       and struct.unpack_from("<H", header, 16)[0] == 3,
                                       "native wheel contains a non-x86_64 shared object")
                    native_members += 1
                    projected = ("/".join(name.split("/")[2:])
                                 if name.startswith(root.removesuffix(".dist-info") + ".data/") else name)
                    native_files.append({"path": projected, "bytes": observed, "sha256": check.hexdigest()})
            _cc_native_require(native_members > 0, "native wheel contains no x86_64 shared library")
            meta = email.parser.BytesParser().parsebytes(archive.read(members[root + "/METADATA"]))
            wheel = email.parser.BytesParser().parsebytes(archive.read(members[root + "/WHEEL"]))
            names, versions, tags = meta.get_all("Name", []), meta.get_all("Version", []), wheel.get_all("Tag", [])
            _cc_native_require(len(names) == len(versions) == 1 and bool(tags) and len(tags) <= 128
                               and all(isinstance(x, str) and 0 < len(x) <= 256 for x in names + versions + tags)
                               and wheel.get_all("Wheel-Version", []) == ["1.0"],
                               "invalid native wheel metadata")
            metadata = {"distribution": names[0], "version": versions[0], "dist_info": root,
                        "tags": tags, "native_members": native_members,
                        "native_files": sorted(native_files, key=lambda row: row["path"]),
                        "expanded_bytes": expanded,
                        "entry_count": total_entries}
        final = os.fstat(stream.fileno())
        current = path.lstat()
        _cc_native_require(_cc_native_regular(current)
                           and _cc_native_file_identity(final) == _cc_native_file_identity(initial)
                           and final.st_ctime_ns == initial.st_ctime_ns
                           and _cc_native_file_identity(current) == _cc_native_file_identity(before)
                           and current.st_ctime_ns == before.st_ctime_ns,
                           "native wheel changed during admission")
    _cc_native_remaining(deadline)
    return {**identity, **metadata}


# Receives only admission metadata (not arbitrary Python code, credentials or
# an index reference). Use the installed pip's packaging implementation, so
# the actual selected interpreter decides supported tags and version syntax.
_CC_NATIVE_TAG_PROBE = r'''
import importlib.metadata as metadata
import json, sys
from pip._vendor.packaging.tags import parse_tag, sys_tags
from pip._vendor.packaging.utils import canonicalize_name, parse_wheel_filename
from pip._vendor.packaging.version import Version
value = json.loads(sys.argv[1])
name, version, build, tags = parse_wheel_filename(value["filename"])
metadata_tags = set().union(*(parse_tag(tag) for tag in value["tags"]))
supported = set(sys_tags())
root = value["dist_info"][:-len(".dist-info")]
distribution, sep, root_version = root.rpartition("-")
if (not sep or canonicalize_name(value["distribution"]) != name
        or canonicalize_name(distribution) != name
        or Version(value["version"]) != version or Version(root_version) != version
        or metadata_tags != tags or any(tag.platform == "any" for tag in tags)
        or not (tags & supported)):
    raise RuntimeError("native wheel filename, metadata or target interpreter tags disagree")
try:
    metadata.distribution(str(name))
except metadata.PackageNotFoundError:
    installed = False
else:
    installed = True
print(json.dumps({"distribution":str(name),"version":str(version),"already_installed":installed,
                  "compatible_tags":sorted(str(tag) for tag in tags & supported)},sort_keys=True))
'''


# Verify actual installed native bytes after pip returns. This script executes
# in the selected interpreter, not in the trusted notebook control process.
_CC_NATIVE_INSTALL_PROBE = r'''
import hashlib, importlib.metadata as metadata, json, pathlib, sys
from pip._vendor.packaging.utils import canonicalize_name
from pip._vendor.packaging.version import Version
expected = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
prefix = pathlib.Path(sys.prefix).resolve()
dist = metadata.distribution(expected["distribution"])
if (canonicalize_name(dist.metadata["Name"]) != expected["distribution"]
        or Version(dist.version) != Version(expected["version"])):
    raise RuntimeError("installed native wheel distribution identity differs")
files = {str(item).replace("\\", "/") for item in (dist.files or ())}
observed = []
for record in expected["native_files"]:
    name = record["path"]
    if name not in files:
        raise RuntimeError("installed native library missing from distribution RECORD")
    path = pathlib.Path(dist.locate_file(name))
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("installed native library is not a regular file")
    path = path.resolve(strict=True)
    path.relative_to(prefix)
    if path.stat().st_size != record["bytes"]:
        raise RuntimeError("installed native library size differs")
    sha = hashlib.sha256()
    total = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            total += len(block)
            if total > record["bytes"]:
                raise RuntimeError("installed native library grew")
            sha.update(block)
    if total != record["bytes"] or sha.hexdigest() != record["sha256"]:
        raise RuntimeError("installed native library hash differs")
    observed.append({"path":name,"bytes":total,"sha256":sha.hexdigest()})
print(json.dumps({"distribution":expected["distribution"],"version":expected["version"],
                  "native_files":observed},sort_keys=True))
'''


class NativeWheelCacheContext:
    """Provision explicitly selected frozen local native packages.

    Inject the existing activated-command and bounded subprocess helpers.
    Optional cache failures are handled before install; failures once pip
    installation begins are fatal. No Drive capability crosses the subprocess
    boundary. The same code builds without storage in standalone notebooks.
    """
    def __init__(self, storage, manifest, implementation, hardware, deadline,
                 workload_reserve, *, fingerprint, command, run, scratch_root):
        self.storage = storage
        self.manifest, self.implementation, self.hardware = manifest, implementation, hardware
        self.deadline, self.workload_reserve = deadline, workload_reserve
        self.fingerprint, self.command, self.run = fingerprint, command, run
        self.root = pathlib.Path(scratch_root)
        self.runtime = None
        self.cpu_models = None

    def _optional_deadline(self, lookup):
        now = time.time()
        remaining = self.deadline - now - self.workload_reserve
        budget = remaining / 2 if lookup else remaining
        if budget < 5:
            raise TimeoutError("insufficient time for optional native wheel cache operation")
        return now + min(60, budget)

    def _call(self, descriptor, job_root, argv, deadline, log_path, label, *, capture=False, timeout=1200):
        command, env = self.command(descriptor, argv, job_root)
        return self.run(command, cwd=job_root, env=env, deadline=deadline,
                        timeout=timeout, log_path=log_path, label=label, capture=capture)

    def _probe(self, descriptor, job_root, script, args, deadline, log_path, label):
        output = self._call(descriptor, job_root, ["python", "-I", "-c", script, *args],
                            deadline, log_path, label, capture=True, timeout=120)
        try:
            value = json.loads(output.strip().splitlines()[-1])
        except (ValueError, IndexError):
            raise NativeWheelAdmissionError("native wheel probe produced invalid evidence") from None
        _cc_native_require(isinstance(value, dict), "native wheel probe evidence is not an object")
        return value

    def _identity(self, descriptor, source, job_root, deadline, log_path, prior):
        if self.runtime is None:
            self.runtime = self.fingerprint(self.manifest["resources"], self.hardware, deadline)
            with open("/proc/cpuinfo", encoding="ascii", errors="replace") as stream:
                self.cpu_models = _cc_native_cpu_models(stream.read(4*1024**2 + 1))
        probe = self._probe(descriptor, job_root, _CC_NATIVE_BUILD_PROBE, [], deadline, log_path,
                            "native wheel build dependency identity")
        conda_packages = probe.pop("conda_packages", None)
        identity = _cc_native_build_identity(descriptor["name"], source, self.manifest,
                                              self.runtime, self.cpu_models, descriptor, probe,
                                              conda_packages, self.implementation, prior)
        return _cc_native_key_digest(identity)

    def _admit(self, descriptor, job_root, path, deadline, log_path, expected=None):
        info = _cc_native_verify_wheel(path, deadline, expected)
        public = {name: info[name] for name in ("filename", "distribution", "version", "dist_info", "tags")}
        tag = self._probe(descriptor, job_root, _CC_NATIVE_TAG_PROBE,
                          [_cc_native_json(public).decode("ascii")], deadline, log_path,
                          "native wheel target interpreter tags")
        _cc_native_require(isinstance(tag.get("distribution"), str) and isinstance(tag.get("version"), str)
                           and isinstance(tag.get("compatible_tags"), list) and bool(tag["compatible_tags"])
                           and tag.get("already_installed") is False,
                           "native wheel targets an already installed distribution or incompatible interpreter")
        return info, tag

    def provision(self, descriptor, source, index, job_root, log_path, report, prior):
        """One selected package; report updated in place for failed-stage evidence."""
        started = time.monotonic()
        report.update(source=source, state="bypass", built=False, published=False)
        scratch = self.root / descriptor["name"] / str(index)
        # The environment root is recreated for each fresh execution. Never
        # overwrite an existing staging path; keep the path stable across runs
        # so pip's direct_url metadata is not randomized between selected builds.
        scratch.parent.mkdir(parents=True, exist_ok=True)
        scratch.mkdir(exist_ok=False)
        wheel_dir = scratch / "wheel"
        wheel_dir.mkdir()
        try:
            _cc_native_verify_source_tree(job_root, source, self.manifest, self.deadline)
            info = tag = key = path = None
            cached = None
            if self.storage is None:
                report["reason"] = "managed_native_wheel_storage_unavailable"
            else:
                lookup_start = time.monotonic()
                try:
                    optional = self._optional_deadline(True)
                    key = self._identity(descriptor, source, job_root, optional, log_path, prior)
                    report.update(key=key, state="miss", runtime_fingerprint=self.runtime,
                                  identity_seconds=time.monotonic() - lookup_start)
                    transfer = time.monotonic()
                    try:
                        cached = self.storage.restore(key, wheel_dir, optional)
                    finally:
                        report["lookup_download_seconds"] = time.monotonic() - transfer
                    if cached is not None:
                        commit = cached["commit"]
                        _cc_native_require(cached["state"] == "restored" and commit["key"] == key,
                                           "native wheel restoration key differs")
                        expected = commit["wheel"]
                        name = expected["filename"]
                        _cc_native_require(isinstance(name, str) and pathlib.PurePosixPath(name).name == name
                                           and "\\" not in name and ":" not in name,
                                           "unsafe restored native wheel basename")
                        path = wheel_dir / name
                        _cc_native_require(list(wheel_dir.iterdir()) == [path],
                                           "unexpected native wheel restoration files")
                        validation = time.monotonic()
                        info, tag = self._admit(descriptor, job_root, path, optional, log_path, expected)
                        report["admission_seconds"] = time.monotonic() - validation
                        report["cold_build_seconds"] = commit["build_seconds"]
                except Exception as exc:
                    # Optional failure before ANY install. Never report raw
                    # storage or subprocess exceptions (may contain private paths).
                    report.update(state="rebuild" if key else "bypass", reason=type(exc).__name__)
                    info = tag = path = cached = None
                    shutil.rmtree(wheel_dir)
                    wheel_dir.mkdir()
                finally:
                    report["lookup_total_seconds"] = time.monotonic() - lookup_start

            if info is None:
                # Build from a verified, self-contained copy so pip's generated
                # build/egg-info files do not mutate the immutable project tree.
                build_root = scratch / "source"
                build_source = _cc_native_verify_source_tree(job_root, source, self.manifest,
                                                             self.deadline, copy_to=build_root)
                build_start = time.monotonic()
                self._call(descriptor, job_root, ["python", "-m", "pip", "wheel",
                           "--no-input", "--no-index", "--no-deps", "--no-cache-dir",
                           "--no-build-isolation", "--wheel-dir", str(wheel_dir), str(build_source)],
                           self.deadline, log_path, "build selected native wheel: " + source)
                report.update(built=True, wheel_build_seconds=time.monotonic() - build_start)
                candidates = list(wheel_dir.iterdir())
                _cc_native_require(len(candidates) == 1, "native build must produce exactly one wheel")
                path = candidates[0]
                validation = time.monotonic()
                info, tag = self._admit(descriptor, job_root, path, self.deadline, log_path)
                report["admission_seconds"] = time.monotonic() - validation

            wheel = {name: info[name] for name in ("filename", "bytes", "sha256")}
            report["wheel"] = wheel
            # At this point only the admitted exact bytes can reach pip. Do not
            # handle install/validation failure as a cache miss; prefix may have
            # been partially modified.
            install_start = time.monotonic()
            self._call(descriptor, job_root, ["python", "-m", "pip", "install", "--no-input",
                       "--no-index", "--no-deps", "--no-cache-dir", str(path)],
                       self.deadline, log_path, "install verified native wheel")
            report["install_seconds"] = time.monotonic() - install_start
            validation = time.monotonic()
            proof = scratch / "installed-proof.json"
            expected = {"distribution": tag["distribution"], "version": tag["version"],
                        "native_files": info["native_files"]}
            with proof.open("xb") as stream:
                stream.write(_cc_native_json(expected))
            observed = self._probe(descriptor, job_root, _CC_NATIVE_INSTALL_PROBE, [str(proof)],
                                   self.deadline, log_path, "verify installed native wheel bytes")
            _cc_native_require(observed == expected, "installed native wheel evidence differs")
            self._call(descriptor, job_root, ["python", "-m", "pip", "check"], self.deadline,
                       log_path, "check native wheel dependencies", timeout=120)
            report.update(installed=observed, validation_seconds=time.monotonic() - validation)
            if cached is not None:
                report["state"] = "hit"
            elif key is not None:
                publication_start = time.monotonic()
                try:
                    optional = self._optional_deadline(False)
                    receipt = self.storage.publish(key, path, wheel, report["wheel_build_seconds"], optional)
                    _cc_native_require(receipt["state"] in ("published", "already_published")
                                       and receipt["commit"]["key"] == key and receipt["commit"]["wheel"] == wheel,
                                       "native wheel publication evidence differs")
                    report.update(published=receipt["state"] == "published",
                                  publication_state=receipt["state"],
                                  confirmed_uploaded_bytes=receipt["confirmed_uploaded_bytes"])
                except Exception as exc:
                    report["publish_error"] = type(exc).__name__
                finally:
                    report["publish_seconds"] = time.monotonic() - publication_start
            return wheel
        except BaseException:
            report["state"] = "failed"
            raise
        finally:
            report["elapsed_seconds"] = time.monotonic() - started
            shutil.rmtree(scratch)
