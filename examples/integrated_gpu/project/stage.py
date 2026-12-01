"""Three shell-driven stages; only the GPU stage imports PyTorch."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time

INPUT = Path("data/synthetic.bin")
SIZE = 1024**3
ELEMENTS = 4096


def digest_file(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            sha.update(block)
    return sha.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def marker(folder):
    write_json(folder / "complete.json", {"state": "complete"})


def prepare():
    assert sys.version_info[:2] == (3, 10)
    assert importlib.util.find_spec("torch") is None
    assert importlib.util.find_spec("colabcola_integrated_cuda") is None
    assert INPUT.stat().st_size == SIZE
    started = time.monotonic()
    digest = digest_file(INPUT)
    with INPUT.open("rb") as stream:
        features = stream.read(ELEMENTS)
    assert len(features) == ELEMENTS
    out = Path("outputs/prepare")
    out.mkdir(parents=True)
    (out / "features.bin").write_bytes(features)
    write_json(out / "report.json", {"input_bytes": SIZE, "input_sha256": digest,
               "features_sha256": hashlib.sha256(features).hexdigest(),
               "python": platform.python_version(), "prefix": sys.prefix,
               "elapsed_seconds": time.monotonic() - started})
    marker(out)
    print("G_PREPARE_COMPLETE", flush=True)


def host_identity():
    flags = [set(line.split(":", 1)[1].split()) for line in Path("/proc/cpuinfo").read_text().splitlines()
             if re.match(r"^flags\s*:", line)]
    assert flags and all(flags)
    query = subprocess.check_output(
        ["/usr/bin/nvidia-smi", "--query-gpu=name,compute_cap,driver_version",
         "--format=csv,noheader,nounits"], text=True, timeout=20).strip()
    name, architecture, driver = [field.strip() for field in query.split(",")]
    return {"kernel": platform.release(), "libc": list(platform.libc_ver()),
            "host_files": {name: digest_file(Path(name)) for name in ("/etc/os-release", "/var/lib/dpkg/status")},
            "cpu_flags": sorted(set.intersection(*flags)), "gpu": name,
            "compute_capability": architecture, "driver": driver}


def gpu():
    import torch
    from torch.utils.cpp_extension import CUDA_HOME
    prefix = Path(sys.prefix).resolve()
    nvcc = Path(shutil.which("nvcc")).resolve()
    assert sys.version_info[:2] == (3, 12)
    assert str(torch.__version__) == "2.7.1+cu128" and torch.version.cuda == "12.8"
    assert torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (7, 5)
    assert Path(CUDA_HOME).resolve() == prefix and nvcc.is_relative_to(prefix)
    version = subprocess.check_output([str(nvcc), "--version"], text=True, timeout=20)
    assert "release 12.8," in version
    library = Path(importlib.util.find_spec("colabcola_integrated_cuda").origin).resolve()
    assert library.is_relative_to(prefix) and library.is_file()
    torch.ops.load_library(str(library))
    raw = Path("outputs/prepare/features.bin").read_bytes()
    x = torch.tensor(list(raw), dtype=torch.float32, device="cuda")
    y = torch.ops.colabcola_cuda_example.add_one(x)
    torch.cuda.synchronize()
    torch.testing.assert_close(y, x + 1, rtol=0, atol=0)
    out = Path("outputs/gpu")
    out.mkdir(parents=True)
    # Store exact integer values in little-endian 16-bit form for CPU evaluation.
    actual = b"".join(int(value).to_bytes(2, "little") for value in y.cpu().tolist())
    (out / "values.bin").write_bytes(actual)
    write_json(out / "report.json", {"python": platform.python_version(), "prefix": str(prefix),
               "torch": str(torch.__version__), "torch_cuda": torch.version.cuda,
               "nvcc": str(nvcc), "nvcc_version": "12.8",
               "library_sha256": digest_file(library), "library_bytes": library.stat().st_size,
               "library": str(library), "elements": len(raw), "maximum_absolute_error": 0,
               "values_sha256": hashlib.sha256(actual).hexdigest(), "host": host_identity()})
    marker(out)
    print("G_GPU_COMPLETE", flush=True)


def evaluate(mode):
    assert sys.version_info[:2] == (3, 10)
    assert importlib.util.find_spec("torch") is None
    assert importlib.util.find_spec("colabcola_integrated_cuda") is None
    raw = Path("outputs/prepare/features.bin").read_bytes()
    expected = b"".join((value + 1).to_bytes(2, "little") for value in raw)
    actual = Path("outputs/gpu/values.bin").read_bytes()
    assert actual == expected and len(raw) == ELEMENTS
    out = Path("outputs/evaluate")
    out.mkdir(parents=True)
    if mode == "timeout":
        (out / "partial.bin").write_bytes(b"unprotected unfinished evaluation\n")
        print("G_EVALUATE_WAITING_FOR_TIMEOUT", flush=True)
        while True:
            time.sleep(5)
            print("G_EVALUATE_HEARTBEAT", flush=True)
    assert mode == "success"
    write_json(out / "report.json", {"python": platform.python_version(), "prefix": sys.prefix,
               "elements": ELEMENTS, "maximum_absolute_error": 0,
               "values_sha256": hashlib.sha256(actual).hexdigest()})
    marker(out)
    print("G_EVALUATE_COMPLETE", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["gpu"]:
        gpu()
    elif len(sys.argv) == 3 and sys.argv[1] == "evaluate":
        evaluate(sys.argv[2])
    else:
        raise SystemExit("unexpected stage")
