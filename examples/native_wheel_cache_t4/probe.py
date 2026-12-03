"""Exercise the installed nvdiffrast CUDA wheel and record matched-run facts."""

import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig

import torch
import nvdiffrast.torch as dr
import _nvdiffrast_c


def digest_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compiler_digest(command, prefix):
    name, = shlex.split(command)
    path = shutil.which(name)
    if path is None or not Path(path).resolve().is_relative_to(prefix):
        raise RuntimeError("compiler escaped selected environment")
    return digest_file(path)


def host_facts():
    fields = ("vendor_id", "cpu family", "model", "stepping", "flags")
    models = set()
    for block in re.split(r"\n\s*\n", Path("/proc/cpuinfo").read_text(encoding="ascii").strip()):
        row = {name.strip(): value.strip() for name, sep, value in
               (line.partition(":") for line in block.splitlines()) if sep}
        if "processor" in row:
            models.add(tuple(row[field] if field != "flags" else " ".join(sorted(row[field].split()))
                             for field in fields))
    if not models or any(not all(row) for row in models):
        raise RuntimeError("CPU identity unavailable")
    query = subprocess.check_output(
        ["/usr/bin/nvidia-smi", "--query-gpu=name,compute_cap,driver_version",
         "--format=csv,noheader,nounits"], text=True, timeout=20)
    gpu, = query.strip().splitlines()
    return {"kernel": platform.release(), "libc": list(platform.libc_ver()),
            "cpu_models": sorted(models), "gpu": [field.strip() for field in gpu.split(",")],
            "host_files": {name: digest_file(name) for name in ("/etc/os-release", "/var/lib/dpkg/status")}}


def main():
    prefix = Path(sys.prefix).resolve()
    library = Path(_nvdiffrast_c.__file__).resolve()
    if (prefix != Path(os.environ["CONDA_PREFIX"]).resolve() or not library.is_relative_to(prefix)
            or torch.__version__ != "2.7.1+cu128" or torch.version.cuda != "12.8"
            or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (7, 5)
            or not torch.cuda.get_device_name().upper().endswith("T4")):
        raise RuntimeError("unexpected T4, framework, or installed extension")

    pos = torch.tensor([[[-.5, -.5, 0., 1.], [.5, -.5, 0., 1.], [0., .5, 0., 1.]]],
                       device="cuda", requires_grad=True)
    tri = torch.tensor([[0, 1, 2]], dtype=torch.int32, device="cuda")
    raster, _ = dr.rasterize(dr.RasterizeCudaContext(), pos, tri, resolution=[32, 32])
    raster[..., :2].square().sum().backward()
    pixels = raster[..., 3]
    covered = int((pixels > 0).sum().item())
    if (not torch.isfinite(raster).all() or pixels[0, 16, 16].item() != 1 or pixels[0, 0, 0].item() != 0
            or not 0 < covered < 1024 or pos.grad is None or not torch.isfinite(pos.grad).all()
            or pos.grad.abs().sum().item() == 0):
        raise RuntimeError("nvdiffrast forward or backward check failed")
    torch.cuda.synchronize()
    raster_bytes = raster.detach().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes()

    report = {
        "trial": Path("trial.txt").read_text(encoding="ascii").strip(),
        "host": host_facts(),
        "toolchain": {
            "python": platform.python_version(),
            "interpreter_sha256": digest_file(sys.executable),
            "soabi": sysconfig.get_config_var("SOABI"),
            "cxx_sha256": compiler_digest(os.environ.get("CXX", "c++"), prefix),
            "nvcc_sha256": compiler_digest(os.environ["CUDACXX"], prefix),
            "torch_cuda": torch.version.cuda,
            "torch_cxx11_abi": bool(torch._C._GLIBCXX_USE_CXX11_ABI),
            "torch_config_sha256": hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
        },
        "numerics": {"covered_pixels": covered, "raster_sha256": hashlib.sha256(raster_bytes).hexdigest(),
                     "backward_passed": True},
        "installed": {"path": library.name, "bytes": library.stat().st_size, "sha256": digest_file(library)},
    }
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/probe.json").write_text(json.dumps(report, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
