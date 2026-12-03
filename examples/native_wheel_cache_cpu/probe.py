"""Verify that the installed native extension executes in the selected prefix."""

import hashlib
import json
import os
from pathlib import Path
import sys

import _cc_cache_cpu_probe


prefix = Path(sys.prefix).resolve()
library = Path(_cc_cache_cpu_probe.__file__).resolve()
if (prefix != Path(os.environ["CONDA_PREFIX"]).resolve()
        or not library.is_relative_to(prefix)):
    raise RuntimeError("native CPU probe escaped its selected environment")

values = [_cc_cache_cpu_probe.transform(i) for i in range(256)]
if values != [i * i + 3 for i in range(256)]:
    raise RuntimeError("native CPU probe returned an incorrect value")

report = {
    "trial": Path("trial.txt").read_text(encoding="ascii").strip(),
    "values": values,
    "library_bytes": library.stat().st_size,
    "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
}
Path("outputs").mkdir(exist_ok=True)
Path("outputs/probe.json").write_text(json.dumps(report, sort_keys=True) + "\n", encoding="utf-8")
