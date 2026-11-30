"""Bounded CPU-only fixture: intentionally exceed the managed 90-second timeout."""
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

CHILD_SECONDS = 300
STAGE = Path("outputs/stage1")
RECEIPT = Path("child-ready.json")


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def identity():
    def descriptor(fd):
        info = os.fstat(fd)
        return {"device": info.st_dev, "inode": info.st_ino, "pipe": stat.S_ISFIFO(info.st_mode)}
    return {"pid": os.getpid(), "pgid": os.getpgrp(), "sid": os.getsid(0),
            "stdout": descriptor(1), "stderr": descriptor(2)}


def child():
    start = time.monotonic()
    facts = identity()
    atomic_json(RECEIPT, facts)
    while time.monotonic() - start < CHILD_SECONDS:
        print("M4_CHILD_ALIVE " + json.dumps({"pid": facts["pid"],
              "elapsed_seconds": round(time.monotonic() - start, 3)}), flush=True)
        time.sleep(5)
    print("M4_CHILD_NATURAL_EXIT", flush=True)


def main():
    STAGE.mkdir(parents=True)
    process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--child"],
                               stdin=subprocess.DEVNULL)
    ready_deadline = time.monotonic() + 15
    while not RECEIPT.is_file():
        if process.poll() is not None or time.monotonic() >= ready_deadline:
            raise RuntimeError("child readiness failed")
        time.sleep(0.05)
    descendant = json.loads(RECEIPT.read_text(encoding="utf-8"))
    parent = identity()
    if (descendant["pid"] != process.pid or descendant["pgid"] != parent["pgid"]
            or descendant["sid"] != parent["sid"]
            or any(descendant[key] != parent[key] or not parent[key]["pipe"]
                   for key in ("stdout", "stderr"))):
        raise RuntimeError("child must share workload group and inherited pipes")
    atomic_json(STAGE / "data.json", {"schema": 1, "parent": parent, "child": descendant,
                                     "intended_child_seconds": CHILD_SECONDS})
    atomic_json(STAGE / "complete.json", {"state": "complete"})
    print("M4_STAGE_ONE_COMPLETE", flush=True)
    # The managed supervisor, not this workload, is responsible for termination.
    process.wait()
    raise RuntimeError("child exited before the intended workload timeout")


if __name__ == "__main__":
    if sys.argv[1:] == ["--child"]:
        child()
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit("unexpected fixture arguments")
