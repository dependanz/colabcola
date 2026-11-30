"""Bounded CPU positive control for real host telemetry and publication."""
import json
import os
from pathlib import Path
import time


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


def main():
    # Fixed, deliberately small memory footprint; do not chase RAM/PSI thresholds.
    buffer = bytearray(16 * 1024 * 1024)
    for offset in range(0, len(buffer), 4096):
        buffer[offset] = 1
    stage = Path("outputs/stage1")
    write_json(stage / "data.json", {"touched_bytes": len(buffer), "pages": len(buffer) // 4096})
    write_json(stage / "complete.json", {"state": "complete"})
    start = time.monotonic()
    for tick in range(36):
        print(f"M4 workload progress {tick + 1}/36", flush=True)
        time.sleep(max(0, start + (tick + 1) * 5 - time.monotonic()))
    write_json(Path("outputs/summary.json"), {"state": "success", "ticks": 36,
               "allocated_bytes": len(buffer), "checksum": sum(buffer)})
    print("M4 workload complete", flush=True)


if __name__ == "__main__":
    main()
