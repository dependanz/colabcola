"""Small ordinary three-command pipeline; stage two deliberately exits 7."""
import os
from pathlib import Path
import sys
import time


def stage1():
    out = Path("outputs/stage1")
    out.mkdir(parents=True)
    (out / "features.bin").write_bytes(b"complete features\n")
    temporary = out / "complete.tmp"
    temporary.write_bytes(b'{"state":"complete"}\n')
    os.replace(temporary, out / "complete.json")
    print("M4_STAGE1_COMPLETE", flush=True)


def stage2():
    out = Path("outputs/stage2")
    out.mkdir(parents=True)
    (out / "partial.bin").write_bytes(b"unfinished stage two\n")
    print("M4_STAGE2_PARTIAL", flush=True)
    # Leave time for ordinary worker polling/publication. This wait is not
    # a durability guarantee; the acceptance verifier checks actual commits.
    time.sleep(30)
    print("M4_STAGE2_INTENTIONAL_EXIT_7", flush=True)
    raise SystemExit(7)


def stage3():
    Path("outputs/stage3").mkdir(parents=True)
    Path("outputs/stage3/unexpected.bin").write_bytes(b"must not run")
    print("M4_UNEXPECTED_STAGE3", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["stage1"]:
        stage1()
    elif sys.argv[1:] == ["stage2"]:
        stage2()
    elif sys.argv[1:] == ["stage3"]:
        stage3()
    else:
        raise SystemExit("unknown fixture stage")
