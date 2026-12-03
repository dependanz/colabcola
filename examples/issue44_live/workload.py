"""Small ordinary three-command pipeline; stage two deliberately exits 7."""
import json
import os
from pathlib import Path
import stat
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


def filesystem_evidence():
    # Small, fixture-only probe of our own paths. Do not record mount sources,
    # remote names, absolute paths, other files or credential-bearing metadata.
    values = {}
    for relative in (".", "outputs", "outputs/stage1", "outputs/stage2",
                     "outputs/stage1/features.bin", "outputs/stage1/complete.json",
                     "outputs/stage2/partial.bin"):
        value = {}
        fd = None
        try:
            info = os.lstat(relative)
            value.update(device=info.st_dev, inode=info.st_ino,
                         regular=stat.S_ISREG(info.st_mode), directory=stat.S_ISDIR(info.st_mode),
                         symlink=stat.S_ISLNK(info.st_mode))
            fd = os.open(relative, os.O_PATH | os.O_NOFOLLOW)
            opened = os.fstat(fd)
            value["descriptor_identity_matches"] = (info.st_dev, info.st_ino, info.st_mode) == (
                opened.st_dev, opened.st_ino, opened.st_mode)
            with open("/proc/self/fdinfo/" + str(fd), "r", encoding="ascii") as stream:
                data = stream.read(4097)
            value["mount_id"] = next((int(line.split(":", 1)[1].strip())
                                     for line in data.splitlines() if line.startswith("mnt_id:")), None)
        except (OSError, ValueError, AttributeError) as exc:
            value["error_type"] = type(exc).__name__
        finally:
            if fd is not None:
                os.close(fd)
        values[relative] = value
    print("M4_FILESYSTEM " + json.dumps(values, sort_keys=True), flush=True)


def stage2():
    out = Path("outputs/stage2")
    out.mkdir(parents=True)
    (out / "partial.bin").write_bytes(b"unfinished stage two\n")
    print("M4_STAGE2_PARTIAL", flush=True)
    filesystem_evidence()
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
