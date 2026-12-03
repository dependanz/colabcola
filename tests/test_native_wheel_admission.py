"""M2a: compatibility key and pre-install wheel validation, no remote compute."""
from __future__ import annotations

import base64
import copy
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
import zipfile

from colabcola import native_wheel_runtime as nw


ROOT = "fixture-1.0.dist-info"
FILENAME = "fixture-1.0-cp312-cp312-linux_x86_64.whl"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def cpuinfo(model=10, flags="sse sse2 avx", processor=0):
    return (f"processor : {processor}\nvendor_id : GenuineIntel\ncpu family : 6\n"
            f"model : {model}\nstepping : 2\nflags : {flags}\n")


def elf(machine=62):
    # Structurally recognizable synthetic ELF header, NOT executable machine
    # code or proof that any binary can import. M4 runs real native extensions.
    result = bytearray(64)
    result[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<HH", result, 16, 3, machine)
    return bytes(result)


def members():
    return {
        "fixture/native.so": elf(),
        "fixture/__init__.py": b"",
        ROOT + "/METADATA": b"Metadata-Version: 2.1\nName: fixture\nVersion: 1.0\n",
        ROOT + "/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: cp312-cp312-linux_x86_64\n",
    }


def wheel(path, files=None, *, record_change=None, extras=(), symlink=None):
    values = dict(members() if files is None else files)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    for name, body in values.items():
        sha = base64.urlsafe_b64encode(hashlib.sha256(body).digest()).decode().rstrip("=")
        row = (name, "sha256=" + sha, str(len(body)))
        writer.writerow(record_change(row) if record_change else row)
    writer.writerow((ROOT + "/RECORD", "", ""))
    values[ROOT + "/RECORD"] = buffer.getvalue().encode()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, body in values.items():
            if name == symlink:
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                archive.writestr(info, body)
            else:
                # Force the actual archived spelling even on Windows, where
                # ZipInfo normally normalizes a backslash before writing it.
                info = zipfile.ZipInfo(name)
                info.filename = name
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, body)
        for name, body in extras:
            archive.writestr(name, body)
    return path


def identity_fixture():
    definition = {"python": "3.12", "cuda": "12.8",
                  "pip": {"cached_builds": ["./native", "./second"]},
                  "env": {"TORCH_CUDA_ARCH_LIST": "7.5"}}
    prefix = "/content/colabcola/environments/" + "a"*64 + "/envs/train"
    descriptor = {"name": "train", "definition": definition, "prefix": prefix}
    manifest = {
        "job_id": "a"*64, "environment_manager": {"sha256": "b"*64},
        "resources": {"accelerator": "gpu"},
        "environments": {"train": definition},
        "files": [{"path": "native/setup.py", "size": 12, "role": "source", "sha256": "c"*64},
                  {"path": "second/pyproject.toml", "size": 12, "role": "source", "sha256": "d"*64}],
    }
    models = nw._cc_native_cpu_models(cpuinfo())
    runtime = {"release": "release-A", "system": "Linux", "architecture": "x86_64",
               "kernel": "6.1", "libc": ["glibc", "2.39"],
               "host_files": {"/etc/os-release": "e"*64, "/var/lib/dpkg/status": "f"*64},
               "cpu_flags": models[0]["flags"],
               "gpus": [{"name": "Tesla T4", "compute_capability": "7.5", "driver": "580.95.05"}]}
    conda = [{"name": "python", "version": "3.12.16", "build_string": "fixture", "sha256": "0"*64},
             {"name": "setuptools", "version": "84.2", "build_string": "fixture", "sha256": "1"*64}]
    probe = {"schema": 1, "prefix": prefix, "conda_prefix": prefix, "python": "3.12.16",
             "implementation": "cpython", "soabi": "cpython-312-x86_64-linux-gnu",
             "extension_suffix": ".cpython-312-x86_64-linux-gnu.so",
             "interpreter": {"path": prefix + "/bin/python", "sha256": "2"*64},
             "distributions": [
                 {"name": "setuptools", "version": "84.2", "metadata": {"METADATA": "3"*64},
                  "conda_owner_sha256": "1"*64},
                 {"name": "torch", "version": "2.7.1+cu128",
                  "metadata": {"METADATA": "4"*64, "RECORD": "5"*64, "WHEEL": "6"*64}},
             ],
             "compilers": {"cxx": {"path": prefix + "/bin/g++", "sha256": "7"*64},
                           "nvcc": {"path": prefix + "/bin/nvcc", "sha256": "8"*64}},
             "torch": {"version": "2.7.1+cu128", "cuda": "12.8", "cxx11_abi": True, "config_sha256": "9"*64},
             "torch_cuda_arch_list": "7.5"}
    return {"name": "train", "source": "./native", "manifest": manifest, "runtime": runtime,
            "cpu_models": models, "descriptor": descriptor, "probe": probe,
            "conda_packages": conda, "implementation": "a1"*32,
            "previous_wheels": []}


class NativeBuildIdentityTests(unittest.TestCase):
    def key(self, value):
        return nw._cc_native_key_digest(nw._cc_native_build_identity(**value))

    def test_exact_build_identity_invalidation(self):
        value = identity_fixture()
        baseline = self.key(value)
        self.assertEqual(len(baseline), 64)
        unchanged = copy.deepcopy(value)
        unchanged["conda_packages"].reverse()
        self.assertEqual(self.key(unchanged), baseline)
        changes = [
            (("manifest", "job_id"), "b"*64),
            (("runtime", "release"), "release-B"),
            (("runtime", "kernel"), "6.2"),
            (("runtime", "host_files", "/var/lib/dpkg/status"), "1"*64),
            (("runtime", "gpus", 0, "driver"), "581.0"),
            (("runtime", "gpus", 0, "compute_capability"), "8.0"),
            (("cpu_models", 0, "model"), 11),
            (("probe", "python"), "3.12.17"),
            (("probe", "soabi"), "changed-soabi"),
            (("probe", "interpreter", "sha256"), "b"*64),
            (("probe", "distributions", 1, "metadata", "RECORD"), "c"*64),
            (("probe", "compilers", "nvcc", "sha256"), "d"*64),
            (("probe", "torch", "cxx11_abi"), False),
            (("conda_packages", 0, "sha256"), "e"*64),
            (("implementation",), "f"*64),
            (("source",), "./second"),
            (("previous_wheels",), [{"filename": FILENAME, "bytes": 123, "sha256": "b"*64}]),
        ]
        for path, change in changes:
            with self.subTest(path=path):
                candidate = copy.deepcopy(value)
                parent = candidate
                for part in path[:-1]:
                    parent = parent[part]
                parent[path[-1]] = change
                self.assertNotEqual(self.key(candidate), baseline)

    def test_legacy_metadata_requires_conda_ownership_and_is_hash_bound(self):
        candidate = identity_fixture()
        distribution = candidate["probe"]["distributions"][0]
        distribution["metadata"] = {"PKG-INFO": "3"*64}
        baseline = self.key(candidate)
        distribution["metadata"]["PKG-INFO"] = "4"*64
        self.assertNotEqual(self.key(candidate), baseline)
        distribution.pop("conda_owner_sha256")
        distribution["metadata"]["RECORD"] = "5"*64
        with self.assertRaisesRegex(nw.NativeWheelAdmissionError, "verified conda ownership"):
            self.key(candidate)

    def test_missing_or_conflicting_compatibility_is_not_a_cache_key(self):
        changes = [
            (("manifest", "job_id"), None),
            (("manifest", "files"), []),
            (("descriptor", "prefix"), "/other"),
            (("runtime", "cpu_flags"), ["sse"]),
            (("runtime", "gpus"), []),
            (("probe", "soabi"), None),
            (("probe", "distributions", 1, "metadata"), {"METADATA": "a"*64}),
            (("probe", "distributions", 0, "conda_owner_sha256"), "f"*64),
            (("probe", "torch_cuda_arch_list"), None),
            (("probe", "torch", "cuda"), "12.9"),
            (("conda_packages", 0, "sha256"), None),
            (("probe", "compilers"), {}),
            (("source",), "./../escape"),
        ]
        for path, change in changes:
            with self.subTest(path=path):
                candidate = identity_fixture()
                parent = candidate
                for part in path[:-1]:
                    parent = parent[part]
                parent[path[-1]] = change
                with self.assertRaises(nw.NativeWheelAdmissionError):
                    self.key(candidate)

    def test_cpu_model_inventory_exact_and_order_independent(self):
        same = nw._cc_native_cpu_models(cpuinfo() + "\n" + cpuinfo(processor=1))
        self.assertEqual(same, nw._cc_native_cpu_models(cpuinfo()))
        first = cpuinfo(model=10, flags="sse sse2 avx")
        second = cpuinfo(model=11, flags="sse sse2", processor=1)
        self.assertEqual(nw._cc_native_cpu_models(first + "\n" + second),
                         nw._cc_native_cpu_models(second + "\n" + first))
        self.assertEqual(len(nw._cc_native_cpu_models(first + "\n" + second)), 2)
        for text in ("", first.replace("stepping : 2\n", ""), first.replace("flags : sse sse2 avx", "flags :")):
            with self.subTest(text=text):
                with self.assertRaises(nw.NativeWheelAdmissionError):
                    nw._cc_native_cpu_models(text)

    def test_probe_strings_compile(self):
        compile(nw._CC_NATIVE_BUILD_PROBE, "<build probe>", "exec")
        compile(nw._CC_NATIVE_TAG_PROBE, "<tag probe>", "exec")


class NativeSourceVerificationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "native"
        (self.source / "sub").mkdir(parents=True)
        self.files = {"native/setup.py": b"# fixture\n", "native/sub/file.c": b"source\n",
                      "native/sub/empty": b""}
        for name, body in self.files.items():
            (self.root / name).write_bytes(body)
        self.manifest = {"files": [{"path": name, "role": "source", "size": len(body), "sha256": digest(body)}
                                   for name, body in self.files.items()]}
        self.deadline = time.time() + 30

    def verify(self):
        return nw._cc_native_verify_source_tree(self.root, "./native", self.manifest, self.deadline)

    def test_selected_frozen_source_bytes_verified(self):
        self.assertEqual(self.verify(), self.source.resolve())
        (self.source / "sub/file.c").write_bytes(b"mutate\n")
        with self.assertRaisesRegex(nw.NativeWheelAdmissionError, "source bytes or identity changed"):
            self.verify()

    def test_unexpected_or_missing_files_and_directories_rejected(self):
        for relative, directory in (("extra", False), ("emptydir", True)):
            with self.subTest(relative=relative):
                path = self.source / relative
                if directory:
                    path.mkdir()
                else:
                    path.touch()
                with self.assertRaises(nw.NativeWheelAdmissionError):
                    self.verify()
                if directory:
                    path.rmdir()
                else:
                    path.unlink()
        (self.source / "sub/file.c").unlink()
        with self.assertRaisesRegex(nw.NativeWheelAdmissionError, "missing frozen members"):
            self.verify()

    def test_source_symlink_refused(self):
        path = self.source / "sub/file.c"
        path.unlink()
        try:
            path.symlink_to(self.source / "setup.py")
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation unavailable")
        with self.assertRaises(nw.NativeWheelAdmissionError):
            self.verify()

    def test_expired_deadline_refused(self):
        self.deadline = time.time() - 1
        with self.assertRaises(TimeoutError):
            self.verify()


class NativeWheelAdmissionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / FILENAME
        self.deadline = time.time() + 30

    def verify(self, **kw):
        return nw._cc_native_verify_wheel(self.path, self.deadline, **kw)

    def test_exact_byte_and_record_admission(self):
        wheel(self.path)
        result = self.verify()
        self.assertEqual(result["native_members"], 1)
        self.assertEqual(result["filename"], FILENAME)
        self.assertEqual(result["sha256"], digest(self.path.read_bytes()))
        self.assertEqual(result["bytes"], self.path.stat().st_size)
        self.assertEqual(result["tags"], ["cp312-cp312-linux_x86_64"])
        expected = {key: result[key] for key in ("filename", "bytes", "sha256")}
        self.assertEqual(self.verify(expected=expected), result)
        with self.assertRaisesRegex(nw.NativeWheelAdmissionError, "exact expected bytes"):
            self.verify(expected={**expected, "sha256": "f"*64})

    def test_bad_record_hash_size_and_uncovered_member(self):
        for edit in (lambda row: (row[0], "sha256=incorrect", row[2]),
                     lambda row: (row[0], row[1], "999")):
            with self.subTest(edit=edit):
                wheel(self.path, record_change=edit)
                with self.assertRaisesRegex(nw.NativeWheelAdmissionError, "RECORD hash or size"):
                    self.verify()
        wheel(self.path, extras=[("not_in_record.py", b"bad")])
        with self.assertRaisesRegex(nw.NativeWheelAdmissionError, "RECORD coverage"):
            self.verify()

    def test_unsafe_paths_special_files_and_case_collisions(self):
        for name in ("../escape", "/absolute", "a\\b", "C:evil", "a/../b",
                     "fixture/NUL.py", "fixture/Native.so", "Fixture/other.py", "fixture/__init__.py/sub",
                     "fixture-1.0.data/scripts/anything",
                     "fixture-1.0.data/platlib/fixture/native.so"):
            with self.subTest(name=name):
                wheel(self.path, {**members(), name: b"bad"})
                with self.assertRaises(nw.NativeWheelAdmissionError):
                    self.verify()
        wheel(self.path, symlink="fixture/native.so")
        with self.assertRaisesRegex(nw.NativeWheelAdmissionError, "special or linked"):
            self.verify()

    def test_bad_elf_and_no_native_member(self):
        for data in (b"not ELF", elf(machine=183)):
            with self.subTest(data=data[:4]):
                wheel(self.path, {**members(), "fixture/native.so": data})
                with self.assertRaisesRegex(nw.NativeWheelAdmissionError, "non-x86_64"):
                    self.verify()
        files = members()
        del files["fixture/native.so"]
        wheel(self.path, files)
        with self.assertRaisesRegex(nw.NativeWheelAdmissionError, "no x86_64 shared library"):
            self.verify()

    def test_early_zip_directory_and_expanded_bounds(self):
        wheel(self.path)
        for attr, bound in (("_CC_NATIVE_WHEEL_ENTRIES", 3),
                            ("_CC_NATIVE_DIRECTORY_BYTES", 10),
                            ("_CC_NATIVE_EXPANDED_BYTES", 10),
                            ("_CC_NATIVE_WHEEL_BYTES", 10),
                            ("_CC_NATIVE_METADATA_BYTES", 10)):
            with self.subTest(attr=attr), mock.patch.object(nw, attr, bound):
                with self.assertRaises(nw.NativeWheelAdmissionError):
                    self.verify()

    def test_expired_deadline_and_corrupted_zip_rejected(self):
        wheel(self.path)
        self.deadline = time.time() - 1
        with self.assertRaises(TimeoutError):
            self.verify()
        self.deadline = time.time() + 30
        self.path.write_bytes(b"not a zip")
        with self.assertRaises(nw.NativeWheelAdmissionError):
            self.verify()

    def test_tag_probe_runs_in_real_selected_interpreter(self):
        from pip._vendor.packaging.tags import sys_tags
        tag = next(tag for tag in sys_tags() if tag.platform != "any")
        value = {"filename": "fixture-1.0-" + str(tag) + ".whl", "tags": [str(tag)],
                 "distribution": "fixture", "version": "1.0", "dist_info": ROOT}
        def run(candidate):
            return subprocess.run([sys.executable, "-I", "-c", nw._CC_NATIVE_TAG_PROBE, json.dumps(candidate)],
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
        result = run(value)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(tag), json.loads(result.stdout)["compatible_tags"])
        for change in ({"distribution": "other"}, {"version": "2.0"}, {"dist_info": "other-1.0.dist-info"},
                       {"filename": "fixture-1.0-py3-none-any.whl", "tags": ["py3-none-any"]},
                       {"tags": ["cp999-cp999-linux_x86_64"]},
                       {"filename": "fixture-1.0-cp999-cp999-linux_x86_64.whl",
                        "tags": ["cp999-cp999-linux_x86_64"]}):
            with self.subTest(change=change):
                self.assertNotEqual(run({**value, **change}).returncode, 0)


if __name__ == "__main__":
    unittest.main()
