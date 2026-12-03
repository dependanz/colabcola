"""Offline recipe-to-provisioning acceptance with real native build/install.

The local rehearsal replaces the Colab allocation and micromamba package
solver with a fresh venv and a synthetic conda inventory. Pip, the PEP 517
backend, C compiler, wheel admission, worker, private storage and extension
import execute for real. It is not a CUDA or live Drive benchmark.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import sysconfig
import tempfile
import time
import unittest
from unittest import mock
import urllib.error
import zipfile

from colabcola import build_bundle, build_notebook, lifecycle_io as lio
from colabcola import lifecycle_worker as worker
from colabcola.environments import normalize_environments
from colabcola.errors import SpecError
from colabcola.invocation import load_job_invocation
from colabcola.lifecycle import verify_final
from colabcola.packager import package, parser
from test_environment_cache import fixture_manager_download, fixture_manager_run
from test_private_assets import AssetDriveHTTP


def declaration():
    return {"work": {"python": f"{sys.version_info.major}.{sys.version_info.minor}",
                     "pip": {"no_build_isolation": True, "cached_builds": ["./native"]}}}


def pack(root, project, stem, environments=None, extra=()):
    output = root / (stem + ".colajob")
    args = parser().parse_args(["--project", str(project), "--output", str(output),
                                "--name", "selective-native-fixture", "--artifact", "outputs/**",
                                "--timeout", "120", "--max-seconds", "600", *extra])
    args.environments = environments if environments is not None else declaration()
    args.steps = [{"name": "work", "environment": "work", "command": ["python", "stage.py"]}]
    package(args)
    return build_bundle(load_job_invocation(output))


class CachedBuildDeclarationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.project = self.root / "project"
        self.project.mkdir()
        (self.project / "native").mkdir()
        (self.project / "native/setup.py").write_text("# frozen local package\n", encoding="utf-8")
        (self.project / "stage.py").write_text("pass\n", encoding="utf-8")

    def test_opt_in_declaration_and_default(self):
        parsed = normalize_environments(declaration())["work"]
        self.assertEqual(parsed["pip"]["cached_builds"], ["./native"])
        self.assertTrue(parsed["pip"]["no_build_isolation"])
        ordinary = normalize_environments({"work": {"python": "3.12"}})["work"]
        self.assertNotIn("cached_builds", ordinary["pip"])
        other = declaration()
        other["second"] = {"python": "3.12", "cache": True}
        self.assertTrue(normalize_environments(other)["second"]["cache"])

    def test_invalid_and_overlapping_declarations(self):
        cases = (None, True, "./native", [], ["native"], ["./"], ["./../native"],
                 ["./native/.."], ["./native//sub"], ["./native."], ["./native "],
                 ["./native\\sub"], ["./native:\u0001"], ["./outputs/native"],
                 ["./_COLABCOLA/native"], ["./native", "./Native"],
                 ["./native", "./native/sub"], ["./native" + str(i) for i in range(9)])
        for value in cases:
            with self.subTest(value=value):
                env = declaration()
                env["work"]["pip"]["cached_builds"] = value
                with self.assertRaises(SpecError):
                    normalize_environments(env)
        for update in ({"no_build_isolation": False}, {"packages": ["./native"]},
                       {"packages": ["./native/sub"]}):
            with self.subTest(update=update):
                env = declaration()
                env["work"]["pip"].update(update)
                with self.assertRaises(SpecError):
                    normalize_environments(env)
        env = declaration()
        env["work"]["cache"] = True
        with self.assertRaises(SpecError):
            normalize_environments(env)

    def test_packaging_frozen_job_and_compiled_notebook(self):
        with mock.patch("subprocess.run", side_effect=AssertionError("packaging executed source")), \
             mock.patch("urllib.request.urlopen", side_effect=AssertionError("packaging accessed network")):
            first = pack(self.root, self.project, "first")
            second = pack(self.root, self.project, "second")
        self.assertEqual(first.job_id, second.job_id)
        manifest = json.loads(first.canonical_manifest_bytes)
        self.assertEqual(manifest["environments"]["work"]["pip"]["cached_builds"], ["./native"])
        self.assertTrue(any(row["path"] == "native/setup.py" and row["role"] == "source"
                            for row in manifest["files"]))
        notebook = json.loads(build_notebook(first).notebook_bytes)
        source = next(cell["source"] for cell in notebook["cells"]
                      if cell["metadata"].get("colabcola", {}).get("group") == "environment")
        self.assertIn("class NativeWheelCacheContext", source)
        self.assertIn("COLABCOLA_NATIVE_WHEEL_CACHE_STORAGE", source)
        self.assertIn("_COLABCOLA_NATIVE_WHEEL_IMPLEMENTATION", source)
        compile(source, "<environment cell>", "exec")
        ordinary = pack(self.root, self.project, "ordinary", {"work": {"python": "3.12"}})
        raw = build_notebook(ordinary).notebook_bytes.decode()
        self.assertNotIn("class NativeWheelCacheContext", raw)
        (self.project / "native/setup.py").write_text("# changed\n", encoding="utf-8")
        self.assertNotEqual(pack(self.root, self.project, "changed").job_id, first.job_id)

    def test_missing_and_excluded_build_sources_rejected(self):
        with self.assertRaisesRegex(SpecError, "cached native build"):
            pack(self.root, self.project, "excluded", extra=("--exclude", "native/**"))
        (self.project / "native/setup.py").unlink()
        with self.assertRaisesRegex(SpecError, "cached native build"):
            pack(self.root, self.project, "missing")

    def test_requirements_and_external_data_overlap_rejected(self):
        (self.project / "req.txt").write_text("./native\n", encoding="utf-8")
        env = declaration()
        env["work"]["pip"]["requirements"] = ["req.txt"]
        with self.assertRaisesRegex(SpecError, "cached native build"):
            pack(self.root, self.project, "requirement", env)
        outside = self.root / "outside.bin"
        outside.write_bytes(b"not source")
        with self.assertRaisesRegex(SpecError, "cached native build"):
            pack(self.root, self.project, "data", extra=("--data", str(outside) + "=native/data.bin"))

    def test_schema_checks_opt_in_and_conflict(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("optional JSON schema validator unavailable")
        pack(self.root, self.project, "schema")
        mapping = json.loads((self.root / "schema.colajob").read_text())
        schema = json.loads((Path(__file__).parents[1] / "schemas/job-v1.schema.json").read_text())
        validator = jsonschema.Draft202012Validator(schema)
        validator.validate(mapping)
        mapping["environments"]["work"]["cache"] = True
        with self.assertRaises(jsonschema.ValidationError):
            validator.validate(mapping)
        mapping["environments"]["work"]["cache"] = False
        mapping["environments"]["work"]["pip"]["cached_builds"] = ["./../escape"]
        with self.assertRaises(jsonschema.ValidationError):
            validator.validate(mapping)


_NATIVE_BUILDS = []
_NATIVE_INSTALLS = []


def native_fixture_run(argv, **kwargs):
    if "create" in argv and "--prefix" in argv:
        output = fixture_manager_run(argv, **kwargs)
        prefix = Path(argv[argv.index("--prefix") + 1])
        conda_meta = prefix / "conda-meta"
        conda_meta.mkdir()
        # Exercise both legacy metadata layouts in the real target interpreter.
        site = prefix / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
        legacy_directory = site / "cc_legacy_directory-1.0.egg-info"
        legacy_directory.mkdir()
        directory_metadata = legacy_directory / "PKG-INFO"
        directory_metadata.write_text("Metadata-Version: 2.1\nName: cc-legacy-directory\nVersion: 1.0\n",
                                      encoding="utf-8")
        file_metadata = site / "cc_legacy_file-1.0.egg-info"
        file_metadata.write_text("Metadata-Version: 2.1\nName: cc-legacy-file\nVersion: 1.0\n",
                                 encoding="utf-8")
        (conda_meta / "fixture-python.json").write_text(json.dumps(
            {"name": "python", "version": platform.python_version(), "build": "fixture_0",
             "sha256": "a" * 64,
             "files": [path.relative_to(prefix).as_posix() for path in (directory_metadata, file_metadata)]}),
            encoding="utf-8")
        return output
    if "pip" in argv and "wheel" in argv:
        assert "--no-index" in argv and "--no-deps" in argv and "--no-build-isolation" in argv
        _NATIVE_BUILDS.append(list(argv))
    if "pip" in argv and "install" in argv and argv[-1].endswith(".whl"):
        assert "--no-index" in argv and "--no-deps" in argv
        _NATIVE_INSTALLS.append(list(argv))
    assert "test-lease" not in str(kwargs["env"])
    assert "PRIVATE_FIXTURE_TOKEN" not in kwargs["env"]
    return fixture_manager_run(argv, **kwargs)


_C_SOURCE = r'''
#include <Python.h>
static PyObject *value(PyObject *self, PyObject *args) { return PyLong_FromLong(17); }
static PyMethodDef methods[] = {{"value", value, METH_NOARGS, NULL}, {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_cc_selective_probe", NULL, -1, methods};
PyMODINIT_FUNC PyInit__cc_selective_probe(void) { return PyModule_Create(&module); }
'''

# A standard-library-only in-tree PEP 517 backend avoids installing test
# dependencies from an index. Pip invokes it, and it compiles actual ELF.
_BACKEND = r'''
import base64
import csv
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
import zipfile

def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    root = Path(__file__).resolve().parent
    tag = "cp" + str(sys.version_info.major) + str(sys.version_info.minor)
    tag += "-" + tag + "-" + sysconfig.get_platform().replace("-", "_").replace(".", "_")
    dist = "cc_native_probe-1.0.dist-info"
    filename = "cc_native_probe-1.0-" + tag + ".whl"
    with tempfile.TemporaryDirectory() as temp:
        binary = Path(temp) / ("_cc_selective_probe" + sysconfig.get_config_var("EXT_SUFFIX"))
        subprocess.run(["cc", "-shared", "-fPIC", "-I" + sysconfig.get_path("include"),
                        str(root / "native.c"), "-o", str(binary)],
                       check=True, timeout=30)
        members = {
            binary.name: binary.read_bytes(),
            dist + "/METADATA": b"Metadata-Version: 2.1\nName: cc-native-probe\nVersion: 1.0\n",
            dist + "/WHEEL": ("Wheel-Version: 1.0\nGenerator: offline-fixture\nRoot-Is-Purelib: false\nTag: "
                              + tag + "\n").encode(),
        }
    rows = io.StringIO(newline="")
    writer = csv.writer(rows, lineterminator="\n")
    for name, body in sorted(members.items()):
        sha = base64.urlsafe_b64encode(hashlib.sha256(body).digest()).decode().rstrip("=")
        writer.writerow([name, "sha256=" + sha, len(body)])
    writer.writerow([dist + "/RECORD", "", ""])
    members[dist + "/RECORD"] = rows.getvalue().encode()
    with zipfile.ZipFile(Path(wheel_directory) / filename, "w", compression=zipfile.ZIP_DEFLATED) as out:
        for name, body in sorted(members.items()):
            out.writestr(zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)), body)
    return filename
'''


@unittest.skipUnless(sys.platform == "linux" and platform.machine() == "x86_64"
                     and shutil.which("cc") and shutil.which("c++"),
                     "real Linux x86_64 native wheel rehearsal requires C/C++ compiler")
class NativeWheelProvisioningTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.content = self.root / "content"
        self.project = self.root / "project"
        (self.project / "native").mkdir(parents=True)
        (self.project / "native/pyproject.toml").write_text(
            '[build-system]\nrequires=[]\nbuild-backend="fixture_backend"\nbackend-path=["."]\n',
            encoding="utf-8")
        (self.project / "native/fixture_backend.py").write_text(_BACKEND, encoding="utf-8")
        (self.project / "native/native.c").write_text(_C_SOURCE, encoding="utf-8")
        (self.project / "stage.py").write_text('''import hashlib,json,os,sys
from pathlib import Path
import _cc_selective_probe
assert Path(sys.prefix) == Path(os.environ["CONDA_PREFIX"])
assert "PRIVATE_FIXTURE_TOKEN" not in os.environ
assert "test-lease" not in str(dict(os.environ))
Path("outputs").mkdir(exist_ok=True)
Path("outputs/result.json").write_text(json.dumps({
    "value":_cc_selective_probe.value(),
    "sha256":hashlib.sha256(Path(_cc_selective_probe.__file__).read_bytes()).hexdigest()}))
''', encoding="utf-8")
        remote = self.root / "remote"
        remote.mkdir()
        self.drive = AssetDriveHTTP(remote)
        _NATIVE_BUILDS.clear()
        _NATIVE_INSTALLS.clear()

    def storage(self, parent, token):
        return lio.NativeWheelCacheStorage(parent, token, store_factory=self.drive.factory)

    def execute(self, artifact, stem, *, managed=True, release="fixture-selective-A",
                expected_state="success"):
        if self.content.exists():
            shutil.rmtree(self.content)
        document = json.loads(artifact.notebook_bytes)
        for cell in document["cells"]:
            if cell["cell_type"] == "code" and cell["metadata"]["colabcola"]["group"] == "environment":
                anchor = "# Build all declared environments as a separate stage before any workload step."
                self.assertEqual(cell["source"].count(anchor), 1)
                cell["source"] = cell["source"].replace(anchor,
                    "from test_native_wheel_provisioning import fixture_manager_download, native_fixture_run\n"
                    "_colabcola_env_download = fixture_manager_download\n"
                    "_colabcola_env_run = native_fixture_run\n" + anchor, 1)
        control = self.root / stem
        control.mkdir()
        raw = json.dumps(document).encode()
        (control / "notebook.ipynb").write_bytes(raw)
        lio.atomic(control / "drive-token.json", {"access_token": "test-lease", "expires_at": time.time()+1800})
        config = {"directory": str(control), "content_root": str(self.content), "deadline": time.time()+600,
                  "files": {"notebook.ipynb": lio.digest(raw)}}
        if managed:
            config["parent"] = "private-parent"
        lio.atomic(control / "worker.json", config)
        with mock.patch.dict(os.environ, {"COLAB_RELEASE_TAG": release, "PRIVATE_FIXTURE_TOKEN": "test-lease"}), \
             mock.patch.object(worker, "NativeWheelCacheStorage", side_effect=self.storage), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            if expected_state == "success":
                worker.execute_notebook(control / "worker.json")
            else:
                with self.assertRaisesRegex(RuntimeError, f"colabcola job ended in {expected_state};"):
                    worker.execute_notebook(control / "worker.json")
        root = self.content / "colabcola/results" / artifact.bundle.job_id
        result = verify_final(root, artifact.bundle.job_id)
        self.assertEqual(result["terminal_state"], expected_state, result.get("failure"))
        self.assertNotIn("test-lease", json.dumps(result))
        report = result["environment"]["environments"]["environments"]["work"]["native_wheels"][0]
        with zipfile.ZipFile(root / "artifacts.zip") as archive:
            if expected_state != "success":
                self.assertEqual(archive.namelist(), ["result.json"])
                self.assertEqual(result["steps"], [])
                self.assertEqual(result["failure"]["environment"], "work")
                return report, result
            output = json.loads(archive.read("outputs/result.json"))
        self.assertEqual(output["sha256"], report["installed"]["native_files"][0]["sha256"])
        return report, output

    def test_real_cold_warm_corruption_invalidation_and_standalone(self):
        artifact = build_notebook(pack(self.root, self.project, "job"))
        cold, first = self.execute(artifact, "cold")
        self.assertEqual(cold["state"], "miss", cold)
        self.assertTrue(cold["built"])
        self.assertTrue(cold["published"], cold)
        self.assertEqual(cold["confirmed_uploaded_bytes"], cold["wheel"]["bytes"])
        self.assertEqual(first["value"], 17)
        warm, second = self.execute(artifact, "warm")
        self.assertEqual(warm["state"], "hit", warm)
        self.assertFalse(warm["built"])
        self.assertFalse(warm["published"])
        self.assertEqual(warm["key"], cold["key"])
        self.assertEqual(warm["wheel"], cold["wheel"])
        self.assertEqual(second, first)
        self.assertEqual(len(_NATIVE_BUILDS), 1)
        self.assertEqual(len(_NATIVE_INSTALLS), 2)
        member_ids = [key for key, obj in self.drive.objects.items()
                      if obj["appProperties"]["cc_kind"] == lio.PRIVATE_ASSET_KIND_PREFIX + "member"]
        self.assertTrue(member_ids)
        self.drive.corrupt.update(member_ids)
        fallback, third = self.execute(artifact, "corrupt")
        self.assertEqual(fallback["state"], "rebuild", fallback)
        self.assertTrue(fallback["built"])
        self.assertFalse(fallback["published"])
        self.assertEqual(third["value"], 17)
        self.drive.corrupt.clear()

        def deny_drive(req, timeout):
            raise urllib.error.HTTPError(req.full_url, 403, "fixture access denied", {}, None)

        with mock.patch.object(self.drive, "request", side_effect=deny_drive) as unavailable:
            denied, recovered = self.execute(artifact, "unavailable")
        unavailable.assert_called()
        self.assertEqual(denied["state"], "rebuild", denied)
        self.assertEqual(denied["key"], cold["key"])
        self.assertEqual(denied["reason"], "DriveAccessUnavailable")
        self.assertTrue(denied["built"])
        self.assertFalse(denied["published"])
        self.assertEqual(recovered["value"], 17)

        changed, fourth = self.execute(artifact, "release-change", release="fixture-selective-B")
        self.assertEqual(changed["state"], "miss", changed)
        self.assertNotEqual(changed["key"], cold["key"])
        self.assertTrue(changed["built"])
        self.assertEqual(fourth["value"], 17)
        before = len(self.drive.events)
        standalone, fifth = self.execute(artifact, "standalone", managed=False)
        self.assertEqual(standalone["state"], "bypass", standalone)
        self.assertTrue(standalone["built"])
        self.assertNotIn("key", standalone)
        self.assertEqual(len(self.drive.events), before)
        self.assertEqual(fifth["value"], 17)
        original_source = self.project / "native/native.c"
        original_source.write_text(_C_SOURCE.replace("PyLong_FromLong(17)", "PyLong_FromLong(29)"),
                                   encoding="utf-8")
        updated = build_notebook(pack(self.root, self.project, "source-change"))
        source_change, updated_output = self.execute(updated, "source-change")
        self.assertEqual(source_change["state"], "miss", source_change)
        self.assertNotEqual(source_change["key"], cold["key"])
        self.assertNotEqual(source_change["wheel"]["sha256"], cold["wheel"]["sha256"])
        self.assertTrue(source_change["built"])
        self.assertEqual(updated_output["value"], 29)
        self.assertEqual(len(_NATIVE_BUILDS), 6)
        self.assertEqual(len(_NATIVE_INSTALLS), 7)
        print("SELECTIVE CACHE EVIDENCE", json.dumps({
            "cold": {k: v for k, v in cold.items() if k != "runtime_fingerprint"},
            "warm": {k: v for k, v in warm.items() if k != "runtime_fingerprint"},
            "fallback_state": fallback["state"], "release_change": changed["state"],
            "unavailable_drive": denied["state"], "source_change": source_change["state"],
            "standalone": standalone["state"], "builds": len(_NATIVE_BUILDS),
            "installs": len(_NATIVE_INSTALLS)}, sort_keys=True))


    def test_interrupted_index_publication_does_not_expose_a_hit(self):
        artifact = build_notebook(pack(self.root, self.project, "job"))
        index_kind = lio.NATIVE_WHEEL_CACHE_KIND_PREFIX + "commit"
        self.drive.fail_kind = index_kind
        first, output = self.execute(artifact, "interrupted")
        self.assertEqual(output["value"], 17)
        self.assertTrue(first["built"])
        self.assertFalse(first["published"])
        self.assertEqual(first["publish_error"], "DriveAccessUnavailable")
        kinds = {obj["appProperties"]["cc_kind"] for obj in self.drive.objects.values()}
        self.assertIn(lio.PRIVATE_ASSET_KIND_PREFIX + "commit", kinds)
        self.assertNotIn(index_kind, kinds)

        self.drive.fail_kind = None
        retry, retried_output = self.execute(artifact, "retry-publication")
        self.assertEqual(retry["state"], "miss", retry)
        self.assertEqual(retry["key"], first["key"])
        self.assertTrue(retry["built"])
        self.assertTrue(retry["published"], retry)
        self.assertEqual(retried_output["value"], output["value"])
        self.assertEqual(len(_NATIVE_BUILDS), 2)
        self.assertEqual(len(_NATIVE_INSTALLS), 2)

    def test_cold_dependency_check_failure_stops_execution_and_publication(self):
        backend_path = self.project / "native/fixture_backend.py"
        backend_path.write_text(_BACKEND.replace(
            r"Name: cc-native-probe\nVersion: 1.0\n",
            r"Name: cc-native-probe\nVersion: 1.0\nRequires-Dist: cc-fixture-dependency-unavailable==9999\n"),
            encoding="utf-8")
        artifact = build_notebook(pack(self.root, self.project, "job"))
        failed, result = self.execute(artifact, "broken-dependency", expected_state="environment_failed")
        self.assertEqual(failed["state"], "failed")
        self.assertTrue(failed["built"])
        self.assertIn("install_seconds", failed)
        self.assertIn("check native wheel dependencies failed", result["failure"]["message"])
        self.assertIn("cc-fixture-dependency-unavailable", result["failure"]["message"])
        self.assertFalse(failed["published"])
        self.assertFalse(any(event[0] == "put" for event in self.drive.events))
        self.assertEqual(len(_NATIVE_BUILDS), 1)
        self.assertEqual(len(_NATIVE_INSTALLS), 1)

    def test_warm_installed_hash_failure_stops_without_rebuilding(self):
        artifact = build_notebook(pack(self.root, self.project, "job"))
        cold, _ = self.execute(artifact, "cold")
        self.assertTrue(cold["published"], cold)
        before = len(self.drive.events)
        run = fixture_manager_run
        changed = []

        def corrupt_installed_library(argv, **kwargs):
            result = run(argv, **kwargs)
            if "pip" in argv and "install" in argv and argv[-1].endswith(".whl"):
                prefix = Path(argv[argv.index("--prefix") + 1])
                installed, = prefix.rglob("_cc_selective_probe*.so")
                body = installed.read_bytes()
                installed.write_bytes(body[:-1] + bytes([body[-1] ^ 1]))
                changed.append(installed)
            return result

        with mock.patch(__name__ + ".fixture_manager_run", side_effect=corrupt_installed_library):
            failed, result = self.execute(artifact, "wrong-installed-hash", expected_state="environment_failed")
        self.assertEqual(len(changed), 1)
        self.assertEqual(failed["state"], "failed")
        self.assertEqual(failed["wheel"], cold["wheel"])
        self.assertEqual(failed["key"], cold["key"])
        self.assertIn("installed native library hash differs", result["failure"]["message"])
        self.assertFalse(failed["built"])
        self.assertFalse(failed["published"])
        self.assertFalse(any(event[0] == "put" for event in self.drive.events[before:]))
        self.assertEqual(len(_NATIVE_BUILDS), 1)
        self.assertEqual(len(_NATIVE_INSTALLS), 2)


if __name__ == "__main__":
    unittest.main()
