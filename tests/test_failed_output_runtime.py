"""Issue #44: inventory only, not an authorization to recover incomplete files."""
from __future__ import annotations

import contextlib
import glob
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from types import SimpleNamespace
import zipfile

from colabcola import (
    DriveControllerAuth, JobSpec, bind_job_arguments, build_bundle,
    build_drive_controller, build_notebook, build_staged_bundle,
    drive_receipt_for_observed_upload, write_staged_bundle,
)
from colabcola import failed_output_runtime as inventory
from colabcola.lifecycle import verify_final
from test_notebook import notebook_job


def declarations(*patterns, maximum_bytes=1024 * 1024):
    return [{"pattern": pattern, "required": True, "maximum_bytes": maximum_bytes}
            for pattern in patterns]


def root_identity(path):
    info = path.stat()
    return info.st_dev, info.st_ino


def supports_safe_hashes():
    return (os.scandir in os.supports_fd and os.open in os.supports_dir_fd
            and os.stat in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW")
            and hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NONBLOCK"))


def supports_mount_identity():
    return (sys.platform.startswith("linux") and supports_safe_hashes()
            and hasattr(os, "O_PATH"))


class OverlayMetadata:
    """Model overlayfs stat(2): regular files may have nonuniform st_dev.

    Actual paths, descriptors, mount IDs and file reads remain real. Only
    the inode device number from stat/fstat/lstat is varied consistently.
    """
    def __init__(self):
        self.supports_dir_fd = (os.supports_dir_fd - {os.stat}) | {self.stat}

    def __getattr__(self, name):
        return getattr(os, name)

    @staticmethod
    def adjust(info):
        if not stat.S_ISREG(info.st_mode):
            return info
        fields = {name: getattr(info, name) for name in (
            "st_dev", "st_ino", "st_mode", "st_size", "st_mtime_ns",
            "st_ctime_ns", "st_nlink")}
        fields["st_dev"] += 1000000
        return SimpleNamespace(**fields)

    def stat(self, *args, **kwargs):
        return self.adjust(os.stat(*args, **kwargs))

    def lstat(self, *args, **kwargs):
        return self.adjust(os.lstat(*args, **kwargs))

    def fstat(self, fd):
        return self.adjust(os.fstat(fd))


class FailedOutputInventoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "job"
        self.root.mkdir()
        self.identity = root_identity(self.root)

    def write(self, relative, data):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def scan(self, *patterns, **limits):
        return inventory._colabcola_inventory_scan(
            self.root, declarations(*patterns), time.monotonic() + 5,
            root_identity=self.identity, **limits)

    def test_glob_parity_and_overlapping_declarations(self):
        for name in ("outputs/a.txt", "outputs/sub/a.txt", "outputs/sub/b.bin",
                     "outputs/.hidden", "outputs/.private/inside.txt",
                     "outside.txt", "outputs/regular-file"):
            self.write(name, name.encode())
        patterns = ("outputs/**", "outputs/**/*.txt", "outputs/sub/[ab].*",
                    "outputs/.private/*.txt", "outputs/.hidden", "outputs/regular-file/**")
        expected = sorted({Path(path).relative_to(self.root).as_posix()
                           for pattern in patterns
                           for path in glob.glob(str(self.root / pattern), recursive=True)
                           if Path(path).is_file()})
        result = self.scan(*patterns)
        self.assertEqual(result["state"], "complete", result)
        self.assertEqual([f["path"] for f in result["files"]], expected)
        self.assertEqual(result["file_count"], len(expected))
        self.assertEqual(result["bytes"], sum((self.root / name).stat().st_size for name in expected))
        self.assertEqual(result["limitations"], [])
        self.assertEqual(self.scan("outputs/regular-file/**")["file_count"], 0)
        for record in result["files"]:
            if supports_safe_hashes():
                self.assertEqual(record["sha256"], hashlib.sha256((self.root / record["path"]).read_bytes()).hexdigest())
                self.assertEqual(record["hash_status"], "verified")
            else:
                self.assertIsNone(record["sha256"])
                self.assertEqual(record["hash_status"], "unavailable")

    def test_hidden_paths_follow_explicit_pattern_only(self):
        self.write("outputs/.hidden/a.bin", b"private")
        self.write("outputs/.file", b"hidden")
        self.write("outputs/public/b.bin", b"public")
        self.assertEqual([f["path"] for f in self.scan("outputs/**")["files"]],
                         ["outputs/public/b.bin"])
        self.assertEqual([f["path"] for f in self.scan("outputs/**/.file", "outputs/.hidden/**")["files"]],
                         ["outputs/.file", "outputs/.hidden/a.bin"])

    @unittest.skipUnless(os.name == "posix", "POSIX links and FIFO fixture")
    def test_links_and_special_files_never_enter_inventory(self):
        outside = self.root.parent / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_bytes(b"outside-secret")
        safe = self.write("outputs/ok.txt", b"abc")
        (safe.parent / "link-dir").symlink_to(outside, target_is_directory=True)
        (safe.parent / "link-file").symlink_to(outside / "secret.txt")
        (safe.parent / "broken").symlink_to(outside / "missing")
        os.mkfifo(safe.parent / "fifo")
        (safe.parent / "loop").symlink_to(safe.parent, target_is_directory=True)
        report = self.scan("outputs/**")
        self.assertEqual(report["state"], "partial")
        self.assertIn("unsafe_entry", report["limitations"])
        self.assertIn("symlink_entry", report["limitations"])
        self.assertIn("nonregular_entry", report["limitations"])
        self.assertEqual([f["path"] for f in report["files"]], ["outputs/ok.txt"])
        self.assertEqual(report["bytes"], 3)
        self.assertNotIn("outside-secret", json.dumps(report))
        self.assertNotIn(str(outside), json.dumps(report))

    @unittest.skipUnless(os.name == "posix", "POSIX hardlink fixture")
    def test_hardlinks_have_metadata_but_no_content_digest(self):
        outside = self.root.parent / "secret"
        outside.write_bytes(b"not read")
        (self.root / "outputs").mkdir()
        os.link(outside, self.root / "outputs" / "linked.bin")
        report = self.scan("outputs/**")
        self.assertEqual(report["file_count"], 1)
        self.assertEqual(report["bytes"], 8)
        self.assertIsNone(report["files"][0]["sha256"])
        self.assertIn(report["files"][0]["hash_status"], ("hardlinked", "unavailable"))

    @unittest.skipUnless(supports_mount_identity(), "requires Linux descriptor mount identity")
    def test_overlay_regular_file_device_mismatch_on_same_mount_is_not_unsafe(self):
        path = self.write("outputs/stage1/features.bin", b"features")
        second = self.write("outputs/stage2/partial.bin", b"partial")
        with mock.patch.object(inventory, "os", OverlayMetadata()):
            self.assertNotEqual(inventory.os.stat(path).st_dev, self.root.stat().st_dev)
            self.assertNotEqual(inventory.os.stat(second).st_dev, self.root.stat().st_dev)
            report = self.scan("outputs/**", "outputs/**/*.bin")
        self.assertEqual(report["state"], "complete", report)
        self.assertEqual(report["limitations"], [])
        self.assertEqual(report["file_count"], 2)
        self.assertEqual(report["hashed_files"], 2)
        self.assertEqual({row["path"]: row["sha256"] for row in report["files"]},
                         {"outputs/stage1/features.bin": hashlib.sha256(b"features").hexdigest(),
                          "outputs/stage2/partial.bin": hashlib.sha256(b"partial").hexdigest()})

    @unittest.skipUnless(supports_mount_identity(), "requires Linux descriptor mount identity")
    def test_distinct_mount_ids_are_rejected_even_with_same_device_number(self):
        good = self.write("outputs/ok.bin", b"ok")
        foreign = self.write("outputs/mounted.bin", b"external file")
        nested = self.write("outputs/mounted-dir/secret.bin", b"external directory")
        blocked_inodes = {foreign.stat().st_ino, nested.parent.stat().st_ino}
        self.assertEqual(good.stat().st_dev, foreign.stat().st_dev)
        self.assertEqual(good.stat().st_dev, nested.parent.stat().st_dev)

        # Simulate a bind mount or distinct mount on the same device. Do not
        # need mount privileges; all descriptor operations remain real.
        def mount_id(fd):
            return 200 if os.fstat(fd).st_ino in blocked_inodes else 100

        original_read = os.read
        def read_checked(fd, count):
            self.assertEqual(os.fstat(fd).st_ino, good.stat().st_ino,
                             "must not read content on rejected mounts")
            return original_read(fd, count)

        with mock.patch.object(inventory, "_colabcola_inventory_mount_id", side_effect=mount_id), \
             mock.patch.object(inventory.os, "read", side_effect=read_checked):
            report = self.scan("outputs/**")
        self.assertEqual(report["state"], "partial", report)
        self.assertIn("mount_boundary", report["limitations"])
        self.assertEqual([row["path"] for row in report["files"]], ["outputs/ok.bin"])
        self.assertEqual(report["files"][0]["sha256"], hashlib.sha256(b"ok").hexdigest())

    @unittest.skipUnless(supports_mount_identity(), "requires Linux descriptor mount identity")
    def test_mount_identity_unavailable_does_not_relax_safety(self):
        self.write("outputs/value.bin", b"must not read")
        with mock.patch.object(inventory, "_colabcola_inventory_mount_id", return_value=None), \
             mock.patch.object(inventory.os, "read", side_effect=AssertionError("unexpected content read")):
            report = self.scan("outputs/**")
        self.assertNotEqual(report["state"], "complete", report)
        self.assertEqual(report["files"], [])
        self.assertIn("mount_identity_unavailable", report["limitations"])

    def test_hash_budget_does_not_truncate_metadata_counts(self):
        self.write("outputs/large.bin", b"x" * 100)
        self.write("outputs/small.bin", b"abc")
        report = self.scan("outputs/**", hash_bytes=3)
        self.assertEqual(report["state"], "complete")
        self.assertEqual(report["file_count"], 2)
        self.assertEqual(report["bytes"], 103)
        records = {f["path"]: f for f in report["files"]}
        self.assertIsNone(records["outputs/large.bin"]["sha256"])
        if supports_safe_hashes():
            self.assertEqual(records["outputs/large.bin"]["hash_status"], "budget")
            self.assertEqual(records["outputs/small.bin"]["sha256"], hashlib.sha256(b"abc").hexdigest())
            self.assertEqual(report["hashed_files"], 1)
        else:
            self.assertEqual(report["hashed_files"], 0)

    def test_file_and_entry_limits_explicitly_mark_partial(self):
        for i in range(5):
            self.write(f"outputs/{i}.bin", b"x")
        limited = self.scan("outputs/**", max_files=2)
        self.assertEqual((limited["state"], limited["file_count"], limited["bytes"]), ("partial", 2, 2))
        self.assertIn("file_limit", limited["limitations"])
        limited = self.scan("outputs/**", max_entries=2)
        self.assertEqual(limited["state"], "partial")
        self.assertIn("entry_limit", limited["limitations"])
        self.assertLessEqual(limited["file_count"], 2)

    def test_depth_pattern_and_long_path_limits_are_explicit(self):
        self.write("outputs/" + "d/" * 34 + "file.bin", b"x")
        report = self.scan("outputs/**")
        self.assertEqual(report["state"], "partial")
        self.assertIn("depth_limit", report["limitations"])
        report = self.scan(*[f"outputs/missing{i}" for i in range(129)])
        self.assertEqual(report["state"], "partial")
        self.assertIn("pattern_limit", report["limitations"])
        report = self.scan("outputs/" + "a" * 1100)
        self.assertEqual(report["state"], "partial")
        self.assertIn("pattern_limit_or_unsafe", report["limitations"])

    def test_replaced_root_and_unverified_root_are_not_scanned(self):
        self.root.rename(self.root.parent / "original-job")
        self.root.mkdir()
        self.write("outputs/foreign.bin", b"foreign")
        report = self.scan("outputs/**")
        self.assertEqual(report["state"], "unavailable")
        self.assertIn("unsafe_job_root", report["limitations"])
        self.assertEqual(report["files"], [])
        report = inventory._colabcola_discarded_outputs(
            self.root, declarations("outputs/**"), root_identity=None)
        self.assertEqual(report["state"], "unavailable")
        self.assertIn("job_root_not_verified", report["limitations"])

    def test_no_declarations_is_exact_zero_even_without_root(self):
        report = inventory._colabcola_discarded_outputs(
            self.root / "missing", [], root_identity=None)
        self.assertEqual((report["state"], report["file_count"], report["bytes"]),
                         ("complete", 0, 0))

    def test_finalization_budget_refuses_scan_before_start(self):
        with mock.patch.object(inventory, "_colabcola_inventory_scan", side_effect=AssertionError("must not scan")):
            report = inventory._colabcola_discarded_outputs(
                self.root, declarations("outputs/**"), root_identity=self.identity,
                lifecycle_deadline=time.time() + 5)
        self.assertEqual(report["state"], "unavailable")
        self.assertEqual(report["limitations"], ["finalization_budget"])

    def test_blocked_inventory_cannot_hold_finalization(self):
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()
        def blocked(*args, **kwargs):
            entered.set()
            try:
                release.wait(5)
                return inventory._colabcola_inventory_result("complete")
            finally:
                finished.set()
        try:
            with mock.patch.object(inventory, "_COLABCOLA_INVENTORY_SECONDS", 0.1), \
                 mock.patch.object(inventory, "_colabcola_inventory_scan", side_effect=blocked):
                start = time.monotonic()
                report = inventory._colabcola_discarded_outputs(
                    self.root, declarations("outputs/**"), root_identity=self.identity)
                self.assertLess(time.monotonic() - start, 3)
            self.assertTrue(entered.is_set())
            self.assertEqual(report["state"], "unavailable")
            self.assertEqual(report["limitations"], ["scan_did_not_finish"])
        finally:
            release.set()
            finished.wait(2)

    def test_unconfirmed_workload_termination_marks_observation_partial(self):
        self.write("outputs/a.bin", b"a")
        report = inventory._colabcola_discarded_outputs(
            self.root, declarations("outputs/**"), root_identity=self.identity,
            execution_facts={"kill_requested": True, "leader_reaped": False})
        self.assertEqual(report["state"], "partial")
        self.assertIn("workload_termination_unconfirmed", report["limitations"])
        self.assertEqual(report["file_count"], 1)


class FailedOutputNotebookTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "main.py"

    def execute(self, source, *, outputs=None, terminal="job_failed", drive=False,
                timeout=60, python_requires=None, before_execution=None, patch_archive=False):
        self.source.write_text(source, encoding="utf-8")
        mapping = notebook_job(self.source)
        mapping["outputs"] = outputs if outputs is not None else declarations("outputs/**")
        mapping["run"]["timeout_seconds"] = timeout
        if python_requires:
            mapping["python"]["requires_python"] = python_requires
        bundle = build_bundle(bind_job_arguments(JobSpec.from_mapping(mapping, base_dir=self.root)))
        content_root = self.root / "content"
        namespace = {"COLABCOLA_CONTENT_ROOT_OVERRIDE": str(content_root)}
        if drive:
            staged = build_staged_bundle(bundle)
            staged_path = self.root / staged.file_name
            write_staged_bundle(staged, staged_path)
            receipt = drive_receipt_for_observed_upload(
                staged, remote_file_id="fixture_payload", remote_parent_id="fixture_parent",
                remote_relative_path=f"colabcola/staging/{bundle.job_id}/{staged.file_name}")
            artifact = build_drive_controller(staged, receipt, DriveControllerAuth(
                google_cloud_project_id="colabcola-fixture",
                oauth_client_id="controller-fixture.apps.googleusercontent.com",
                colab_secret_name="COLABCOLA_GOOGLE_DRIVE_OAUTH"))
            namespace["COLABCOLA_STAGED_BUNDLE_PATH_OVERRIDE"] = str(staged_path)
        else:
            artifact = build_notebook(bundle)
        document = json.loads(artifact.notebook_bytes)
        job_root = content_root / "colabcola" / "jobs" / bundle.job_id
        result_root = content_root / "colabcola" / "results" / bundle.job_id
        if before_execution:
            before_execution(job_root)
        original_open = zipfile.ZipFile.open
        def fail_output_open(archive, name, mode="r", *args, **kwargs):
            filename = name.filename if isinstance(name, zipfile.ZipInfo) else name
            if mode == "w" and filename == "outputs/value.bin":
                raise OSError("injected output packaging error")
            return original_open(archive, name, mode, *args, **kwargs)
        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            if patch_archive:
                stack.enter_context(mock.patch.object(zipfile.ZipFile, "open", new=fail_output_open))
            if terminal != "success":
                stack.enter_context(self.assertRaisesRegex(RuntimeError, terminal))
            for cell in document["cells"]:
                if cell["cell_type"] == "code":
                    exec(cell["source"], namespace)
        result = verify_final(result_root, bundle.job_id)
        self.assertEqual(result["terminal_state"], terminal)
        with zipfile.ZipFile(result_root / "artifacts.zip") as archive:
            if terminal != "success":
                self.assertEqual(archive.namelist(), ["result.json"])
                self.assertEqual(result["outputs"], [])
                self.assertEqual(json.loads(archive.read("result.json")), result)
        return result, result_root

    SOURCE = "from pathlib import Path\nPath('outputs').mkdir()\nPath('outputs/value.bin').write_bytes(b'abc')\n"

    def test_failed_notebook_inventory_deduplicates_and_preserves_failure(self):
        result, _ = self.execute(self.SOURCE + "raise SystemExit(7)\n",
            outputs=declarations("outputs/**", "outputs/*.bin", "outputs/value.bin"))
        self.assertEqual(result["process_exit_code"], 7)
        self.assertEqual(result["failure"]["stage"], "execution")
        report = result["discarded_outputs"]
        self.assertEqual((report["state"], report["file_count"], report["bytes"]), ("complete", 1, 3))
        self.assertEqual(report["files"][0]["path"], "outputs/value.bin")

    def test_drive_controller_failed_inventory_and_result_archive(self):
        result, _ = self.execute(self.SOURCE + "raise SystemExit(4)\n", drive=True)
        self.assertEqual(result["process_exit_code"], 4)
        self.assertEqual(result["discarded_outputs"]["file_count"], 1)
        self.assertEqual(result["discarded_outputs"]["bytes"], 3)

    def test_output_validation_failure_still_inventories_over_limit_files(self):
        result, _ = self.execute(self.SOURCE, outputs=declarations("outputs/**", maximum_bytes=1),
                                 terminal="output_validation_failed")
        self.assertEqual(result["process_exit_code"], 0)
        self.assertEqual(result["failure"]["stage"], "output_validation")
        self.assertEqual(result["discarded_outputs"]["file_count"], 1)
        self.assertEqual(result["discarded_outputs"]["bytes"], 3)

    def test_packaging_failure_recovers_metadata_only_archive(self):
        result, _ = self.execute(self.SOURCE, terminal="output_validation_failed", patch_archive=True)
        self.assertEqual(result["failure"]["stage"], "result_packaging")
        self.assertEqual(result["discarded_outputs"]["file_count"], 1)
        self.assertEqual(result["discarded_outputs"]["bytes"], 3)

    def test_timeout_diagnostics_are_not_replaced_by_inventory(self):
        result, _ = self.execute(self.SOURCE + "import time\ntime.sleep(30)\n", timeout=1)
        self.assertEqual(result["failure"]["exception_type"], "TimeoutError")
        self.assertEqual(result["execution"]["reason"], "workload_timeout")
        self.assertTrue(result["execution"]["timeout_fired"])
        self.assertTrue(result["execution"]["leader_reaped"])
        self.assertEqual(result["discarded_outputs"]["file_count"], 1)

    def test_preflight_failure_cannot_inventory_stale_unverified_job_root(self):
        def stale(root):
            (root / "outputs").mkdir(parents=True)
            (root / "outputs" / "stale.bin").write_bytes(b"stale")
        result, _ = self.execute(self.SOURCE, terminal="preflight_failed",
                                 python_requires=">=99", before_execution=stale)
        self.assertEqual(result["discarded_outputs"]["state"], "unavailable")
        self.assertEqual(result["discarded_outputs"]["files"], [])
        self.assertIn("job_root_not_verified", result["discarded_outputs"]["limitations"])

    def test_success_retains_normal_verified_outputs_without_failure_inventory(self):
        result, _ = self.execute(self.SOURCE, terminal="success")
        self.assertNotIn("discarded_outputs", result)
        self.assertEqual(result["outputs"], [{"path": "outputs/value.bin", "size": 3,
                                             "sha256": hashlib.sha256(b"abc").hexdigest()}])


if __name__ == "__main__":
    unittest.main()
