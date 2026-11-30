"""Issue #46 M1: exercise generated execution and actual bounded subprocesses."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import zipfile

from colabcola import JobSpec, bind_job_arguments, build_bundle, build_notebook
from colabcola import execution_runtime as runtime
from test_notebook import notebook_job


class BrokenDisplay:
    def write(self, _):
        raise OSError("private display failure")

    def flush(self):
        pass


class BlockedDisplay:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def write(self, _):
        self.entered.set()
        self.release.wait(10)

    def flush(self):
        pass


class WorkloadSupervisionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.stdout_path = self.root / "stdout.log"
        self.stderr_path = self.root / "stderr.log"
        self.stdout_path.touch()
        self.stderr_path.touch()

    def run_child(self, source, *, timeout=5, stdout=None, stderr=None,
                  checkpoint_thread=None, checkpoint_stop=None, checkpoint_errors=None):
        start = time.monotonic()
        code, error, facts = runtime._colabcola_run_workload(
            [sys.executable, "-u", "-c", source], cwd=self.root,
            environment=os.environ.copy(), deadline=start + timeout,
            timeout_seconds=timeout, stdout_path=self.stdout_path, stderr_path=self.stderr_path,
            stdout_display=stdout if stdout is not None else io.StringIO(),
            stderr_display=stderr if stderr is not None else io.StringIO(),
            capture_stdout=True, capture_stderr=True,
            checkpoint_thread=checkpoint_thread, checkpoint_stop=checkpoint_stop,
            checkpoint_errors=checkpoint_errors)
        return code, error, facts, time.monotonic() - start

    def test_normal_output_is_exact_and_displayed(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        code, error, facts, _ = self.run_child(
            "import os; os.write(1, b'hello\\rworld\\n'); os.write(2, b'error stream\\n')",
            stdout=stdout, stderr=stderr)
        self.assertEqual(code, 0)
        self.assertIsNone(error)
        self.assertTrue(facts["leader_reaped"])
        self.assertFalse(facts["kill_requested"])
        self.assertEqual(facts["stdout"]["reader"], "completed")
        self.assertEqual(facts["stdout"]["display"], "completed")
        self.assertEqual(facts["stderr"]["reader"], "completed")
        self.assertEqual(self.stdout_path.read_bytes(), b"hello\rworld\n")
        self.assertEqual(self.stderr_path.read_bytes(), b"error stream\n")
        self.assertEqual(stdout.getvalue(), "hello\rworld\n")
        self.assertEqual(stderr.getvalue(), "error stream\n")

    def test_timeout_kills_running_child_and_retains_logs(self):
        code, error, facts, elapsed = self.run_child(
            "import time; print('before timeout', flush=True); time.sleep(30)", timeout=1.0)
        self.assertIsInstance(error, TimeoutError)
        self.assertEqual(facts["reason"], "workload_timeout")
        self.assertTrue(facts["timeout_fired"])
        self.assertTrue(facts["kill_requested"])
        self.assertTrue(facts["leader_reaped"])
        self.assertNotEqual(code, 0)
        self.assertIn(b"before timeout", self.stdout_path.read_bytes())
        self.assertLess(elapsed, 9)

    def test_failed_stdout_display_is_detected_and_captured(self):
        code, error, facts, elapsed = self.run_child(
            "import time; print('captured', flush=True); time.sleep(30)", stdout=BrokenDisplay())
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual(facts["reason"], "output_drain_failed")
        self.assertEqual(facts["stdout"]["display_error"], "OSError")
        self.assertNotIn("private display failure", str(error))
        self.assertTrue(facts["leader_reaped"])
        self.assertIn(b"captured", self.stdout_path.read_bytes())
        self.assertLess(elapsed, 9)

    def test_capture_open_failure_is_not_silent(self):
        # Replace the destination with a directory. The reader must surface
        # the real I/O failure and kill the otherwise long-running child.
        self.stdout_path.unlink()
        self.stdout_path.mkdir()
        _, error, facts, elapsed = self.run_child("import time; time.sleep(30)")
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual(facts["reason"], "output_drain_failed")
        self.assertEqual(facts["stdout"]["reader"], "failed")
        self.assertIsNotNone(facts["stdout"]["reader_error"])
        self.assertTrue(facts["leader_reaped"])
        self.assertLess(elapsed, 9)

    def test_blocked_display_cannot_hold_capture_or_teardown(self):
        sink = BlockedDisplay()
        try:
            with mock.patch.object(runtime, "_COLABCOLA_DRAIN_STALL_SECONDS", 0.2), \
                 mock.patch.object(runtime, "_COLABCOLA_TEARDOWN_SECONDS", 0.5):
                _, error, facts, elapsed = self.run_child(
                    "import time; print('captured before blocked sink', flush=True); time.sleep(30)",
                    stdout=sink)
            self.assertTrue(sink.entered.is_set())
            self.assertIsInstance(error, RuntimeError)
            self.assertEqual(facts["reason"], "output_drain_failed")
            self.assertEqual(facts["stdout"]["display_error"], "DisplayStalled")
            self.assertTrue(facts["leader_reaped"])
            self.assertIn(b"captured before blocked sink", self.stdout_path.read_bytes())
            self.assertLess(elapsed, 4)
        finally:
            sink.release.set()

    @unittest.skipUnless(os.name == "posix", "POSIX process group signal semantics")
    def test_descendant_inheriting_pipe_after_leader_exit_is_bounded(self):
        source = ("import subprocess,sys; "
                  "subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
                  "print('leader done', flush=True)")
        with mock.patch.object(runtime, "_COLABCOLA_DRAIN_EXIT_GRACE", 0.3):
            code, error, facts, elapsed = self.run_child(source)
        self.assertEqual(code, 0)
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual(facts["reason"], "output_drain_timeout")
        self.assertTrue(facts["group_kill_sent"])
        self.assertTrue(facts["leader_reaped"])
        self.assertTrue(facts["stdout"]["eof"])
        self.assertIn(b"leader done", self.stdout_path.read_bytes())
        self.assertLess(elapsed, 4)

    def test_checkpoint_join_is_bounded(self):
        entered, release, stop = threading.Event(), threading.Event(), threading.Event()
        def stuck():
            entered.set()
            release.wait(10)
        checkpoint = threading.Thread(target=stuck, daemon=True)
        try:
            with mock.patch.object(runtime, "_COLABCOLA_TEARDOWN_SECONDS", 0.3):
                _, error, facts, elapsed = self.run_child("print('normal exit')",
                    checkpoint_thread=checkpoint, checkpoint_stop=stop, checkpoint_errors=[])
            self.assertTrue(entered.is_set())
            self.assertTrue(stop.is_set())
            self.assertIsInstance(error, RuntimeError)
            self.assertEqual(facts["reason"], "checkpoint_teardown_timeout")
            self.assertEqual(facts["checkpoint"], "incomplete")
            self.assertTrue(facts["leader_reaped"])
            self.assertLess(elapsed, 4)
        finally:
            release.set()
            checkpoint.join(timeout=1)

    def test_generated_notebook_timeout_writes_failed_result_archive(self):
        source = self.root / "main.py"
        source.write_text("import time\nprint('before timeout', flush=True)\ntime.sleep(30)\n",
                          encoding="utf-8")
        mapping = notebook_job(source)
        mapping["run"]["timeout_seconds"] = 1
        bundle = build_bundle(bind_job_arguments(JobSpec.from_mapping(mapping, base_dir=self.root), ()))
        artifact = build_notebook(bundle)
        document = json.loads(artifact.notebook_bytes)
        content_root = self.root / "content"
        namespace = {"COLABCOLA_CONTENT_ROOT_OVERRIDE": str(content_root)}
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "job_failed"):
                for cell in document["cells"]:
                    if cell["cell_type"] == "code":
                        exec(cell["source"], namespace)
        result_root = content_root / "colabcola" / "results" / bundle.job_id
        result = json.loads((result_root / "result.json").read_text(encoding="utf-8"))
        self.assertEqual(result["terminal_state"], "job_failed")
        self.assertEqual(result["failure"]["exception_type"], "TimeoutError")
        self.assertEqual(result["execution"]["reason"], "workload_timeout")
        self.assertTrue(result["execution"]["leader_reaped"])
        self.assertIn(b"before timeout", (result_root / "stdout.log").read_bytes())
        with zipfile.ZipFile(result_root / "artifacts.zip") as archive:
            self.assertEqual(json.loads(archive.read("result.json")), result)
