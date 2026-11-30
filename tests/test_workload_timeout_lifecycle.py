"""Issue #46 M2: durable failure evidence and managed finalization policy."""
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
import time
import unittest
from unittest import mock
import zipfile

from colabcola import JobSpec, bind_job_arguments, build_bundle, build_notebook
from colabcola import lifecycle_worker as worker
from colabcola.lifecycle import verify_final
from colabcola.lifecycle_io import (
    WORKLOAD_EXECUTION_MEMBER, atomic, digest, encoded, publish, workload_execution_record,
)
from colabcola.managed import Progress, _report_result
import test_lifecycle as fixtures
from test_notebook import notebook_job


class WorkloadLifecycleTests(unittest.TestCase):
    setUp = fixtures.LifecycleTests.setUp
    engine = fixtures.LifecycleTests.engine
    reload = fixtures.LifecycleTests.reload
    running = fixtures.LifecycleTests.running
    final_snapshot = fixtures.LifecycleTests.final_snapshot

    def monitored(self):
        engine = self.running()
        engine.plan.update(workload_timeout_seconds=20, finalization_reserve_seconds=50)
        atomic(self.root / "plan.json", engine.plan)
        return engine

    def record(self, *, phase="failure_observed", reason="workload_timeout", **changes):
        facts = {"reason": reason, "timeout_seconds": 20, "timeout_fired": reason == "workload_timeout",
                 "kill_requested": phase == "teardown_complete", "leader_reaped": phase == "teardown_complete"}
        return {"schema": 1, **self.identity, "attempt": 1, "phase": phase, "at": self.now,
                "execution": facts, **changes}

    def publish_record(self, record):
        return publish(self.store, self.identity, "logs",
                       {WORKLOAD_EXECUTION_MEMBER: encoded(record)}, attempt=1)

    def test_timeout_status_survives_restart_and_hard_wall_without_retry(self):
        engine = self.monitored()
        self.provider.observe = mock.Mock(return_value={"state": "running", "attempt": 1,
                                                        "workload_execution": self.record()})
        engine.advance()
        self.assertEqual(engine.state["phase"], "monitoring")
        self.assertEqual(engine.state["attempts"][0]["workload_execution"]["source"], "owned_status")
        self.assertEqual(self.provider.releases, [])
        engine = self.reload()
        self.now = engine.state["deadline"]
        engine.advance()
        self.assertEqual(engine.state["phase"], "failed")
        self.assertEqual(engine.state["reason"], "workload_timeout")
        self.assertEqual(engine.state["execution_diagnostics"]["stop_trigger"], "wall_budget_exhausted")
        self.assertFalse(engine.state["execution_diagnostics"]["final_artifacts_recovered"])
        self.assertEqual(self.provider.releases, ["vm-1"])
        self.assertEqual(len(self.provider.allocations), 1)

    def test_verified_logs_record_is_bound_to_attempt_and_not_replayed(self):
        engine = self.monitored()
        record = self.record(reason="output_drain_failed")
        record["execution"]["stdout"] = {"reader": "failed", "reader_error": "OSError",
                                         "private_message": "secret must not enter journal"}
        self.publish_record(record)
        engine.advance()
        attempt = engine.state["attempts"][0]
        self.assertEqual(attempt["workload_execution"]["source"], "verified_logs")
        self.assertEqual(attempt["workload_execution"]["execution"]["stdout"]["reader_error"], "OSError")
        self.assertNotIn("secret must not enter journal", json.dumps(engine.state))
        engine = self.reload()
        engine.advance()
        self.assertEqual(sum(e["event"] == "workload_failure_observed" for e in engine.state["events"]), 1)
        self.provider.observe = mock.Mock(return_value={"state": "running", "attempt": 1,
                                                        "workload_execution": self.record(reason="output_drain_failed")})
        engine.advance()
        self.assertEqual(engine.state["attempts"][0]["workload_execution"]["source"], "verified_logs")

    def test_malformed_foreign_or_wrong_timeout_evidence_is_ignored(self):
        engine = self.monitored()
        invalid = [self.record(at=self.now + 100), self.record(attempt=2), self.record(job_id="foreign"),
                   self.record(execution={"reason": "workload_timeout", "timeout_seconds": 21, "timeout_fired": True}),
                   self.record(execution={"reason": "workload_timeout", "timeout_seconds": 20, "timeout_fired": False}),
                   self.record(schema=True)]
        for record in invalid:
            with self.subTest(record=record):
                self.provider.observe = mock.Mock(return_value={"state": "running", "attempt": 1,
                                                                "workload_execution": record})
                engine.advance()
                self.assertNotIn("workload_execution", engine.state["attempts"][0])
        self.assertEqual(self.provider.releases, [])

    def test_final_bundle_recovers_specific_timeout_and_cli_reports_failure(self):
        engine = self.monitored()
        output = io.StringIO()
        engine.observer = Progress(self.root, output)
        record = self.record(phase="teardown_complete")
        result = {"job_id": self.identity["job_id"], "terminal_state": "job_failed", "outputs": [],
                  "execution": record["execution"]}
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("result.json", encoded(result))
        final = publish(self.store, self.identity, "final",
                        {"result.json": encoded(result), "artifacts.zip": archive.getvalue(),
                         WORKLOAD_EXECUTION_MEMBER: encoded(record)}, attempt=1)
        engine.advance()
        self.assertEqual(engine.state["phase"], "failed")
        self.assertEqual(engine.state["reason"], "workload_timeout")
        self.assertEqual(engine.state["final"]["sha256"], final["sha256"])
        self.assertTrue(engine.state["execution_diagnostics"]["final_artifacts_recovered"])
        self.assertEqual(engine.state["execution_diagnostics"]["source"], "verified_final")
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(_report_result(engine.state, engine.plan, self.root, engine.observer), 3)
        value = json.loads(stdout.getvalue())
        self.assertFalse(value["run_success"])
        self.assertEqual(value["final_artifacts_status"], "verified")
        self.assertEqual(value["reason"], "workload_timeout")
        self.assertIn("Workload timeout fired", output.getvalue())
        self.assertIn("final diagnostic bundle verified", output.getvalue())

    def test_failed_worker_final_reconciliation_does_not_allocate_again(self):
        engine = self.monitored()
        self.provider.observe = mock.Mock(return_value={"state": "failed", "attempt": 1,
                                                        "workload_execution": self.record()})
        engine.advance()
        self.assertEqual(engine.state["phase"], "monitoring")
        self.assertIn("pending_final", engine.state)
        self.now += 31
        engine.advance()
        self.assertEqual(engine.state["phase"], "failed")
        self.assertEqual(engine.state["reason"], "workload_timeout")
        self.assertEqual(len(self.provider.allocations), 1)
        self.assertEqual(self.provider.releases, ["vm-1"])

    def test_verified_success_cannot_erase_known_failure(self):
        engine = self.monitored()
        self.publish_record(self.record())
        engine.advance()
        self.final_snapshot(1, 0)
        engine.advance()
        self.assertEqual(engine.state["phase"], "failed")
        self.assertEqual(engine.state["reason"], "workload_timeout")
        self.assertEqual(engine.state["execution_diagnostics"]["stop_trigger"], "execution_evidence_conflict")


class ManagedNotebookDeadlineTests(unittest.TestCase):
    def test_timeout_record_precedes_real_group_termination(self):
        from colabcola import execution_runtime as runtime
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = []
            def journal(phase, facts):
                records.append((phase, dict(facts)))
            original_kill = runtime._colabcola_kill_workload
            def kill(process, facts, deadline):
                self.assertEqual(records[0][0], "failure_observed")
                self.assertEqual(records[0][1]["reason"], "workload_timeout")
                self.assertFalse(records[0][1]["kill_requested"])
                return original_kill(process, facts, deadline)
            with mock.patch.object(runtime, "_colabcola_kill_workload", side_effect=kill):
                code, error, facts = runtime._colabcola_run_workload(
                    [sys.executable, "-c", "import time;time.sleep(30)"], cwd=root,
                    environment=os.environ.copy(), deadline=time.monotonic() + 1,
                    timeout_seconds=1, stdout_path=root / "stdout.log", stderr_path=root / "stderr.log",
                    stdout_display=io.StringIO(), stderr_display=io.StringIO(),
                    capture_stdout=True, capture_stderr=True, journal=journal)
            self.assertIsInstance(error, TimeoutError)
            self.assertNotEqual(code, 0)
            self.assertEqual([phase for phase, _ in records], ["failure_observed", "teardown_complete"])
            self.assertTrue(records[-1][1]["leader_reaped"])

    def execute(self, *, clipped=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "work.py"
            source.write_text("import time\nprint('workload entered', flush=True)\ntime.sleep(30)\n", encoding="utf-8")
            mapping = notebook_job(source)
            mapping["run"]["timeout_seconds"] = 1 if not clipped else 60
            bundle = build_bundle(bind_job_arguments(JobSpec.from_mapping(mapping, base_dir=root), ()))
            artifact = build_notebook(bundle)
            notebook = root / "notebook.ipynb"
            notebook.write_bytes(artifact.notebook_bytes)
            config = {"directory": str(root), "content_root": str(root / "content"),
                      "run_id": "a"*32, "job_id": bundle.job_id, "attempt": 1,
                      "files": {"notebook.ipynb": digest(notebook.read_bytes())},
                      "deadline": time.time() + (5 if clipped else 90),
                      "finalization_reserve_seconds": 30, "workload_timeout_seconds": mapping["run"]["timeout_seconds"]}
            config_path = root / "worker.json"
            atomic(config_path, config)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "job_failed"):
                    worker.execute_notebook(config_path)
            result_root = root / "content" / "colabcola" / "results" / bundle.job_id
            result = verify_final(result_root, bundle.job_id)
            record = json.loads((root / "workload-execution.json").read_text())
            logs = worker.log_members(result_root, root / "content" / "colabcola" / "jobs" / bundle.job_id,
                                      [], control_root=root)
            self.assertEqual(json.loads(logs[WORKLOAD_EXECUTION_MEMBER]), record)
            self.assertEqual(record["phase"], "teardown_complete")
            self.assertEqual(record["execution"]["reason"], result["execution"]["reason"])
            self.assertEqual(record["execution"]["reason"],
                             "workload_finalization_reserve" if clipped else "workload_timeout")
            self.assertEqual(record["execution"]["timeout_fired"], not clipped)
            if clipped:
                self.assertFalse(record["execution"]["kill_requested"])
                self.assertNotIn(b"workload entered", (result_root / "stdout.log").read_bytes())
            else:
                self.assertTrue(record["execution"]["leader_reaped"])
                self.assertIn(b"workload entered", (result_root / "stdout.log").read_bytes())

    def test_managed_notebook_timeout_writes_attempt_bound_record_and_archive(self):
        self.execute()

    def test_exhausted_reserve_refuses_workload_launch(self):
        self.execute(clipped=True)

    @unittest.skipUnless(sys.platform == "linux", "Linux worker process orchestration")
    def test_final_publication_failure_has_three_attempts_not_an_unbounded_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {"directory": str(root), "content_root": str(root / "content"),
                      "run_id": "a"*32, "job_id": "b"*64, "attempt": 1, "files": {},
                      "parent": "fixture", "deadline": time.time() + 90,
                      "finalization_reserve_seconds": 30, "checkpoint_pattern": "outputs/none*.json",
                      "log_patterns": [], "poll_seconds": 0.01}
            path = root / "worker.json"
            atomic(path, config)
            process = mock.Mock(pid=123)
            process.poll.return_value = 0
            with (mock.patch.object(worker, "DriveStore"),
                  mock.patch.object(worker, "acquire_inputs"),
                  mock.patch.object(worker, "verified_inputs"),
                  mock.patch.object(worker.subprocess, "Popen", return_value=process),
                  mock.patch.object(worker, "ExecutionWatchdog") as watchdog,
                  mock.patch.object(worker, "checkpoint_members", return_value=[]),
                  mock.patch.object(worker, "log_members", return_value={}),
                  mock.patch.object(worker, "safe_file", side_effect=OSError("missing bundle")) as missing,
                  mock.patch.object(worker.time, "sleep") as sleep):
                watchdog.return_value.reason = None
                # If a regression tries a fourth retry, fail the test immediately.
                sleep.side_effect = [None, None, AssertionError("unbounded final retries")]
                worker.run(path)
            self.assertEqual(missing.call_count, 3)
            status = json.loads((root / "status.json").read_text())
            self.assertEqual(status["state"], "persistence_failed")
            self.assertEqual(status["persistence_error"], "OSError")

    @unittest.skipUnless(sys.platform == "linux" and hasattr(os, "pidfd_open")
                         and hasattr(signal, "pidfd_send_signal"), "Linux pidfd/session cleanup")
    def test_watchdog_stops_nested_group_not_unrelated_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt = root / "child.pid"
            code = ("import subprocess,sys,time,pathlib;"
                    "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],process_group=0);"
                    "pathlib.Path(sys.argv[1]).write_text(str(p.pid));time.sleep(60)")
            executor = subprocess.Popen([sys.executable, "-c", code, str(receipt)], start_new_session=True)
            unrelated = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(60)"], start_new_session=True)
            child = None
            guard = None
            try:
                limit = time.monotonic() + 5
                while not receipt.exists() and time.monotonic() < limit:
                    time.sleep(0.02)
                child = int(receipt.read_text())
                self.assertEqual(os.getsid(child), executor.pid)
                self.assertNotEqual(os.getpgid(child), executor.pid)
                guard = worker.ExecutionWatchdog({"deadline": time.time() - 1, "finalization_reserve_seconds": 30},
                                                 root, executor)
                guard.start()
                self.assertEqual(executor.wait(timeout=6), -signal.SIGKILL)
                limit = time.monotonic() + 3
                def dead():
                    try:
                        return (Path("/proc") / str(child) / "stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
                    except FileNotFoundError:
                        return True
                while not dead() and time.monotonic() < limit:
                    time.sleep(0.02)
                self.assertTrue(dead(), "nested workload survived outer watchdog")
                self.assertIsNone(unrelated.poll())
                guard.thread.join(timeout=2)
                self.assertEqual(json.loads((root / "watchdog.json").read_text())["reason"], "wall_budget_exhausted")
            finally:
                if guard:
                    guard.stop()
                if child is not None:
                    try:
                        os.killpg(child, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                for proc in (executor, unrelated):
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait(timeout=5)
