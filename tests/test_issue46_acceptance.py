"""M3: real worker/executor/workload, local Drive transport, simulated allocation.

No Google credentials, external network, GPU, or live allocation. The test-only
display failure and final-commit gate are injected at their respective I/O
boundaries; the production compiler, supervisor, worker and recovery run normally.
"""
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
from types import SimpleNamespace
import unittest

from colabcola.lifecycle import Supervisor, TERMINAL, prepare, verify_final
from colabcola.lifecycle_io import (
    LifecycleError, WORKLOAD_EXECUTION_MEMBER, atomic, digest, recover, snapshots,
)
from colabcola.managed import Progress, _report_result
from test_lifecycle import Provider
from test_lifecycle_worker import FileStore
from test_notebook import notebook_job


class AcceptanceStore(FileStore):
    """Local immutable objects, with an explicit final-publication fault boundary."""
    def __init__(self, directory, scenario):
        super().__init__(directory)
        self.scenario = scenario

    def put(self, kind, name, body):
        if kind == "final" and self.scenario != "silent":
            # Keep the final invisible until the controller has observed the
            # independently produced failure record and reloaded its journal.
            end = time.monotonic() + 12
            while not (self.directory / "allow-final").exists():
                if time.monotonic() >= end:
                    raise LifecycleError("acceptance final gate expired")
                time.sleep(0.02)
            with (self.directory / "final-attempts.txt").open("a", encoding="utf-8") as out:
                out.write("final\n")
            if self.scenario == "missing_final":
                raise LifecycleError("injected final commit transport failure")
        key = digest(body)
        ref = {"id": key, "bytes": len(body), "sha256": key}
        if (self.directory / (key + ".json")).is_file():
            if self.get(ref) != body:
                raise LifecycleError("existing acceptance object differs")
            return ref
        return super().put(kind, name, body)

    def list(self, kind):
        return [{**record, "createdTime": str(
            (self.directory / (record["id"] + ".json")).stat().st_mtime_ns).zfill(24)}
                for record in super().list(kind)]


def pid_identity(pid):
    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        return {"pid": pid, "state": fields[0], "start": int(fields[19]),
                "group": int(fields[2]), "session": int(fields[3])}
    except (OSError, ValueError, IndexError):
        return None


def child_alive(receipt):
    if not receipt:
        return False
    current = pid_identity(receipt["pid"])
    return bool(current and current["start"] == receipt["start"] and current["state"] != "Z")


class FaultSink:
    """Only the generated stdout forwarding thread sees the injected error."""
    def __init__(self, stream):
        self.stream = stream
        self.buffer = None

    def write(self, value):
        if threading.current_thread().name == "colabcola-stdout-display" and value:
            raise OSError("synthetic private display error")
        return self.stream.write(value)

    def flush(self):
        return self.stream.flush()


def run_worker(config_path, store_path, scenario):
    # Import exactly the frozen worker source uploaded by the simulated provider.
    sys.path.insert(0, str(Path(config_path).parent))
    import lifecycle_worker as worker
    worker.DriveStore = lambda *args: AcceptanceStore(store_path, scenario)
    if scenario == "drain":
        original = subprocess.Popen

        def spawn(argv, **kwargs):
            if len(argv) == 4 and argv[-1] == "--execute":
                argv = [sys.executable, str(Path(__file__).resolve()), "--executor-fault", config_path]
            return original(argv, **kwargs)

        worker.subprocess.Popen = spawn
    worker.run(config_path)


def execute_fault(config_path):
    sys.path.insert(0, str(Path(config_path).parent))
    import lifecycle_worker as worker
    sys.stdout = FaultSink(sys.stdout)
    worker.execute_notebook(config_path)


class LocalProvider(Provider):
    def __init__(self, root, store, scenario):
        super().__init__()
        self.root, self.store, self.scenario = root, store, scenario
        self.active.add("unrelated")
        self.control = root / "control"
        self.content = root / "content"
        self.process = None
        self.output = root / "worker-output.log"
        self.child_dead_at_release = None
        self.job = None

    def boot(self, endpoint, plan, attempt, token):
        if self.process is not None:
            raise AssertionError("acceptance must not boot a second workload")
        super().boot(endpoint, plan, attempt, token)
        # Small-input provider path: recover the staged, hash-bound input bytes
        # as the exact files that a real provider uploads to the attempt directory.
        inputs = snapshots(self.store, plan, "input")
        if len(inputs) != 1:
            raise AssertionError("expected one staged input commit")
        recover(self.store, inputs[0], self.control)
        config = {key: plan[key] for key in (
            "run_id", "job_id", "parent", "files", "checkpoint_pattern",
            "log_patterns", "artifact_groups", "artifact_output_rules", "gpu",
            "hardware_policy", "authorization_policy", "workload_timeout_seconds",
            "finalization_reserve_seconds")}
        config.update(directory=str(self.control), content_root=str(self.content),
                      attempt=attempt["number"], deadline=attempt["deadline"],
                      resume=attempt.get("resume"), allocation_id=attempt["allocation_id"],
                      endpoint=endpoint, poll_seconds=0.05)
        atomic(self.control / "worker.json", config)
        atomic(self.control / "drive-token.json", token)
        self.job = self.content / "colabcola" / "jobs" / plan["job_id"]
        with self.output.open("wb") as stream:
            self.process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--worker",
                 str(self.control / "worker.json"), str(self.store.directory), self.scenario],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)

    def observe(self, endpoint, plan, attempt, token):
        path = self.control / "status.json"
        if not path.exists():
            return {"state": "starting", "attempt": attempt["number"]}
        return json.loads(path.read_text())

    def child_receipt(self):
        if self.job is None:
            return None
        path = self.job / "child.json"
        return json.loads(path.read_text()) if path.is_file() else None

    def release(self, endpoint):
        # Observe the descendant before any release-side termination. A simulated
        # allocation release cannot itself satisfy the workload termination check.
        self.child_dead_at_release = not child_alive(self.child_receipt())
        if self.process is not None:
            self.process.wait(timeout=5)
        super().release(endpoint)

    def close_fixture(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        receipt = self.child_receipt()
        if child_alive(receipt) and hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
            try:
                fd = os.pidfd_open(receipt["pid"])
            except ProcessLookupError:
                return
            try:
                if child_alive(receipt):
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
            except ProcessLookupError:
                pass
            finally:
                os.close(fd)


WORKLOAD = '''import json, os, subprocess, sys, time
from pathlib import Path

scenario = sys.argv[1]
out = Path("outputs/stage1")
out.mkdir(parents=True)
(out / "features.bin").write_bytes(b"completed-stage-one")
if scenario != "silent":
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                             stdin=subprocess.DEVNULL)
    fields = Path("/proc", str(child.pid), "stat").read_text().rsplit(")", 1)[1].split()
    Path("child.tmp").write_text(json.dumps({"pid": child.pid, "start": int(fields[19])}))
    os.replace("child.tmp", "child.json")
(out / "done.tmp").write_text(json.dumps({"state": "complete"}))
os.replace(out / "done.tmp", out / "done.json")
# The local acceptance observer confirms the completed output before permitting
# the workload to print. No product state or timeout is modified.
while not Path("controller-ready").exists():
    time.sleep(0.02)
if scenario == "silent":
    time.sleep(1.0)
else:
    print("stage one complete; entering long second stage", flush=True)
    time.sleep(60)
'''


@unittest.skipUnless(sys.platform == "linux" and hasattr(os, "pidfd_open")
                     and hasattr(signal, "pidfd_send_signal"),
                     "M3 uses real Linux managed process sessions and pidfds")
class Issue46Acceptance(unittest.TestCase):
    def exercise(self, scenario):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        source = root / "work.py"
        source.write_text(WORKLOAD, encoding="utf-8")
        mapping = notebook_job(source)
        mapping["entrypoint"]["argv"] = [scenario]
        mapping["run"]["timeout_seconds"] = 6 if scenario in ("timeout", "missing_final") else 20
        mapping["outputs"] = [{"pattern": "outputs/**", "required": True, "maximum_bytes": 4096}]
        mapping["managed_recovery"] = {"checkpoint_pattern": "outputs/no-checkpoint*.json",
            "log_patterns": [], "artifact_groups": [{"marker": "outputs/stage1/done.json",
                "files": ["features.bin"], "ready_when": {"state": "complete"}}]}
        job = root / "work.colajob"
        atomic(job, mapping)
        helper = root / "helper.json"
        atomic(helper, ["unused-test-token-helper"])
        directory = root / "run"
        prepare(SimpleNamespace(job=job, job_args=(), run_dir=directory,
            token_command=helper, drive_parent="fixture", gpu="NONE",
            max_attempts=2, max_seconds=120, fault_after_checkpoint=False,
            provider_backend="legacy", high_mem=False))
        plan = json.loads((directory / "plan.json").read_text())
        self.assertEqual(plan["finalization_reserve_seconds"], 60)
        store = AcceptanceStore(root / "store", scenario)
        provider = LocalProvider(root, store, scenario)
        self.addCleanup(provider.close_fixture)
        token = lambda: {"access_token": "synthetic-test-token", "expires_at": time.time() + 3600}
        output = io.StringIO()
        offset = 0
        def clock():
            return time.time() + offset
        def restart():
            return Supervisor(directory, provider, AcceptanceStore(store.directory, scenario),
                              token, clock=clock, observer=Progress(directory, output))
        engine = restart()
        deadline = time.monotonic() + 35
        intermediate = None
        failure_seen = False
        advanced_reconciliation = False
        while engine.state["phase"] not in TERMINAL and time.monotonic() < deadline:
            engine.advance()
            state = engine.state
            if intermediate is None and state.get("artifacts"):
                intermediate = state["artifacts"]
                self.assertFalse(state.get("final"))
                self.assertIsNone(provider.process.poll())
                self.assertEqual((Path(intermediate["local_directory"]) /
                                  "outputs/stage1/features.bin").read_bytes(), b"completed-stage-one")
                (provider.job / "controller-ready").touch()
            if state.get("attempts") and state["attempts"][0].get("workload_execution") and not failure_seen:
                self.assertNotEqual(scenario, "silent")
                self.assertFalse(state.get("final"))
                self.assertEqual(state["phase"], "monitoring")
                self.assertEqual(provider.releases, [])
                self.assertIsNotNone(intermediate)
                failure_seen = True
                before = state["attempts"][0]["workload_execution"]
                engine = restart()
                self.assertEqual(engine.state["attempts"][0]["workload_execution"], before)
                (store.directory / "allow-final").touch()
            if (scenario == "missing_final" and state.get("pending_final")
                    and provider.process.poll() is not None and not advanced_reconciliation):
                # Advance only the controller's final-reconciliation clock after
                # real worker exit and actual three failed final commit attempts.
                self.assertEqual((store.directory / "final-attempts.txt").read_text().splitlines(),
                                 ["final", "final", "final"])
                offset = 31
                advanced_reconciliation = True
                engine = restart()
            if provider.process is not None and provider.process.poll() not in (None, 0):
                self.fail("local worker process failed: " + provider.output.read_text()[-2000:])
            time.sleep(0.05)
        state = engine.state
        self.assertIn(state["phase"], TERMINAL, (state.get("phase"), output.getvalue()[-2000:]))
        self.assertIsNotNone(intermediate)
        self.assertEqual(state["artifacts"]["sha256"], intermediate["sha256"])
        self.assertEqual(len(state["attempts"]), 1)
        self.assertTrue(state["attempts"][0]["released"])
        self.assertEqual(provider.releases, ["vm-1"])
        self.assertEqual(provider.active, {"unrelated"})
        self.assertEqual(len(provider.allocations), 1)
        self.assertTrue(provider.child_dead_at_release)
        self.assertEqual(provider.process.returncode, 0)
        events = state["events"]
        names = [row["event"] for row in events]
        self.assertEqual([json.loads(row) for row in (directory / "events.ndjson").read_text().splitlines()], events)
        self.assertNotIn("synthetic-test-token", json.dumps(state))
        with contextlib.redirect_stdout(io.StringIO()) as report:
            exit_code = _report_result(state, plan, directory, engine.observer)
        summary = json.loads(report.getvalue())
        self.assertEqual(summary["completed_outputs_status"], "verified")
        status = json.loads((provider.control / "status.json").read_text())
        if scenario == "silent":
            self.assertEqual(state["phase"], "completed")
            self.assertEqual(state["reason"], "success")
            self.assertEqual(exit_code, 0)
            self.assertTrue(summary["run_success"])
            self.assertFalse(failure_seen)
            self.assertNotIn("workload_failure_observed", names)
            self.assertNotIn("workload_execution", state["attempts"][0])
            self.assertFalse((provider.control / "workload-execution.json").exists())
            self.assertEqual(summary["final_artifacts_status"], "verified")
            result = verify_final(state["final"]["local_directory"], plan["job_id"])
            self.assertEqual(result["stdout"]["bytes"], 0)
            self.assertEqual(result["stderr"]["bytes"], 0)
        else:
            expected = "output_drain_failed" if scenario == "drain" else "workload_timeout"
            self.assertTrue(failure_seen)
            self.assertEqual(state["phase"], "failed")
            self.assertEqual(state["reason"], expected)
            self.assertEqual(exit_code, 3)
            self.assertFalse(summary["run_success"])
            self.assertEqual(names.count("workload_failure_observed"), 1)
            self.assertLess(names.index("completed_artifacts_verified"), names.index("workload_failure_observed"))
            self.assertLess(names.index("workload_failure_observed"), names.index("cleanup_requested"))
            record = json.loads((provider.control / "workload-execution.json").read_text())
            facts = record["execution"]
            self.assertEqual(record["phase"], "teardown_complete")
            self.assertEqual(facts["reason"], expected)
            self.assertTrue(facts["leader_reaped"])
            self.assertTrue(facts["group_kill_sent"])
            self.assertEqual(facts["timeout_fired"], scenario != "drain")
            self.assertNotIn("synthetic private display error", json.dumps(state))
            self.assertNotIn("synthetic private display error", output.getvalue())
            self.assertIn("stage one complete", (provider.content / "colabcola" / "results" /
                                                plan["job_id"] / "stdout.log").read_text())
            if scenario == "drain":
                self.assertEqual(facts["stdout"]["display_error"], "OSError")
            if scenario == "missing_final":
                self.assertTrue(advanced_reconciliation)
                self.assertEqual(status["state"], "persistence_failed")
                self.assertEqual(summary["final_artifacts_status"], "missing")
                self.assertFalse(state["execution_diagnostics"]["final_artifacts_recovered"])
                self.assertEqual(store.list("final"), [])
                self.assertEqual((store.directory / "final-attempts.txt").read_text().splitlines(),
                                 ["final", "final", "final"])
                logs = Path(state["logs"]["local_directory"])
                self.assertEqual(json.loads((logs / WORKLOAD_EXECUTION_MEMBER).read_text())["execution"]["reason"], expected)
            else:
                self.assertEqual(summary["final_artifacts_status"], "verified")
                self.assertTrue(state["execution_diagnostics"]["final_artifacts_recovered"])
                final = Path(state["final"]["local_directory"])
                result = verify_final(final, plan["job_id"])
                self.assertEqual(result["terminal_state"], "job_failed")
                self.assertEqual(result["execution"]["reason"], expected)
                self.assertEqual(json.loads((final / WORKLOAD_EXECUTION_MEMBER).read_text()), record)
                self.assertIn(b"stage one complete", (final / "runtime/stdout.log").read_bytes())
                self.assertLess(names.index("final_artifacts_verified"), names.index("owned_runtime_released"))
                self.assertLess(events[names.index("final_artifacts_verified")]["time"], state["deadline"])
        if state.get("final"):
            final_root = Path(state["final"]["local_directory"])
            attempt_evidence = json.loads((final_root / "attempt.json").read_text())
            self.assertEqual(attempt_evidence["completed_artifacts_commit"],
                             {k: intermediate[k] for k in ("id", "sha256", "bytes")})
            self.assertEqual(state["completed_output_reconciliation"]["state"], "verified")
        print("\nM3 " + scenario + ": " + json.dumps({
            "reason": state["reason"], "cli_exit": exit_code,
            "final_artifacts_status": summary["final_artifacts_status"],
            "completed_outputs_status": summary["completed_outputs_status"],
            "owned_release": True, "replacement_allocations": 0,
            "descendant_dead_before_release": provider.child_dead_at_release,
            "failure_observed_before_final": failure_seen,
        }, sort_keys=True))

    def test_timeout_full_managed_failure_chain(self):
        self.exercise("timeout")

    def test_real_display_drain_failure(self):
        self.exercise("drain")

    def test_failed_final_publication_retains_timeout_and_completed_output(self):
        self.exercise("missing_final")

    def test_healthy_silent_workload_is_not_stalled(self):
        self.exercise("silent")


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        run_worker(sys.argv[2], sys.argv[3], sys.argv[4])
    elif len(sys.argv) == 3 and sys.argv[1] == "--executor-fault":
        execute_fault(sys.argv[2])
    else:
        unittest.main()
