"""M3: public recipe CLI, real worker/launcher/stages, local immutable Drive transport.

Only cloud admission/allocation/transport and controller polling cadence are
substituted. The worker, generated notebook, output inventory, publication,
supervisor, terminal recovery and CLI reporting are production code.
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
import time
from types import SimpleNamespace
import unittest
from unittest import mock
import uuid
import zipfile

from colabcola import lifecycle, preflight
from colabcola.cli import main as cli_main
from colabcola.lifecycle_io import DriveAccessUnavailable, atomic, digest, recover, snapshots
from colabcola.package_guide import save_answers
from test_lifecycle import Provider
from test_lifecycle_worker import FileStore

MARKER = b'{"state": "complete"}\n'
STABLE = b"stable-stage-one"
OLD = b"old-version"
NEW = b"new-version"
FRESH = b"second-stage"
PARTIAL = b"unprotected-partial"
SUCCESS = b"third-stage-success"
LARGE_SIZE = 16 * 1024 * 1024 + 1
GROUP = {"marker": "outputs/stage*/done.json", "files": ["*.bin"],
         "ready_when": {"state": "complete"}}


class LocalStore(FileStore):
    """Hash-checked immutable local objects; explicitly inject only transport faults."""
    def __init__(self, directory, scenario, *, controller=False):
        super().__init__(directory)
        self.scenario = scenario
        self.controller = controller
        self.first_artifact = None
        self.block_newer = controller and scenario == "delayed"
        self.blocked_reads = []
        self.released = False
        self.deadline = None

    def put(self, kind, name, body):
        if kind == "final" and self.scenario == "missing_final":
            with (self.directory / "final-attempts.txt").open("a", encoding="utf-8") as stream:
                stream.write("failed\n")
            raise DriveAccessUnavailable("injected final publication failure")
        key = digest(body)
        ref = {"id": key, "sha256": key, "bytes": len(body)}
        metadata = self.directory / (key + ".json")
        path = self.directory / (key + ".bin")
        if metadata.is_file():
            if json.loads(metadata.read_text())["kind"] != kind or self.get(ref) != body:
                raise AssertionError("fixture immutable object conflict")
        else:
            temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
            try:
                temporary.write_bytes(body)
                os.replace(temporary, path)
                atomic(metadata, {"kind": kind, "size": len(body)})
            finally:
                temporary.unlink(missing_ok=True)
            if self.get(ref) != body:
                raise AssertionError("fixture write readback mismatch")
        return ref

    def get(self, ref):
        if self.block_newer and self.first_artifact and ref["id"] != self.first_artifact:
            meta = json.loads((self.directory / (ref["id"] + ".json")).read_text())
            if meta["kind"] == "artifacts":
                self.blocked_reads.append({"id": ref["id"], "after_release": self.released})
                raise DriveAccessUnavailable("injected completed-head read failure")
        return super().get(ref)

    def list(self, kind):
        records = [{**record, "createdTime": str(
            (self.directory / (record["id"] + ".json")).stat().st_mtime_ns).zfill(24)}
            for record in super().list(kind)]
        if self.controller and self.scenario == "delayed" and kind == "artifacts" and self.first_artifact:
            return [record for record in records if record["id"] == self.first_artifact]
        return records


def run_worker(config_path, store_path, scenario):
    # Exactly the worker and IO module included in the frozen input commit.
    sys.path.insert(0, str(Path(config_path).parent))
    import lifecycle_worker as worker
    worker.DriveStore = lambda *args: LocalStore(store_path, scenario)
    worker.run(config_path)


class LocalProvider(Provider):
    def __init__(self, root, store, scenario):
        super().__init__()
        self.root, self.store, self.scenario = root, store, scenario
        self.active.add("unrelated")
        self.control, self.content = root / "control", root / "content"
        self.process = None
        self.output = root / "worker-output.log"
        self.first_snapshot = None
        self.job = None
        self.journal = None
        self.close_calls = 0

    def assignments(self):
        return [SimpleNamespace(endpoint=endpoint) for endpoint in sorted(self.active)]

    def close(self):
        self.close_calls += 1

    def refresh_token(self, endpoint, plan, attempt, token):
        atomic(self.control / "drive-token.json", token)

    def boot(self, endpoint, plan, attempt, token):
        if self.process is not None:
            raise AssertionError("replacement runtime is not allowed in this fixture")
        super().boot(endpoint, plan, attempt, token)
        self.journal = Path(plan["directory"])
        inputs = snapshots(self.store, plan, "input")
        if len(inputs) != 1:
            raise AssertionError("expected one verified input commit")
        recover(self.store, inputs[0], self.control)
        config = {key: plan[key] for key in (
            "run_id", "job_id", "parent", "files", "checkpoint_pattern",
            "log_patterns", "artifact_output_rules", "gpu", "hardware_policy",
            "authorization_policy", "workload_timeout_seconds", "finalization_reserve_seconds")}
        if "artifact_groups" in plan:
            config["artifact_groups"] = plan["artifact_groups"]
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
        status_path = self.control / "status.json"
        if not status_path.exists():
            return {"state": "starting", "attempt": attempt["number"]}
        state = json.loads((self.journal / "state.json").read_text())
        if self.first_snapshot is None and state.get("artifacts"):
            # Stage one can proceed only after its actual snapshot is verified
            # locally. This is a fixture handshake, not a product-state edit.
            self.first_snapshot = state["artifacts"]
            self.store.first_artifact = self.first_snapshot["id"]
            (self.job / "controller-ready").touch()
        status = json.loads(status_path.read_text())
        if self.scenario == "delayed" and self.first_snapshot:
            # Deliberately stale *completed-output receipt*, not a fabricated
            # final commit. The final-bound receipt remains genuine.
            status["artifacts_commit"] = {key: self.first_snapshot[key]
                                          for key in ("id", "sha256", "bytes")}
        return status

    def release(self, endpoint):
        if self.process is not None:
            self.process.wait(timeout=5)
            if self.process.returncode != 0:
                raise AssertionError("worker did not finish normally")
        super().release(endpoint)
        self.store.released = True

    def close_fixture(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=6)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)


class PollClock:
    """Shorten the controller's sleep only; never alter workload or wall deadlines."""
    def __init__(self):
        self.limit = time.monotonic() + 45

    def __getattr__(self, name):
        return getattr(time, name)

    def sleep(self, seconds):
        if time.monotonic() > self.limit:
            raise TimeoutError("M3 fixture controller exceeded its test budget")
        time.sleep(min(seconds, 0.05))


STAGE1 = '''import os, sys, time
from pathlib import Path
scenario = sys.argv[1]
out = Path("outputs/stage1")
out.mkdir(parents=True)
(out / "stable.bin").write_bytes(b"stable-stage-one")
(out / "version.bin").write_bytes(b"old-version")
with (out / "large.bin").open("wb") as stream:
    stream.truncate(16 * 1024 * 1024 + 1)
(out / "done.tmp").write_bytes(b'{"state": "complete"}\\n')
os.replace(out / "done.tmp", out / "done.json")
print("M3_STAGE1_MARKER_PUBLISHED", flush=True)
if scenario != "no_groups":
    limit = time.monotonic() + 20
    while not Path("controller-ready").exists():
        if time.monotonic() >= limit:
            raise RuntimeError("fixture handshake expired")
        time.sleep(0.02)
print("M3_STAGE1_FINISHED", flush=True)
'''

STAGE2 = '''import os, sys, time
from pathlib import Path
scenario = sys.argv[1]
out = Path("outputs/stage2")
out.mkdir(parents=True)
(out / "fresh.bin").write_bytes(b"second-stage")
(out / "done.tmp").write_bytes(b'{"state": "complete"}\\n')
os.replace(out / "done.tmp", out / "done.json")
Path("outputs/partial.bin").write_bytes(b"unprotected-partial")
if scenario != "success":
    # Deliberately violate the immutable-output promise for one member only;
    # a matching filename and size must not hide this different version.
    Path("outputs/stage1/version.bin").write_bytes(b"new-version")
if scenario == "partial":
    Path("outputs/unsafe.bin").symlink_to("../stage1.py")
    os.mkfifo("outputs/unsafe-fifo")
print("M3_STAGE2_WRITTEN", flush=True)
if scenario == "timeout":
    time.sleep(60)
elif scenario != "success":
    raise SystemExit(7)
'''

STAGE3 = '''from pathlib import Path
Path("outputs/success.bin").write_bytes(b"third-stage-success")
print("M3_STAGE3_FINISHED", flush=True)
'''


class RecipeGuideTests(unittest.TestCase):
    def test_documented_recipe_and_exact_stage_sources_package_and_execute_offline(self):
        from colabcola.compiler import compile_invocation
        from colabcola.invocation import load_job_invocation
        import re

        guide = (Path(__file__).resolve().parents[1] / "docs" / "RECIPES.md").read_text(encoding="utf-8")
        section = guide.split("### Worked two-stage example", 1)[1].split("### Completion-marker contract", 1)[0]
        files = re.findall(r"\*\*`([^`]+)`\*\*\s*\n\s*```(?:toml|python)\n(.*?)\n```", section, re.DOTALL)
        self.assertEqual([name for name, _ in files], ["pipeline.colaml", "stage1.py", "stage2.py"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            for name, body in files:
                (project / name).write_text(body + "\n", encoding="utf-8")
            job = root / "documented.colajob"
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli_main(["package", "--colaml", str(project / "pipeline.colaml"),
                                 "--non-interactive", "--output", str(job)])
            self.assertEqual(code, 0, err.getvalue())
            self.assertEqual(json.loads(out.getvalue())["warnings"], [])
            spec = load_job_invocation(job).spec
            self.assertEqual(spec.managed_recovery.artifact_groups[0].mapping(),
                             {"marker": "outputs/stage1/complete.json", "files": ["features.bin"],
                              "ready_when": {"state": "complete"}})
            compiled = compile_invocation(load_job_invocation(job), root / "notebook.ipynb")
            content = root / "content"
            namespace = {"COLABCOLA_CONTENT_ROOT_OVERRIDE": str(content)}
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "job_failed"):
                    for cell in json.loads(compiled.notebook_bytes)["cells"]:
                        if cell["cell_type"] == "code":
                            exec(cell["source"], namespace)
            result = lifecycle.verify_final(content / "colabcola" / "results" / compiled.job_id,
                                            compiled.job_id)
            self.assertEqual(result["process_exit_code"], 7)
            self.assertEqual(result["outputs"], [])
            inventory = result["discarded_outputs"]
            self.assertEqual(inventory["state"], "complete")
            self.assertEqual([row["path"] for row in inventory["files"]],
                             ["outputs/stage1/complete.json", "outputs/stage1/features.bin",
                              "outputs/stage2/partial.bin"])


@unittest.skipUnless(sys.platform == "linux" and hasattr(os, "pidfd_open")
                     and hasattr(signal, "pidfd_send_signal"),
                     "M3 real managed Linux worker/session acceptance")
class Issue44Acceptance(unittest.TestCase):
    def exercise(self, scenario):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        project = root / "project"
        project.mkdir()
        for name, source in (("stage1.py", STAGE1), ("stage2.py", STAGE2), ("stage3.py", STAGE3)):
            (project / name).write_text(source, encoding="utf-8")
        atomic(root / "helper.json", ["must-not-run"])
        recipe = root / "pipeline.colaml"
        outputs = {"include": ["outputs/**", "outputs/**/*.bin"],
                   "maximum_bytes": 32 * 1024 * 1024, "checkpoints": [], "logs": []}
        if scenario != "no_groups":
            outputs["completed"] = [GROUP]
        save_answers(recipe, {"name": "issue44-m3", "project": "project",
            "include": ["stage1.py", "stage2.py", "stage3.py"],
            "commands": [["python", "stage1.py", scenario], ["python", "stage2.py", scenario],
                         ["python", "stage3.py"]],
            "inputs": [], "environment": {"python": ">=3.12", "dependencies": []},
            "compute": {"gpu": "NONE", "high_mem": False}, "outputs": outputs,
            "limits": {"timeout_seconds": 12 if scenario == "timeout" else 45,
                       "max_seconds": 120, "max_runtimes": 2},
            "execution": {"drive_parent": "fixture", "token_command": "helper.json",
                          "provider_backend": "legacy", "runtime_version": "latest"}})
        workspace = root / "run"
        journal = workspace / "pipeline.run"
        store = LocalStore(root / "store", scenario, controller=True)
        provider = LocalProvider(root, store, scenario)
        self.addCleanup(provider.close_fixture)
        arguments = ["run", "--colaml", str(recipe), "--run-dir", str(workspace),
                     "--non-interactive", "--allow-active-assignment", "unrelated"]

        def load_state():
            return json.loads((journal / "state.json").read_text())

        def invoke(*, reopening=False):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.ExitStack() as stack:
                stack.enter_context(contextlib.redirect_stdout(out))
                stack.enter_context(contextlib.redirect_stderr(err))
                stack.enter_context(mock.patch("colabcola.lifecycle.DriveStore", return_value=store))
                stack.enter_context(mock.patch("colabcola.lifecycle.get_token", return_value={
                    "access_token": "synthetic-only", "expires_at": time.time() + 3600}))
                if reopening:
                    stack.enter_context(mock.patch("colabcola.lifecycle_provider.provider_for_plan",
                        side_effect=AssertionError("must not construct provider on terminal reopen")))
                    stack.enter_context(mock.patch.object(store, "put",
                        side_effect=AssertionError("terminal recovery must be read-only")))
                    stack.enter_context(mock.patch("colabcola.workflow._package",
                        side_effect=AssertionError("must not repackage terminal run")))
                else:
                    stack.enter_context(mock.patch("colabcola.lifecycle_provider.provider_for_plan",
                                                   return_value=provider))
                    stack.enter_context(mock.patch("colabcola.preflight.installation_integrity",
                                                   return_value={"files_verified": 1, "fixture": True}))
                    stack.enter_context(mock.patch("colabcola.lifecycle_provider.dependency_report",
                                                   return_value={"provider_source_verified": True}))
                    stack.enter_context(mock.patch("colabcola.preflight.drive_parent",
                                                   return_value={"owned": True}))
                    # Override admission disk threshold only, not actual chunk recovery.
                    stack.enter_context(mock.patch.object(preflight, "shutil", SimpleNamespace(
                        disk_usage=lambda path: SimpleNamespace(free=100 * 1024**3))))
                    stack.enter_context(mock.patch.object(lifecycle, "time", PollClock()))
                code = cli_main(arguments)
            return code, out.getvalue(), err.getvalue()

        code, out, messages = invoke()
        self.assertEqual(code, 0 if scenario == "success" else 3,
                         messages[-5000:] + "\n" + (provider.output.read_text()[-2000:]
                                                       if provider.output.is_file() else ""))
        summary = json.loads(out)
        state = load_state()
        plan = json.loads((journal / "plan.json").read_text())
        self.assertEqual(state["preflight"]["state"], "passed")
        self.assertEqual(plan["max_attempts"], 2)
        self.assertEqual(len(state["attempts"]), 1)
        self.assertTrue(state["attempts"][0]["released"])
        self.assertEqual(provider.releases, ["vm-1"])
        self.assertEqual(provider.active, {"unrelated"})
        self.assertEqual(len(provider.allocations), 1)
        self.assertEqual(provider.boots, ["vm-1"])
        self.assertEqual(provider.process.returncode, 0)
        self.assertEqual(provider.close_calls, 1)
        self.assertEqual(json.loads((workspace / "cli-exit.json").read_text())["exit_code"], code)
        self.assertEqual([json.loads(row) for row in (journal / "events.ndjson").read_text().splitlines()],
                         state["events"])
        self.assertNotIn("synthetic-only", json.dumps(state))
        packaging = json.loads((workspace / "packaging.json").read_text())
        self.assertEqual(bool(packaging["warnings"]), scenario == "no_groups")
        self.assertEqual("Warning: Multi-step workload" in messages, scenario == "no_groups")
        self.assertEqual(summary["completed_outputs_status"],
                         "not_configured" if scenario == "no_groups" else "verified")
        if scenario != "no_groups":
            self.assertIsNotNone(provider.first_snapshot)
            first = Path(provider.first_snapshot["local_directory"])
            self.assertEqual((first / "outputs/stage1/stable.bin").read_bytes(), STABLE)
            self.assertEqual((first / "outputs/stage1/version.bin").read_bytes(), OLD)
        if scenario == "delayed":
            self.assertEqual(state["phase"], "failed")
            self.assertEqual(state["completed_output_reconciliation"]["state"], "pending")
            self.assertEqual(summary["output_recovery"]["completed_output_evidence"], "pending")
            self.assertEqual(summary["output_recovery"]["by_status"]["unknown"]["files"], 4)
            self.assertEqual(summary["output_recovery"]["by_status"]["not_recovered"]["files"], 0)
            self.assertEqual(summary["output_recovery"]["by_status"]["recovered"]["files"], 2)
            self.assertEqual(summary["output_recovery"]["by_status"]["version_uncertain"]["files"], 1)
            self.assertTrue(store.blocked_reads)
            self.assertTrue(all(row["after_release"] for row in store.blocked_reads))
            self.assertIn("reconnect to the same workspace to retry without allocating", messages)
            first_state = state
            store.block_newer = False
            code, out, messages = invoke(reopening=True)
            self.assertEqual(code, 3, messages)
            summary, state = json.loads(out), load_state()
            self.assertTrue(summary["viewing_existing_run"])
            self.assertEqual(state["completed_output_reconciliation"]["state"], "verified")
            self.assertEqual(state["attempts"], first_state["attempts"])
            self.assertEqual(state["deadline"], first_state["deadline"])
            self.assertEqual(state["reason"], first_state["reason"])
            self.assertEqual(state["final"], first_state["final"])
            self.assertNotEqual(state["artifacts"]["sha256"], first_state["artifacts"]["sha256"])
            names = [row["event"] for row in state["events"]]
            self.assertLess(names.index("owned_runtime_released"), names.index("late_completed_artifacts_verified"))
            self.assertEqual(names.count("late_completed_artifacts_verified"), 1)
            again_code, again_out, _ = invoke(reopening=True)
            self.assertEqual(again_code, 3)
            self.assertEqual(json.loads(again_out)["output_recovery"], summary["output_recovery"])
            self.assertEqual(load_state(), state)

        expected_paths = {
            "outputs/stage1/done.json": MARKER,
            "outputs/stage1/stable.bin": STABLE,
            "outputs/stage1/version.bin": OLD if scenario == "success" else NEW,
            "outputs/stage2/done.json": MARKER,
            "outputs/stage2/fresh.bin": FRESH,
            "outputs/partial.bin": PARTIAL,
        }
        sizes = {path: len(body) for path, body in expected_paths.items()}
        sizes["outputs/stage1/large.bin"] = LARGE_SIZE
        if scenario == "success":
            expected_paths["outputs/success.bin"] = SUCCESS
            sizes["outputs/success.bin"] = len(SUCCESS)
        if scenario == "missing_final":
            self.assertEqual(state["phase"], "failed")
            self.assertEqual(state["reason"], "runtime_persistence_failed")
            self.assertEqual(summary["final_artifacts_status"], "missing")
            self.assertEqual(summary["output_recovery"]["inventory_reason"], "final_missing")
            self.assertIsNone(summary["output_recovery"]["observed"])
            self.assertIsNone(summary["output_recovery"]["by_status"])
            self.assertIn("Excluded outputs: unknown", messages)
            self.assertEqual((store.directory / "final-attempts.txt").read_text().splitlines(),
                             ["failed"] * 3)
            # A result really was generated; only the final commit failed.
            result_root = provider.content / "colabcola" / "results" / plan["job_id"]
            result = lifecycle.verify_final(result_root, plan["job_id"])
            self.assertEqual(result["process_exit_code"], 7)
            self.assertEqual(result["discarded_outputs"]["file_count"], len(sizes))
            self.assertEqual(store.list("final"), [])
        else:
            self.assertEqual(summary["final_artifacts_status"], "verified")
            final_root = Path(state["final"]["local_directory"])
            result = lifecycle.verify_final(final_root, plan["job_id"])
            if scenario != "no_groups":
                receipt = json.loads((final_root / "attempt.json").read_text())
                self.assertEqual(receipt["completed_artifacts_commit"],
                                 {key: state["artifacts"][key] for key in ("id", "sha256", "bytes")})
                self.assertEqual(state["completed_output_reconciliation"]["state"], "verified")
            with zipfile.ZipFile(final_root / "artifacts.zip") as archive:
                if scenario == "success":
                    self.assertTrue(summary["run_success"])
                    self.assertEqual(state["phase"], "completed")
                    self.assertNotIn("output_recovery", summary)
                    self.assertNotIn("discarded_outputs", result)
                    self.assertEqual(set(archive.namelist()), {"result.json", *sizes})
                    self.assertEqual({row["path"]: row["size"] for row in result["outputs"]}, sizes)
                    for path, body in expected_paths.items():
                        self.assertEqual(archive.read(path), body)
                    self.assertEqual(archive.getinfo("outputs/stage1/large.bin").file_size, LARGE_SIZE)
                else:
                    self.assertFalse(summary["run_success"])
                    self.assertEqual(state["phase"], "failed")
                    self.assertEqual(state["reason"], "workload_timeout" if scenario == "timeout" else "job_failed")
                    self.assertEqual(result["terminal_state"], "job_failed")
                    self.assertEqual(result["outputs"], [])
                    self.assertEqual(archive.namelist(), ["result.json"])
                    self.assertEqual(result["process_exit_code"], -signal.SIGKILL if scenario == "timeout" else 7)
                    if scenario == "timeout":
                        self.assertTrue(result["execution"]["timeout_fired"])
                        self.assertTrue(result["execution"]["leader_reaped"])
                        self.assertEqual(summary["execution_diagnostics"]["execution"]["reason"], "workload_timeout")
                    report = summary["output_recovery"]
                    inventory = result["discarded_outputs"]
                    self.assertEqual(report["inventory_state"], "partial" if scenario == "partial" else "complete")
                    self.assertEqual(inventory["file_count"], len(sizes))
                    self.assertEqual(report["observed"], {"files": len(sizes), "bytes": sum(sizes.values())})
                    self.assertEqual({row["path"]: row["size"] for row in inventory["files"]}, sizes)
                    rows = {row["path"]: row for row in report["files"]}
                    for path, body in expected_paths.items():
                        self.assertEqual(rows[path]["sha256"], digest(body))
                    large = rows["outputs/stage1/large.bin"]
                    self.assertEqual(large["hash_status"], "budget")
                    self.assertIsNone(large["sha256"])
                    if scenario == "no_groups":
                        self.assertEqual(report["completed_output_evidence"], "not_configured")
                        expected_status = {path: "not_recovered" for path in sizes}
                    else:
                        self.assertEqual(report["completed_output_evidence"], "verified")
                        expected_status = {path: "recovered" for path in sizes}
                        expected_status.update({"outputs/stage1/version.bin": "not_recovered",
                                                "outputs/partial.bin": "not_recovered",
                                                "outputs/stage1/large.bin": "version_uncertain"})
                        self.assertEqual(rows["outputs/stage1/version.bin"]["reason"], "different_completed_version")
                        self.assertEqual(rows["outputs/stage1/version.bin"]["completed_version"]["sha256"], digest(OLD))
                        self.assertEqual(rows["outputs/stage1/large.bin"]["reason"], "observed_content_not_hashed")
                    self.assertEqual({path: row["status"] for path, row in rows.items()}, expected_status)
                    for category, totals in report["by_status"].items():
                        paths = [path for path, status in expected_status.items() if status == category]
                        self.assertEqual(totals, {"files": len(paths), "bytes": sum(sizes[path] for path in paths)})
                    self.assertIn("[[outputs.completed]]", messages)
                    if scenario == "partial":
                        self.assertIn("unsafe_entry", inventory["limitations"])
                        self.assertIn("at least 7 declared files", messages)

        if scenario != "no_groups":
            saved = Path(state["artifacts"]["local_directory"])
            for path, body in (("outputs/stage1/done.json", MARKER), ("outputs/stage1/stable.bin", STABLE),
                               ("outputs/stage1/version.bin", OLD), ("outputs/stage2/done.json", MARKER),
                               ("outputs/stage2/fresh.bin", FRESH)):
                self.assertEqual((saved / path).read_bytes(), body)
            self.assertEqual((saved / "outputs/stage1/large.bin").stat().st_size, LARGE_SIZE)
            self.assertFalse((saved / "outputs/partial.bin").exists())
            self.assertEqual(set(state["artifacts"]["commit"]["members"]),
                             set(sizes) - {"outputs/partial.bin", "outputs/success.bin"})
        if scenario != "success":
            self.assertFalse((provider.job / "outputs/success.bin").exists())
        self.assertEqual(provider.releases, ["vm-1"])
        self.assertEqual(len(provider.allocations), 1)
        print("\nM3 " + scenario + ": " + json.dumps({
            "reason": state["reason"], "cli_exit": code,
            "final_artifacts_status": summary["final_artifacts_status"],
            "completed_outputs_status": summary["completed_outputs_status"],
            "output_recovery": summary.get("output_recovery", {}).get("by_status"),
            "owned_release": True, "replacement_allocations": 0,
            "exact_receipt_recovered_on_reopen": scenario == "delayed",
        }, sort_keys=True))

    def test_nonzero_exit_distinguishes_protected_changed_large_and_unprotected_files(self):
        self.exercise("mixed")

    def test_final_receipt_recovers_delayed_head_on_reopen_without_allocation(self):
        self.exercise("delayed")

    def test_missing_final_keeps_completed_files_and_unknown_inventory(self):
        self.exercise("missing_final")

    def test_no_completed_groups_warns_and_reports_all_observed_versions_not_recovered(self):
        self.exercise("no_groups")

    def test_partial_inventory_never_reports_unsafe_entries_or_exact_total(self):
        self.exercise("partial")

    def test_timeout_keeps_original_failure_and_output_recovery_diagnostics(self):
        self.exercise("timeout")

    def test_success_has_normal_verified_final_and_no_failure_inventory(self):
        self.exercise("success")


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        run_worker(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        unittest.main()
