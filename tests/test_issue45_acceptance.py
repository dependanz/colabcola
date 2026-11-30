"""M3 deterministic lifecycle acceptance, with no Google or live memory allocation.

Production collector, snapshot publication/recovery, supervisor, lease renewal,
journal, CLI observer and cleanup are exercised together. Only the provider,
Drive object transport, procfs readings and time are controlled fixtures.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest

from colabcola.lifecycle import Supervisor, recover_terminal_final
from colabcola.lifecycle_auth import RenewalPump, TokenLease, authorization_health
from colabcola.lifecycle_io import (
    DriveAccessUnavailable, RuntimeStatusUnavailable, atomic, digest, encoded, publish,
)
from colabcola.lifecycle_memory import TELEMETRY_MEMBER
from colabcola.lifecycle_worker import CompletedArtifacts, collect_host_telemetry
from colabcola.managed import Progress
from test_lifecycle import MemoryStore, Provider


class SimulatedProvider(Provider):
    def __init__(self, clock):
        super().__init__()
        self.clock = clock
        self.outage = False
        self.status = {}
        self.deliveries = []

    def boot(self, endpoint, plan, attempt, token):
        super().boot(endpoint, plan, attempt, token)
        self.status = {"state": "running", "attempt": attempt["number"]}

    def observe(self, endpoint, plan, attempt, token):
        if self.outage:
            raise RuntimeStatusUnavailable("synthetic private runtime URL")
        return {**self.status, "heartbeat_at": self.clock()}

    def refresh_token(self, endpoint, plan, attempt, token):
        self.deliveries.append((endpoint, token["expires_at"], self.outage))
        if self.outage:
            raise RuntimeStatusUnavailable("synthetic private delivery URL")


class Issue45Acceptance(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.now = 1000.0
        self.output = io.StringIO()
        self.store = MemoryStore()
        self.provider = SimulatedProvider(lambda: self.now)
        self.provider.active.add("unrelated")
        self.identity = {"run_id": "a"*32, "job_id": "b"*64}
        self.credential_failure = False
        self.credential_reads = 0
        self.plan = {**self.identity, "directory": str(self.root), "max_attempts": 2,
                     "max_seconds": 3000, "fault_after_checkpoint": False, "gpu": "NONE",
                     "loss_grace_seconds": 90, "poll_seconds": 5,
                     "authorization_policy": "renewable-v1",
                     "artifact_groups": [{"marker": "outputs/*/done.json",
                                          "ready_when": {"done": True}, "files": ["*.bin"]}],
                     "artifact_output_rules": [{"pattern": "outputs/**", "maximum_bytes": 1024**2}],
                     "files": {}}
        for name in ("notebook.ipynb", "lifecycle_worker.py", "lifecycle_io.py"):
            (self.root / name).write_bytes(b"fixture")
            self.plan["files"][name] = digest(b"fixture")
        atomic(self.root / "plan.json", self.plan)
        atomic(self.root / "state.json", {"phase": "prepared", "attempts": [], "events": []})
        self.job = self.root / "job"
        self.control = self.root / "control"
        self.proc = self.root / "proc"
        self.cgroup = self.root / "cgroup"
        for path in (self.job, self.control, self.proc / "pressure", self.proc / "self", self.cgroup):
            path.mkdir(parents=True)
        (self.proc / "self/cgroup").write_text("0::/\n")
        (self.cgroup / "cgroup.controllers").write_text("memory\n")
        (self.cgroup / "memory.max").write_text(str(100 * 1024**2))
        (self.cgroup / "memory.current").write_text(str(50 * 1024**2))
        (self.cgroup / "memory.events").write_text("oom 0\noom_kill 0\n")
        self.restart()
        for _ in range(3):
            self.tick()
        self.assertEqual(self.engine.state["phase"], "monitoring")
        self.renew()
        self.tick()
        self.assertEqual(self.engine.state["drive_authorization"]["expires_at"], 1800)

    def load_credential(self):
        self.credential_reads += 1
        if self.credential_failure:
            raise DriveAccessUnavailable("synthetic private credential")
        return {"access_token": "synthetic-token-initial" if self.now < 1200 else "synthetic-token-next",
                "expires_at": 1800 if self.now < 1200 else 6000}

    def restart(self):
        self.lease = TokenLease(self.load_credential, clock=lambda: self.now)
        self.engine = Supervisor(self.root, self.provider, self.store, self.lease,
                                 clock=lambda: self.now, observer=Progress(self.root, self.output))
        self.pump = RenewalPump(self.engine, self.provider, self.lease, clock=lambda: self.now)

    def renew(self):
        # Exactly the pump's real delivery and failure paths, without a thread
        # or wall-clock sleeps. Mirror supervise()'s journal health projection.
        try:
            self.pump.once()
        except Exception as exc:
            self.pump.failed(exc)
        self.engine.state["drive_authorization"] = authorization_health(
            self.engine.state, self.pump.health, now=self.now)
        self.engine.save()

    def tick(self):
        self.engine.state["drive_authorization"] = authorization_health(
            self.engine.state, self.pump.health, now=self.now)
        self.engine.save()
        self.engine.advance()

    def sample(self, at, available, some=0, full=0):
        self.now = float(at)
        (self.proc / "meminfo").write_text(
            f"MemTotal: 102400 kB\nMemAvailable: {available*1024} kB\n")
        (self.proc / "pressure/memory").write_text(
            f"some avg10={some} avg60=0 avg300=0 total=0\n"
            f"full avg10={full} avg60=0 avg300=0 total=0\n")
        data = collect_host_telemetry(self.control, self.job, proc_root=self.proc,
                                      cgroup_root=self.cgroup, clock=lambda: self.now)
        snap = publish(self.store, self.identity, "logs", {
            TELEMETRY_MEMBER: encoded(data), "runtime/stdout.log": f"sample at {at}\n".encode()},
            step=at, attempt=1)
        self.provider.status["logs_commit"] = {k: snap[k] for k in ("id", "sha256", "bytes")}
        # Observe a new receipt, then recover its verified bytes. No direct
        # mutation of worker status or memory evidence in controller state.
        self.tick()
        self.tick()
        self.assertEqual(self.engine.state["attempts"][0]["host_memory"]["snapshot_sha256"], snap["sha256"])
        return snap

    def completed_output_and_checkpoint(self):
        folder = self.job / "outputs/stage1"
        folder.mkdir(parents=True)
        (folder / "features.bin").write_bytes(b"verified intermediate features")
        atomic(folder / "done.json", {"done": True})
        config = {**self.plan, "attempt": 1}
        artifact = CompletedArtifacts(config, self.job, self.control).publish(self.store)
        self.assertIsNotNone(artifact)
        self.provider.status["artifacts_commit"] = {k: artifact[k] for k in ("id", "sha256", "bytes")}
        checkpoint = publish(self.store, self.identity, "checkpoint",
                             {"state.pt": b"verified checkpoint"}, step=1, attempt=1)
        self.tick()
        self.tick()
        self.assertEqual(self.engine.state["artifacts"]["sha256"], artifact["sha256"])
        self.assertEqual(self.engine.state["checkpoint"]["sha256"], checkpoint["sha256"])
        return artifact, checkpoint

    def assert_owned_cleanup(self):
        self.assertEqual(self.provider.releases, ["vm-1"])
        self.assertEqual(self.provider.active, {"unrelated"})
        self.assertEqual(len(self.provider.allocations), 1)
        self.assertEqual(self.provider.boots, ["vm-1"])
        self.assertTrue(self.engine.state["attempts"][0]["released"])
        for name in ("state.json", "events.ndjson"):
            contents = (self.root / name).read_text()
            self.assertNotIn("synthetic-token-", contents)
            self.assertNotIn("synthetic private", contents)
        self.assertNotIn("synthetic-token-", self.output.getvalue())

    def test_original_failure_sequence(self):
        self.sample(1500, 20)
        self.assertNotIn("host_memory_alert", self.engine.state)
        artifact, checkpoint = self.completed_output_and_checkpoint()
        self.sample(1540, 8, some=11)
        self.assertEqual(self.engine.state["host_memory_alert"]["level"], "warning")
        snap = self.sample(1559, 4, some=16, full=9)
        self.assertEqual(self.engine.state["host_memory_alert"]["level"], "critical")
        self.assertIn("Warning: Elevated host memory pressure", self.output.getvalue())
        self.assertIn("Warning: Severe host memory pressure", self.output.getvalue())
        self.assertIn("high_mem", self.output.getvalue())
        self.now = 1560
        self.provider.outage = True
        self.tick()
        self.renew()
        self.assertEqual(self.engine.state["drive_authorization"]["delivery"]["stage"], "delivery")
        self.assertEqual(self.engine.state["drive_authorization"]["delivery"]["state"], "retrying")
        self.assertEqual(self.engine.state["drive_authorization"]["expires_at"], 1800)
        self.assertEqual(self.provider.deliveries[-1], ("vm-1", 6000, True))
        self.now = 1620
        self.restart()
        self.renew()
        self.tick()
        self.assertEqual(self.engine.state["phase"], "monitoring")
        self.assertEqual(self.engine.state["attempts"][0]["runtime_status"]["first_seen_at"], 1560)
        self.now = 1679
        self.tick()
        self.assertEqual(self.engine.state["phase"], "monitoring")
        self.assertEqual(self.provider.releases, [])
        self.now = 1680
        self.tick()
        state = self.engine.state
        self.assertEqual(state["phase"], "failed")
        self.assertEqual(state["reason"], "runtime_unresponsive")
        evidence = state["runtime_diagnostics"]
        self.assertEqual(evidence["suspected_cause"], "host_memory_exhaustion")
        self.assertEqual(evidence["termination_cause"], "unknown")
        self.assertEqual(evidence["stop_trigger"], "authorization_margin")
        self.assertEqual(evidence["elapsed_seconds"], 120)
        self.assertEqual(evidence["authorization_delivery_stage"], "delivery")
        self.assertEqual(evidence["authorization_delivery_state"], "retrying")
        self.assertEqual(evidence["last_host_memory"]["snapshot_sha256"], snap["sha256"])
        self.assertEqual(evidence["last_host_memory"]["oom_counters"]["oom_kill"], 0)
        self.assertEqual(state["artifacts"]["sha256"], artifact["sha256"])
        self.assertEqual(state["checkpoint"]["sha256"], checkpoint["sha256"])
        self.assertEqual((Path(state["artifacts"]["local_directory"]) / "outputs/stage1/features.bin").read_bytes(),
                         b"verified intermediate features")
        self.assertEqual((self.root / "checkpoints" / checkpoint["sha256"] / "state.pt").read_bytes(),
                         b"verified checkpoint")
        self.assertNotIn("final", state)
        self.assert_owned_cleanup()
        rows = state["events"]
        names = [r["event"] for r in rows]
        self.assertEqual(names.count("host_memory_pressure"), 2)
        self.assertEqual(names.count("runtime_status_unavailable_observed"), 1)
        self.assertLess(names.index("host_memory_pressure"), names.index("runtime_status_unavailable_observed"))
        self.assertLess(names.index("runtime_status_monitoring_exhausted"), names.index("owned_runtime_released"))
        self.assertEqual([json.loads(x) for x in (self.root / "events.ndjson").read_text().splitlines()], rows)
        print("\nM3 original sequence:", json.dumps({
            "reason": state["reason"], "suspected_cause": evidence["suspected_cause"],
            "outage_seconds": evidence["elapsed_seconds"], "delivery_stage": evidence["authorization_delivery_stage"],
            "completed_artifacts_verified": True, "checkpoint_verified": True,
            "owned_release": True, "replacement_allocations": 0}, sort_keys=True))

    def test_genuine_credential_failure_negative_control(self):
        self.sample(1500, 30)
        self.credential_failure = True
        self.now = 1560
        self.renew()
        self.assertEqual(self.engine.state["drive_authorization"]["delivery"]["stage"], "credentials")
        self.assertEqual(self.engine.state["drive_authorization"]["expires_at"], 1800)
        self.tick()
        self.assertEqual(self.engine.state["phase"], "monitoring")
        self.now = 1680
        self.renew()
        self.tick()
        self.assertEqual(self.engine.state["phase"], "failed")
        self.assertEqual(self.engine.state["reason"], "drive_authorization_expiring")
        self.assertNotIn("runtime_diagnostics", self.engine.state)
        self.assertNotIn("host_memory_alert", self.engine.state)
        self.assert_owned_cleanup()
        print("\nM3 credential control: drive_authorization_expiring; owned release verified")

    def test_transient_proxy_outage_negative_control(self):
        self.sample(1500, 30)
        self.now = 1560
        self.provider.outage = True
        self.tick()
        self.renew()
        self.assertEqual(self.engine.state["drive_authorization"]["delivery"]["stage"], "delivery")
        self.now = 1590
        self.restart()
        self.provider.outage = False
        self.renew()
        self.tick()
        self.assertEqual(self.engine.state["phase"], "monitoring")
        self.assertEqual(self.engine.state["drive_authorization"]["expires_at"], 6000)
        self.assertNotIn("runtime_status", self.engine.state["attempts"][0])
        self.assertNotIn("connectivity", self.engine.state)
        self.assertNotIn("runtime_diagnostics", self.engine.state)
        self.assertNotIn("host_memory_alert", self.engine.state)
        self.assertEqual(self.provider.releases, [])
        self.assertEqual(len(self.provider.allocations), 1)
        # Deliberate cancellation only after the recovery has been verified.
        atomic(self.root / "cancel.request", {})
        self.tick()
        self.assertEqual(self.engine.state["phase"], "cancelled")
        self.assert_owned_cleanup()
        print("\nM3 transient control: monitoring resumed; no premature release; explicit cancel cleaned up")
