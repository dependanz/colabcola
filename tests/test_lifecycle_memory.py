"""Issue #45 M1: verified memory diagnostics, without terminating compute."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from colabcola.lifecycle_io import digest, publish
from colabcola.lifecycle_memory import TELEMETRY_MEMBER, read_host_memory, memory_alert
from colabcola.managed import Progress
import test_lifecycle as fixtures


def telemetry(at=1000, available=20, *, some=0, full=0, oom=0):
    return {"schema": 1, "observed_at": at,
            "memory_bytes": {"MemTotal": 100 * 1024**2,
                             "MemAvailable": available * 1024**2},
            "pressure": {"memory": {"some": {"avg10": some},
                                    "full": {"avg10": full}}},
            "cgroup": {"version": 2, "memory_events": {"oom": oom, "oom_kill": 0}}}


class MemoryInterpretationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "runtime").mkdir()

    def read(self, value, *, attempt=1, source_attempt=1, now=1000, previous=None, raw=None):
        body = json.dumps(value).encode() if raw is None else raw
        (self.root / TELEMETRY_MEMBER).write_bytes(body)
        sha = digest(body)
        snapshot = {"sha256": "a" * 64, "commit": {"kind": "logs", "schema": 1,
                    "attempt": source_attempt,
                    "members": {TELEMETRY_MEMBER: {"bytes": len(body), "sha256": sha}}}}
        return read_host_memory(snapshot, self.root, attempt, now, previous=previous)

    def test_memory_and_psi_boundaries(self):
        for available, some, full, level in [(10, 0, 0, None), (5, 0, 0, "warning"),
                (4, 0, 0, "critical"), (20, 10, 0, "warning"),
                (20, 0, 5, "critical"), (20, 16, 9, "critical")]:
            with self.subTest(available=available, some=some, full=full):
                sample = self.read(telemetry(available=available, some=some, full=full))
                alert, event = memory_alert(sample, None)
                self.assertEqual(alert["level"] if alert else None, level)
                self.assertEqual(event is not None, level is not None)

    def test_oom_deltas_not_absolute_values_or_counter_resets(self):
        baseline = self.read(telemetry(at=900, oom=4))
        self.assertIsNone(memory_alert(baseline, None)[0])
        next_sample = self.read(telemetry(at=910, oom=5), previous=baseline)
        alert, event = memory_alert(next_sample, None)
        self.assertEqual(alert["level"], "critical")
        self.assertEqual(event[1]["conditions"], {"oom": "critical"})
        reset = self.read(telemetry(at=920, oom=0), previous=next_sample)
        self.assertNotIn("oom", reset["conditions"])
        self.assertEqual(memory_alert(reset, alert)[0]["level"], "critical")
        stable = self.read(telemetry(at=930, oom=0), previous=reset)
        self.assertEqual(memory_alert(stable, alert)[1][0], "host_memory_pressure_cleared")
        foreign = self.read(telemetry(at=940, oom=9), previous=baseline, attempt=2, source_attempt=2)
        self.assertNotIn("oom", foreign["conditions"])

    def test_stale_and_partial_samples_cannot_clear_warning(self):
        initial = self.read(telemetry(at=800, full=9), now=800)
        alert, _ = memory_alert(initial, None)
        stale = self.read(telemetry(at=810), now=1000, previous=initial)
        self.assertFalse(stale["fresh"])
        self.assertEqual(memory_alert(stale, alert), (alert, None))
        partial = telemetry(at=990)
        partial["pressure"] = {}
        sample = self.read(partial, previous=stale)
        self.assertEqual(memory_alert(sample, alert)[0]["level"], "critical")
        fresh = self.read(telemetry(at=1000), previous=sample)
        self.assertIsNone(memory_alert(fresh, alert)[0])

    def test_malformed_missing_foreign_and_out_of_order_are_not_evidence(self):
        for value in ([], {"schema": True}, telemetry(at=1006), telemetry(at=float("nan")),
                      telemetry(at=True), {"schema": 1, "observed_at": 1000}):
            with self.subTest(value=value):
                self.assertIsNone(self.read(value))
        self.assertIsNone(self.read(telemetry(), source_attempt=2))
        self.assertIsNone(self.read(telemetry(), raw=b"{" + b" " * 65536))
        self.assertIsNone(self.read(telemetry(), raw=b"{not json}"))
        first = self.read(telemetry())
        self.assertIsNone(self.read(telemetry(at=999), previous=first))
        self.assertIsNone(self.read(telemetry(), previous=first))
        invalid = telemetry()
        invalid["memory_bytes"]["MemAvailable"] = True
        invalid["pressure"]["memory"]["full"]["avg10"] = float("inf")
        sample = self.read(invalid)
        self.assertIsNone(sample["available_ratio"])
        self.assertNotIn("host_psi_full_avg10", sample["conditions"])

    def test_member_is_rehashed_after_recovery(self):
        raw = json.dumps(telemetry()).encode()
        (self.root / TELEMETRY_MEMBER).write_bytes(raw)
        snap = {"commit": {"kind": "logs", "schema": 1, "attempt": 1,
                "members": {TELEMETRY_MEMBER: {"bytes": len(raw), "sha256": "0" * 64}}}}
        self.assertIsNone(read_host_memory(snap, self.root, 1, 1000))


class SupervisorMemoryTests(unittest.TestCase):
    setUp = fixtures.LifecycleTests.setUp
    engine = fixtures.LifecycleTests.engine
    reload = fixtures.LifecycleTests.reload
    running = fixtures.LifecycleTests.running

    def publish_sample(self, engine, value, attempt=1):
        snap = publish(self.store, self.identity, "logs",
                       {TELEMETRY_MEMBER: json.dumps(value).encode()}, attempt=attempt)
        reference = {key: snap[key] for key in ("id", "sha256", "bytes")}
        observed = {"state": "running", "attempt": attempt, "heartbeat_at": self.now,
                    "logs_commit": reference}
        engine.state["worker"] = observed
        self.provider.observe = mock.Mock(return_value=observed)
        engine.advance()
        return snap

    def transitions(self, engine):
        return [e for e in engine.state["events"] if e["event"].startswith("host_memory_pressure")]

    def test_warning_visible_before_provider_observation_and_persists_across_restart(self):
        engine = self.running()
        output = io.StringIO()
        engine.observer = Progress(self.root, output)
        snap = self.publish_sample(engine, telemetry(at=self.now, available=6, some=16, full=9))
        self.assertIn("Warning: Severe host memory pressure", output.getvalue())
        self.assertIn("high_mem", output.getvalue())
        self.assertIn("Host RAM available:", output.getvalue())
        self.assertEqual(engine.state["attempts"][0]["host_memory"]["snapshot_sha256"], snap["sha256"])
        self.assertEqual(engine.state["host_memory_alert"]["level"], "critical")
        self.assertEqual(len(self.transitions(engine)), 1)
        self.assertEqual(self.provider.releases, [])
        restarted = self.reload()
        self.now += 5
        self.publish_sample(restarted, telemetry(at=self.now, available=6, full=9))
        self.assertEqual(len(self.transitions(restarted)), 1)
        self.now += 5
        self.publish_sample(restarted, telemetry(at=self.now))
        self.assertNotIn("host_memory_alert", restarted.state)
        self.assertEqual([e["event"] for e in self.transitions(restarted)],
                         ["host_memory_pressure", "host_memory_pressure_cleared"])
        self.assertEqual(self.provider.releases, [])

    def test_warning_and_verified_log_are_durable_before_slow_lookup(self):
        engine = self.running()
        output = io.StringIO()
        engine.observer = Progress(self.root, output)
        snap = publish(self.store, self.identity, "logs",
                       {TELEMETRY_MEMBER: json.dumps(telemetry(available=4)).encode()}, attempt=1)

        def lookup(endpoint):
            state = json.loads((self.root / "state.json").read_text())
            self.assertEqual(state["logs"]["sha256"], snap["sha256"])
            self.assertEqual(state["attempts"][0]["host_memory"]["snapshot_sha256"], snap["sha256"])
            self.assertIn("Warning: Severe host memory pressure", output.getvalue())
            return endpoint

        self.provider.lookup = mock.Mock(side_effect=lookup)
        engine.advance()
        self.provider.lookup.assert_called_once()
        self.assertEqual(engine.state["phase"], "monitoring")
        self.assertNotIn("connectivity", engine.state)

    def test_new_attempt_clears_active_alert_but_retains_old_attempt_evidence(self):
        engine = self.running()
        self.publish_sample(engine, telemetry(available=4))
        self.provider.active.clear()
        engine.advance()
        engine.advance()
        self.assertEqual(engine.state["phase"], "recovering")
        engine.advance()
        self.assertNotIn("host_memory_alert", engine.state)
        self.assertEqual(engine.state["attempts"][0]["host_memory"]["attempt"], 1)
        self.assertNotIn("host_memory", engine.state["attempts"][1])
        engine.advance()
        engine.advance()
        self.now += 5
        self.publish_sample(engine, telemetry(at=self.now), attempt=2)
        self.assertNotIn("host_memory_alert", engine.state)
        self.assertEqual(engine.state["attempts"][1]["host_memory"]["attempt"], 2)


if __name__ == "__main__":
    unittest.main()
