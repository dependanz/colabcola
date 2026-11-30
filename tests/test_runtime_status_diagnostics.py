"""Issue #45 M2: runtime-status failure precedence and safe bounded cleanup."""
import io
import json
from types import SimpleNamespace
import unittest
from unittest import mock

from colabcola.lifecycle import RUNTIME_STATUS_GRACE_SECONDS
from colabcola.lifecycle_io import (
    DriveAccessUnavailable, LifecycleError, RuntimeStatusUnavailable, atomic, publish,
)
from colabcola.lifecycle_memory import TELEMETRY_MEMBER
from colabcola.lifecycle_provider import GoogleProvider
from colabcola.managed import Progress
from test_lifecycle_memory import telemetry
import test_lifecycle as fixtures


class RuntimeStatusTests(unittest.TestCase):
    setUp = fixtures.LifecycleTests.setUp
    engine = fixtures.LifecycleTests.engine
    reload = fixtures.LifecycleTests.reload
    running = fixtures.LifecycleTests.running
    final_snapshot = fixtures.LifecycleTests.final_snapshot

    def monitored(self, expires=5000):
        engine = self.running()
        engine.plan["authorization_policy"] = "renewable-v1"
        engine.state["deadline"] = 3000
        engine.state["drive_authorization"] = {"attempt": 1, "expires_at": expires}
        atomic(self.root / "plan.json", engine.plan)
        engine.save()
        return engine

    def proxy_failure(self):
        self.provider.observe = mock.Mock(side_effect=RuntimeStatusUnavailable(
            "private proxy URL must not enter the journal"))

    def publish_telemetry(self, engine, value):
        snap = publish(self.store, self.identity, "logs",
                       {TELEMETRY_MEMBER: json.dumps(value).encode()}, attempt=1)
        engine.state["worker"] = {"attempt": 1, "state": "running",
            "logs_commit": {key: snap[key] for key in ("id", "bytes", "sha256")}}
        engine.save()
        return snap

    def test_sustained_proxy_failure_with_critical_memory_preempts_lease_expiry(self):
        engine = self.monitored(expires=1241)
        snap = self.publish_telemetry(engine, telemetry(at=999, available=4, full=9))
        engine.advance()
        self.now += 1
        self.provider.active.add("unrelated")
        self.proxy_failure()
        engine.advance()
        self.assertEqual(engine.state["phase"], "monitoring")
        self.assertEqual(engine.state["attempts"][0]["runtime_status"]["first_seen_at"], 1001)
        self.assertEqual(self.provider.releases, [])
        self.now += RUNTIME_STATUS_GRACE_SECONDS - 1
        engine = self.reload()
        engine.advance()
        self.assertEqual(engine.state["phase"], "monitoring")
        self.now += 1
        engine.advance()
        self.assertEqual(engine.state["phase"], "failed")
        self.assertEqual(engine.state["reason"], "runtime_unresponsive")
        evidence = engine.state["runtime_diagnostics"]
        self.assertEqual(evidence["suspected_cause"], "host_memory_exhaustion")
        self.assertEqual(evidence["termination_cause"], "unknown")
        self.assertEqual(evidence["stop_trigger"], "authorization_margin")
        self.assertEqual(evidence["last_host_memory"]["snapshot_sha256"], snap["sha256"])
        self.assertEqual(evidence["elapsed_seconds"], RUNTIME_STATUS_GRACE_SECONDS)
        self.assertEqual(self.provider.releases, ["vm-1"])
        self.assertEqual(self.provider.active, {"unrelated"})
        self.assertEqual(len(self.provider.allocations), 1)
        self.assertNotIn("private proxy URL", json.dumps(engine.state))

    def test_unresponsive_without_telemetry_has_unknown_cause(self):
        engine = self.monitored()
        self.proxy_failure()
        engine.advance()
        self.now += RUNTIME_STATUS_GRACE_SECONDS
        engine.advance()
        self.assertEqual(engine.state["reason"], "runtime_unresponsive")
        self.assertEqual(engine.state["runtime_diagnostics"]["suspected_cause"], "unknown")
        self.assertNotIn("last_host_memory", engine.state["runtime_diagnostics"])

    def test_transient_proxy_failure_clears_after_restart_without_releasing(self):
        engine = self.monitored()
        self.proxy_failure()
        engine.advance()
        self.assertEqual(engine.state["connectivity"], "unknown")
        self.now += 10
        self.provider.observe.side_effect = None
        self.provider.observe.return_value = {"state": "running", "attempt": 1, "heartbeat_at": self.now}
        engine = self.reload()
        engine.advance()
        self.assertEqual(engine.state["phase"], "monitoring")
        self.assertNotIn("runtime_status", engine.state["attempts"][0])
        self.assertIn("last_runtime_status_episode", engine.state["attempts"][0])
        self.assertNotIn("connectivity", engine.state)
        self.assertEqual(self.provider.releases, [])
        self.assertEqual(len([e for e in engine.state["events"]
                              if e["event"] == "runtime_status_restored"]), 1)

    def test_listing_inconsistency_has_bound_but_is_not_proof_of_vm_death(self):
        engine = self.monitored()
        self.provider.lookup = mock.Mock(return_value=None)
        engine.advance()
        self.assertEqual(engine.state["attempts"][0]["runtime_status"]["signal"],
                         "assignment_listing_inconsistent")
        self.now += RUNTIME_STATUS_GRACE_SECONDS
        engine = self.reload()
        engine.advance()
        self.assertEqual(engine.state["reason"], "runtime_status_unavailable")
        self.assertEqual(engine.state["runtime_diagnostics"]["suspected_cause"], "unknown")
        self.assertEqual(len(self.provider.allocations), 1)
        self.assertEqual(self.provider.releases, ["vm-1"])

    def test_control_plane_failure_remains_unknown_until_lease_bound(self):
        engine = self.monitored(expires=1420)
        self.provider.lookup_error = True
        engine.advance()
        self.now = 1120
        engine.advance()
        self.assertEqual(engine.state["phase"], "monitoring")
        self.assertEqual(self.provider.releases, [])
        self.now = 1300
        engine.advance()
        self.assertEqual(engine.state["reason"], "runtime_status_unavailable")
        self.assertEqual(engine.state["runtime_diagnostics"]["signal"], "control_plane_unknown")

    def test_control_plane_outage_cannot_consume_new_owned_proxy_grace(self):
        engine = self.monitored()
        self.provider.lookup_error = True
        engine.advance()
        self.now += 2 * RUNTIME_STATUS_GRACE_SECONDS
        self.provider.lookup_error = False
        self.proxy_failure()
        engine.advance()
        self.assertEqual(engine.state["phase"], "monitoring")
        self.assertEqual(engine.state["attempts"][0]["runtime_status"]["bounded_since"], self.now)
        self.assertEqual(self.provider.releases, [])
        self.now += RUNTIME_STATUS_GRACE_SECONDS - 1
        engine.advance()
        self.assertEqual(engine.state["phase"], "monitoring")
        self.now += 1
        engine.advance()
        self.assertEqual(engine.state["reason"], "runtime_unresponsive")

    def test_cli_exposes_last_verified_memory_and_diagnostic_reason(self):
        engine = self.monitored()
        output = io.StringIO()
        engine.observer = Progress(self.root, output)
        self.publish_telemetry(engine, telemetry(at=999, available=4))
        engine.advance()
        self.proxy_failure()
        self.now += 1
        engine.advance()
        self.now += RUNTIME_STATUS_GRACE_SECONDS
        engine.advance()
        self.assertIn("Owned runtime status unavailable", output.getvalue())
        self.assertIn("Last verified host RAM available:", output.getvalue())
        self.assertIn("suggests memory exhaustion", output.getvalue())
        self.assertIn("cause not confirmed", output.getvalue())

    def test_single_proxy_failure_at_lease_margin_does_not_claim_unresponsiveness(self):
        engine = self.monitored(expires=1120)
        self.proxy_failure()
        engine.advance()
        self.assertEqual(engine.state["reason"], "runtime_status_unavailable")
        self.assertEqual(engine.state["runtime_diagnostics"]["observations"], 1)

    def test_responsive_runtime_keeps_genuine_lease_failure_even_when_drive_unavailable(self):
        engine = self.monitored(expires=1120)
        engine.state["drive_authorization"]["delivery"] = {"stage": "credentials", "state": "retrying"}
        self.store.list = mock.Mock(side_effect=DriveAccessUnavailable("credential secret"))
        self.provider.observe = mock.Mock(return_value={"state": "running", "attempt": 1,
                                                       "heartbeat_at": self.now})
        engine.token = mock.Mock(side_effect=AssertionError("must not fetch runtime token"))
        engine.advance()
        self.provider.observe.assert_called_once()
        engine.token.assert_not_called()
        self.assertEqual(engine.state["reason"], "drive_authorization_expiring")
        self.assertNotIn("credential secret", json.dumps(engine.state))

    def test_drive_transport_failure_does_not_mask_proxy_outage(self):
        engine = self.monitored()
        self.store.list = mock.Mock(side_effect=DriveAccessUnavailable("Drive unavailable"))
        self.proxy_failure()
        engine.advance()
        self.now += RUNTIME_STATUS_GRACE_SECONDS
        engine.advance()
        self.assertEqual(engine.state["reason"], "runtime_unresponsive")
        self.assertEqual(engine.state["runtime_diagnostics"]["drive_recovery_error"],
                         "DriveAccessUnavailable")

    def test_stale_worker_and_delivery_failure_at_margin_is_ambiguous(self):
        engine = self.monitored(expires=1120)
        engine.state["drive_authorization"]["delivery"] = {"stage": "delivery", "state": "retrying"}
        self.provider.observe = mock.Mock(return_value={"state": "running", "attempt": 1,
                                                       "heartbeat_at": self.now - 121})
        engine.advance()
        self.assertEqual(engine.state["reason"], "runtime_status_unavailable")
        self.assertEqual(engine.state["runtime_diagnostics"]["signal"],
                         "worker_heartbeat_stale_with_delivery_failure")
        self.assertEqual(engine.state["runtime_diagnostics"]["last_worker_heartbeat"], 879)

    def test_recent_verified_worker_progress_prevents_unresponsive_claim(self):
        engine = self.monitored()
        self.proxy_failure()
        engine.advance()
        self.now += RUNTIME_STATUS_GRACE_SECONDS
        snap = self.publish_telemetry(engine, telemetry(at=self.now, available=4))
        engine.advance()
        self.assertEqual(engine.state["reason"], "runtime_status_unavailable")
        evidence = engine.state["runtime_diagnostics"]
        self.assertTrue(evidence["recent_verified_worker_progress"])
        self.assertEqual(evidence["last_host_memory"]["snapshot_sha256"], snap["sha256"])

    def test_stale_receipt_does_not_hide_drive_progress_after_proxy_outage(self):
        engine = self.monitored()
        # Real worker log commits can share a checkpoint step. Catalogue creation
        # order, not random IDs, establishes their order.
        dates = {}
        original_list = self.store.list
        def ordered(kind):
            return [{**item, "createdTime": dates.get(item["id"], "")}
                    for item in original_list(kind)]
        self.store.list = ordered

        first = self.publish_telemetry(engine, telemetry(at=999, available=4))
        dates[first["id"]] = "2026-11-30T00:00:00Z"
        cached = dict(engine.state["worker"])
        self.provider.observe = mock.Mock(return_value=cached)
        engine.advance()
        self.now = 1001
        self.proxy_failure()
        engine.advance()
        self.assertTrue(engine.state["attempts"][0]["progress_catalog_pending"])
        self.now = 1060
        fresh = publish(self.store, self.identity, "logs",
                        {TELEMETRY_MEMBER: json.dumps(telemetry(at=1060)).encode()}, attempt=1)
        dates[fresh["id"]] = "2026-11-30T00:01:00Z"
        # The actual worker is publishing, but its cached status reference never
        # changes and no test directly edits the controller's worker state.
        engine = self.reload()
        engine.advance()
        self.assertEqual(engine.state["worker"]["logs_commit"]["sha256"], first["sha256"])
        self.assertEqual(engine.state["logs"]["sha256"], fresh["sha256"])
        self.assertEqual(engine.state["attempts"][0]["host_memory"]["observed_at"], 1060)
        self.assertNotIn("host_memory_alert", engine.state)
        self.now = 1121
        engine.advance()
        self.assertEqual(engine.state["reason"], "runtime_status_unavailable")
        self.assertTrue(engine.state["runtime_diagnostics"]["recent_verified_worker_progress"])
        self.assertEqual(engine.state["runtime_diagnostics"]["suspected_cause"], "unknown")
        self.assertEqual(engine.state["runtime_diagnostics"]["last_host_memory"]["snapshot_sha256"], fresh["sha256"])

    def test_catalogue_mode_survives_stale_reconnection_and_listing_lag(self):
        engine = self.monitored()
        first = self.publish_telemetry(engine, telemetry(at=999))
        cached = dict(engine.state["worker"])
        self.provider.observe = mock.Mock(return_value=cached)
        engine.advance()
        self.now = 1001
        self.proxy_failure()
        engine.advance()
        self.now = 1010
        fresh = publish(self.store, self.identity, "logs",
                        {TELEMETRY_MEMBER: json.dumps(telemetry(at=1010)).encode()},
                        step=1, attempt=1)
        engine.advance()
        self.assertEqual(engine.state["logs"]["sha256"], fresh["sha256"])
        original_list = self.store.list
        def lagging(kind):
            return [v for v in original_list(kind) if v["id"] != fresh["id"]]
        self.provider.observe.side_effect = None
        self.provider.observe.return_value = cached
        self.store.list = lagging
        engine = self.reload()
        engine.advance()
        self.assertNotIn("runtime_status", engine.state["attempts"][0])
        self.assertTrue(engine.state["attempts"][0]["progress_catalog_pending"])
        self.assertEqual(engine.state["logs"]["sha256"], fresh["sha256"])
        engine.advance()
        self.assertEqual(engine.state["logs"]["sha256"], fresh["sha256"])
        self.assertEqual(engine.state["attempts"][0]["host_memory"]["observed_at"], 1010)
        self.store.list = original_list
        self.provider.observe.return_value = {**cached, "logs_commit":
            {k: fresh[k] for k in ("id", "sha256", "bytes")}}
        engine.advance()
        self.assertNotIn("progress_catalog_pending", engine.state["attempts"][0])
        self.assertEqual(engine.state["logs"]["sha256"], fresh["sha256"])
        self.assertEqual(self.provider.releases, [])

    def test_equal_step_missing_prior_head_can_advance_by_verified_telemetry(self):
        engine = self.monitored()
        first = self.publish_telemetry(engine, telemetry(at=999))
        cached = dict(engine.state["worker"])
        self.provider.observe = mock.Mock(return_value=cached)
        engine.advance()
        self.now = 1001
        self.proxy_failure()
        engine.advance()
        self.now = 1010
        fresh = publish(self.store, self.identity, "logs",
                        {TELEMETRY_MEMBER: json.dumps(telemetry(at=1010)).encode()}, attempt=1)
        original_list = self.store.list
        self.store.list = lambda kind: [v for v in original_list(kind) if v["id"] != first["id"]]
        engine.advance()
        self.assertEqual(engine.state["logs"]["sha256"], fresh["sha256"])
        self.assertEqual(engine.state["attempts"][0]["host_memory"]["observed_at"], 1010)
        self.assertEqual(self.provider.releases, [])

    def test_verified_final_precedes_expiring_authorization(self):
        engine = self.monitored(expires=1120)
        snap = self.final_snapshot(1, 0)
        self.proxy_failure()
        engine.advance()
        self.provider.observe.assert_not_called()
        self.assertEqual(engine.state["phase"], "completed")
        self.assertEqual(engine.state["final"]["sha256"], snap["sha256"])

    def test_final_published_during_last_status_probe_is_honored(self):
        engine = self.monitored()
        self.proxy_failure()
        engine.advance()
        self.now += RUNTIME_STATUS_GRACE_SECONDS

        def final_then_timeout(*args):
            self.final_snapshot(1, 0)
            raise RuntimeStatusUnavailable("proxy unavailable")
        self.provider.observe.side_effect = final_then_timeout
        engine.advance()
        self.assertEqual(engine.state["phase"], "completed")
        self.assertEqual(engine.state["reason"], "success")
        self.assertNotIn("runtime_diagnostics", engine.state)

    def test_release_reconciliation_failure_preserves_cleanup_intent_across_restart(self):
        engine = self.monitored()
        self.proxy_failure()
        engine.advance()
        self.now += RUNTIME_STATUS_GRACE_SECONDS
        original = self.provider.release
        self.provider.release = mock.Mock(return_value=None)
        engine.advance()
        self.assertEqual(engine.state["phase"], "cleanup")
        self.assertEqual(engine.state["reason"], "runtime_unresponsive")
        self.assertFalse(engine.state["attempts"][0].get("released"))
        self.assertEqual(len(self.provider.allocations), 1)
        self.provider.release = original
        engine = self.reload()
        engine.advance()
        self.assertEqual(engine.state["phase"], "failed")
        self.assertTrue(engine.state["attempts"][0]["released"])
        self.assertEqual(len(self.provider.allocations), 1)

    def test_confirmed_absence_retains_normal_checkpoint_retry(self):
        engine = self.monitored()
        checkpoint = publish(self.store, self.identity, "checkpoint",
                             {"state.pt": b"checkpoint"}, step=3)
        self.provider.active.clear()
        engine.advance()
        engine.advance()
        self.assertEqual(engine.state["phase"], "recovering")
        self.assertEqual(engine.state["last_failure"]["cause"], "runtime_lost")
        engine.advance()
        self.assertEqual(engine.state["phase"], "allocating")
        self.assertEqual(engine.state["attempts"][1]["resume"], checkpoint)
        self.assertNotIn("runtime_status", engine.state["attempts"][1])

    def test_invalid_identity_is_not_proxy_failure(self):
        engine = self.monitored()
        self.provider.observe = mock.Mock(return_value={"state": "running", "attempt": 2})
        engine.advance()
        self.now += RUNTIME_STATUS_GRACE_SECONDS
        engine.advance()
        self.assertEqual(engine.state["phase"], "monitoring")
        self.assertEqual(engine.state["attempts"][0]["runtime_status"]["signal"], "status_evidence_invalid")
        self.assertEqual(self.provider.releases, [])


class ProviderRuntimeStatusTests(unittest.TestCase):
    def test_proxy_transport_is_typed_and_http_access_is_distinct(self):
        import requests
        provider = GoogleProvider.__new__(GoogleProvider)
        session = SimpleNamespace(url="https://example.invalid", token="private")
        with mock.patch("requests.request", side_effect=requests.exceptions.ReadTimeout("secret")):
            with self.assertRaises(RuntimeStatusUnavailable) as result:
                provider._contents(session, "GET", "status.json")
            self.assertEqual(result.exception.signal, "runtime_proxy_unavailable")
            self.assertNotIn("secret", str(result.exception))
        for code, signal in ((503, "runtime_proxy_unavailable"), (403, "runtime_access_unavailable")):
            with self.subTest(code=code), mock.patch("requests.request", return_value=SimpleNamespace(status_code=code)):
                with self.assertRaises(RuntimeStatusUnavailable) as result:
                    provider._contents(session, "GET", "status.json")
                self.assertEqual(result.exception.signal, signal)
        with mock.patch("requests.request", return_value=SimpleNamespace(status_code=404)):
            with self.assertRaises(FileNotFoundError):
                provider._contents(session, "GET", "status.json")


if __name__ == "__main__":
    unittest.main()
