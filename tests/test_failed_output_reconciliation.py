"""M2: version-aware failed-output reporting and final-receipt recovery."""
from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
import unittest
from unittest import mock
import uuid
import zipfile

from colabcola.failed_output_diagnostics import (
    SCOPE, STATUSES, failed_output_recovery, validate_inventory,
)
from colabcola.lifecycle import recover_terminal_final, verify_final
from colabcola.lifecycle_io import (
    LifecycleError, atomic, digest, encoded, publish, publish_files, recover,
)
from colabcola.managed import Progress, _report_result
import test_lifecycle as fixtures


GROUP = {"marker": "outputs/stage*/done.json", "files": ["*.bin"],
         "ready_when": {"state": "complete"}}
RULES = [{"pattern": "outputs/**", "maximum_bytes": 1024 * 1024}]
LEGACY = object()


def reference(snapshot):
    return {key: snapshot[key] for key in ("id", "bytes", "sha256")}


def observed(path, body, *, hashed=True):
    return {"path": path, "size": len(body), "sha256": digest(body) if hashed else None,
            "hash_status": "verified" if hashed else "budget"}


def inventory(*rows, state="complete", limitations=()):
    rows = sorted(rows, key=lambda row: row["path"])
    return {"schema": 1, "scope": SCOPE, "state": state, "files": rows,
            "file_count": len(rows), "bytes": sum(row["size"] for row in rows),
            "hashed_files": sum(row["sha256"] is not None for row in rows),
            "limitations": list(limitations)}


class InventoryValidationTests(unittest.TestCase):
    def test_valid_recursive_declared_inventory_and_partial_metadata(self):
        value = inventory(observed("outputs/a.txt", b"a"),
                          observed("outputs/deep/b.txt", b"bb", hashed=False),
                          state="partial", limitations=["entry_limit"])
        rules = [{"pattern": "outputs/**/*.txt", "maximum_bytes": 100}]
        valid = validate_inventory(value, rules)
        self.assertEqual(valid["file_count"], 2)
        self.assertEqual(valid["bytes"], 3)
        self.assertEqual(valid["hashed_files"], 1)
        self.assertEqual(valid["state"], "partial")

    def test_untrusted_inventory_contract_rejects_invalid_counts_paths_and_hashes(self):
        base = inventory(observed("outputs/a.bin", b"a"))
        variants = [
            {**base, "schema": True},
            {**base, "scope": "all_files"},
            {**base, "file_count": True},
            {**base, "bytes": 2},
            {**base, "hashed_files": 0},
            {**base, "state": "unavailable"},
            {**base, "state": "partial"},
            {**base, "limitations": ["arbitrary private error"]},
            {**base, "files": [base["files"][0], base["files"][0]], "file_count": 2,
             "bytes": 2, "hashed_files": 2},
        ]
        for path in ("../outside", "/absolute", "outputs/../secret", "outputs/bad\nname",
                     "outputs\\bad", "outputs/.hidden", "undeclared.bin"):
            variants.append(inventory(observed(path, b"a")))
        for change in ({"size": True}, {"size": -1}, {"sha256": "bad"},
                       {"hash_status": "verified", "sha256": None},
                       {"hash_status": "budget"}, {"hash_status": "private text"}):
            invalid = copy.deepcopy(base)
            invalid["files"][0].update(change)
            variants.append(invalid)
        for value in variants:
            with self.subTest(value=value):
                self.assertIsNone(validate_inventory(value, RULES))

    def test_recursive_pattern_does_not_match_file_as_directory_prefix(self):
        value = inventory(observed("outputs/regular", b"x"))
        self.assertIsNone(validate_inventory(value, [{"pattern": "outputs/regular/**"}]))
        self.assertIsNotNone(validate_inventory(value, [{"pattern": "outputs/**"}]))

    def test_unknown_inventory_is_not_an_exact_zero(self):
        unavailable = inventory(state="unavailable", limitations=["finalization_budget"])
        self.assertIsNotNone(validate_inventory(unavailable, RULES))
        self.assertEqual(validate_inventory(inventory(), RULES)["file_count"], 0)


class ReconciliationTests(unittest.TestCase):
    setUp = fixtures.LifecycleTests.setUp
    engine = fixtures.LifecycleTests.engine
    reload = fixtures.LifecycleTests.reload
    running = fixtures.LifecycleTests.running

    def monitored(self, *, groups=True):
        engine = self.running()
        engine.plan.update(parent="fixture", token_command=["must-not-run"],
                           artifact_output_rules=RULES)
        if groups:
            engine.plan["artifact_groups"] = [GROUP]
        atomic(self.root / "plan.json", engine.plan)
        return engine

    def completed(self, bodies, *, attempt=1, step=1, local=False):
        folder = self.root / ("sources-" + uuid.uuid4().hex)
        paths = {}
        for name, body in bodies.items():
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
            paths[name] = path
        snapshot = publish_files(self.store, self.identity, "artifacts", paths,
                                 attempt=attempt, step=step)
        if local:
            snapshot["local_directory"] = str(recover(
                self.store, snapshot, self.root / "artifacts" / snapshot["sha256"]))
        return snapshot

    def final(self, evidence, *, receipt=LEGACY, attempt=1, local=False):
        result = {"job_id": self.identity["job_id"], "terminal_state": "job_failed",
                  "outputs": []}
        if evidence is not None:
            result["discarded_outputs"] = evidence
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("result.json", encoded(result))
        attempt_evidence = {"attempt": attempt, "restored_step": 0, "checkpoint_step": 0}
        if receipt is not LEGACY:
            attempt_evidence["completed_artifacts_commit"] = receipt
        snapshot = publish(self.store, self.identity, "final",
                           {"result.json": encoded(result), "artifacts.zip": buffer.getvalue(),
                            "attempt.json": encoded(attempt_evidence)}, attempt=attempt)
        if local:
            snapshot["local_directory"] = str(recover(
                self.store, snapshot, self.root / "artifacts" / snapshot["sha256"]))
        return snapshot

    def report(self, state, plan, *, existing=False):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out):
            code = _report_result(state, plan, self.root, Progress(self.root, err), existing=existing)
        self.assertEqual(code, 3, err.getvalue())
        result = json.loads(out.getvalue())
        self.assertFalse(result["run_success"])
        return result, err.getvalue()

    def test_first_allocation_timeout_skips_workload_recovery_advice(self):
        detail = "Colab allocation POST HTTP 503 Service Unavailable (outcome=2)"
        state = {"phase": "failed", "reason": "allocation_timeout",
                 "attempts": [{"number": 1, "allocation_error": detail}]}
        result, console = self.report(state, self.identity)
        self.assertEqual(result["last_allocation_error"], detail)
        self.assertIn("allocation timed out before workload startup", console)
        self.assertNotIn("Hint:", console)
        self.assertNotIn("artifact recovery is incomplete", console)

    def reopen(self):
        with mock.patch("colabcola.lifecycle_provider.provider_for_plan",
                        side_effect=AssertionError("terminal recovery must not create a provider")), \
             mock.patch.object(self.store, "put", side_effect=AssertionError("terminal recovery must not upload")):
            return recover_terminal_final(self.root, store=self.store)

    def test_exact_final_receipt_recovers_unlisted_new_head_after_release(self):
        engine = self.monitored()
        older = self.completed({"outputs/same.bin": b"same"}, local=True)
        newer = self.completed({"outputs/same.bin": b"same", "outputs/version.bin": b"old!",
                                "outputs/metadata.bin": b"data"}, step=2)
        engine.save(artifacts=older)
        final = self.final(inventory(
            observed("outputs/same.bin", b"same"),
            observed("outputs/version.bin", b"new!"),
            observed("outputs/metadata.bin", b"data", hashed=False),
            observed("outputs/missing.bin", b"missing")), receipt=reference(newer))
        real_list = self.store.list

        def list_hidden(kind):
            return [] if kind == "artifacts" else real_list(kind)

        with mock.patch.object(self.store, "list", side_effect=list_hidden):
            engine.advance()
            self.assertEqual(engine.state["phase"], "failed")
            self.assertEqual(engine.state["reason"], "job_failed")
            self.assertEqual(engine.state["final"]["sha256"], final["sha256"])
            self.assertEqual(engine.state["artifacts"]["sha256"], older["sha256"])
            self.assertEqual(engine.state["completed_output_reconciliation"]["state"], "pending")
            self.assertEqual(self.provider.releases, ["vm-1"])
            self.assertEqual(len(self.provider.allocations), 1)
            before, _ = self.report(engine.state, engine.plan)
            self.assertEqual(before["output_recovery"]["by_status"]["unknown"]["files"], 3)
            recovered = self.reopen()
            again = self.reopen()
        self.assertEqual(recovered, again)
        self.assertEqual(recovered["artifacts"]["sha256"], newer["sha256"])
        self.assertEqual(recovered["completed_output_reconciliation"]["state"], "verified")
        self.assertEqual(recovered["phase"], "failed")
        self.assertEqual(recovered["reason"], "job_failed")
        self.assertEqual(recovered["deadline"], engine.state["deadline"])
        self.assertEqual(recovered["attempts"], engine.state["attempts"])
        summary, messages = self.report(recovered, engine.plan, existing=True)
        report = summary["output_recovery"]
        self.assertEqual(report["inventory_state"], "complete")
        self.assertEqual(report["completed_output_evidence"], "verified")
        self.assertEqual(report["observed"], {"files": 4, "bytes": 19})
        self.assertEqual(report["by_status"], {
            "recovered": {"files": 1, "bytes": 4},
            "not_recovered": {"files": 2, "bytes": 11},
            "version_uncertain": {"files": 1, "bytes": 4},
            "unknown": {"files": 0, "bytes": 0}})
        files = {row["path"]: row for row in report["files"]}
        self.assertEqual(files["outputs/version.bin"]["reason"], "different_completed_version")
        self.assertEqual(files["outputs/version.bin"]["completed_version"]["sha256"], digest(b"old!"))
        self.assertEqual(files["outputs/metadata.bin"]["reason"], "observed_content_not_hashed")
        self.assertIn("Not recovered as completed outputs: 2 files (11 bytes observed)", messages)
        self.assertIn("outputs/missing.bin", messages)
        self.assertIn("[[outputs.completed]]", messages)
        names = [event["event"] for event in recovered["events"]]
        self.assertLess(names.index("owned_runtime_released"), names.index("late_completed_artifacts_verified"))
        self.assertEqual(names.count("late_completed_artifacts_verified"), 1)

    def test_transient_exact_recovery_failure_keeps_final_and_retry_marker(self):
        engine = self.monitored()
        protected = self.completed({"outputs/stage1.bin": b"saved"})
        self.final(inventory(observed("outputs/stage1.bin", b"saved")),
                   receipt=reference(protected))
        engine.advance()
        self.assertEqual(engine.state["phase"], "failed")
        real_get = self.store.get

        def failed_get(ref):
            if ref["id"] == protected["id"]:
                raise LifecycleError("private transport detail")
            return real_get(ref)

        with mock.patch.object(self.store, "get", side_effect=failed_get):
            failed = self.reopen()
            repeated = self.reopen()
        self.assertEqual(failed, repeated)
        self.assertEqual(failed["phase"], "failed")
        self.assertIn("final", failed)
        self.assertNotIn("artifacts", failed)
        self.assertEqual(failed["completed_output_reconciliation"]["state"], "pending")
        self.assertNotIn("private transport detail", json.dumps(failed))
        summary, _ = self.report(failed, engine.plan)
        self.assertEqual(summary["output_recovery"]["by_status"]["unknown"]["files"], 1)
        self.assertEqual(summary["final_artifacts_status"], "verified")
        recovered = self.reopen()
        self.assertEqual(recovered["completed_output_reconciliation"]["state"], "verified")
        summary, _ = self.report(recovered, engine.plan)
        self.assertEqual(summary["output_recovery"]["by_status"]["recovered"]["files"], 1)
        self.assertEqual(self.provider.releases, ["vm-1"])

    def test_terminal_receipt_cannot_replace_verified_head_with_non_cumulative_copy(self):
        engine = self.monitored()
        original = self.completed({"outputs/a.bin": b"a", "outputs/b.bin": b"b"}, step=2, local=True)
        contradictory = self.completed({"outputs/a.bin": b"changed"}, step=3)
        engine.save(artifacts=original)
        self.final(inventory(observed("outputs/a.bin", b"a"), observed("outputs/b.bin", b"b")),
                   receipt=reference(contradictory))
        engine.advance()
        state = self.reopen()
        self.assertEqual(state["artifacts"]["sha256"], original["sha256"])
        self.assertEqual(state["completed_output_reconciliation"]["state"], "pending")
        self.assertEqual(state["phase"], "failed")
        self.assertEqual(state["reason"], "job_failed")
        summary, _ = self.report(state, engine.plan)
        self.assertEqual(summary["output_recovery"]["by_status"]["recovered"]["files"], 2)

    def test_explicit_null_terminal_receipt_confirms_no_completed_copy(self):
        engine = self.monitored()
        self.final(inventory(observed("outputs/a.bin", b"abc")), receipt=None)
        engine.advance()
        self.assertEqual(engine.state["completed_output_reconciliation"]["state"], "none")
        summary, _ = self.report(engine.state, engine.plan)
        report = summary["output_recovery"]
        self.assertEqual(report["completed_output_evidence"], "none")
        self.assertEqual(report["by_status"]["not_recovered"], {"files": 1, "bytes": 3})

    def test_legacy_catalogue_recovery_is_not_authoritative_absence(self):
        engine = self.monitored()
        protected = self.completed({"outputs/a.bin": b"a"})
        self.final(inventory(observed("outputs/a.bin", b"a"), observed("outputs/b.bin", b"bb")))
        engine.advance()
        state = self.reopen()
        self.assertEqual(state["artifacts"]["sha256"], protected["sha256"])
        self.assertEqual(state["completed_output_reconciliation"]["state"], "unconfirmed")
        summary, _ = self.report(state, engine.plan)
        report = summary["output_recovery"]
        self.assertEqual(report["completed_output_evidence"], "unconfirmed")
        self.assertEqual(report["by_status"]["recovered"]["files"], 1)
        self.assertEqual(report["by_status"]["unknown"]["files"], 1)
        self.assertEqual(report["by_status"]["not_recovered"]["files"], 0)

    def test_earlier_attempt_snapshot_cannot_prove_current_attempt_recovery(self):
        engine = self.monitored()
        older = self.completed({"outputs/a.bin": b"a"}, attempt=1, local=True)
        final = self.final(inventory(observed("outputs/a.bin", b"a")),
                           attempt=2, receipt=None, local=True)
        state = {"phase": "failed", "attempts": [{"number": 1}, {"number": 2}],
                 "artifacts": older, "final": final}
        result = verify_final(final["local_directory"], engine.plan["job_id"])
        report = failed_output_recovery(state, engine.plan, result, completed_verified=True)
        self.assertEqual(report["other_attempt_completed_snapshot"], 1)
        self.assertEqual(report["attempt"], 2)
        self.assertEqual(report["by_status"]["recovered"]["files"], 0)
        self.assertEqual(report["by_status"]["not_recovered"]["files"], 1)

    def test_missing_final_and_missing_legacy_inventory_have_unknown_counts(self):
        engine = self.monitored(groups=False)
        engine.finish("failed", "runtime_lost")
        summary, messages = self.report(engine.state, engine.plan)
        self.assertIsNone(summary["output_recovery"]["observed"])
        self.assertIsNone(summary["output_recovery"]["by_status"])
        self.assertEqual(summary["output_recovery"]["inventory_reason"], "final_missing")
        self.assertIn("Excluded outputs: unknown", messages)
        self.final(None)
        state = self.reopen()
        summary, _ = self.report(state, engine.plan)
        self.assertEqual(summary["output_recovery"]["inventory_reason"], "inventory_not_recorded")
        self.assertIsNone(summary["output_recovery"]["observed"])

    def test_partial_inventory_reports_only_observed_lower_bound_and_hint(self):
        engine = self.monitored(groups=False)
        self.final(inventory(observed("outputs/a.bin", b"abc"), state="partial",
                             limitations=["entry_limit"]))
        engine.advance()
        summary, messages = self.report(engine.state, engine.plan)
        report = summary["output_recovery"]
        self.assertEqual(report["inventory_state"], "partial")
        self.assertEqual(report["observed"], {"files": 1, "bytes": 3})
        self.assertEqual(report["by_status"]["not_recovered"], {"files": 1, "bytes": 3})
        self.assertIn("at least 1 declared files", messages)
        self.assertIn("[[outputs.completed]]", messages)

    def test_empty_partial_inventory_displays_unknown_with_specific_boundary_reason(self):
        engine = self.monitored(groups=False)
        self.final(inventory(state="partial", limitations=["unsafe_entry", "mount_boundary"]))
        engine.advance()
        summary, messages = self.report(engine.state, engine.plan)
        report = summary["output_recovery"]
        self.assertEqual(report["inventory_state"], "partial")
        self.assertEqual(report["observed"], {"files": 0, "bytes": 0})
        self.assertEqual(report["inventory_limitations"], ["mount_boundary", "unsafe_entry"])
        self.assertIn("Excluded outputs: unknown; partial inventory", messages)
        self.assertIn("inventory limitations: mount_boundary, unsafe_entry", messages)
        self.assertNotIn("Not recovered as completed outputs: 0 files", messages)

    def test_unavailable_runtime_inventory_is_not_zero_discarded_outputs(self):
        engine = self.monitored(groups=False)
        self.final(inventory(state="unavailable", limitations=["finalization_budget"]))
        engine.advance()
        summary, _ = self.report(engine.state, engine.plan)
        report = summary["output_recovery"]
        self.assertEqual(report["inventory_reason"], "runtime_inventory_unavailable")
        self.assertEqual(report["inventory_limitations"], ["finalization_budget"])
        self.assertIsNone(report["observed"])
        self.assertIsNone(report["by_status"])

    def test_invalid_inventory_does_not_replace_primary_failure(self):
        engine = self.monitored(groups=False)
        bad = inventory(observed("outputs/a.bin", b"abc"))
        bad["bytes"] = 123
        self.final(bad)
        engine.advance()
        summary, _ = self.report(engine.state, engine.plan)
        self.assertEqual(summary["state"], "failed")
        self.assertEqual(summary["reason"], "job_failed")
        self.assertEqual(summary["output_recovery"]["inventory_state"], "invalid")
        self.assertIsNone(summary["output_recovery"]["observed"])

    def test_locally_replaced_result_and_zip_cannot_forge_inventory(self):
        engine = self.monitored(groups=False)
        self.final(inventory(observed("outputs/a.bin", b"a")))
        engine.advance()
        root = Path(engine.state["final"]["local_directory"])
        result = verify_final(root, engine.plan["job_id"])
        result["discarded_outputs"] = inventory(observed("outputs/b.bin", b"forged"))
        atomic(root / "result.json", result)
        with zipfile.ZipFile(root / "artifacts.zip", "w") as archive:
            archive.writestr("result.json", encoded(result))
        self.assertEqual(verify_final(root, engine.plan["job_id"]), result)
        summary, _ = self.report(engine.state, engine.plan)
        report = summary["output_recovery"]
        self.assertEqual(report["inventory_reason"], "inventory_source_unverified")
        self.assertIsNone(report["observed"])
        self.assertEqual(report["files"], [])

    def test_empty_complete_inventory_reports_exact_observed_zero(self):
        engine = self.monitored(groups=False)
        self.final(inventory())
        engine.advance()
        summary, _ = self.report(engine.state, engine.plan)
        report = summary["output_recovery"]
        self.assertEqual(report["inventory_state"], "complete")
        self.assertEqual(report["observed"], {"files": 0, "bytes": 0})
        self.assertTrue(all(report["by_status"][status] == {"files": 0, "bytes": 0}
                            for status in STATUSES))


if __name__ == "__main__":
    unittest.main()
