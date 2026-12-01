"""One real CPU Colab run with an intentional failed second command.

The managed CLI must exit 3. This acceptance wrapper succeeds only if the
actual CLI summary, verified final and completed snapshots, and journal agree.
--verify-only rechecks retained local evidence without any CLI invocation.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import time
import zipfile

from colabcola.cli import main as cli_main
from colabcola.lifecycle import verify_final
from colabcola.lifecycle_io import atomic, digest, encoded, read_regular
from colabcola.managed import _verify_completed_outputs

RECIPE = Path(__file__).resolve().with_name("pipeline.colaml")
PROTECTED = {
    "outputs/stage1/complete.json": b'{"state":"complete"}\n',
    "outputs/stage1/features.bin": b"complete features\n",
}
UNPROTECTED = {"outputs/stage2/partial.bin": b"unfinished stage two\n"}
EXPECTED = {**PROTECTED, **UNPROTECTED}
GROUP = {"marker": "outputs/stage1/complete.json", "files": ["features.bin"],
         "ready_when": {"state": "complete"}}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def snapshot_root(snapshot, plan, journal, kind):
    commit = snapshot["commit"]
    require(commit["kind"] == kind and commit["schema"] == 2 and
            commit["attempt"] == 1 and all(commit[k] == plan[k] for k in ("run_id", "job_id")),
            "snapshot identity differs")
    raw = encoded(commit)
    require(digest(raw) == snapshot["sha256"] and len(raw) == snapshot["bytes"],
            "snapshot commit digest differs")
    root = Path(snapshot["local_directory"])
    require(root == journal / "artifacts" / snapshot["sha256"], "unexpected recovered directory")
    _verify_completed_outputs(snapshot, plan["job_id"])
    return root


def verify(workspace, journal, plan, state, cli):
    events = state.get("events", [])
    names = [row["event"] for row in events]
    attempts = state.get("attempts", [])
    attempt = attempts[0] if len(attempts) == 1 else {}
    summary = cli.get("summary") or {}
    checks, errors, saved = {}, {}, {}

    def check(name, action):
        try:
            checks[name] = bool(action())
        except Exception as exc:
            checks[name] = False
            errors[name] = type(exc).__name__

    def admission():
        ref = state["preflight"]
        report = load(ref["path"])
        standalone_ref = load(workspace / "m4-launch-intent.json")["standalone_preflight"]
        standalone = load(standalone_ref["path"])
        common = [item["name"] for item in report["checks"]]
        separate = [item["name"] for item in standalone["checks"]]
        return (standalone_ref["state"] == standalone["state"] == "passed"
                and digest(encoded(standalone)) == standalone_ref["sha256"]
                and all(standalone[key] == report[key] for key in ("job_id", "run_id", "plan_sha256",
                                                                  "controller_version", "platform", "hardware_policy"))
                and standalone["allocation_performed"] is False and standalone["upload_performed"] is False
                and all(item["state"] == "passed" for item in standalone["checks"])
                and separate == common + ["client_cleanup"]
                and ref["state"] == report["state"] == "passed"
                and digest(encoded(report)) == ref["sha256"]
                and report["job_id"] == plan["job_id"] and report["run_id"] == plan["run_id"]
                and report["plan_sha256"] == digest(encoded(plan))
                and all(item["state"] == "passed" for item in report["checks"])
                and report["allocation_performed"] is False)
    check("verified_preflight_admission", admission)

    def cli_failure():
        receipt = load(workspace / "cli-exit.json")
        return (cli.get("run_id") == plan["run_id"] and cli.get("plan_sha256") == digest(encoded(plan))
                and cli.get("cli_exit") == receipt["exit_code"] == 3
                and receipt["phase"] == state["phase"] == summary["state"] == "failed"
                and receipt["attempts"] == 1 and receipt["approval_sha256"] == digest(encoded(plan))
                and receipt["job_id"] == summary["job_id"] == plan["job_id"]
                and summary["reason"] == state["reason"] == "job_failed"
                and summary["run_success"] is False and summary["viewing_existing_run"] is False
                and summary["final_artifacts_status"] == summary["completed_outputs_status"] == "verified"
                and summary["final_terminal_state"] == "job_failed")
    check("expected_public_cli_failure_and_receipt", cli_failure)

    hardware = state.get("hardware", {})
    check("actual_cpu_hardware_verified", lambda:
          hardware.get("state") == "passed" and hardware.get("requested_gpu") == "NONE"
          and hardware.get("gpus") == [] and hardware.get("attempt") == 1
          and hardware.get("job_id") == plan["job_id"] and hardware.get("run_id") == plan["run_id"]
          and hardware.get("allocation_id") == attempt.get("allocation_id"))

    check("one_owned_allocation_and_release", lambda:
          len(attempts) == 1 and attempt.get("number") == 1 and attempt.get("released") is True
          and names.count("runtime_allocated") == names.count("owned_runtime_released") == 1
          and names.count("allocation_intent") == 1)

    check("journal_projection_matches", lambda:
          [json.loads(row) for row in (journal / "events.ndjson").read_text().splitlines()] == events)

    def final_bundle():
        final = snapshot_root(state["final"], plan, journal, "final")
        result = verify_final(final, plan["job_id"])
        saved.update(final=final, result=result)
        with zipfile.ZipFile(final / "artifacts.zip") as archive:
            return (archive.namelist() == ["result.json"]
                    and json.loads(archive.read("result.json")) == result
                    and result["terminal_state"] == "job_failed"
                    and result["failure"]["stage"] == "execution"
                    and result["process_exit_code"] == 7 and result["outputs"] == []
                    and str(final) == summary["result_directory"])
    check("failed_diagnostic_archive_verified_no_unprotected_bytes", final_bundle)

    def completed_bundle():
        root = snapshot_root(state["artifacts"], plan, journal, "artifacts")
        saved["completed"] = root
        return (set(state["artifacts"]["commit"]["members"]) == set(PROTECTED)
                and all(read_regular(root, path, 1048576) == body for path, body in PROTECTED.items())
                and all(not (root / path).exists() for path in UNPROTECTED)
                and str(root) == summary["completed_artifact_directory"])
    check("completed_stage_and_marker_content_verified", completed_bundle)

    def terminal_receipt():
        receipt = load(saved["final"] / "attempt.json")
        head = state["artifacts"]
        reconciliation = state["completed_output_reconciliation"]
        return (receipt["attempt"] == 1 and receipt["completed_artifacts_commit"] ==
                {key: head[key] for key in ("id", "sha256", "bytes")}
                and reconciliation["attempt"] == 1 and reconciliation["state"] == "verified"
                and reconciliation["final_sha256"] == state["final"]["sha256"])
    check("final_bound_exact_completed_receipt_verified", terminal_receipt)

    def logs():
        result = saved["result"]
        raw = read_regular(saved["final"], "runtime/stdout.log", 8 * 1024 * 1024)
        stdout = result["stdout"]
        text = raw.decode("utf-8")
        markers = ("M4_STAGE1_COMPLETE", "command 1/3 exited 0", "M4_STAGE2_PARTIAL",
                   "M4_STAGE2_INTENTIONAL_EXIT_7", "command 2/3 exited 7")
        return (stdout["captured"] is True and stdout["truncated"] is False
                and stdout["bytes"] == len(raw) and stdout["sha256"] == digest(raw)
                and all(text.count(marker) == 1 for marker in markers)
                and [text.index(marker) for marker in markers] == sorted(text.index(marker) for marker in markers)
                and "command 3/3 starting" not in text and "M4_UNEXPECTED_STAGE3" not in text
                and result.get("execution", {}).get("timeout_fired") is False)
    check("real_stage_order_nonzero_exit_and_stage3_not_run", logs)

    def filesystem():
        text = read_regular(saved["final"], "runtime/stdout.log", 8 * 1024 * 1024).decode("utf-8")
        lines = [line.removeprefix("M4_FILESYSTEM ") for line in text.splitlines()
                 if line.startswith("M4_FILESYSTEM ")]
        if len(lines) != 1:
            return False
        evidence = json.loads(lines[0])
        saved["filesystem"] = evidence
        directories = {".", "outputs", "outputs/stage1", "outputs/stage2"}
        if set(evidence) != directories | set(EXPECTED):
            return False
        mount = evidence["."]["mount_id"]
        return (type(mount) is int and mount > 0
                and all(row.get("mount_id") == mount and row.get("symlink") is False
                        and row.get("descriptor_identity_matches") is True
                        and row.get("directory") is (path in directories)
                        and row.get("regular") is (path in EXPECTED)
                        for path, row in evidence.items()))
    check("actual_filesystem_mount_and_descriptor_evidence", filesystem)

    def inventory():
        value = saved["result"]["discarded_outputs"]
        expected_rows = [{"path": path, "size": len(body), "sha256": digest(body),
                          "hash_status": "verified"} for path, body in sorted(EXPECTED.items())]
        saved["inventory"] = value
        return (value == {"schema": 1, "scope": "declared_files_excluded_from_final_archive",
                           "state": "complete", "file_count": len(EXPECTED),
                           "bytes": sum(map(len, EXPECTED.values())), "hashed_files": len(EXPECTED),
                           "files": expected_rows, "limitations": []})
    check("runtime_inventory_exact_unique_paths_sizes_and_hashes", inventory)

    def classification():
        report = summary["output_recovery"]
        expected_counts = {"recovered": {"files": len(PROTECTED), "bytes": sum(map(len, PROTECTED.values()))},
                           "not_recovered": {"files": len(UNPROTECTED), "bytes": sum(map(len, UNPROTECTED.values()))},
                           "version_uncertain": {"files": 0, "bytes": 0}, "unknown": {"files": 0, "bytes": 0}}
        rows = {row["path"]: row for row in report["files"]}
        if not (report["schema"] == 1 and report["scope"] == "current_attempt_completed_outputs"
                and report["attempt"] == 1 and report["inventory_state"] == "complete"
                and report["inventory_limitations"] == [] and report["completed_output_evidence"] == "verified"
                and report["completed_snapshot_sha256"] == state["artifacts"]["sha256"]
                and report["observed"] == {"files": len(EXPECTED), "bytes": sum(map(len, EXPECTED.values()))}
                and report["by_status"] == expected_counts
                and len(rows) == len(report["files"]) == len(EXPECTED) and set(rows) == set(EXPECTED)):
            return False
        for path, body in EXPECTED.items():
            row = rows[path]
            if (row["sha256"], row["size"], row["hash_status"]) != (digest(body), len(body), "verified"):
                return False
            if path in PROTECTED:
                if (row["status"], row["reason"], row["completed_version"]) != (
                        "recovered", "verified_content_match", {"bytes": len(body), "sha256": digest(body)}):
                    return False
            elif (row["status"], row["reason"]) != ("not_recovered", "no_completed_copy") or "completed_version" in row:
                return False
        return True
    check("public_json_classifies_two_recovered_and_one_not_recovered", classification)

    def console():
        log = (workspace / "launch.log").read_text(encoding="utf-8")
        package = load(workspace / "packaging.json")
        return (package["warnings"] == []
                and f"Excluded from final archive: 3 declared files ({sum(map(len, EXPECTED.values()))} bytes observed)." in log
                and f"Recovered by completed groups (content verified): 2 files ({sum(map(len, PROTECTED.values()))} bytes observed)." in log
                and f"Not recovered as completed outputs: 1 files ({sum(map(len, UNPROTECTED.values()))} bytes observed)." in log
                and "Output not_recovered: outputs/stage2/partial.bin" in log
                and "Hint: Configure [[outputs.completed]]" in log)
    check("console_reports_exclusion_and_actionable_marker_hint", console)

    def ordering():
        final_index = names.index("final_artifacts_verified")
        release_index = names.index("owned_runtime_released")
        early = [i for i, name in enumerate(names) if name == "completed_artifacts_verified"]
        late = [i for i, name in enumerate(names) if name == "late_completed_artifacts_verified"]
        return (names.count("final_artifacts_verified") == 1
                and final_index < names.index("cleanup_requested") < release_index
                and events[final_index]["time"] < state["deadline"]
                and (any(i < final_index for i in early) or any(i > release_index for i in late)))
    check("final_recovery_within_budget_and_completed_recovery_order", ordering)

    report = {"checks": checks, "errors": errors, "passed": sum(checks.values()), "total": len(checks),
              "run_id": plan["run_id"], "job_id": plan["job_id"], "phase": state.get("phase"),
              "reason": state.get("reason"), "cli_exit": cli.get("cli_exit"),
              "final_artifacts_status": summary.get("final_artifacts_status"),
              "completed_outputs_status": summary.get("completed_outputs_status"),
              "output_recovery": summary.get("output_recovery"),
              "filesystem_evidence": saved.get("filesystem"),
              "completed_verified_before_final": ("completed_artifacts_verified" in names
                  and "final_artifacts_verified" in names
                  and names.index("completed_artifacts_verified") < names.index("final_artifacts_verified")),
              "note": "Real CPU workload and Drive transport; no injected cloud faults. Only the declared stage-two nonzero exit is intentional."}
    atomic(workspace / "m4-acceptance.json", report)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    require(all(checks.values()), "M4 incomplete; inspect retained evidence; do not allocate again automatically")
    print("ISSUE 44 M4 LIVE ACCEPTANCE PASSED", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--profile", default="default")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    workspace = args.run_dir.resolve()
    workflow = load(workspace / "workflow.json")
    require(Path(workflow["recipe"]).resolve() == RECIPE and workflow["job_file"] == "pipeline.colajob",
            "unexpected prepared recipe")
    journal = workspace / "pipeline.run"
    plan, state = load(journal / "plan.json"), load(journal / "state.json")
    require(Path(plan["directory"]) == journal and plan["job_id"] == workflow["job_id"]
            and plan["gpu"] == "NONE" and plan["max_attempts"] == 1 and plan["max_seconds"] == 600
            and plan["workload_timeout_seconds"] == 120 and plan["finalization_reserve_seconds"] == 60
            and plan["provider_backend"] == "legacy" and plan["runtime_version"] == "latest"
            and plan["high_mem"] is False and plan["fault_after_checkpoint"] is False
            and plan["artifact_groups"] == [GROUP]
            and plan["artifact_output_rules"] == [{"pattern": pattern, "maximum_bytes": 1048576}
                                                   for pattern in ("outputs/**", "outputs/**/*.bin")],
            "unexpected prepared execution/output policy")
    receipt = workspace / "m4-cli-exit.json"
    intent = workspace / "m4-launch-intent.json"
    if not args.verify_only:
        require(state["phase"] == "prepared" and state["attempts"] == []
                and state.get("preflight", {}).get("state") == "passed" and not receipt.exists(),
                "fresh preflighted workspace required; use --verify-only for existing evidence")
        # Exclusive create: a second wrapper cannot start another attempt here.
        with intent.open("x", encoding="utf-8") as stream:
            json.dump({"run_id": plan["run_id"], "plan_sha256": digest(encoded(plan)),
                       "standalone_preflight": state["preflight"], "at": time.time()}, stream)
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture):
            code = cli_main(["run", "--profile", args.profile, "--colaml", str(RECIPE),
                             "--run-dir", str(workspace), "--non-interactive"])
        try:
            summary = json.loads(capture.getvalue())
        except ValueError:
            summary = None
        atomic(receipt, {"run_id": plan["run_id"], "plan_sha256": digest(encoded(plan)),
                         "cli_exit": code, "summary": summary, "returned_at": time.time()})
        print(capture.getvalue(), end="", flush=True)
    require(receipt.is_file(), "no recorded CLI exit; inspect existing journal without launching another run")
    verify(workspace, journal, plan, load(journal / "state.json"), load(receipt))


if __name__ == "__main__":
    main()
