"""Run or verify one real managed CPU timeout acceptance on Colab.

Expected managed CLI exit is 3, not 0. This wrapper exits 0 only when the
retained journal, actual verified artifacts and teardown evidence pass.
--verify-only never calls the managed CLI or allocates a runtime.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import time

from colabcola.cli import main as cli_main
from colabcola.lifecycle import verify_final
from colabcola.lifecycle_io import (
    WORKLOAD_EXECUTION_MEMBER, atomic, digest, encoded, read_regular,
    workload_execution_record,
)
from colabcola.managed import _verify_completed_outputs

RECIPE = Path(__file__).resolve().with_name("pipeline.colaml")
EXPECTED_TIMEOUT = 90
EXPECTED_TOTAL = 600
EXPECTED_RESERVE = 60


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def snapshot_root(snapshot, plan, journal, kind):
    commit = snapshot["commit"]
    require(commit["kind"] == kind and commit["attempt"] == 1 and
            all(commit[k] == plan[k] for k in ("run_id", "job_id")),
            "snapshot identity differs")
    raw = encoded(commit)
    require(digest(raw) == snapshot["sha256"] and len(raw) == snapshot["bytes"],
            "snapshot commit digest differs")
    root = Path(snapshot["local_directory"])
    require(root == journal / "artifacts" / snapshot["sha256"], "unexpected recovered path")
    # This small fixture uses schema 2 for both final and completed outputs;
    # the member verifier checks every byte independently of the CLI summary.
    _verify_completed_outputs(snapshot, plan["job_id"])
    return root


def verify(workspace, journal, plan, state, cli):
    events = state.get("events", [])
    names = [event["event"] for event in events]
    attempts = state.get("attempts", [])
    attempt = attempts[0] if len(attempts) == 1 else {}
    checks, errors = {}, {}
    facts = {}
    recovered = {}

    def check(name, action):
        try:
            checks[name] = bool(action())
        except Exception as exc:
            checks[name] = False
            errors[name] = type(exc).__name__

    def event_time(name):
        return events[names.index(name)]["time"]

    check("expected_cli_failure_not_wrapper_error", lambda:
          cli.get("run_id") == plan["run_id"] and
          cli.get("plan_sha256") == digest(encoded(plan)) and cli.get("cli_exit") == 3 and
          state.get("phase") == "failed" and state.get("reason") == "workload_timeout")

    def admission():
        ref = state["preflight"]
        report = load(ref["path"])
        return (ref["state"] == report["state"] == "passed"
                and digest(encoded(report)) == ref["sha256"]
                and report["job_id"] == plan["job_id"] and report["run_id"] == plan["run_id"]
                and report["plan_sha256"] == digest(encoded(plan))
                and all(item["state"] == "passed" for item in report["checks"])
                and report["allocation_performed"] is False)
    check("verified_preflight_admission", admission)

    check("one_exact_owned_cpu_allocation_released", lambda:
          len(attempts) == 1 and attempt.get("number") == 1 and attempt.get("released") is True
          and attempt.get("release_evidence", {}).get("state") == "absent"
          and names.count("runtime_allocated") == names.count("owned_runtime_released") == 1
          and names.count("allocation_intent") == 1)

    hardware = state.get("hardware", {})
    check("actual_cpu_hardware_verified", lambda:
          hardware.get("state") == "passed" and hardware.get("requested_gpu") == "NONE"
          and hardware.get("gpus") == [] and hardware.get("attempt") == 1
          and hardware.get("job_id") == plan["job_id"] and hardware.get("run_id") == plan["run_id"]
          and hardware.get("allocation_id") == attempt.get("allocation_id"))

    check("journal_projection_matches", lambda:
          [json.loads(row) for row in (journal / "events.ndjson").read_text().splitlines()] == events)

    def intermediate():
        snapshot = state["artifacts"]
        root = snapshot_root(snapshot, plan, journal, "artifacts")
        recovered["intermediate"] = root
        recovered["data"] = load(root / "outputs/stage1/data.json")
        return (set(snapshot["commit"]["members"]) ==
                {"outputs/stage1/data.json", "outputs/stage1/complete.json"}
                and load(root / "outputs/stage1/complete.json") == {"state": "complete"}
                and recovered["data"]["schema"] == 1
                and event_time("completed_artifacts_verified") < event_time("workload_failure_observed"))
    check("intermediate_stage_verified_before_timeout", intermediate)

    def group_identity():
        data = recovered["data"]
        parent, child = data["parent"], data["child"]
        return (data["intended_child_seconds"] == 300
                and type(parent["pid"]) is type(child["pid"]) is int
                and parent["pid"] > 0 and child["pid"] > 0 and parent["pid"] != child["pid"]
                and parent["pgid"] == child["pgid"] and parent["sid"] == child["sid"]
                and parent["pgid"] > 0 and parent["sid"] > 0 and parent["pgid"] != parent["sid"]
                and all(parent[key] == child[key] and parent[key]["pipe"] is True
                        for key in ("stdout", "stderr")))
    check("child_in_owned_workload_group_and_inherited_pipes", group_identity)

    def final_bundle():
        root = snapshot_root(state["final"], plan, journal, "final")
        result = verify_final(root, plan["job_id"])
        recovered.update(final=root, result=result)
        return (result["terminal_state"] == "job_failed" and result["outputs"] == []
                and result["failure"]["stage"] == "execution"
                and result["failure"]["exception_type"] == "TimeoutError"
                and result["process_exit_code"] == -signal.SIGKILL)
    check("failed_result_archive_verified", final_bundle)

    def timeout_record():
        result, root = recovered["result"], recovered["final"]
        record = load(root / WORKLOAD_EXECUTION_MEMBER)
        facts.update(record["execution"])
        canonical = workload_execution_record(record, plan, 1)
        diagnostic = state["execution_diagnostics"]
        result_record = workload_execution_record({**record, "execution": result["execution"]}, plan, 1)
        return (canonical is not None and canonical == record == result_record
                and record["phase"] == "teardown_complete"
                and facts["reason"] == "workload_timeout" and facts["timeout_fired"] is True
                and facts["timeout_seconds"] == EXPECTED_TIMEOUT
                and 89 <= facts["elapsed_seconds"] <= 105
                and diagnostic["final_artifacts_recovered"] is True
                and workload_execution_record(diagnostic, plan, 1) == record
                and diagnostic["source"] == "verified_final"
                and workload_execution_record(attempt["workload_execution"], plan, 1) == record)
    check("attempt_bound_timeout_and_teardown_record_verified", timeout_record)

    check("group_signal_leader_reaped_both_pipes_eof", lambda:
          facts["kill_requested"] is True and facts["group_kill_sent"] is True
          and facts["leader_reaped"] is True and "group_kill_error" not in facts
          and all(facts[name]["reader"] == facts[name]["display"] == "completed"
                  and facts[name]["eof"] is True for name in ("stdout", "stderr")))

    def captured_logs():
        result, root = recovered["result"], recovered["final"]
        body = {}
        for name in ("stdout", "stderr"):
            raw = read_regular(root, "runtime/" + name + ".log", 8 * 1024 * 1024)
            evidence = result[name]
            if not (evidence["captured"] is True and evidence["truncated"] is False
                    and evidence["bytes"] == len(raw) == facts[name]["bytes_captured"]
                    and evidence["sha256"] == digest(raw)):
                return False
            body[name] = raw
        text = body["stdout"].decode("utf-8")
        child_pid = recovered["data"]["child"]["pid"]
        ticks = [json.loads(line.removeprefix("M4_CHILD_ALIVE "))
                 for line in text.splitlines() if line.startswith("M4_CHILD_ALIVE ")]
        recovered["child_ticks"] = len(ticks)
        recovered["last_child_elapsed_seconds"] = max((tick["elapsed_seconds"] for tick in ticks), default=0)
        return (bool(ticks) and all(tick["pid"] == child_pid for tick in ticks)
                and recovered["last_child_elapsed_seconds"] >= 60
                and "M4_STAGE_ONE_COMPLETE" in text and "M4_CHILD_NATURAL_EXIT" not in text)
    check("child_alive_late_and_captured_logs_rehashed", captured_logs)

    check("diagnostic_bundle_recovered_within_shared_budget", lambda:
          names.count("workload_failure_observed") == 1
          and event_time("workload_failure_observed") <= event_time("final_artifacts_verified")
          < event_time("cleanup_requested") <= event_time("owned_runtime_released")
          and event_time("final_artifacts_verified") < state["deadline"]
          and "runtime_status_monitoring_exhausted" not in names
          and state.get("execution_diagnostics", {}).get("stop_trigger") == "job_failed")

    report = {"checks": checks, "errors": errors, "passed": sum(checks.values()), "total": len(checks),
              "phase": state.get("phase"), "reason": state.get("reason"), "cli_exit": cli.get("cli_exit"),
              "run_id": plan["run_id"], "job_id": plan["job_id"], "execution": facts,
              "child_ticks": recovered.get("child_ticks"),
              "last_child_elapsed_seconds": recovered.get("last_child_elapsed_seconds"),
              "final_artifacts_status": "verified" if checks.get("failed_result_archive_verified") else "missing_or_unverified",
              "completed_outputs_status": "verified" if checks.get("intermediate_stage_verified_before_timeout") else "missing_or_unverified",
              "note": "Real CPU timeout and Drive publication. Same-group child, inherited-pipe EOF, group kill and reaped leader are corroborating termination evidence; not an independent post-kill PID census."}
    atomic(workspace / "m4-acceptance.json", report)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    require(all(checks.values()), "M4 acceptance incomplete; inspect retained evidence; do not allocate again automatically")
    print("ISSUE 46 M4 LIVE ACCEPTANCE PASSED", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--profile", default="default")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    workspace = args.run_dir.resolve()
    workflow = load(workspace / "workflow.json")
    journal = workspace / Path(workflow["job_file"]).with_suffix(".run")
    plan = load(journal / "plan.json")
    state = load(journal / "state.json")
    require(Path(workflow["recipe"]).resolve() == RECIPE and Path(plan["directory"]) == journal,
            "unexpected prepared job")
    require(plan["gpu"] == "NONE" and plan["max_attempts"] == 1 and plan["max_seconds"] == EXPECTED_TOTAL
            and plan["workload_timeout_seconds"] == EXPECTED_TIMEOUT
            and plan["finalization_reserve_seconds"] == EXPECTED_RESERVE
            and plan["provider_backend"] == "legacy" and plan["runtime_version"] == "latest"
            and plan["high_mem"] is False and plan["fault_after_checkpoint"] is False,
            "unexpected runtime policy")
    receipt = workspace / "m4-cli-exit.json"
    intent = workspace / "m4-launch-intent.json"
    if not args.verify_only:
        require(state["phase"] == "prepared" and state["attempts"] == [] and
                state.get("preflight", {}).get("state") == "passed" and not intent.exists() and not receipt.exists(),
                "fresh preflighted workspace required; use --verify-only for existing evidence")
        atomic(intent, {"run_id": plan["run_id"], "plan_sha256": digest(encoded(plan)), "at": time.time()})
        code = cli_main(["run", "--profile", args.profile, "--colaml", str(RECIPE),
                         "--run-dir", str(workspace), "--non-interactive"])
        atomic(receipt, {"run_id": plan["run_id"], "plan_sha256": digest(encoded(plan)),
                         "cli_exit": code, "returned_at": time.time()})
    require(receipt.is_file(), "no recorded CLI exit; inspect existing journal without launching another run")
    verify(workspace, journal, plan, load(journal / "state.json"), load(receipt))


if __name__ == "__main__":
    main()
