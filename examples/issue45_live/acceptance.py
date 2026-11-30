"""M4: real Colab CPU job, with a bounded controller-local status fault.

Run only after prepare and preflight of this example. No remote service,
workload, credentials, memory readings or Drive responses are modified.
The controller's observe method alone is temporarily interrupted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch
import zipfile

from colabcola.cli import main as cli_main
from colabcola.lifecycle import verify_final
from colabcola.lifecycle_io import RuntimeStatusUnavailable, atomic, digest, read_regular
from colabcola.lifecycle_memory import TELEMETRY_MEMBER
from colabcola.lifecycle_provider import GoogleProvider
from colabcola.managed import _verify_completed_outputs

INJECTION_SECONDS = 60
MAX_INJECTED_CALLS = 12
RECIPE = Path(__file__).resolve().with_name("pipeline.colaml")


def check(condition, label):
    if not condition:
        raise RuntimeError(label)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--profile", default="default")
    args = parser.parse_args()
    workspace = args.run_dir.resolve()
    workflow = load(workspace / "workflow.json")
    journal = workspace / Path(workflow["job_file"]).with_suffix(".run")
    plan = load(journal / "plan.json")
    state_path = journal / "state.json"
    check(Path(workflow["recipe"]).resolve() == RECIPE, "unexpected recipe")
    check(plan["gpu"] == "NONE" and plan["max_attempts"] == 1 and plan["max_seconds"] == 900
          and plan.get("provider_backend", "legacy") == "legacy"
          and not plan.get("high_mem", False), "unexpected runtime bounds")
    check(load(state_path)["phase"] == "prepared", "use a fresh prepared workspace; no repeat allocations")
    evidence_path = workspace / "m4-controller-fault.json"
    check(not evidence_path.exists(), "fault evidence already exists")
    evidence = {"fault": "local synthetic observe failure", "injection_limit_seconds": INJECTION_SECONDS,
                "injected_calls": 0, "verified_progress_during_injection": False}
    original_observe = GoogleProvider.observe
    started = None
    finished = False

    def persist():
        atomic(evidence_path, evidence)

    def observe(provider, endpoint, current_plan, attempt, token):
        nonlocal started, finished
        # Match only the intended owned attempt and current run. Fail closed
        # to normal observation if the injection is not applicable.
        if finished or current_plan["run_id"] != plan["run_id"] or attempt["number"] != 1:
            return original_observe(provider, endpoint, current_plan, attempt, token)
        state = load(state_path)
        sample = state["attempts"][0].get("host_memory", {})
        worker = state.get("worker", {})
        cached = worker.get("logs_commit", {}).get("sha256")
        head = state.get("logs", {})
        if started is None:
            if not (worker.get("attempt") == 1 and worker.get("state") == "running"
                    and cached and sample.get("snapshot_sha256") == cached == head.get("sha256")
                    and -5 <= time.time() - sample["observed_at"] <= 120):
                return original_observe(provider, endpoint, current_plan, attempt, token)
            started = time.monotonic()
            evidence.update(started_at=time.time(), baseline_sha256=cached,
                            baseline_observed_at=sample["observed_at"])
            print("M4 INJECT: controller-only synthetic status failure; worker remains untouched", flush=True)
        elif (sample.get("snapshot_sha256") not in (None, evidence["baseline_sha256"])
                and sample.get("observed_at", 0) > evidence["started_at"]
                and cached == evidence["baseline_sha256"]
                and head.get("sha256") == sample["snapshot_sha256"]):
            member = head["commit"]["members"][TELEMETRY_MEMBER]
            raw = read_regular(head["local_directory"], TELEMETRY_MEMBER, 65536)
            check(digest(raw) == member["sha256"] and len(raw) == member["bytes"],
                  "new log telemetry integrity mismatch")
            evidence.update(verified_progress_during_injection=True,
                            recovered_sha256=head["sha256"],
                            recovered_member_sha256=member["sha256"],
                            recovered_observed_at=sample["observed_at"])
            finished = True
        if (finished or time.monotonic() - started >= INJECTION_SECONDS
                or evidence["injected_calls"] >= MAX_INJECTED_CALLS):
            finished = True
            evidence["injection_elapsed_seconds"] = time.monotonic() - started
            evidence["resumed_real_observation"] = True
            persist()
            print("M4 INJECT: resuming genuine provider observation", flush=True)
            return original_observe(provider, endpoint, current_plan, attempt, token)
        evidence["injected_calls"] += 1
        persist()
        raise RuntimeStatusUnavailable("M4 controller-local synthetic proxy status failure")

    persist()
    with patch.object(GoogleProvider, "observe", observe):
        code = cli_main(["run", "--profile", args.profile, "--colaml", str(RECIPE),
                         "--run-dir", str(workspace), "--non-interactive"])
    state = load(state_path)
    events = state["events"]
    names = [row["event"] for row in events]
    checks = {}

    def record(name, condition):
        checks[name] = bool(condition)

    record("successful_cli_and_terminal_state", code == 0 and state["phase"] == "completed"
           and state.get("reason") == "success")
    record("exactly_one_owned_allocation_and_release", len(state["attempts"]) == 1
           and state["attempts"][0].get("released") is True
           and names.count("runtime_allocated") == names.count("owned_runtime_released") == 1)
    sample = state["attempts"][0].get("host_memory", {}) if state["attempts"] else {}
    head = state.get("logs", {})
    sample_ok = False
    if sample and head.get("sha256") == sample.get("snapshot_sha256"):
        raw = read_regular(head["local_directory"], TELEMETRY_MEMBER, 65536)
        member = head["commit"]["members"][TELEMETRY_MEMBER]
        data = json.loads(raw)
        sample_ok = (sample.get("attempt") == head["commit"]["attempt"] == 1
                     and len(raw) == member["bytes"] and digest(raw) == member["sha256"]
                     and sample["observed_at"] == data["observed_at"]
                     and sample["memory_total_bytes"] == data["memory_bytes"]["MemTotal"]
                     and sample["memory_available_bytes"] == data["memory_bytes"]["MemAvailable"]
                     and 0 <= sample["memory_available_bytes"] <= sample["memory_total_bytes"])
    record("actual_verified_host_memory_sample", sample_ok)
    record("bounded_local_fault_exercised", evidence["injected_calls"] > 0
           and evidence.get("resumed_real_observation"))
    record("new_verified_drive_telemetry_during_stale_receipt", evidence["verified_progress_during_injection"])
    if evidence["verified_progress_during_injection"]:
        raw = read_regular(journal / "logs" / evidence["recovered_sha256"], TELEMETRY_MEMBER, 65536)
        record("recovered_outage_telemetry_rehash", digest(raw) == evidence["recovered_member_sha256"])
    else:
        record("recovered_outage_telemetry_rehash", False)
    record("status_restored_without_terminal_outage", "runtime_status_unavailable_observed" in names
           and "runtime_status_restored" in names and "runtime_status_monitoring_exhausted" not in names
           and names.index("runtime_status_unavailable_observed") < names.index("runtime_status_restored"))
    record("journal_projection_matches", [json.loads(row) for row in
           (journal / "events.ndjson").read_text().splitlines()] == events)
    final_ok = intermediate_ok = False
    if state.get("final"):
        final = Path(state["final"]["local_directory"])
        result = verify_final(final, plan["job_id"])
        with zipfile.ZipFile(final / "artifacts.zip") as archive:
            summary = json.loads(archive.read("outputs/summary.json"))
            first = json.loads(archive.read("outputs/stage1/data.json"))
        final_ok = (result["terminal_state"] == "success" and summary ==
                    {"state": "success", "ticks": 36, "allocated_bytes": 16*1024**2, "checksum": 4096}
                    and first == {"touched_bytes": 16*1024**2, "pages": 4096})
    if state.get("artifacts"):
        _verify_completed_outputs(state["artifacts"], plan["job_id"])
        intermediate = Path(state["artifacts"]["local_directory"])
        intermediate_ok = (load(intermediate / "outputs/stage1/complete.json") == {"state": "complete"}
                           and load(intermediate / "outputs/stage1/data.json") ==
                           {"touched_bytes": 16*1024**2, "pages": 4096})
    record("final_workload_outputs_verified", final_ok)
    record("completed_output_verified", intermediate_ok)
    report = {"checks": checks, "passed": sum(checks.values()), "total": len(checks),
              "cli_exit": code, "phase": state["phase"], "reason": state.get("reason"),
              "fault": evidence, "last_host_memory": sample,
              "natural_memory_warning_events": names.count("host_memory_pressure"),
              "note": "Live telemetry and Drive; synthetic controller-local observation fault; no deliberate host memory exhaustion."}
    atomic(workspace / "m4-acceptance.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    check(all(checks.values()), "M4 acceptance incomplete; inspect report, do not start another runtime automatically")
    print("ISSUE 45 M4 LIVE ACCEPTANCE PASSED", flush=True)


if __name__ == "__main__":
    main()
