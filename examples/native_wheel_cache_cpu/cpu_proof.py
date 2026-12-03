"""Prepare, run, or verify one bounded CPU native-wheel cache proof case."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import uuid
import zipfile

from colabcola.failed_output_diagnostics import snapshot_identity_valid
from colabcola.lifecycle import verify_final
from colabcola.lifecycle_io import LifecycleError, digest, encoded


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def project_for(suite, case):
    project = suite / "project"
    if not suite.exists() and case == "cold":
        suite.mkdir(parents=True)
        project.mkdir()
        fixture = Path(__file__).resolve().parent
        for name in ("pipeline.colaml", "probe.py"):
            shutil.copyfile(fixture / name, project / name)
        shutil.copytree(fixture / "native", project / "native", ignore=shutil.ignore_patterns("__pycache__"))
        (project / "trial.txt").write_text(uuid.uuid4().hex + "\n", encoding="ascii")
    require(project.is_dir(), "suite project is missing")
    return project


def prepared_plan(workspace):
    workflow = load(workspace / "workflow.json")
    journal = workspace / "pipeline.run"
    plan = load(journal / "plan.json")
    require(workflow["job_file"] == "pipeline.colajob" and plan["directory"] == str(journal)
            and workflow["job_id"] == plan["job_id"], "prepared job identity differs")
    require(plan["gpu"] == "NONE" and plan["high_mem"] is False
            and plan["max_attempts"] == 1 and plan["max_seconds"] == 900
            and plan["workload_timeout_seconds"] == 60 and plan["finalization_reserve_seconds"] == 60
            and plan["provider_backend"] == "legacy" and plan["fault_after_checkpoint"] is False,
            "CPU plan bounds differ")
    definition = plan["environments"]["probe"]
    require(set(plan["environments"]) == {"probe"} and definition["python"] == "3.12"
            and definition["pip"]["cached_builds"] == ["./native"] and not definition.get("cache"),
            "the plan does not request the isolated native-wheel cache")
    return journal, plan


def require_admission(preflight, plan):
    admitted = load(Path(preflight["path"]))
    require(preflight["state"] == admitted["state"] == "passed"
            and admitted["job_id"] == plan["job_id"] and admitted["run_id"] == plan["run_id"]
            and admitted["plan_sha256"] == digest(encoded(plan))
            and preflight["sha256"] == digest(encoded(admitted))
            and admitted["allocation_performed"] is False and admitted["upload_performed"] is False,
            "preflight evidence does not bind the exact prepared plan")


def verified_run(workspace, journal, plan, step_name):
    state = load(journal / "state.json")
    receipt = load(workspace / "cli-exit.json")
    require(receipt["exit_code"] == 0 and receipt["job_id"] == plan["job_id"]
            and receipt["approval_sha256"] == digest(encoded(plan))
            and state["phase"] == "completed", "managed run did not complete successfully")
    intent = load(workspace / "m5-launch-intent.json")
    require(intent["plan_sha256"] == receipt["approval_sha256"], "launch plan approval differs")
    require_admission(intent["preflight"], plan)
    require_admission(state["preflight"], plan)
    attempt, = state["attempts"]
    events = [row["event"] for row in state["events"]]
    require(attempt["number"] == 1 and attempt["released"] is True and attempt["allocation_id"]
            and events.count("allocation_intent") == events.count("runtime_allocated")
            == events.count("owned_runtime_released") == 1
            and events.index("final_artifacts_verified") < events.index("owned_runtime_released"),
            "one owned allocation and verified release were not established")
    require(state["hardware"]["state"] == "passed" and state["hardware"]["requested_gpu"] == plan["gpu"],
            "runtime hardware evidence differs")
    snapshot = state["final"]
    require(snapshot_identity_valid(snapshot, plan, 1, "final"), "final snapshot identity differs")
    recovered = Path(snapshot["local_directory"])
    require(recovered == journal / "artifacts" / snapshot["sha256"], "unexpected final recovery path")
    result = verify_final(recovered, plan["job_id"])
    step, = result["steps"]
    require(result["terminal_state"] == "success" and step["name"] == step_name
            and step["exit_code"] == 0 and step["state"] == "success", "native workload failed")
    release_time = next(row["time"] for row in state["events"] if row["event"] == "owned_runtime_released")
    return state, attempt, recovered, result, release_time - attempt["allocated_at"]


def verify_one(suite, case):
    workspace = suite / case
    journal, plan = prepared_plan(workspace)
    state, attempt, recovered, result, allocated_seconds = verified_run(workspace, journal, plan, "check-cpu-wheel")
    require(state["hardware"]["gpus"] == [], "CPU hardware evidence differs")
    environment = result["environment"]["environments"]["environments"]["probe"]
    native, = environment["native_wheels"]
    installed, = native["installed"]["native_files"]
    with zipfile.ZipFile(recovered / "artifacts.zip") as archive:
        report = json.loads(archive.read("outputs/probe.json"))
    trial = (suite / "project" / "trial.txt").read_text(encoding="ascii").strip()
    require(re.fullmatch("[0-9a-f]{32}", trial) and report["trial"] == trial
            and report["values"] == [i * i + 3 for i in range(256)]
            and report["library_sha256"] == installed["sha256"]
            and report["library_bytes"] == installed["bytes"],
            "recovered numerical output or installed library identity differs")
    return {"case": case, "job_id": plan["job_id"], "run_id": plan["run_id"],
            "allocation_id": attempt["allocation_id"], "endpoint": attempt["endpoint"],
            "elapsed_setup_seconds": environment["elapsed_seconds"],
            "allocated_seconds": allocated_seconds,
            "native_wheel": native, "probe": report}


def require_cold(cold):
    native = cold["native_wheel"]
    uploaded = native.get("confirmed_uploaded_bytes")
    # A new verified index can reference verified chunks already in Drive.
    require(native["state"] == "miss" and native["built"] is True and native["published"] is True
            and native.get("publication_state") == "published"
            and type(uploaded) is int and 0 <= uploaded <= native["wheel"]["bytes"],
            "cold run did not verify a newly published wheel"
            f" (state={native['state']}, reason={native.get('reason')}, "
            f"publication_state={native.get('publication_state')}, "
            f"publish_error={native.get('publish_error')}, uploaded={uploaded})")


def require_warm(cold, warm):
    first, second = cold["native_wheel"], warm["native_wheel"]
    require(cold["job_id"] == warm["job_id"]
            and all(cold[name] != warm[name] for name in ("run_id", "allocation_id", "endpoint")),
            "warm case must rerun the identical job on a distinct runtime")
    require(second["state"] == "hit" and second["built"] is False and second["published"] is False
            and "wheel_build_seconds" not in second and second["key"] == first["key"]
            and second["runtime_fingerprint"] == first["runtime_fingerprint"]
            and second["wheel"] == first["wheel"] and second["installed"] == first["installed"]
            and warm["probe"] == cold["probe"],
            "verified compatible wheel reuse was not established")


def verify(suite, case):
    cold = verify_one(suite, "cold")
    proof = cold if case == "cold" else verify_one(suite, "warm")
    summary = {name: value for name, value in proof.items() if name not in ("endpoint", "native_wheel", "probe")}
    summary["native_wheel"] = {name: value for name, value in proof["native_wheel"].items()
                               if name != "runtime_fingerprint"}
    summary["values_checked"] = len(proof["probe"]["values"])
    print(json.dumps(summary, indent=2), flush=True)
    require_cold(cold)
    if case == "warm":
        require_warm(cold, proof)
    print(f"M5 CPU {case.upper()} ACCEPTED", flush=True)


def assert_unlaunched(workspace, journal, plan):
    state = load(journal / "state.json")
    previous = load(workspace / "cli-exit.json")
    intent = workspace / "m5-launch-intent.json"
    require(not os.path.lexists(intent) and state["phase"] == "prepared"
            and state["attempts"] == [] and state.get("deadline") is None
            and all(row["event"].startswith("preflight_") for row in state["events"])
            and (previous.get("prepare_only") is True or previous.get("preflight_only") is True)
            and previous.get("phase") == "prepared" and previous.get("attempts") == 0,
            "workspace has prior launch evidence or is not prepared")
    require(previous["job_id"] == plan["job_id"]
            and previous["approval_sha256"] == digest(encoded(plan)),
            "previous CLI receipt disagrees with the prepared plan")


def launch_prepared(command, work, journal, plan):
    assert_unlaunched(work, journal, plan)
    subprocess.run(command + ["--preflight-only"], check=True)
    assert_unlaunched(work, journal, plan)
    preflight = load(journal / "state.json")["preflight"]
    approval = digest(encoded(plan))
    require_admission(preflight, plan)
    with (work / "m5-launch-intent.json").open("x", encoding="utf-8") as f:
        json.dump({"plan_sha256": approval, "preflight": preflight}, f)
    subprocess.run(command + ["--approve", approval], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "verify"))
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--case", required=True, choices=("cold", "warm"))
    parser.add_argument("--profile", default="default")
    args = parser.parse_args()
    suite = args.suite.resolve()
    try:
        if args.action == "verify":
            verify(suite, args.case)
            return
        cold_plan = None
        expected = None
        if args.case == "warm":
            cold = verify_one(suite, "cold")
            require_cold(cold)
            expected = cold["job_id"]
            _, cold_plan = prepared_plan(suite / "cold")
        work = suite / args.case
        project = project_for(suite, args.case)
        command = [sys.executable, "-m", "colabcola", "run", "--profile", args.profile,
                   "--colaml", str(project / "pipeline.colaml"), "--run-dir", str(work), "--non-interactive"]
        if expected:
            command.extend(["--expect-job-id", expected])
        if not os.path.lexists(work):
            subprocess.run(command + ["--prepare-only"], check=True)
        journal, plan = prepared_plan(work)
        if cold_plan is not None:
            require(all(plan[name] == cold_plan[name] for name in ("job_id", "parent", "token_command", "files")),
                    "warm plan differs in job, Drive scope, or frozen runtime code")
        assert_unlaunched(work, journal, plan)
        if args.action == "prepare":
            print(f"M5 CPU prepared job {plan['job_id']} with no allocation.", flush=True)
            return
        launch_prepared(command, work, journal, plan)
        verify(suite, args.case)
    except (OSError, TypeError, ValueError, KeyError, LifecycleError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"M5 CPU incomplete: {exc}") from exc


if __name__ == "__main__":
    main()
