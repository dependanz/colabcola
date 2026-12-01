"""Prepare and run the G1–G4 integrated GPU acceptance suite, one allocation at a time.

Create a fresh suite with init, then run exactly one numbered case. Each case
preserves the prepared recipe, admission reports, CLI JSON, journal and verified
artifact evidence. verify is local-only and never creates a provider.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid
import zipfile

from colabcola.lifecycle import verify_final
from colabcola.lifecycle_io import atomic, digest, encoded, read_regular, verify_private_input_result
from colabcola.failed_output_diagnostics import snapshot_identity_valid, terminal_completed_receipt
from colabcola.managed import _verify_completed_outputs
from colabcola.package_guide import save_answers

HERE = Path(__file__).resolve().parent
ASSET_BYTES = 1024**3
BLOCK = 8 * 1024**2
TARGET = "data/synthetic.bin"
FILES = ("stage.py", "run_stage.sh", "native.txt", "native/setup.py", "native/extension.cu")
CASES = ("G1", "G2", "G3", "G4")
MAX_SECONDS = 3600
PARTIAL = b"unprotected unfinished evaluation\n"
GROUPS = [
    {"marker": "outputs/prepare/complete.json", "files": ["features.bin", "report.json"],
     "ready_when": {"state": "complete"}},
    {"marker": "outputs/gpu/complete.json", "files": ["values.bin", "report.json"],
     "ready_when": {"state": "complete"}},
    {"marker": "outputs/evaluate/complete.json", "files": ["report.json"],
     "ready_when": {"state": "complete"}},
]
EARLY = {"outputs/prepare/complete.json", "outputs/prepare/features.bin",
         "outputs/prepare/report.json", "outputs/gpu/complete.json",
         "outputs/gpu/values.bin", "outputs/gpu/report.json"}
SUCCESS = EARLY | {"outputs/evaluate/report.json", "outputs/evaluate/complete.json"}
PARTIAL_PATH = "outputs/evaluate/partial.bin"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_asset(path, suite_id, size=ASSET_BYTES):
    """Generate distinct deterministic blocks; do not benchmark a sparse/zero file."""
    sha = hashlib.sha256()
    first = b""
    with path.open("xb") as stream:
        for offset in range(0, size, BLOCK):
            block = hashlib.shake_256(("colabcola-GPU-suite-v1:" + suite_id +
                                       ":" + str(offset // BLOCK)).encode("ascii")).digest(min(BLOCK, size - offset))
            if offset == 0:
                first = block[:4096]
            stream.write(block)
            sha.update(block)
    expected = b"".join((value + 1).to_bytes(2, "little") for value in first)
    return {"bytes": size, "sha256": sha.hexdigest(),
            "features_sha256": digest(first), "values_sha256": digest(expected)}


def recipe(suite_id, case, *, execution=None):
    require(case in CASES, "unknown case")
    cache = case in ("G2", "G3")
    value = {
        "name": "integrated-gpu-" + suite_id,
        "project": "project", "include": list(FILES), "inputs": [],
        "private_inputs": [{"source": "synthetic.bin", "target": TARGET}],
        "environments": {
            "prepare": {"python": "3.10"},
            "train": {
                "python": "3.12", "cuda": "12.8",
                "conda": {"channels": ["nvidia/label/cuda-12.8.1", "conda-forge"],
                          "packages": ["cuda-nvcc=12.8.93", "cuda-cudart-dev=12.8.90",
                                       "cuda-cccl=12.8.90", "gxx_linux-64=13.3.0", "ninja=1.12.1",
                                       "setuptools", "wheel"]},
                "pip": {"index_url": "https://download.pytorch.org/whl/cu128",
                        "packages": ["torch==2.7.1+cu128"], "requirements": ["native.txt"],
                        "no_build_isolation": True},
                "env": {"MAX_JOBS": "1", "TORCH_CUDA_ARCH_LIST": "7.5"},
            },
        },
        "steps": [
            {"name": "prepare", "environment": "prepare", "command": ["bash", "run_stage.sh", "prepare"]},
            {"name": "gpu", "environment": "train", "command": ["bash", "run_stage.sh", "gpu"]},
            {"name": "evaluate", "environment": "prepare",
             "command": ["bash", "run_stage.sh", "evaluate", "timeout" if case == "G4" else "success"]},
        ],
        "compute": {"gpu": "T4", "high_mem": False},
        "outputs": {"include": ["outputs/**", "outputs/**/*.bin"], "maximum_bytes": 1048576,
                    "completed": copy.deepcopy(GROUPS), "logs": [], "checkpoints": []},
        "limits": {"timeout_seconds": 120 if case == "G4" else 600,
                   "max_seconds": MAX_SECONDS, "max_runtimes": 1, "seed": 2026},
        "execution": {"runtime_version": "latest", "provider_backend": "legacy"},
    }
    if cache:
        value["environments"]["train"]["cache"] = True
        value["environments"]["train"]["cache_cpu"] = "exact"
    if execution:
        value["execution"].update(execution)
    return value


def recipe_file(root, case):
    return root / ("cached.colaml" if case in ("G2", "G3") else case.lower() + ".colaml")


def initialize(root, *, size=ASSET_BYTES, execution=None, suite_id=None):
    root.mkdir(parents=True, exist_ok=False)
    suite_id = suite_id or uuid.uuid4().hex
    require(len(suite_id) == 32 and all(c in "0123456789abcdef" for c in suite_id),
            "invalid suite identity")
    for name in FILES:
        path = root / "project" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / "project" / name, path)
    asset = make_asset(root / "synthetic.bin", suite_id, size)
    for case in ("G1", "G2", "G4"):
        save_answers(recipe_file(root, case), recipe(suite_id, case, execution=execution))
    sources = {name: file_sha(root / "project" / name) for name in FILES}
    recipes = {case: file_sha(recipe_file(root, case)) for case in CASES}
    atomic(root / "suite.json", {"schema": 1, "suite_id": suite_id, "asset": asset,
                                "project_files": sources, "recipes": recipes})
    return load(root / "suite.json")


def suite_metadata(root):
    meta = load(root / "suite.json")
    require(meta["schema"] == 1 and meta["asset"]["bytes"] == ASSET_BYTES, "not a full-size live suite")
    require(meta["project_files"] == {name: file_sha(root / "project" / name) for name in FILES},
            "suite project has changed")
    require(meta["recipes"] == {case: file_sha(recipe_file(root, case)) for case in CASES},
            "suite recipe has changed")
    require((root / "synthetic.bin").stat().st_size == ASSET_BYTES and
            file_sha(root / "synthetic.bin") == meta["asset"]["sha256"], "private input has changed")
    return meta


def frozen_plan(workspace, meta, case):
    journal = workspace / recipe_file(workspace.parent, case).with_suffix(".run").name
    plan = load(journal / "plan.json")
    workflow = load(workspace / "workflow.json")
    require(plan["directory"] == str(journal) and plan["job_id"] == workflow["job_id"], "plan identity differs")
    require(plan["gpu"] == "T4" and plan["high_mem"] is False and plan["max_attempts"] == 1
            and plan["max_seconds"] == MAX_SECONDS and plan["finalization_reserve_seconds"] == 60
            and plan["workload_timeout_seconds"] == (120 if case == "G4" else 600),
            "unexpected prepared execution bounds")
    require(plan["private_inputs"] == [{"target": TARGET, "bytes": ASSET_BYTES,
                                        "sha256": meta["asset"]["sha256"]}], "private input differs")
    require(plan["artifact_groups"] == GROUPS, "completion group policy differs")
    require(set(plan["environments"]) == {"prepare", "train"} and
            plan["environments"]["prepare"]["python"] == "3.10" and
            plan["environments"]["train"]["python"] == "3.12" and
            bool(plan["environments"]["train"].get("cache")) == (case in ("G2", "G3")) and
            not plan["environments"]["prepare"].get("cache"), "environment policy differs")
    require([step["name"] for step in plan["steps"]] == ["prepare", "gpu", "evaluate"] and
            all(step["command"][0:2] == ["bash", "run_stage.sh"] for step in plan["steps"]),
            "frozen shell stages differ")
    return journal, plan


def snapshot_root(snapshot, plan, journal, kind):
    require(snapshot_identity_valid(snapshot, plan, 1, kind), "invalid " + kind + " commit identity")
    path = Path(snapshot["local_directory"])
    require(path == journal / "artifacts" / snapshot["sha256"], "unexpected recovery directory")
    _verify_completed_outputs(snapshot, plan["job_id"])
    return path


def verify(root, case, meta=None):
    """Reverify all retained evidence. A cache miss is not a functional failure."""
    meta = meta or suite_metadata(root)
    workspace = root / case
    journal, plan = frozen_plan(workspace, meta, case)
    state = load(journal / "state.json")
    receipt = load(workspace / "integration-cli.json")
    summary = receipt["summary"] or {}
    checks, errors, saved = {}, {}, {}

    def check(name, action):
        try:
            checks[name] = bool(action())
        except Exception as exc:
            checks[name] = False
            errors[name] = type(exc).__name__

    expected_exit = 3 if case == "G4" else 0
    expected_reason = "workload_timeout" if case == "G4" else "success"
    expected_phase = "failed" if case == "G4" else "completed"
    expected_terminal = "job_failed" if case == "G4" else "success"
    attempts = state.get("attempts", [])
    attempt = attempts[0] if len(attempts) == 1 else {}
    names = [row["event"] for row in state.get("events", [])]
    plan_sha = digest(encoded(plan))

    def admission():
        intent = load(workspace / "integration-intent.json")
        standalone_ref, actual_ref = intent["preflight"], state["preflight"]
        standalone, actual = load(standalone_ref["path"]), load(actual_ref["path"])
        return (intent["plan_sha256"] == plan_sha
                and all(report["state"] == "passed" and report["plan_sha256"] == plan_sha
                        and report["job_id"] == plan["job_id"] and report["run_id"] == plan["run_id"]
                        and report["allocation_performed"] is False and report["upload_performed"] is False
                        and all(item["state"] == "passed" for item in report["checks"])
                        for report in (standalone, actual))
                and digest(encoded(standalone)) == standalone_ref["sha256"]
                and digest(encoded(actual)) == actual_ref["sha256"]
                and [item["name"] for item in standalone["checks"]] ==
                    [item["name"] for item in actual["checks"]] + ["client_cleanup"])
    check("same_plan_standalone_and_launch_preflight", admission)

    check("expected_cli_and_terminal_state", lambda:
          receipt["exit_code"] == expected_exit and receipt["plan_sha256"] == plan_sha
          and load(workspace / "cli-exit.json")["exit_code"] == expected_exit
          and state["phase"] == summary["state"] == expected_phase
          and state["reason"] == summary["reason"] == expected_reason
          and summary["job_id"] == plan["job_id"]
          and summary["run_success"] is (case != "G4")
          and summary["final_terminal_state"] == expected_terminal
          and summary["final_artifacts_status"] == summary["completed_outputs_status"] == "verified")
    check("one_owned_allocation_and_release", lambda:
          len(attempts) == 1 and attempt["number"] == 1 and attempt["released"] is True
          and names.count("allocation_intent") == names.count("runtime_allocated") ==
              names.count("owned_runtime_released") == 1
          and names.index("final_artifacts_verified") < names.index("owned_runtime_released"))
    check("actual_t4_hardware", lambda:
          state["hardware"]["state"] == "passed" and state["hardware"]["requested_gpu"] == "T4"
          and state["hardware"]["allocation_id"] == attempt["allocation_id"]
          and state["hardware"]["run_id"] == plan["run_id"]
          and state["hardware"]["job_id"] == plan["job_id"]
          and len(state["hardware"]["gpus"]) == 1
          and state["hardware"]["gpus"][0]["name"].upper().endswith("T4"))
    check("host_memory_observed", lambda:
          attempt["host_memory"]["attempt"] == 1
          and 0 <= attempt["host_memory"]["memory_available_bytes"] <= attempt["host_memory"]["memory_total_bytes"]
          and attempt["host_memory"]["memory_total_bytes"] > 0)
    check("journal_projection", lambda:
          [json.loads(row) for row in (journal / "events.ndjson").read_text().splitlines()] == state["events"])

    def final():
        path = snapshot_root(state["final"], plan, journal, "final")
        result = verify_final(path, plan["job_id"])
        saved.update(final=path, result=result)
        with zipfile.ZipFile(path / "artifacts.zip") as archive:
            expected = {"result.json"} | (set() if case == "G4" else SUCCESS)
            return result["terminal_state"] == expected_terminal and set(archive.namelist()) == expected
    check("verified_final_bundle", final)

    def completed():
        path = snapshot_root(state["artifacts"], plan, journal, "artifacts")
        saved["completed"] = path
        evidence, ref = terminal_completed_receipt(state["final"], plan, 1)
        expected = EARLY if case == "G4" else SUCCESS
        if (evidence != "reference" or ref != {key: state["artifacts"][key] for key in ("id", "bytes", "sha256")}
                or set(state["artifacts"]["commit"]["members"]) != expected):
            return False
        if case != "G4":
            with zipfile.ZipFile(saved["final"] / "artifacts.zip") as archive:
                return all(archive.read(name) == read_regular(path, name, 1048576) for name in expected)
        return not (path / PARTIAL_PATH).exists()
    check("exact_completed_head_and_output_bytes", completed)

    def private():
        result = saved["result"]
        verify_private_input_result(plan["private_inputs"], result)
        staging = state["private_input_staging"][TARGET]
        saved["private_staging"] = staging
        if case == "G1":
            return (staging["state"] == "published" and staging["confirmed_uploaded_bytes"] == ASSET_BYTES
                    or staging["state"] == "reused" and staging["confirmed_uploaded_bytes"] == 0)
        earlier = load(root / "G1" / recipe_file(root, "G1").with_suffix(".run").name / "state.json")
        return (staging["state"] == "reused" and staging["confirmed_uploaded_bytes"] == 0
                and state["private_input_receipts"][TARGET] == earlier["private_input_receipts"][TARGET])
    check("private_input_identity_and_reuse", private)

    def environments():
        result = saved["result"]
        evidence = result["environment"]["environments"]
        records = evidence["environments"]
        prep, train = records["prepare"], records["train"]
        saved.update(environments=records, environment_seconds=evidence["elapsed_seconds"])
        return (evidence["state"] == "ready" and prep["state"] == train["state"] == "ready"
                and prep["facts"]["python"].startswith("3.10.") and train["facts"]["python"].startswith("3.12.")
                and prep["facts"]["prefix"] != train["facts"]["prefix"]
                and train["facts"]["torch"] == {"version": "2.7.1+cu128", "cuda": "12.8"}
                and train["facts"]["cuda_compiler"]["version"] == "12.8"
                and not any(p["name"].lower().replace("_", "-") in ("torch", "colabcola-integrated-cuda")
                            for p in prep["facts"]["packages"])
                and any(p["name"].lower().replace("_", "-") == "colabcola-integrated-cuda" and p["version"] == "1.0.0"
                        for p in train["facts"]["packages"]))
    check("two_isolated_environments_and_installed_native_wheel", environments)

    def steps():
        rows = saved["result"]["steps"]
        saved["steps"] = rows
        if [row["name"] for row in rows] != ["prepare", "gpu", "evaluate"]:
            return False
        if [row["environment"] for row in rows] != ["prepare", "train", "prepare"]:
            return False
        for row, declared in zip(rows, plan["steps"], strict=True):
            if row["command"] != declared["command"]:
                return False
        if any(row["state"] != "success" or row["exit_code"] != 0 for row in rows[:2]):
            return False
        if case == "G4":
            return saved["result"]["failed_step"] == "evaluate" and rows[2]["state"] in ("running", "failed")
        return rows[2]["state"] == "success" and rows[2]["exit_code"] == 0
    check("ordered_packaged_bash_steps", steps)

    def numeric():
        path = saved["completed"]
        prep, gpu = (load(path / name / "report.json") for name in ("outputs/prepare", "outputs/gpu"))
        features = read_regular(path, "outputs/prepare/features.bin", 4096)
        values = read_regular(path, "outputs/gpu/values.bin", 8192)
        expected = b"".join((value + 1).to_bytes(2, "little") for value in features)
        saved.update(prep=prep, gpu=gpu)
        if not (prep["input_bytes"] == ASSET_BYTES and prep["input_sha256"] == meta["asset"]["sha256"]
                and digest(features) == prep["features_sha256"] == meta["asset"]["features_sha256"]
                and len(features) == 4096 and values == expected
                and digest(values) == gpu["values_sha256"] == meta["asset"]["values_sha256"]
                and gpu["elements"] == 4096 and gpu["maximum_absolute_error"] == 0
                and gpu["python"].startswith("3.12.") and prep["python"].startswith("3.10.")
                and gpu["prefix"] != prep["prefix"]
                and gpu["torch"] == "2.7.1+cu128" and gpu["torch_cuda"] == gpu["nvcc_version"] == "12.8"
                and gpu["host"]["compute_capability"] == "7.5"
                and gpu["library_bytes"] > 0 and len(gpu["library_sha256"]) == 64):
            return False
        if case != "G4":
            evaluation = load(path / "outputs/evaluate/report.json")
            return (evaluation["prefix"] == prep["prefix"] and evaluation["python"].startswith("3.10.")
                    and evaluation["elements"] == 4096 and evaluation["maximum_absolute_error"] == 0
                    and evaluation["values_sha256"] == digest(values))
        return True
    check("independently_verified_input_features_and_exact_gpu_values", numeric)

    def outcome():
        result = saved["result"]
        if case != "G4":
            return (result["process_exit_code"] == 0 and "discarded_outputs" not in result
                    and "output_recovery" not in summary)
        facts = result["execution"]
        report = summary["output_recovery"]
        rows = {row["path"]: row for row in report["files"]}
        if not (facts["reason"] == "workload_timeout" and facts["timeout_fired"] is True
                and facts["leader_reaped"] is True and facts["group_kill_sent"] is True
                and state["execution_diagnostics"]["execution"]["reason"] == "workload_timeout"
                and 119 <= facts["elapsed_seconds"] <= 135
                and result["outputs"] == []
                and report["inventory_state"] == "complete" and report["inventory_limitations"] == []
                and report["completed_output_evidence"] == "verified"
                and set(rows) == EARLY | {PARTIAL_PATH}
                and report["by_status"]["recovered"]["files"] == len(EARLY)
                and report["by_status"]["not_recovered"] == {"files": 1, "bytes": len(PARTIAL)}
                and report["by_status"]["unknown"]["files"] == report["by_status"]["version_uncertain"]["files"] == 0
                and rows[PARTIAL_PATH]["status"] == "not_recovered"
                and rows[PARTIAL_PATH]["sha256"] == digest(PARTIAL)
                and all(rows[name]["status"] == "recovered"
                        and rows[name]["sha256"] == file_sha(saved["completed"] / name) for name in EARLY)):
            return False
        return "G_EVALUATE_WAITING_FOR_TIMEOUT" in read_regular(saved["final"], "runtime/stdout.log", 8*1024**2).decode()
    check("success_or_exact_timeout_and_failed_output_reconciliation", outcome)

    cache = saved.get("environments", {}).get("train", {}).get("cache")
    train = saved.get("environments", {}).get("train", {})
    stages = [item.get("name") for item in train.get("stages", [])]
    cache_gate = "not_exercised"
    if case in ("G1", "G4"):
        check("uncached_native_provisioning", lambda: cache is None and "conda" in stages
              and "pip-packages" in stages and "pip-requirements-1" in stages)
        cache_gate = "not_requested"
    elif isinstance(cache, dict):
        if (case == "G2" and cache.get("state") == "miss" and cache.get("published") is True
                and type(cache.get("archive_bytes")) is int and 0 < cache["archive_bytes"] <= 4*1024**3
                and isinstance(cache.get("key"), str) and len(cache["key"]) == 64
                and "conda" in stages and "pip-requirements-1" in stages):
            cache_gate = "cold_published"
        elif case == "G3" and cache.get("state") == "hit" and cache.get("published") is False and stages == ["cache-restore"]:
            cache_gate = "warm_hit"
        else:
            cache_gate = "not_established"
    else:
        cache_gate = "not_established"

    result = saved.get("result", {})
    timing = {"controller_seconds": receipt.get("elapsed_seconds"),
              "runtime_seconds": result.get("duration_seconds"),
              "environment_seconds": saved.get("environment_seconds"),
              "train_setup_seconds": train.get("elapsed_seconds"),
              "train_stages": train.get("stages", []),
              "steps": saved.get("steps"),
              "cache": cache, "private_staging": saved.get("private_staging"),
              "allocated_seconds": (next((row["time"] for row in state["events"] if row["event"] == "owned_runtime_released"), 0)
                                    - attempt.get("allocated_at", 0)) if attempt.get("allocated_at") else None}
    # Compare resolved distributions/conda records without absolute prefix fields.
    resolved = {name: {key: rec["facts"].get(key) for key in ("python", "packages", "conda_packages")}
                for name, rec in saved.get("environments", {}).items()
                if isinstance(rec.get("facts"), dict)}
    report = {"case": case, "functional_pass": all(checks.values()), "checks": checks, "errors": errors,
              "cache_gate": cache_gate, "job_id": plan["job_id"], "plan_sha256": plan_sha,
              "run_id": plan["run_id"], "allocation_id": attempt.get("allocation_id"),
              "phase": state.get("phase"), "reason": state.get("reason"),
              "output_recovery": summary.get("output_recovery"), "gpu": saved.get("gpu"),
              "resolved": resolved, "timing": timing}
    atomic(workspace / "integration-acceptance.json", report)
    # Keep terminal evidence compact while retaining full resolved-package and
    # runtime-fingerprint data in the report for later exact comparisons.
    display = {key: value for key, value in report.items() if key not in ("resolved", "gpu", "timing")}
    display["gpu"] = {key: value for key, value in (report["gpu"] or {}).items() if key != "host"}
    display["timing"] = {key: value for key, value in timing.items() if key not in ("steps", "cache")}
    display["timing"]["cache"] = ({key: value for key, value in cache.items() if key != "runtime_fingerprint"}
                                  if isinstance(cache, dict) else None)
    display["evidence"] = str(workspace / "integration-acceptance.json")
    print(json.dumps(display, indent=2, sort_keys=True), flush=True)
    require(report["functional_pass"], "functional acceptance incomplete; inspect retained evidence")
    print(case + " FUNCTIONAL ACCEPTANCE PASSED; cache gate: " + cache_gate, flush=True)
    return report


def positive_reuses(build, publication, restore):
    delta = build - restore
    return math.floor(publication / delta) + 1 if delta > 0 else None


def comparison(root):
    reports = {case: load(root / case / "integration-acceptance.json") for case in CASES
               if (root / case / "integration-acceptance.json").is_file()}
    result = {"available_cases": list(reports), "functional_passes": {c: r["functional_pass"] for c, r in reports.items()},
              "cache_comparison": "not_established", "performance_claim": "none"}
    if all(c in reports for c in ("G1", "G2", "G3")):
        a, b, c = (reports[name] for name in ("G1", "G2", "G3"))
        cold, warm = b["timing"]["cache"] or {}, c["timing"]["cache"] or {}
        compatibility = (all(r["functional_pass"] for r in (a, b, c))
            and b["cache_gate"] == "cold_published" and c["cache_gate"] == "warm_hit"
            and a["job_id"] != b["job_id"] == c["job_id"]
            and len({r["allocation_id"] for r in (a, b, c)}) == 3
            and cold.get("key") and cold["key"] == warm.get("key")
            and cold.get("runtime_fingerprint") == warm.get("runtime_fingerprint")
            and b["gpu"]["library_sha256"] == c["gpu"]["library_sha256"])
        result["cache_comparison"] = "compatible_hit" if compatibility else "not_established"
        matched_control = bool(compatibility and a["gpu"]["host"] == b["gpu"]["host"] == c["gpu"]["host"]
                               and set(a["resolved"]) == {"prepare", "train"}
                               and a["resolved"] == b["resolved"] == c["resolved"])
        result["matched_uncached_control"] = matched_control
        if compatibility:
            build, publication, restore = (cold["cold_build_seconds"], cold["publish_seconds"],
                                           warm["setup_seconds"])
            result.update(cache_key=cold["key"], archive_bytes=cold["archive_bytes"],
                          cold_build_seconds=build, publication_seconds=publication, warm_setup_seconds=restore,
                          signed_savings_vs_publishing_build=build-restore,
                          positive_reuses_vs_publishing_build=positive_reuses(build, publication, restore),
                          note="One observation per case; a cache hit is not a general speedup claim.")
            if matched_control:
                control = a["timing"]["train_setup_seconds"]
                # Account for all of G2's actual setup overhead above G1, not just archive publication.
                overhead = b["timing"]["train_setup_seconds"] - control
                result.update(uncached_setup_seconds=control, signed_warm_savings_seconds=control-restore,
                              cold_overhead_vs_control_seconds=overhead,
                              positive_reuses_vs_uncached_control=positive_reuses(control, max(0, overhead), restore),
                              performance_claim="single matched observation only")
    atomic(root / "comparison.json", result)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return result


def invoke(args):
    started = time.monotonic()
    process = subprocess.run([sys.executable, "-m", "colabcola", *args], stdout=subprocess.PIPE, text=True)
    print(process.stdout, end="", flush=True)
    try:
        summary = json.loads(process.stdout)
    except ValueError:
        summary = None
    return {"exit_code": process.returncode, "summary": summary, "elapsed_seconds": time.monotonic() - started}


def require_unlaunched_workspace(workspace, journal, plan):
    """Permit a deliberate preflight retry, never a second allocation."""
    require(not workspace.is_symlink() and workspace.is_dir()
            and not journal.is_symlink() and journal.is_dir(), "unsafe prepared workspace")
    for name in ("integration-intent.json", "integration-cli.json", "integration-acceptance.json"):
        require(not os.path.lexists(workspace / name),
                "launch evidence already exists; inspect the original journal, never auto-rerun")
    state = load(journal / "state.json")
    require(state["phase"] == "prepared" and state["attempts"] == []
            and state.get("deadline") is None
            and all(row["event"].startswith("preflight_") for row in state["events"]),
            "workspace is not an unlaunched prepared case")
    previous = load(workspace / "cli-exit.json")
    require((previous.get("prepare_only") is True or previous.get("preflight_only") is True)
            and previous.get("phase") == "prepared" and previous.get("attempts") == 0
            and previous.get("job_id") == plan["job_id"]
            and previous.get("approval_sha256") == digest(encoded(plan)),
            "prior CLI evidence does not bind an unlaunched prepared case")


def run(root, case, profile, *, resume_prepared=False, allow_active_assignments=()):
    meta = suite_metadata(root)
    workspace = root / case
    if resume_prepared:
        require(workspace.is_dir(), "resume requires an existing prepared case")
        journal, plan = frozen_plan(workspace, meta, case)
        require_unlaunched_workspace(workspace, journal, plan)
    else:
        require(not os.path.lexists(workspace),
                "case already exists; use --resume-prepared only for an unlaunched prepared case, or verify")
    if case != "G1":
        require(load(root / "G1" / "integration-acceptance.json")["functional_pass"], "G1 not accepted")
    if case == "G3":
        cold = load(root / "G2" / "integration-acceptance.json")
        require(cold["functional_pass"] and cold["cache_gate"] == "cold_published",
                "G2 did not publish a verified cold cache; do not consume a speculative G3 allocation")
    args = ["run", "--profile", profile, "--colaml", str(recipe_file(root, case)),
            "--run-dir", str(workspace), "--non-interactive"]
    for endpoint in allow_active_assignments:
        args.extend(["--allow-active-assignment", endpoint])
    if not resume_prepared:
        require(invoke(args + ["--prepare-only"])["exit_code"] == 0, "prepare failed")
    journal, plan = frozen_plan(workspace, meta, case)
    require_unlaunched_workspace(workspace, journal, plan)
    if case == "G3":
        require(plan["job_id"] == cold["job_id"], "G3 job differs from G2")
    require(invoke(args + ["--preflight-only"])["exit_code"] == 0, "preflight failed; no allocation requested")
    state = load(journal / "state.json")
    require_unlaunched_workspace(workspace, journal, plan)
    require(state["preflight"]["state"] == "passed", "not a freshly admitted case")
    with (workspace / "integration-intent.json").open("x", encoding="utf-8") as stream:
        json.dump({"plan_sha256": digest(encoded(plan)), "preflight": state["preflight"],
                   "case": case}, stream)
    receipt = invoke(args)
    receipt["plan_sha256"] = digest(encoded(plan))
    atomic(workspace / "integration-cli.json", receipt)
    report = verify(root, case, meta)
    comparison(root)
    if case == "G2" and report["cache_gate"] != "cold_published":
        print("G2 CACHE PUBLICATION NOT ESTABLISHED; inspect timings and bounds before deciding G3.", flush=True)
    if case == "G3" and report["cache_gate"] != "warm_hit":
        print("G3 CACHE HIT NOT ESTABLISHED; no automatic replacement allocation.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "run", "verify", "compare"))
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--profile", default="default")
    parser.add_argument("--resume-prepared", action="store_true",
                        help="retry admission of an existing case with zero launch evidence")
    parser.add_argument("--allow-active-assignment", action="append", default=[],
                        help="explicitly permit a known concurrent assignment during both preflights")
    args = parser.parse_args()
    if args.action != "run" and (args.resume_prepared or args.allow_active_assignment):
        parser.error("resume and assignment overrides apply only to run")
    root = args.suite.resolve()
    if args.action == "init":
        print(json.dumps(initialize(root), indent=2), flush=True)
    elif args.action == "compare":
        comparison(root)
    else:
        require(args.case is not None, "--case is required")
        if args.action == "run":
            run(root, args.case, args.profile, resume_prepared=args.resume_prepared,
                allow_active_assignments=args.allow_active_assignment)
        else:
            verify(root, args.case)


if __name__ == "__main__":
    main()
