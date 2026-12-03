"""Run or verify one case of the matched T4 wheel-cache benchmark."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import uuid
import zipfile

from colabcola import build_bundle
from colabcola.invocation import load_job_invocation
from colabcola.lifecycle_io import LifecycleError
from examples.native_wheel_cache_cpu.cpu_proof import (
    assert_unlaunched, launch_prepared, load, require, require_cold, require_warm, verified_run,
)
from benchmarks.cache_economics import compare


CASES = ("control", "cold", "warm")
SOURCE = "https://github.com/NVlabs/nvdiffrast.git"
REVISION = "253ac4fcea7de5f396371124af597e6cc957bfae"
SOURCE_MEMBERS = ("LICENSE.txt", "MANIFEST.in", "README.md", "pyproject.toml", "setup.py", "csrc", "nvdiffrast")


def acquire_source(suite, target):
    checkout = suite / "upstream"
    archive = suite / "native-source.tar"
    subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
    git = ["git", "-C", str(checkout)]
    subprocess.run(git + ["fetch", "--no-tags", "--depth=1", SOURCE, REVISION], check=True)
    observed = subprocess.check_output(git + ["rev-parse", "FETCH_HEAD"], text=True).strip()
    require(observed == REVISION, "upstream nvdiffrast revision differs")
    subprocess.run(git + ["archive", "--format=tar", "--output", str(archive), REVISION, *SOURCE_MEMBERS], check=True)
    with tarfile.open(archive, "r:") as stream:
        stream.extractall(target, filter="data")


def project_for(suite, case):
    project = suite / "project"
    ready = suite / "source-revision.txt"
    if not suite.exists() and case == "control":
        project.mkdir(parents=True)
        acquire_source(suite, project / "native")
        fixture = Path(__file__).resolve().parent
        shutil.copyfile(fixture / "probe.py", project / "probe.py")
        (project / "trial.txt").write_text(uuid.uuid4().hex + "\n", encoding="ascii")
        (project / "native.txt").write_text("./native\n", encoding="ascii")
        template = (fixture / "pipeline.colaml").read_text(encoding="utf-8")
        for name, directive in (("control", 'requirements = ["native.txt"]'),
                                ("cached", 'cached_builds = ["./native"]')):
            recipe = template.replace("no_build_isolation = true", "no_build_isolation = true\n" + directive)
            (project / (name + ".colaml")).write_text(recipe, encoding="utf-8")
        ready.write_text(REVISION + "\n", encoding="ascii")
    require(ready.is_file() and ready.read_text(encoding="ascii").strip() == REVISION,
            "suite source is incomplete or uses a different upstream revision")
    return project


def recipe_stem(case):
    return "control" if case == "control" else "cached"


def prepared_plan(workspace, case):
    stem = recipe_stem(case)
    journal = workspace / (stem + ".run")
    plan = load(journal / "plan.json")
    workflow = load(workspace / "workflow.json")
    job = workspace / (stem + ".colajob")
    require(workflow["job_file"] == job.name and plan["directory"] == str(journal)
            and workflow["job_id"] == plan["job_id"], "prepared job identity differs")
    require(plan["gpu"] == "T4" and plan["high_mem"] is False
            and plan["max_attempts"] == 1 and plan["max_seconds"] == 1800
            and plan["workload_timeout_seconds"] == 180 and plan["finalization_reserve_seconds"] == 60
            and plan["provider_backend"] == "legacy" and plan["fault_after_checkpoint"] is False,
            "T4 plan bounds differ")
    bundle = build_bundle(load_job_invocation(job))
    require(bundle.job_id == plan["job_id"], "frozen bundle differs from the launch plan")
    manifest = json.loads(bundle.canonical_manifest_bytes)
    require(set(plan["environments"]) == {"probe"}, "T4 plan must use one named environment")
    definition = plan["environments"]["probe"]
    pip = definition["pip"]
    require(definition["python"] == "3.12" and definition["cuda"] == "12.8"
            and definition["env"]["TORCH_CUDA_ARCH_LIST"] == "7.5" and not definition.get("cache"),
            "T4 environment or cache policy differs")
    require((pip.get("cached_builds", []), pip["requirements"]) ==
            (([], ["native.txt"]) if case == "control" else (["./native"], [])),
            "T4 build selection differs")
    return journal, plan, manifest


def comparable_manifest(manifest):
    value = deepcopy(manifest)
    pip = value["environments"]["probe"]["pip"]
    pip.pop("cached_builds", None)
    pip.pop("requirements", None)
    return value


def compare_prepared(current, reference, exact):
    _, plan, manifest = current
    _, other, other_manifest = reference
    require(all(plan[name] == other[name] for name in ("parent", "token_command", "runtime_version",
                                                       "provider_backend", "max_seconds", "max_attempts")),
            "plans differ in Drive scope, provider or limits")
    require(comparable_manifest(manifest) == comparable_manifest(other_manifest),
            "frozen inputs or provisioning changed beyond native build selection")
    require((plan["job_id"] == other["job_id"]) == exact, "unexpected job identity relationship")
    if exact:
        require(plan["files"] == other["files"], "frozen runtime code differs from the cold run")


def conda_inventory(value):
    # micromamba 2.10 wraps its JSON list and includes packages found by pip.
    rows = value.get("packages") if isinstance(value, dict) else value
    require(isinstance(rows, list) and all(isinstance(row, dict) for row in rows),
            "resolved Conda inventory has an unexpected shape")
    records = []
    for row in rows:
        if row.get("channel") == "pypi" and row.get("build_string") == "pypi_0":
            continue  # Python distribution names and versions are compared separately.
        record = tuple(row.get(key) for key in ("name", "version", "build_string", "sha256"))
        require(all(isinstance(part, str) and part for part in record)
                and re.fullmatch("[0-9a-f]{64}", record[-1]),
                "resolved Conda package hashes are incomplete")
        records.append(record)
    require(bool(records) and len({row[0] for row in records}) == len(records),
            "resolved Conda inventory is empty or ambiguous")
    return sorted(records)


def verify_one(suite, case):
    workspace = suite / case
    journal, plan, _ = prepared_plan(workspace, case)
    state, attempt, recovered, result, allocated = verified_run(
        workspace, journal, plan, "check-t4-rasterizer")
    gpu, = state["hardware"]["gpus"]
    require(gpu["name"].upper().endswith("T4"), "observed allocation was not a T4")
    with zipfile.ZipFile(recovered / "artifacts.zip") as archive:
        report = json.loads(archive.read("outputs/probe.json"))
    trial = (suite / "project" / "trial.txt").read_text(encoding="ascii").strip()
    require(re.fullmatch("[0-9a-f]{32}", trial) and report["trial"] == trial
            and report["numerics"]["backward_passed"] is True
            and 0 < report["numerics"]["covered_pixels"] < 1024
            and re.fullmatch("[0-9a-f]{64}", report["numerics"]["raster_sha256"]),
            "T4 numerical evidence differs")

    release = result["runtime"].get("image_release")
    require(re.fullmatch(r"[A-Za-z0-9_.-]{1,160}", release or ""), "runtime image release was not recorded")
    environment = result["environment"]["environments"]["environments"]["probe"]
    facts = environment["facts"]
    stages = {row["name"]: row for row in environment["stages"]}
    packages = sorted((item["name"], item["version"]) for item in facts["packages"])
    conda = conda_inventory(facts["conda_packages"])
    require(any(row[0] == "python" for row in conda), "resolved Conda inventory is missing Python")
    toolchain = dict(report["toolchain"])
    # Conda rewrites the executable's embedded prefix. The control uses a different job path,
    # so compare the Python archive across jobs and keep the exact executable hash in the probe
    # for the same-job cold/warm comparison.
    require(re.fullmatch("[0-9a-f]{64}", toolchain.pop("interpreter_sha256", "")),
            "Python executable hash was not recorded")
    native = None
    if case == "control":
        build = stages.get("pip-requirements-1", {})
        require(build.get("state") == "success" and not environment.get("native_wheels")
                and not environment.get("cache"), "control did not build the ordinary uncached requirement")
    else:
        native, = environment["native_wheels"]
        # Print cache evidence before requiring the verdict so fallback is visible.
        print(json.dumps({"case": case, "cache_state": native["state"], "cache_reason": native.get("reason"),
                          "publication_error": native.get("publish_error")}, indent=2), flush=True)
        installed, = native["installed"]["native_files"]
        require(installed == report["installed"], "installed extension evidence differs from the workload")
        fingerprint = native.get("runtime_fingerprint")
        if fingerprint:
            require(fingerprint["release"] == release, "cache and runtime report different image releases")

    return {"case": case, "job_id": plan["job_id"], "run_id": plan["run_id"],
            "allocation_id": attempt["allocation_id"], "endpoint": attempt["endpoint"],
            "elapsed_setup_seconds": environment["elapsed_seconds"], "allocated_seconds": allocated,
            "native_wheel": native, "probe": report,
            "baseline_facts": {"release": release, "packages": packages, "conda": conda,
                               "toolchain": toolchain, "host": report["host"]},
            "control_build_seconds": stages["pip-requirements-1"]["elapsed_seconds"] if case == "control" else None}


def require_match(control, candidate):
    for field in ("run_id", "allocation_id", "endpoint"):
        require(control[field] != candidate[field], f"the control and {candidate['case']} share a {field}")
    different = [field for field, value in control["baseline_facts"].items()
                 if candidate["baseline_facts"][field] != value]
    require(not different, "control compatibility differs in " + ", ".join(different))
    require(control["probe"]["numerics"] == candidate["probe"]["numerics"], "raster output differs from control")


def verify(suite, case):
    control = verify_one(suite, "control")
    accepted = [control]
    if case != "control":
        compare_prepared(prepared_plan(suite / "cold", "cold"), prepared_plan(suite / "control", "control"), False)
        cold = verify_one(suite, "cold")
        require_cold(cold)
        require_match(control, cold)
        accepted.append(cold)
    if case == "warm":
        compare_prepared(prepared_plan(suite / "warm", "warm"), prepared_plan(suite / "cold", "cold"), True)
        warm = verify_one(suite, "warm")
        require_warm(cold, warm)
        require_match(control, warm)
        accepted.append(warm)

    for proof in accepted:
        summary = {name: value for name, value in proof.items()
                   if name not in ("endpoint", "probe", "baseline_facts", "native_wheel")}
        if proof["native_wheel"] is not None:
            summary["native_wheel"] = {name: value for name, value in proof["native_wheel"].items()
                                       if name != "runtime_fingerprint"}
        summary["numerics"] = proof["probe"]["numerics"]
        print(json.dumps(summary, indent=2), flush=True)
    if case == "warm":
        timing = compare(*(proof["elapsed_setup_seconds"] for proof in accepted), warm_reuses=1)
        print(json.dumps({"matched_triplets": 1, "setup_timing": timing}, indent=2), flush=True)
    print(f"M5 T4 {case.upper()} ACCEPTED", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "verify"))
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--case", required=True, choices=CASES)
    parser.add_argument("--profile", default="default")
    args = parser.parse_args()
    suite = args.suite.resolve()
    case = args.case
    work = suite / case
    try:
        if args.action == "verify":
            verify(suite, case)
            return
        project = project_for(suite, case)
        control_plan = cold_plan = None
        if case != "control":
            control_plan = prepared_plan(suite / "control", "control")
            if args.action == "run":
                control = verify_one(suite, "control")
        if case == "warm":
            cold_plan = prepared_plan(suite / "cold", "cold")
            compare_prepared(cold_plan, control_plan, False)
            if args.action == "run":
                cold = verify_one(suite, "cold")
                require_cold(cold)
                require_match(control, cold)
        command = [sys.executable, "-m", "colabcola", "run", "--profile", args.profile,
                   "--colaml", str(project / (recipe_stem(case) + ".colaml")),
                   "--run-dir", str(work), "--non-interactive"]
        if cold_plan is not None:
            command.extend(["--expect-job-id", cold_plan[1]["job_id"]])
        if not os.path.lexists(work):
            subprocess.run(command + ["--prepare-only"], check=True)
        current = prepared_plan(work, case)
        journal, plan, _ = current
        if control_plan is not None:
            compare_prepared(current, control_plan, False)
        if cold_plan is not None:
            compare_prepared(current, cold_plan, True)
        if args.action == "prepare":
            assert_unlaunched(work, journal, plan)
            print(f"M5 T4 {case.upper()} PREPARED; no allocation", flush=True)
            return
        launch_prepared(command, work, journal, plan)
        verify(suite, case)
    except (OSError, ValueError, TypeError, KeyError, LifecycleError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"M5 T4 incomplete: {exc}") from exc


if __name__ == "__main__":
    main()
