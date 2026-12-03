"""Exercise the matched benchmark's offline packaging and comparison gates."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock
import zipfile

from colabcola.cli import main as colabcola
from examples.native_wheel_cache_t4 import t4_proof
from benchmarks.cache_economics import compare


class T4ProofTests(unittest.TestCase):
    def test_offline_control_and_cached_plans_share_everything_except_build_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            suite = root / "suite"
            helper = root / "token.json"
            helper.write_text('["must-not-run"]', encoding="ascii")

            def acquire(suite, target):
                target.mkdir()
                (target / "setup.py").write_text("from setuptools import setup\nsetup()\n", encoding="utf-8")

            def invoke(argv, *, check):
                status = colabcola(argv[3:])
                if check and status:
                    raise subprocess.CalledProcessError(status, argv)

            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
                    mock.patch.object(t4_proof, "acquire_source", side_effect=acquire) as source, \
                    mock.patch.object(t4_proof.subprocess, "run", side_effect=invoke) as command, \
                    mock.patch("colabcola.onboarding.execution_defaults",
                               return_value={"drive_parent": "fixture-parent", "token_command": helper}), \
                    mock.patch("colabcola.lifecycle.get_token", side_effect=AssertionError("offline")), \
                    mock.patch("colabcola.lifecycle_provider.provider_for_plan",
                               side_effect=AssertionError("offline")):
                for case in t4_proof.CASES:
                    args = ["t4_proof.py", "prepare", "--suite", str(suite), "--case", case]
                    with mock.patch.object(t4_proof.sys, "argv", args):
                        t4_proof.main()
                source.assert_called_once()
                self.assertEqual(command.call_count, 3)
                self.assertTrue(all(call.args[0][-1] == "--prepare-only" for call in command.call_args_list))
                control, cold, warm = (t4_proof.prepared_plan(suite / case, case) for case in t4_proof.CASES)
                t4_proof.compare_prepared(cold, control, False)
                t4_proof.compare_prepared(warm, cold, True)
                for journal, _, _ in (control, cold, warm):
                    self.assertEqual(json.loads((journal / "state.json").read_text())["attempts"], [])

    def test_conda_inventory_accepts_wrapped_micromamba_records_and_compares_only_conda_hashes(self):
        conda = {"name": "numpy", "version": "2.1.3", "build_string": "py312_0",
                 "channel": "conda-forge", "sha256": "a" * 64}
        pip = {"name": "torch", "version": "2.7.1+cu128", "build_string": "pypi_0",
               "channel": "pypi", "sha256": ""}
        expected = [("numpy", "2.1.3", "py312_0", "a" * 64)]
        self.assertEqual(t4_proof.conda_inventory({"packages": [pip, conda]}), expected)
        self.assertEqual(t4_proof.conda_inventory([conda]), expected)
        with self.assertRaisesRegex(ValueError, "hashes are incomplete"):
            t4_proof.conda_inventory({"packages": [dict(conda, sha256=""), pip]})
        with self.assertRaisesRegex(ValueError, "hashes are incomplete"):
            t4_proof.conda_inventory({"packages": [conda, dict(pip, channel="conda-forge")]})
        with self.assertRaisesRegex(ValueError, "empty or ambiguous"):
            t4_proof.conda_inventory({"packages": [pip]})
        with self.assertRaisesRegex(ValueError, "unexpected shape"):
            t4_proof.conda_inventory({"packages": "invalid"})

    def test_matching_rejects_another_image_or_raster(self):
        proof = {"case": "control", "run_id": "a", "allocation_id": "a", "endpoint": "a",
                 "baseline_facts": {"release": "image-a"}, "probe": {"numerics": {"pixels": 128}}}
        candidate = dict(proof, case="warm", run_id="b", allocation_id="b", endpoint="b")
        t4_proof.require_match(proof, candidate)
        with self.assertRaisesRegex(ValueError, "compatibility differs in release"):
            t4_proof.require_match(proof, dict(candidate, baseline_facts={"release": "image-b"}))
        with self.assertRaisesRegex(ValueError, "raster output differs"):
            t4_proof.require_match(proof, dict(candidate, probe={"numerics": {"pixels": 132}}))

    def test_matching_accounts_for_conda_python_relocation(self):
        python = {"name": "python", "version": "3.12.16", "build_string": "h5f976f7_0_cpython",
                  "sha256": "a" * 64}
        environment = {"elapsed_seconds": 10, "facts": {"packages": [], "conda_packages": [python]},
                       "stages": [{"name": "pip-requirements-1", "state": "success", "elapsed_seconds": 2}]}
        result = {"runtime": {"image_release": "image-a"},
                  "environment": {"environments": {"environments": {"probe": environment}}}}
        state = {"hardware": {"gpus": [{"name": "Tesla T4"}]}}
        probe = {"trial": "b" * 32, "host": {},
                 "numerics": {"backward_passed": True, "covered_pixels": 128, "raster_sha256": "c" * 64},
                 "toolchain": {"python": "3.12.16", "soabi": "cpython-312-x86_64-linux-gnu",
                               "interpreter_sha256": "d" * 64}}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "project").mkdir()
            (root / "project" / "trial.txt").write_text(probe["trial"], encoding="ascii")

            def verify_control(run_id):
                attempt = {"allocation_id": run_id, "endpoint": run_id}
                plan = {"job_id": run_id, "run_id": run_id}
                with zipfile.ZipFile(root / "artifacts.zip", "w") as archive:
                    archive.writestr("outputs/probe.json", json.dumps(probe))
                with mock.patch.object(t4_proof, "prepared_plan", return_value=(root, plan, None)), \
                        mock.patch.object(t4_proof, "verified_run", return_value=(state, attempt, root, result, 12)):
                    return t4_proof.verify_one(root, "control")

            before = verify_control("first")
            probe["toolchain"]["interpreter_sha256"] = "e" * 64
            after = verify_control("second")
            self.assertNotEqual(before["probe"]["toolchain"], after["probe"]["toolchain"])
            t4_proof.require_match(before, after)
            probe["toolchain"]["soabi"] = "different-abi"
            with self.assertRaisesRegex(ValueError, "compatibility differs in toolchain"):
                t4_proof.require_match(before, verify_control("second"))
            probe["toolchain"]["soabi"] = after["probe"]["toolchain"]["soabi"]
            python["sha256"] = "f" * 64
            with self.assertRaisesRegex(ValueError, "compatibility differs in conda"):
                t4_proof.require_match(before, verify_control("second"))
            environment["facts"]["conda_packages"] = [dict(python, name="another-package")]
            with self.assertRaisesRegex(ValueError, "Conda inventory is missing Python"):
                verify_control("second")

    def test_savings_count_cold_publication_overhead(self):
        measured = compare(60, 80, 50, warm_reuses=2)
        self.assertEqual(measured["signed_warm_savings_seconds"], 10)
        self.assertEqual(measured["net_savings_seconds"], 0)
        self.assertEqual(measured["break_even_warm_reuses"], 3)
