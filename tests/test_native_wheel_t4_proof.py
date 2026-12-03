"""Exercise the matched benchmark's offline packaging and comparison gates."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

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

    def test_savings_count_cold_publication_overhead(self):
        measured = compare(60, 80, 50, warm_reuses=2)
        self.assertEqual(measured["signed_warm_savings_seconds"], 10)
        self.assertEqual(measured["net_savings_seconds"], 0)
        self.assertEqual(measured["break_even_warm_reuses"], 3)
