"""Exercise the M5 CPU proof's offline preparation and launch guards."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from colabcola.cli import main as colabcola
from examples.native_wheel_cache_cpu import cpu_proof


class CpuProofTests(unittest.TestCase):
    def test_prepare_freezes_cpu_recipe_without_contacting_provider(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            suite = root / "suite"
            calls = []
            helper = root / "token.json"
            helper.write_text('["must-not-run"]', encoding="ascii")

            def invoke(argv, *, check):
                calls.append(argv[3:])
                status = colabcola(argv[3:])
                if check and status:
                    raise subprocess.CalledProcessError(status, argv)

            args = ["cpu_proof.py", "prepare", "--suite", str(suite), "--case", "cold"]
            # Stub only the child entry point and use normal workflow packaging.
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
                    mock.patch.object(cpu_proof.sys, "argv", args), \
                    mock.patch.object(cpu_proof.subprocess, "run", side_effect=invoke), \
                    mock.patch("colabcola.onboarding.execution_defaults",
                               return_value={"drive_parent": "fixture-parent", "token_command": helper}), \
                    mock.patch("colabcola.lifecycle.get_token", side_effect=AssertionError("offline")), \
                    mock.patch("colabcola.lifecycle_provider.provider_for_plan",
                               side_effect=AssertionError("offline")):
                cpu_proof.main()
                cpu_proof.main()
                journal, plan = cpu_proof.prepared_plan(suite / "cold")
                self.assertEqual(plan["steps"][0]["command"], ["python", "probe.py"])
                self.assertEqual(json.loads((journal / "state.json").read_text())["attempts"], [])
                self.assertRegex((suite / "project" / "trial.txt").read_text().strip(), r"^[0-9a-f]{32}$")
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0][-1], "--prepare-only")
                (suite / "cold" / "m5-launch-intent.json").write_text("{}", encoding="ascii")
                with self.assertRaisesRegex(SystemExit, "prior launch"):
                    cpu_proof.main()

    def test_cold_accepts_verified_deduplication_and_reports_publication_failure(self):
        native = {"state": "miss", "built": True, "published": True,
                  "publication_state": "published", "wheel": {"bytes": 10}}
        for uploaded in (0, 5, 10):
            with self.subTest(uploaded=uploaded):
                cpu_proof.require_cold({"native_wheel": dict(native, confirmed_uploaded_bytes=uploaded)})
        for uploaded in (None, True, -1, 11):
            with self.subTest(uploaded=uploaded), self.assertRaisesRegex(ValueError, "uploaded="):
                cpu_proof.require_cold({"native_wheel": dict(native, confirmed_uploaded_bytes=uploaded)})
        failed = {"state": "miss", "built": True, "published": False, "publish_error": "TimeoutError"}
        with self.assertRaisesRegex(ValueError, "publish_error=TimeoutError"):
            cpu_proof.require_cold({"native_wheel": failed})

    def test_warm_requires_a_hit_and_identical_artifacts_on_a_distinct_runtime(self):
        native = {"state": "miss", "built": True, "published": True, "publication_state": "published",
                  "confirmed_uploaded_bytes": 10, "key": "a" * 64, "wheel": {"bytes": 10, "sha256": "b" * 64},
                  "installed": {"distribution": "fixture"}, "runtime_fingerprint": {"release": "fixture"}}
        cold = {"job_id": "same", "run_id": "cold", "allocation_id": "first", "endpoint": "cold-vm",
                "native_wheel": native, "probe": {"values": [3]}}
        warm = dict(cold, run_id="warm", allocation_id="second", endpoint="warm-vm",
                    native_wheel=dict(native, state="hit", built=False, published=False))
        cpu_proof.require_cold(cold)
        cpu_proof.require_warm(cold, warm)
        for changed in (dict(warm, endpoint="cold-vm"),
                        dict(warm, native_wheel=dict(warm["native_wheel"], state="miss", built=True)),
                        dict(warm, native_wheel=dict(warm["native_wheel"], wheel={"sha256": "c" * 64}))):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                cpu_proof.require_warm(cold, changed)
