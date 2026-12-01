"""Offline checks of the G1–G4 acceptance fixture, no credentials or GPU."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

from colabcola.cli import main
from colabcola.invocation import load_job_invocation
from colabcola.bundle import build_bundle
from colabcola.lifecycle_io import digest

SOURCE = Path(__file__).resolve().parents[1] / "examples/integrated_gpu/suite.py"
spec = importlib.util.spec_from_file_location("integrated_gpu_suite", SOURCE)
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


class IntegratedGpuFixtureTests(unittest.TestCase):
    def test_four_cases_freeze_expected_recipe_differences_and_private_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "suite"
            meta = suite.initialize(root, size=8192, suite_id="1" * 32)
            self.assertEqual(meta["asset"]["bytes"], 8192)
            self.assertEqual(meta["asset"]["sha256"], digest((root / "synthetic.bin").read_bytes()))
            self.assertEqual(meta["recipes"]["G2"], meta["recipes"]["G3"])
            jobs, manifests = {}, {}
            for case in suite.CASES:
                with self.subTest(case=case):
                    job = Path(tmp) / (case + ".colajob")
                    stdout, stderr = io.StringIO(), io.StringIO()
                    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                        code = main(["package", "--colaml", str(suite.recipe_file(root, case)),
                                     "--output", str(job), "--non-interactive"])
                    self.assertEqual(code, 0, stderr.getvalue())
                    self.assertEqual(json.loads(stdout.getvalue())["warnings"], [])
                    bundle = build_bundle(load_job_invocation(job))
                    jobs[case] = bundle.job_id
                    manifest = json.loads(bundle.canonical_manifest_bytes)
                    manifests[case] = manifest
                    self.assertEqual(manifest["private_inputs"], [{"target": suite.TARGET,
                         "bytes": 8192, "sha256": meta["asset"]["sha256"]}])
                    self.assertNotIn(suite.TARGET, {item["path"] for item in manifest["files"]})
                    self.assertEqual(manifest["environments"]["prepare"]["python"], "3.10")
                    train = manifest["environments"]["train"]
                    self.assertEqual(train["python"], "3.12")
                    self.assertEqual(train["cuda"], "12.8")
                    self.assertEqual(train["pip"]["requirements"], ["native.txt"])
                    self.assertEqual(bool(train.get("cache")), case in ("G2", "G3"))
                    self.assertEqual([s["environment"] for s in manifest["steps"]], ["prepare", "train", "prepare"])
                    self.assertTrue(all(s["command"][:2] == ["bash", "run_stage.sh"] for s in manifest["steps"]))
                    self.assertEqual(manifest["managed_recovery"]["artifact_groups"], suite.GROUPS)
                    self.assertEqual(manifest["steps"][-1]["command"][-1], "timeout" if case == "G4" else "success")
                    self.assertEqual(manifest["run"]["timeout_seconds"], 120 if case == "G4" else 600)
            self.assertEqual(jobs["G2"], jobs["G3"])
            self.assertEqual(len(set(jobs.values())), 3)
            a, b = manifests["G1"], manifests["G2"]
            self.assertEqual(a["files"], b["files"])
            self.assertEqual(a["steps"], b["steps"])
            self.assertEqual(a["private_inputs"], b["private_inputs"])
            ac, bc = dict(a["environments"]["train"]), dict(b["environments"]["train"])
            for record in (ac, bc):
                record.pop("cache", None)
                record.pop("cache_cpu", None)
            self.assertEqual(ac, bc)

    def test_economics_does_not_claim_break_even_when_restore_is_slower(self):
        self.assertIsNone(suite.positive_reuses(33.1, 186.42, 71.95))
        self.assertIsNone(suite.positive_reuses(10, 0, 10))
        self.assertEqual(suite.positive_reuses(100, 200, 50), 5)
        self.assertEqual(suite.positive_reuses(100, 0, 50), 1)

    def test_unique_asset_blocks_reproducible_within_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            size = suite.BLOCK + 4096
            self.assertEqual(suite.make_asset(a, "2"*32, size), suite.make_asset(b, "2"*32, size))
            with a.open("rb") as stream:
                first = stream.read(4096)
                stream.seek(suite.BLOCK)
                self.assertNotEqual(first, stream.read(4096))
