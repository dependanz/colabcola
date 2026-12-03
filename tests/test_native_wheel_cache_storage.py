"""M1: exercise real DriveStore and private-asset requests, no cloud or GPU.

The wheel payload here is arbitrary bytes: M2 independently verifies wheel
format/tags and compatibility before installation. These tests concern storage.
"""
from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from colabcola import lifecycle_io as lio
from test_private_assets import AssetDriveHTTP


class NativeWheelCacheStorageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        remote = self.root / "remote"
        remote.mkdir()
        self.drive = AssetDriveHTTP(remote)
        self.key = "a" * 64
        self.source = self.root / "fixture-1.0-cp312-cp312-linux_x86_64.whl"
        self.body = bytes(range(195))
        self.source.write_bytes(self.body)
        self.wheel = {"filename": self.source.name, "bytes": len(self.body),
                      "sha256": lio.digest(self.body)}
        self.deadline = time.time() + 60
        patch = mock.patch.object(lio, "CHUNK_BYTES", 64)
        patch.start()
        self.addCleanup(patch.stop)

    def storage(self, parent="private-parent"):
        return lio.NativeWheelCacheStorage(parent, lambda: "test-lease",
                                           store_factory=self.drive.factory)

    def publish(self, **changes):
        params = {"key": self.key, "source": self.source, "wheel": self.wheel,
                  "build_seconds": 12.5, "deadline": self.deadline}
        params.update(changes)
        return self.storage().publish(**params)

    def restore(self, key=None, parent="private-parent", name="download"):
        destination = self.root / name
        destination.mkdir(exist_ok=True)
        return self.storage(parent).restore(key or self.key, destination, self.deadline)

    def test_commit_last_roundtrip_and_independent_namespaces(self):
        self.assertIsNone(self.storage().inspect(self.key, self.deadline))
        published = self.publish()
        self.assertEqual(published["state"], "published")
        self.assertEqual(published["confirmed_uploaded_bytes"], len(self.body))
        commit = published["commit"]
        self.assertEqual(commit["key"], self.key)
        self.assertEqual(commit["wheel"], self.wheel)
        self.assertEqual(commit["build_seconds"], 12.5)
        writes = [row for row in self.drive.events if row[0] == "put"]
        self.assertEqual([row[1] for row in writes],
                         [lio.PRIVATE_ASSET_KIND_PREFIX + "member"] * 4 +
                         [lio.PRIVATE_ASSET_KIND_PREFIX + "commit",
                          lio.NATIVE_WHEEL_CACHE_KIND_PREFIX + "commit"])
        for row in writes:
            self.assertIn(("get", row[1], row[2]), self.drive.events)
            self.assertLess(self.drive.events.index(row),
                            self.drive.events.index(("get", row[1], row[2])))
        self.assertLess(self.drive.events.index(("get", writes[-2][1], writes[-2][2])),
                        self.drive.events.index(writes[-1]))
        self.source.unlink()
        before = len(self.drive.events)
        restored = self.restore()
        self.assertEqual(restored["state"], "restored")
        self.assertEqual(restored["reference"], published["reference"])
        self.assertEqual((self.root / "download" / self.wheel["filename"]).read_bytes(), self.body)
        self.assertFalse(any(row[0] == "put" for row in self.drive.events[before:]))
        self.assertIsNone(self.restore(key="b" * 64, name="other-key"))
        self.assertIsNone(self.restore(parent="other-parent", name="other-account-scope"))
        with self.assertRaises(lio.LifecycleError):
            self.restore()  # Never overwrite the destination.
        self.assertEqual((self.root / "download" / self.wheel["filename"]).read_bytes(), self.body)

    def test_index_failure_preserves_asset_without_exposing_hit(self):
        self.drive.fail_kind = lio.NATIVE_WHEEL_CACHE_KIND_PREFIX + "commit"
        with self.assertRaises(lio.LifecycleError):
            self.publish()
        self.assertIsNone(self.restore())
        self.assertFalse((self.root / "download" / self.wheel["filename"]).exists())
        self.drive.fail_kind = None
        before = len(self.drive.events)
        published = self.publish()
        self.assertEqual(published["confirmed_uploaded_bytes"], 0)
        self.assertEqual([row[1] for row in self.drive.events[before:] if row[0] == "put"],
                         [lio.NATIVE_WHEEL_CACHE_KIND_PREFIX + "commit"])
        self.assertEqual(self.restore()["commit"]["wheel"], self.wheel)

    def test_payload_failure_prevents_index_publication(self):
        self.drive.fail_kind = lio.PRIVATE_ASSET_KIND_PREFIX + "member"
        with self.assertRaises(lio.LifecycleError):
            self.publish()
        self.assertIsNone(self.storage().inspect(self.key, self.deadline))
        self.assertFalse(any(row[0] == "put" for row in self.drive.events))

    def test_identical_index_reuse_and_different_artifact_conflict(self):
        first = self.publish()
        before = len(self.drive.events)
        reused = self.publish(build_seconds=17)
        self.assertEqual(reused["state"], "already_published")
        self.assertEqual(reused["reference"], first["reference"])
        self.assertEqual(reused["confirmed_uploaded_bytes"], 0)
        self.assertFalse(any(row[0] == "put" for row in self.drive.events[before:]))
        self.source.write_bytes(b"different")
        second = {**self.wheel, "bytes": 9, "sha256": lio.digest(b"different")}
        with self.assertRaisesRegex(lio.LifecycleError, "different artifact"):
            self.publish(wheel=second)
        self.assertEqual(self.restore()["commit"]["wheel"], self.wheel)

    def test_shared_parent_index_and_asset_are_refused(self):
        self.drive.shared_parent = True
        with self.assertRaisesRegex(lio.LifecycleError, "owned, unshared"):
            self.publish()
        self.assertFalse(self.drive.objects)
        self.drive.shared_parent = False
        row = self.publish()
        index_id = row["reference"]["id"]
        asset_id = row["commit"]["asset_reference"]["id"]
        for object_id in (index_id, asset_id):
            with self.subTest(object_id=object_id):
                self.drive.objects[object_id]["shared"] = True
                with self.assertRaises(lio.LifecycleError):
                    self.restore()
                self.assertFalse((self.root / "download" / self.wheel["filename"]).exists())
                self.drive.objects[object_id]["shared"] = False

    def test_index_key_and_forged_asset_reference_rejected(self):
        row = self.publish()
        index_id = row["reference"]["id"]
        commit = row["commit"]
        for change in ({"key": "b" * 64},
                       {"asset_reference": {**commit["asset_reference"], "id": "foreign-object"}},
                       {"wheel": {**self.wheel, "filename": "../escape.whl"}},
                       {"wheel": {**self.wheel, "bytes": True}},
                       {"schema": True}, {"build_seconds": -1}):
            with self.subTest(change=change):
                self.drive.rewrite(index_id, {**commit, **change})
                with self.assertRaises(lio.LifecycleError):
                    self.restore()
                self.assertFalse((self.root / "download" / self.wheel["filename"]).exists())
        self.assertFalse(any(row[0] == "get" and row[-1] == "foreign-object"
                             for row in self.drive.events))

    def test_corrupt_chunk_never_exposes_wheel_or_claims_hit(self):
        row = self.publish()
        asset = self.storage().assets.inspect(
            {"bytes": self.wheel["bytes"], "sha256": self.wheel["sha256"]},
            self.deadline, reference=row["commit"]["asset_reference"])
        self.drive.corrupt.add(asset["commit"]["chunks"][0]["id"])
        with self.assertRaisesRegex(lio.LifecycleError, "integrity mismatch"):
            self.restore()
        self.assertFalse((self.root / "download" / self.wheel["filename"]).exists())
        self.assertFalse(list((self.root / "download").glob(".private-asset-*")))

    def test_existing_corrupt_payload_is_not_indexed_under_new_key(self):
        identity = {"bytes": self.wheel["bytes"], "sha256": self.wheel["sha256"]}
        asset = self.storage().assets.ensure(self.source, identity, self.deadline)
        self.drive.corrupt.add(asset["commit"]["chunks"][0]["id"])
        with self.assertRaises(lio.LifecycleError):
            self.publish()
        self.assertIsNone(self.storage().inspect(self.key, self.deadline))

    def test_invalid_identity_source_or_deadline_never_writes(self):
        for change in ({"key": "../key"}, {"deadline": float("inf")},
                       {"deadline": time.time() - 1}, {"build_seconds": True},
                       {"build_seconds": 10**400},
                       {"wheel": {**self.wheel, "bytes": lio.NATIVE_WHEEL_CACHE_BYTES + 1}},
                       {"wheel": {**self.wheel, "filename": "../" + self.source.name}},
                       {"wheel": {**self.wheel, "filename": "ordinary.txt"}},
                       {"wheel": {**self.wheel, "filename": "NUL.foo-1-cp312-cp312-linux_x86_64.whl"}},
                       {"wheel": {**self.wheel, "sha256": "f" * 64}}):
            with self.subTest(change=change):
                with self.assertRaises((lio.LifecycleError, TimeoutError)):
                    self.publish(**change)
        self.assertFalse(self.drive.objects)

    def test_nonregular_source_rejected_before_remote_access(self):
        self.source.unlink()
        self.source.mkdir()
        with self.assertRaisesRegex(lio.LifecycleError, "matching regular file"):
            self.publish()
        self.assertFalse(self.drive.events)

    def test_symlink_source_rejected_before_remote_access(self):
        target = self.root / "outside-wheel"
        target.write_bytes(self.body)
        self.source.unlink()
        try:
            self.source.symlink_to(target)
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation unavailable")
        with self.assertRaisesRegex(lio.LifecycleError, "matching regular file"):
            self.publish()
        self.assertFalse(self.drive.events)

    def test_windows_ctime_semantics_preserve_object_and_mutation_checks(self):
        fields = dict(st_dev=10, st_ino=25, st_size=195, st_mtime_ns=200,
                      st_birthtime_ns=100)
        path = SimpleNamespace(**fields, st_ctime_ns=100)
        descriptor = SimpleNamespace(**fields, st_ctime_ns=201)
        identity = lio._native_wheel_stat_identity
        self.assertEqual(identity(path, cross_api=True, windows=True),
                         identity(descriptor, cross_api=True, windows=True))
        self.assertNotEqual(identity(path, cross_api=True, windows=False),
                            identity(descriptor, cross_api=True, windows=False))
        for key, value in (("st_dev", 11), ("st_ino", 26), ("st_size", 196),
                           ("st_mtime_ns", 201), ("st_birthtime_ns", 101)):
            with self.subTest(key=key):
                changed = SimpleNamespace(**{**vars(descriptor), key: value})
                self.assertNotEqual(identity(path, cross_api=True, windows=True),
                                    identity(changed, cross_api=True, windows=True))
        changed = SimpleNamespace(**{**vars(descriptor), "st_ctime_ns": 202})
        self.assertNotEqual(identity(descriptor, windows=True), identity(changed, windows=True))
        with self.assertRaisesRegex(lio.LifecycleError, "identity unavailable"):
            identity(SimpleNamespace(**{**vars(descriptor), "st_birthtime_ns": None}),
                     cross_api=True, windows=True)

    def test_existing_index_with_corrupt_payload_cannot_claim_reuse(self):
        row = self.publish()
        asset = self.storage().assets.inspect(
            {"bytes": self.wheel["bytes"], "sha256": self.wheel["sha256"]},
            self.deadline, reference=row["commit"]["asset_reference"])
        self.drive.corrupt.add(asset["commit"]["chunks"][0]["id"])
        before = len(self.drive.events)
        with self.assertRaises(lio.LifecycleError):
            self.publish()
        self.assertFalse(any(e[0] == "put" for e in self.drive.events[before:]))

    def test_shared_or_foreign_catalogue_refused_before_payload_read(self):
        self.publish()
        self.drive.outside = True
        before = len(self.drive.events)
        with self.assertRaises(lio.LifecycleError):
            self.restore()
        self.assertFalse(any(row[0] == "get" and row[1] == lio.PRIVATE_ASSET_KIND_PREFIX + "member"
                             for row in self.drive.events[before:]))
        self.assertFalse((self.root / "download" / self.wheel["filename"]).exists())


if __name__ == "__main__":
    unittest.main()
