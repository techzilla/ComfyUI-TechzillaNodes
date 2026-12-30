import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from core.session_store import SessionConflict, SessionStore


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = SessionStore(self.temp.name)
        self.session = self.store.create("Test session")

    def append(self, session=None, frames=12, metadata=None):
        session = session or self.store.active()
        stage = self.store.stage(session["id"])
        stage.write_bytes(b"completed media")
        return self.store.append(self.store.token(session), stage, {
            "width": 64, "height": 48, "frames": frames, "fps": 24,
            "audio_rate": None, "audio_channels": None,
        }, metadata)

    def test_persist_undo_redo_and_branch(self):
        first, a = self.append()
        second, b = self.append()
        revived = SessionStore(self.temp.name)
        self.assertEqual(revived.active()["head"], b["id"])
        undone = self.store.undo()
        self.assertEqual(undone["head"], a["id"])
        self.assertEqual(self.store.redo()["head"], b["id"])
        self.store.undo()
        branch, c = self.append()
        self.assertEqual(c["parent"], a["id"])
        self.assertEqual([t["id"] for t in self.store.timeline(branch)], [a["id"], c["id"]])
        self.assertIn(b["id"], branch["takes"])
        self.assertTrue(self.store.segment_path(branch["id"], b["id"]).is_file())
        chosen = self.store.use_take(b["id"])
        self.assertEqual([t["id"] for t in self.store.timeline(chosen)], [a["id"], b["id"]])
        self.assertEqual(self.store.view()["active"]["duration"], 1.0)

    def test_nonfinite_prompt_metadata_does_not_discard_take(self):
        prompt = {"123": {"inputs": {"values": [1.25, float("nan"), float("inf"), float("-inf"), {"seed": 42}]}}}
        session, take = self.append(metadata={"notes": "Keep this take", "prompt": prompt})
        saved = self.store.load(session["id"])
        values = saved["takes"][take["id"]]["metadata"]["prompt"]["123"]["inputs"]["values"]
        self.assertEqual(values, [1.25, None, None, None, {"seed": 42}])
        self.assertTrue(math.isnan(prompt["123"]["inputs"]["values"][1]))
        self.assertEqual(saved["head"], take["id"])
        self.assertTrue(self.store.segment_path(session["id"], take["id"]).is_file())
        manifest = self.store._manifest(session["id"]).read_text(encoding="utf-8")
        def reject_constant(value):
            self.fail(f"Nonstandard JSON constant: {value}")
        json.loads(manifest, parse_constant=reject_constant)

    def test_unserializable_optional_prompt_does_not_discard_take(self):
        prompt = {}
        prompt["cycle"] = prompt
        with self.assertLogs("core.session_store", level="WARNING"):
            session, take = self.append(metadata={"notes": "Still save", "prompt": prompt})
        saved = self.store.load(session["id"])
        metadata = saved["takes"][take["id"]]["metadata"]
        self.assertEqual(metadata["notes"], "Still save")
        self.assertIsNone(metadata["prompt"])
        self.assertEqual(saved["head"], take["id"])
        self.assertTrue(self.store.segment_path(session["id"], take["id"]).is_file())

    def test_stale_append_cannot_mutate_timeline(self):
        old = self.store.active()
        first, a = self.append()
        pending = self.store.stage(first["id"])
        pending.write_bytes(b"take")
        with self.assertRaises(SessionConflict):
            self.store.append(self.store.token(old), pending,
                {"width": 64, "height": 48, "frames": 10, "fps": 24})
        self.assertEqual(self.store.active()["head"], a["id"])

    def test_switch_session_rejects_pending_generation(self):
        first = self.store.active()
        second = self.store.create("Second")
        with self.assertRaises(SessionConflict):
            self.store.snapshot_for_token(self.store.token(first))
        self.assertEqual(self.store.select(first["id"])["name"], "Test session")
        self.assertNotEqual(first["id"], second["id"])

    def test_delete_active_session_removes_all_takes_and_previews(self):
        first, a = self.append()
        second, b = self.append()
        second = self.store.undo()
        preview = self.store.preview_path(second["id"], a["id"], True)
        preview.parent.mkdir()
        preview.write_bytes(b"preview")
        other = self.store.create("Keep this session")
        self.store.select(second["id"])
        exported = self.store.root / "export.mp4"
        exported.write_bytes(b"render")
        self.store.delete(second["id"], second["revision"])
        self.assertFalse(self.store._dir(second["id"]).exists())
        self.assertFalse((self.store.root / "active.json").exists())
        self.assertIsNone(self.store.active())
        self.assertEqual([item["id"] for item in self.store.list()], [other["id"]])
        self.assertTrue(self.store._dir(other["id"]).is_dir())
        self.assertEqual(exported.read_bytes(), b"render")
        fresh = self.store.active(create=True)
        self.assertNotIn(fresh["id"], [other["id"], second["id"]])
        with self.assertRaises(SessionConflict):
            self.store.snapshot_for_token(self.store.token(second))

    def test_delete_inactive_keeps_current_selection(self):
        other = self.store.create("Second")
        self.store.delete(self.session["id"], self.session["revision"])
        self.assertEqual(self.store.active_id(), other["id"])
        self.assertFalse(self.store._dir(self.session["id"]).exists())

    def test_delete_rejects_changed_revision_and_invalid_id(self):
        current, _ = self.append()
        with self.assertRaises(SessionConflict):
            self.store.delete(current["id"], self.session["revision"])
        with self.assertRaises(ValueError):
            self.store.delete("../outside", current["revision"])
        self.assertEqual(self.store.active_id(), current["id"])
        self.assertTrue(self.store._dir(current["id"]).exists())

    def test_delete_rename_failure_preserves_active_selection(self):
        with patch.object(Path, "rename", side_effect=PermissionError("file locked")):
            with self.assertRaises(PermissionError):
                self.store.delete(self.session["id"], self.session["revision"])
        self.assertEqual(self.store.active_id(), self.session["id"])
        self.assertTrue(self.store._manifest(self.session["id"]).is_file())

    def test_delete_retries_locked_files_without_exposing_partial_session(self):
        with patch("core.session_store.shutil.rmtree", side_effect=PermissionError("file locked")):
            self.store.delete(self.session["id"], self.session["revision"])
            self.assertFalse(self.store._dir(self.session["id"]).exists())
            self.assertIsNone(self.store.active())
            view = self.store.view()
            self.assertEqual(view["sessions"], [])
            self.assertIn("warning", view)
            self.assertEqual(len(list(self.store.root.glob(".deleting-*"))), 1)
        view = self.store.view()
        self.assertNotIn("warning", view)
        self.assertFalse(list(self.store.root.glob(".deleting-*")))

    def test_resolution_locked_and_path_validated(self):
        session, take = self.append()
        pending = self.store.stage(session["id"])
        pending.write_bytes(b"take")
        with self.assertRaises(ValueError):
            self.store.append(self.store.token(session), pending,
                {"width": 80, "height": 48, "frames": 12, "fps": 24})
        with self.assertRaises(ValueError):
            self.store.segment_path("../outside", take["id"])
        self.assertEqual(self.store.active()["head"], take["id"])


class DeleteRouteTests(unittest.TestCase):
    def setUp(self):
        from core import routes
        self.routes = routes
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = SessionStore(self.temp.name)
        self.session = self.store.create("Delete me")
        self.queue = SimpleNamespace(mutex=threading.RLock(), get_tasks_remaining=lambda: self.remaining)
        self.remaining = 0
        server = SimpleNamespace(PromptServer=SimpleNamespace(instance=SimpleNamespace(prompt_queue=self.queue)))
        for patcher in (patch.dict(sys.modules, {"server": server}),
                        patch.object(routes, "get_store", return_value=self.store)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.action = {"action": "delete", "session_id": self.session["id"], "revision": self.session["revision"]}

    def test_delete_action_rejects_queued_or_running_work(self):
        self.remaining = 1
        with self.assertRaisesRegex(SessionConflict, "running and queued"):
            self.routes._action(self.action)
        self.assertEqual(self.store.active_id(), self.session["id"])
        self.remaining = 0
        result = self.routes._action(self.action)
        self.assertIsNone(result["active"])
        self.assertEqual(result["sessions"], [])

    def test_delete_action_rejects_preview_generation(self):
        with self.routes._PREVIEW_LOCK:
            with self.assertRaisesRegex(SessionConflict, "preview"):
                self.routes._action(self.action)
        self.assertEqual(self.store.active_id(), self.session["id"])
        self.routes._action(self.action)
        self.assertIsNone(self.store.active())


if __name__ == "__main__":
    unittest.main()
