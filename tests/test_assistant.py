"""The built-in assistant, driven through the real SDK against a scripted local server."""
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import server
from copycat import runtime
from copycat.assistant import guide, settings
from copycat.assistant.loop import AssistantError, Cancelled, refine
from copycat.assistant.workbench import TOOLS, Workbench, apply_edit, definitions, PointerEdit
from copycat.motion import MotionFile, ROOT
from fake_claude import FakeClaude, call, sample_pixels

KEY = "sk-test-key-1234567890"


class Prompt(unittest.TestCase):
    def test_skill_rules_are_built_in(self):
        text = guide.system()
        skill = (guide.SKILL/"SKILL.md").read_text("utf8")
        for section in guide.SECTIONS:
            self.assertIn(guide.extract(skill, section), text)
        for page in guide.PRELOADED:
            self.assertIn(guide.page(page), text)
        self.assertEqual(text, guide.system())

    def test_every_linked_page_can_be_read(self):
        linked = set(re.findall(r"\b([A-Z_]+)\.md", guide.system()))-{"SKILL"}
        self.assertLessEqual(linked, set(guide.PAGES))

    def test_adapter_covers_the_commands_in_the_skill(self):
        text = guide.system()
        table = guide.ADAPTER
        for command in set(re.findall(r"node yoyo\.mjs ([\w-]+)", text)):
            with self.subTest(command=command):
                self.assertTrue(command in table or command == "models")
        for tool in re.findall(r"\b(view_frames|save_\w+|edit_\w+|inspect_\w+|get_schema|read_guide)\b", table):
            self.assertIn(tool, TOOLS)

    def test_tool_definitions(self):
        for tool in definitions():
            self.assertEqual(tool["input_schema"]["type"], "object")
            self.assertTrue(tool["description"] and hasattr(Workbench, tool["name"]))

    def test_pointer_edits_do_not_invent_places(self):
        data = {"tracks": [{"axle": {"turns": []}}]}
        apply_edit(data, PointerEdit(path="/tracks/0/axle/turns/-", value={"start": 1}))
        apply_edit(data, PointerEdit(path="/tracks/0/axle/turns/0/start", value=2))
        self.assertEqual(data["tracks"][0]["axle"]["turns"], [{"start": 2}])
        apply_edit(data, PointerEdit(path="/tracks/0/axle", op="remove"))
        self.assertEqual(data, {"tracks": [{}]})
        for path in ("/tracks/3", "/missing/key", "/tracks/x"):
            with self.assertRaises(ValueError):
                apply_edit(data, PointerEdit(path=path, value=1))


class Assistant(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.video, extract = sample_pixels("1A")
        cls.enterClassContext(patch("copycat.analysis.analyze.extract_pixels", extract))
        folder = ROOT/"calibrations"/server.assets.digest(cls.video)
        cls.layers = {n: json.loads((folder/(n+".json")).read_bytes())
                      for n in ("observations", "hypotheses", "constraints")}
        for key in ("observationsSha256", "version", "division"):
            cls.layers["hypotheses"].pop(key)
        cls.clip = MotionFile.model_validate_json(cls.video.with_suffix(".json").read_bytes()).expanded

    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))

    def claude(self, script, **options):
        if isinstance(script, list):
            turns = script
            script = lambda i, request: turns[min(i, len(turns)-1)]
        fake = FakeClaude(script, **options)
        self.addCleanup(fake.close)
        self.enterContext(patch.dict(os.environ, ANTHROPIC_BASE_URL=fake.url, NO_PROXY="127.0.0.1,localhost"))
        return fake

    def quick_solve(self):
        """Skip only the solver. Every other tool stays real."""
        def solve(bench, args):
            bench.attempts.append(dict(clip=self.clip))
            return json.dumps(dict(attempt=len(bench.attempts)))
        self.enterContext(patch.object(Workbench, "solve", solve))

    def run_refine(self, **options):
        return refine(self.video, "1A", self.folder, **{**dict(key=KEY, model="claude-opus-5-6", budget=5.), **options})

    def test_complete_analysis_with_the_real_solver(self):
        fake = self.claude([
            [call("view_frames", frames=[0, 8], crop=[600, 100, 300, 300]), call("inspect_candidates")],
            [call("save_observations", rows=self.layers["observations"]["observations"])],
            [call("save_project", hypotheses=self.layers["hypotheses"], constraints=self.layers["constraints"])],
            [call("solve")],
            [call("view_frames", frames=[100], overlay="solution"), call("inspect_motion", start=8, end=9)],
            [call("finish", attempt=1, summary="Done")]])
        stages = []
        result = self.run_refine(language="en", report=lambda **k: stages.append(k))
        self.assertTrue(result["complete"])
        self.assertEqual((result["summary"], result["clip"].source, len(result["clip"].frames)), ("Done", "agent", 190))
        self.assertGreater(result["cost"], 0)
        self.assertEqual(len(fake.requests), 6)
        first, last = fake.requests[0], fake.requests[-1]
        self.assertEqual(first["model"], "claude-opus-5-6")
        self.assertIn("English", json.dumps(first["messages"]))
        for before, after in zip(fake.requests, fake.requests[1:]):
            # Thinking blocks and the prompt cache both need an unchanged history.
            self.assertEqual(before["messages"], after["messages"][:len(before["messages"])])
            self.assertEqual((before["system"], before["tools"]), (after["system"], after["tools"]))
        results = [b for m in last["messages"] if m["role"] == "user" for b in m["content"]
                   if isinstance(b, dict) and b["type"] == "tool_result"]
        self.assertFalse([r for r in results if r["is_error"]])
        self.assertIn('"valid":true', json.dumps(results).replace("\\", ""))
        self.assertIn("coverage", json.dumps(results))
        self.assertTrue(all(0 < s["progress"] <= 95 for s in stages))
        self.assertNotIn(KEY, json.dumps(fake.requests))

    def test_tool_errors_go_back_to_claude(self):
        self.quick_solve()
        fake = self.claude([[call("view_frames", frames=[9999]), call("nonsense"), call("finish", attempt=1, summary="x")],
                            [call("save_project", hypotheses={}, constraints={})],
                            [call("solve")], [call("finish", attempt=1, summary="ok")]])
        self.assertTrue(self.run_refine()["complete"])
        errors = fake.requests[1]["messages"][-1]["content"]
        self.assertEqual([r["is_error"] for r in errors], [True]*3)
        self.assertIn('"valid":false', fake.requests[2]["messages"][-1]["content"][0]["content"])

    def test_budget_keeps_the_last_solve(self):
        self.quick_solve()
        fake = self.claude([[call("solve")], [call("inspect_candidates")]], tokens=20_000)
        result = self.run_refine(budget=1.)
        self.assertEqual((result["complete"], result["summary"]), (False, "已达到费用上限"))
        self.assertEqual(len(fake.requests), 3)     # 0.48 USD each
        with self.assertRaisesRegex(AssistantError, "已达到费用上限，尚未得到可用回放"):
            fake.script = lambda i, request: [call("inspect_candidates")]
            self.folder = Path(self.enterContext(TemporaryDirectory()))
            self.run_refine(budget=.5)

    def test_stopping_early_is_reminded_once(self):
        fake = self.claude([[dict(type="text", text="All done")]])
        with self.assertRaisesRegex(AssistantError, "提前停止"):
            self.run_refine()
        self.assertEqual(len(fake.requests), 2)

    def test_api_errors_and_cancellation(self):
        self.claude([(401, "invalid x-api-key")])
        with self.assertRaisesRegex(AssistantError, "Key 无效"):
            self.run_refine()
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        fake = self.claude([(400, "Your credit balance is too low")])
        with self.assertRaises(AssistantError) as caught:
            self.run_refine()
        self.assertIn("credit balance", caught.exception.detail)
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        with self.assertRaises(Cancelled):
            self.run_refine(cancelled=lambda: True)
        self.assertEqual(len(fake.requests), 1)

    def test_long_video_is_refused_before_any_request(self):
        fake = self.claude([])
        with patch("copycat.assistant.workbench.MAX_FRAMES", 100), self.assertRaisesRegex(ValueError, "30 秒"):
            self.run_refine()
        self.assertFalse(fake.requests)

    def service(self):
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("ANTHROPIC_API_KEY", None)
        self.enterContext(patch.object(runtime, "STATE", self.folder/".yoyo"))
        self.enterContext(patch.object(server, "DATA", self.folder/"data"))
        self.enterContext(patch.object(server, "jobs", {}))
        server.DATA.mkdir()
        return TestClient(server.app)

    def wait(self, client, key):
        for _ in range(600):
            row = client.get("/api/jobs/"+key).json()
            if "clip" in row or "error" in row:
                return row
            time.sleep(.05)
        self.fail("Timed out")

    def test_key_is_checked_stored_and_never_returned(self):
        client = self.service()
        fake = self.claude([])
        url = "/api/assistant"
        self.assertFalse(client.get(url).json()["configured"])
        self.assertEqual(client.put(url, json={"key": "sk-bad-key-000000"}).status_code, 422)
        self.assertFalse(client.get(url).json()["configured"])
        saved = client.put(url, json={"key": KEY, "model": "claude-sonnet-5-6", "budget": 2})
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertEqual(fake.keys[-1], KEY)
        self.assertEqual((saved.json()["hint"], saved.json()["model"], saved.json()["budget"]),
                         ("7890", "claude-sonnet-5-6", 2))
        for page in (saved, client.get(url), client.get("/api/status")):
            self.assertNotIn(KEY, page.text)
        self.assertTrue(client.get("/api/status").json()["assistant"])
        if os.name == "posix":
            self.assertEqual((runtime.STATE/settings.FILE).stat().st_mode & 0o077, 0)
        self.assertEqual(client.put(url, json={"budget": 0}).status_code, 422)
        self.assertEqual(client.put(url, json={"key": KEY}, headers={"Origin": "https://example.org"}).status_code, 403)
        self.assertFalse(client.delete(url+"/key").json()["configured"])
        self.assertEqual(client.get(url).json()["budget"], 2)

    def test_refinement_is_saved_as_a_revision(self):
        self.quick_solve()
        client = self.service()
        with self.video.open("rb") as stream:
            original = server.save_pair(stream, self.video.with_suffix(".json").read_bytes(), example=True)
        url = f"/api/clips/{original['id']}/refine"
        self.assertEqual(client.post(url).status_code, 409)
        settings.save(key=KEY)
        self.claude([[call("solve")], [call("finish", attempt=1, summary="ok")]])
        key = client.post(url).json()["id"]
        row = self.wait(client, key)["clip"]
        self.assertEqual((row["parentId"], row["name"], row["video"]), (original["id"], original["name"], True))
        self.assertEqual((row["assistant"]["summary"], row["assistant"]["complete"]), ("ok", True))
        self.assertEqual({p.name for p in (server.DATA/key).iterdir()}, {"motion.json", "meta.json"})
        self.assertEqual(len(server.clips()), 2)
        self.assertIsNone(client.get("/api/status").json()["refining"])

    def test_failed_and_cancelled_refinements_leave_nothing_behind(self):
        client = self.service()
        with self.video.open("rb") as stream:
            original = server.save_pair(stream, self.video.with_suffix(".json").read_bytes(), example=True)
        url = f"/api/clips/{original['id']}/refine"
        settings.save(key=KEY)
        self.claude([(400, "Your credit balance is too low")])
        key = client.post(url).json()["id"]
        row = self.wait(client, key)
        self.assertIn("credit balance", row["detail"])
        self.assertFalse((server.DATA/key).exists())

        def slow(i, request):
            time.sleep(.05)
            return [call("inspect_candidates")]
        self.claude(slow)
        key = client.post(url).json()["id"]
        self.assertEqual(client.post(url).status_code, 409)
        self.assertEqual(client.get("/api/status").json()["refining"], key)
        self.assertEqual(client.delete("/api/jobs/"+key).status_code, 202)
        self.assertEqual(self.wait(client, key)["error"], "已取消 AI 精修")
        self.assertFalse((server.DATA/key).exists())
        self.assertEqual([r["id"] for r in server.clips()], [original["id"]])
