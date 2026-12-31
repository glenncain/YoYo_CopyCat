from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import time
from typing import get_args
import unittest
from unittest.mock import patch
from io import BytesIO
import hashlib
from fastapi.testclient import TestClient

import server
from copycat import runtime, updates

import package_release
from copycat.motion import DIVISIONS, Division, ROOT


class Distribution(unittest.TestCase):
    def test_manifest_matches_protocol_and_solver_capabilities(self):
        self.assertEqual(set(DIVISIONS), set(get_args(Division)))
        self.assertEqual({k:v["calibrationMode"] for k,v in DIVISIONS.items()},
                         {"1A":"layered","2A":"layered","3A":"layered","4A":"layered","5A":"layered"})
        self.assertEqual({k for k,v in DIVISIONS.items() if v.get("pairedCords")},{"2A","3A"})
        self.assertEqual({k for k,v in DIVISIONS.items() if v.get("looping")},{"2A"})
        for key, expected in {
            "lengthSolver": set(DIVISIONS),
            "surfacePlayback": set(DIVISIONS),
            "counterweight": {"5A"},
            "freeEnd": {"4A"},
        }.items():
            self.assertEqual({d for d, spec in DIVISIONS.items() if spec[key]}, expected)

    def test_agent_entry_point_handles_paths_without_shell_expansion(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / "中文 & (1) 摘要.json"
            cmd = ["node", ROOT/"yoyo.mjs", "summarize", "tests/fixtures/motion.json", "-o", output]
            subprocess.run(cmd, cwd=folder, check=True, capture_output=True, timeout=60)
            self.assertEqual(json.loads(output.read_bytes())["division"], "1A")
            self.assertNotEqual(subprocess.run(cmd, cwd=folder, capture_output=True, timeout=60).returncode, 0)

    def test_offline_bundle_whitelist(self):
        names = {file.relative_to(ROOT).as_posix() for file in package_release.runtime_files()}
        self.assertTrue({"web/logo.png", "web/sample.mjs", "web/groove.js", "agent/template.md",
                         "skills/yoyo-analysis/SKILL.md", "LICENSE"} <= names)
        self.assertFalse(any(n.startswith(("data/", ".yoyo/", "scratch/", "replays/")) for n in names))
        self.assertEqual({n for n in names if n.startswith("resources/")},
                         {f"resources/examples/{d}.{ext}" for d in DIVISIONS for ext in ("json", "mp4")})


class Closing(unittest.TestCase):
    def test_a_half_loaded_video_cannot_keep_the_app_open(self):
        with TemporaryDirectory() as folder:
            video = Path(folder) / "preview.mp4"
            with video.open("wb") as stream:
                stream.truncate(64 * 1024**2)
            sockets = []
            create = socket.create_server
            def listen(*args, **kwargs):
                sockets.append(create(*args, **kwargs))
                return sockets[-1]
            with patch.multiple(runtime, STATE=Path(folder)/".yoyo", HOME=Path(folder), BOOTSTRAP=Path(folder)/"b.md"), \
                    patch.multiple(server, seed_examples=lambda: None, queue=ThreadPoolExecutor(1), CLOSING=1), \
                    patch.object(server.assets, "directory", return_value=Path(folder)), \
                    patch.object(server, "folder", return_value=Path(folder)), \
                    patch.object(server.socket, "create_server", side_effect=listen):
                (Path(folder) / "meta.json").write_text('{"assetId": "a"}', "utf8")
                service = Thread(target=server.start, args=(0, False), daemon=True)
                service.start()
                for _ in range(100):
                    if session := runtime.read("service.json"):
                        break
                    time.sleep(.05)
                with socket.create_connection(("127.0.0.1", session["port"])) as tab:
                    tab.sendall(f"GET /api/video/{'a'*32} HTTP/1.1\r\nHost: 127.0.0.1:{session['port']}\r\n\r\n".encode())
                    self.assertIn(b"200 OK", tab.recv(64))
                    server.app.state.server.should_exit = True
                    service.join(10)
                    self.assertFalse(service.is_alive())


class Desktop(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(runtime, "STATE", root/".yoyo"))
        self.enterContext(patch.object(runtime, "HOME", root))
        self.enterContext(patch.object(runtime, "BOOTSTRAP", root/"agent/bootstrap.md"))
        self.enterContext(patch.object(runtime, "FROZEN", True))
        self.enterContext(patch.object(runtime, "CLI", '"mock bin/yoyo"'))
        self.enterContext(patch.object(server, "DATA", root/"data"))
        self.enterContext(patch.object(server, "published", None))
        server.DATA.mkdir()
        self.client = TestClient(server.app)

    def test_agent_and_preferences(self):
        self.assertTrue(self.client.get("/api/status").json()["welcome"])
        self.client.post("/api/preferences?language=en&welcomed=true&cord=bold")
        self.assertFalse(runtime.ready())
        cfg = runtime.configure("local")
        self.assertTrue(cfg["ready"])
        skill = Path(cfg["skill"])
        self.assertIn(runtime.CLI + " publish", skill.read_text("utf8"))
        self.assertIn(runtime.CLI + " configure", runtime.BOOTSTRAP.read_text("utf8"))
        for file in skill.parent.rglob("*.md"):
            self.assertNotIn("node yoyo.mjs", file.read_text("utf8"))
        status = self.client.get("/api/status").json()
        self.assertTrue(status["ready"])
        self.assertFalse(status["welcome"])
        self.assertEqual((status["language"], status["cord"]), ("en", "bold"))
        skill.unlink()
        self.assertFalse(runtime.ready())

    def test_examples_are_normal_and_seeded_once(self):
        server.seed_examples()
        self.assertEqual([r["division"] for r in server.clips()], list(DIVISIONS))
        row = server.clips()[0]
        self.assertTrue(row["video"])
        server.delete_clip(row["id"])
        server.seed_examples()
        self.assertEqual(len(server.clips()), len(DIVISIONS)-1)

    def test_publish_requires_auth_and_valid_pair(self):
        url = "/api/publish"
        self.assertEqual(self.client.post(url).status_code, 401)
        headers = {"Authorization": "Bearer " + server.token}
        self.assertEqual(self.client.post(url, headers={**headers, "Origin": "https://example.org"}).status_code, 403)
        first, other, *_ = sorted(runtime.EXAMPLES.glob("*.json"))
        files = {"video": first.with_suffix(".mp4").read_bytes(), "motion": b"{}"}
        self.assertEqual(self.client.post(url, headers=headers, files=files).status_code, 422)
        files["motion"] = other.read_bytes()
        self.assertEqual(self.client.post(url, headers=headers, files=files).status_code, 422)
        self.assertFalse(server.clips())
        files["motion"] = first.read_bytes()
        response = self.client.post(url, headers=headers, files=files)
        self.assertEqual(response.status_code, 201, response.text)
        row = response.json()
        self.assertTrue(row["video"])
        self.assertEqual(server.clips(), [row])
        self.assertEqual(self.client.get("/api/status").json()["published"], row)
        self.assertNotIn(server.token, self.client.get("/api/status").text)

    def test_stale_session_cannot_be_used(self):
        runtime.store("service.json", dict(port=1, token="invalid", tray=True))
        self.assertFalse(runtime.status()["running"])
        self.assertEqual(runtime.stop(), {"running": False})
        with runtime.FileLock(runtime.STATE / "service.lock"):
            info = runtime.status()
            self.assertTrue(info["running"] and info["tray"])
            self.assertNotIn("token", info)

    def test_stop_requires_same_origin_action_or_cli_authorization(self):
        url = "/api/stop"
        with patch.object(server.app.state, "server", create=True) as service:
            service.should_exit = False
            action = {"X-YoYo-Action": "stop"}
            self.assertEqual(self.client.post(url).status_code, 401)
            self.assertEqual(self.client.post(url, headers=action).status_code, 401)
            self.assertEqual(self.client.post(url, headers={**action, "Origin": "https://example.org"}).status_code, 403)
            self.assertFalse(service.should_exit)
            for headers in ({**action, "Origin": "http://testserver"}, {"Authorization": "Bearer " + server.token}):
                service.should_exit = False
                self.assertEqual(self.client.post(url, headers=headers).status_code, 200)
                self.assertTrue(service.should_exit)

    def test_update_selection(self):
        data = dict(version="99.10.0", platforms={"target": {"sha256": "a"*64}})
        self.assertIsNone(updates.select(data, "other"))
        with patch.object(runtime, "VERSION", "99.9.9"):
            self.assertEqual(updates.select(data, "target")["version"], "99.10.0")
        with patch.object(runtime, "VERSION", data["version"]):
            self.assertIsNone(updates.select(data, "target"))
        data["platforms"]["target"]["sha256"] = "invalid"
        self.assertIsNone(updates.select(data, "target"))

    def release(self, binary=b"installer"):
        runtime.STATE.mkdir(exist_ok=True)
        self.download = self.enterContext(patch.object(updates, "urlopen", side_effect=lambda *a, **kw: BytesIO(binary)))
        self.launch = self.enterContext(patch.object(updates.subprocess, "Popen"))
        return dict(target="test", version="99.10.0", sha256=hashlib.sha256(binary).hexdigest())

    def test_installer_download_is_checked_before_launch(self):
        item = self.release()
        with self.assertRaises(ValueError):
            updates.install(dict(item, sha256="0"*64))
        self.launch.assert_not_called()
        self.assertFalse(list((runtime.STATE / "update").iterdir()))
        updates.install(item)
        command, = self.launch.call_args.args
        self.assertEqual(command[0].read_bytes(), b"installer")
        self.assertIn("/UPDATE=1", command)
        self.assertEqual(command[-1], f"/DIR={runtime.HOME}")

    def test_a_new_version_installs_itself_once_at_the_next_launch(self):
        item = self.release()
        self.assertFalse(updates.resume())
        updates.prepare(item)
        updates.prepare(item)
        self.assertEqual(self.download.call_count, 1)
        self.launch.assert_not_called()
        self.assertTrue(updates.resume())
        self.assertEqual(self.launch.call_count, 1)
        # The old version is still here, so the update failed. It must not repeat by itself.
        self.assertFalse(updates.resume())
        updates.prepare(item)
        self.assertFalse(updates.resume())
        self.assertEqual((self.download.call_count, self.launch.call_count), (1, 1))
        self.assertFalse((runtime.STATE / "update").exists())
        updates.prepare(dict(item, version="99.11.0"))
        self.assertTrue(updates.resume())

    def test_a_damaged_or_installed_download_is_not_run(self):
        item = self.release()
        updates.prepare(item)
        with patch.object(runtime, "VERSION", item["version"]):
            self.assertFalse(updates.resume())
        self.assertFalse((runtime.STATE / "update").exists())
        updates.prepare(dict(item, version="99.11.0"))
        file, = (runtime.STATE / "update").iterdir()
        file.write_bytes(b"damaged")
        calls = self.download.call_count
        self.assertFalse(updates.resume())
        self.launch.assert_not_called()
        self.assertEqual(self.download.call_count, calls)
        updates.prepare(dict(item, version="99.11.0"))
        self.assertEqual(self.download.call_count, calls+1)

    def test_an_update_brings_the_configured_skill_along(self):
        runtime.refresh()
        self.assertFalse(runtime.read("agent.json"))
        skill = Path(runtime.configure("local")["skill"])
        with patch.object(runtime, "VERSION", "99.10.0"):
            self.assertFalse(runtime.ready())
            runtime.refresh()
            self.assertTrue(runtime.ready())
            self.assertIn("CLI 99.10.0", skill.read_text("utf8"))
        (skill.parent / ".copycat").unlink()
        text = skill.read_text("utf8")
        runtime.refresh()
        self.assertEqual(skill.read_text("utf8"), text)
