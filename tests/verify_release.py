"""Exercise an offline installation in a new workspace. Only the scripted Claude uses source imports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import build_opener, ProxyHandler


ROOT = Path(__file__).resolve().parent.parent


def verify_assistant(cli, video, output):
    """Run a whole AI refinement in the installed app, against a scripted local Claude."""
    sys.path.insert(0, str(ROOT))
    from fake_claude import FakeClaude, call
    with video.open("rb") as stream:
        project = ROOT / "calibrations" / hashlib.file_digest(stream, "sha256").hexdigest()
    observations, hypotheses, constraints = (
        json.loads((project / (name + ".json")).read_bytes()) for name in ("observations", "hypotheses", "constraints"))
    for key in ("observationsSha256", "version", "division"):
        hypotheses.pop(key)
    turns = [[call("view_frames", frames=[0, 8]), call("inspect_candidates")],
             [call("save_observations", rows=observations["observations"])],
             [call("save_project", hypotheses=hypotheses, constraints=constraints)],
             [call("solve")], [call("finish", attempt=1, summary="Done")]]
    fake = FakeClaude(lambda i, request: turns[min(i, len(turns) - 1)])
    try:
        env = dict(os.environ, ANTHROPIC_BASE_URL=fake.url, ANTHROPIC_API_KEY="sk-verify-only",
                   NO_PROXY="127.0.0.1,localhost")
        text = subprocess.check_output([*cli, "refine", video, "-d", "1A", "-o", output],
                                       env=env, encoding="utf8", timeout=900)
        result = json.loads(text[("\n" + text).rindex("\n{"):])   # The solver prints notes first.
    finally:
        fake.close()
    if not result["complete"] or result["summary"] != "Done" or not output.exists():
        raise ValueError(result)
    if "能力矩阵" not in json.dumps(fake.requests[0]["system"], ensure_ascii=False):
        raise ValueError("Skill rules missing from the prompt")
    print("AI refinement completed with a scripted Claude")


def verify(installer, scratch, inno=False):
    manifest = json.loads((installer.parent / "updates.json").read_bytes())
    version = manifest["version"]
    target = installer.name.split(f"-{version}-", 1)[1].split("-Setup")[0]
    with installer.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["platforms"][target]["sha256"]:
            raise ValueError("Installer checksum mismatch")
    with TemporaryDirectory(dir=scratch, prefix="verify-") as tmp:
        home = Path(tmp) / "YoYo 安装"
        silent = ["/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/VERIFY=1"]
        install = [installer, *(silent + [f"/DIR={home}"] if inno else ["--directory", home])]
        if inno:
            # The original YoYo CopyCat marks its folder with .copycat-install.
            original = Path(tmp) / "original"
            (original / "data").mkdir(parents=True)
            for name in (".copycat-install", "yoyo.exe", "data/replay.json"):
                (original / name).write_text("original", encoding="utf8")
            before = sorted(original.rglob("*"))
            if subprocess.run([installer, *silent, f"/DIR={original}"]).returncode == 0:
                raise ValueError("Installed over the original app")
            if sorted(original.rglob("*")) != before or (original / "yoyo.exe").read_text("utf8") != "original":
                raise ValueError("Changed the original app's folder")
            print("Refused to install over the original app")
        subprocess.run(install, check=True)
        cli = home / ("yoyo" + installer.name.split("-Setup")[-1])

        def run(*args):
            return subprocess.check_output([cli, *args], cwd=tmp, encoding="utf8").strip()

        if run("--version") != version:
            raise ValueError("Version mismatch")
        run("models", "--check")
        cfg = json.loads(run("status"))
        if not cfg["modelValid"]:
            raise ValueError(cfg)
        work = Path(run("scratch"))
        if not work.is_relative_to(Path(cfg["workspace"]) / "scratch"):
            raise ValueError(work)
        service = subprocess.Popen([cli, "start", "--no-browser"], cwd=tmp)
        try:
            session = home / ".yoyo/service.json"
            for _ in range(300):
                if session.exists() or service.poll() is not None:
                    break
                time.sleep(.2)
            port = json.loads(session.read_bytes())["port"]
            status = json.loads(run("status"))
            if not status["running"] or (inno and not status["tray"]) or "token" in status:
                raise ValueError(status)
            if run("start", "--no-browser") != status["url"]:
                raise ValueError("Duplicate launch failed")
            opener = build_opener(ProxyHandler({}))

            def get(path):
                with opener.open(f"http://127.0.0.1:{port}/api/{path}", timeout=30) as response:
                    return json.load(response)

            rows = get("clips")
            if [r["division"] for r in rows] != list(get("models")["divisions"]):
                raise ValueError(rows)
            if set(get("assistant")["models"]) != {"claude-opus-5-6", "claude-sonnet-5-6"}:
                raise ValueError("Assistant settings unavailable")
            row = rows[0]
            video = home / "data/assets" / row["assetId"] / "input.video"
            motion = home / "data" / row["id"] / "motion.json"
            run("observe", video, work / "frames", "--candidates", "-d", row["division"])
            run("analyze", video, "-d", row["division"], "--raw", "-o", work / "draft.json")
            print(run("validate", work / "draft.json"))
            print(run("validate", motion))
            verify_assistant([cli], video, work / "refined.json")
            print(run("validate", work / "refined.json"))
            run("diagnose", motion, "--at", "0", "--report", work / "geometry.json")
            run("review", video, motion, "--substeps", "2", "--at", "0", "--report", work / "review.json")
            result = json.loads(run("publish", "--video", video, "--motion", motion))
            if not result["video"] or result != dict(get("clips")[0], url=result["url"]):
                raise ValueError(result)
            print("Installation, single instance, model, assistant settings, analysis, review and publication passed")
            if json.loads(run("stop"))["running"] or service.wait(timeout=30) or session.exists():
                raise ValueError("Shutdown failed")
            if json.loads(run("stop"))["running"]:
                raise ValueError("Repeated shutdown failed")
        finally:
            if service.poll() is None:
                service.terminate()
                service.wait(timeout=30)
        sentinel = work / "preserve.txt"
        sentinel.touch()
        subprocess.run(install, check=True)
        if not sentinel.exists() or not motion.exists():
            raise ValueError("Upgrade did not preserve state")
        print("Reinstall preserved data, workspace and configuration")
        if inno:
            uninstaller, = home.glob("unins*" + cli.suffix)
            subprocess.run([uninstaller, *silent], check=True)
            if cli.exists() or not sentinel.exists() or not motion.exists():
                raise ValueError("Uninstall failed to preserve user files")
            print("Uninstall removed program files and preserved user files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("installer", type=Path)
    parser.add_argument("--inno", action="store_true")
    args = parser.parse_args()
    scratch = Path("scratch").resolve()
    scratch.mkdir(exist_ok=True)
    verify(args.installer.resolve(), scratch, args.inno)
