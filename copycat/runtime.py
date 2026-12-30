"""Installation-local state shared by the service and CLI."""
import json
import sys
import tempfile
import time
from pathlib import Path
from filelock import FileLock, Timeout

from copycat.motion import ROOT, MotionFile, weights

PACKAGE = json.loads((ROOT / "package.json").read_bytes())
VERSION = PACKAGE["version"]
PRODUCT = PACKAGE["productName"]
FROZEN = getattr(sys, "frozen", False)
HOME = Path(sys.executable).resolve().parent if FROZEN else ROOT
STATE = HOME / ".yoyo"
EXAMPLES = ROOT / "resources/examples"
CLI = f'"{Path(sys.executable).resolve().as_posix()}"' if FROZEN else f'node "{(ROOT / "yoyo.mjs").as_posix()}"'


def setup_name(version, target):
    return f"{PRODUCT.replace(' ', '-')}-{version}-{target}-Setup"


def read(name):
    try:
        return json.loads((STATE / name).read_bytes())
    except FileNotFoundError:
        return {}


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8") as stream:
        tmp = Path(stream.name)
        stream.write(text)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def store(name, data):
    STATE.mkdir(mode=0o700, exist_ok=True)
    write(STATE / name, json.dumps(data, ensure_ascii=False, indent=2))


def workspace():
    return HOME / "workspace" if FROZEN else ROOT


def active_session():
    session = read("service.json")
    if session:
        try:
            with FileLock(STATE / "service.lock", timeout=0):
                return None
        except Timeout:
            return dict(session, url=f"http://127.0.0.1:{int(session['port'])}")


def stop():
    import httpx
    session = active_session()
    if not session:
        return {"running": False}
    try:
        response = httpx.post(session["url"] + "/api/stop", trust_env=False,
                              headers={"Authorization": "Bearer " + session["token"]})
        response.raise_for_status()
    except httpx.HTTPError as error:
        raise ValueError("Could not stop YoYo CopyCat") from error
    for _ in range(100):
        if active_session() != session:
            return {"running": False}
        time.sleep(.1)
    return {"running": True, "stopping": True}


def status():
    session = active_session() or {}
    try:
        model = str(weights())
    except (OSError, ValueError) as error:
        model = str(error)
        valid = False
    else:
        valid = True
    return dict(version=VERSION, cli=CLI, config=str(STATE), workspace=str(workspace()),
                running=bool(session), url=session.get("url"), tray=session.get("tray", False),
                model=model, modelValid=valid)


def publish(video, motion):
    import httpx
    session = active_session()
    if not session:
        raise ValueError("Start YoYo CopyCat before publishing")
    raw = motion.read_bytes()
    MotionFile.model_validate_json(raw).expanded
    url = session["url"]
    try:
        with video.open("rb") as stream:
            response = httpx.post(url + "/api/publish", trust_env=False, timeout=240,
                                  headers={"Authorization": "Bearer " + session["token"]},
                                  files={"motion": ("motion.json", raw), "video": ("input.video", stream)})
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        raise ValueError(f"Publish failed ({response.status_code}) {response.text[:500]}") from error
    except httpx.HTTPError as error:
        raise ValueError("Cannot reach the local workbench. Restart YoYo CopyCat.") from error
    row = response.json()
    return dict(**row, url=url + "/?clip=" + row["id"])
