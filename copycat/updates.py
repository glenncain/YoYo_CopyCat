"""Follow the release manifest on GitHub and install each new version at the next launch."""
import hashlib
import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
import sys
from threading import Lock
from urllib.request import urlopen

from copycat import assets, runtime

RELEASES = runtime.PACKAGE["repository"] + "/releases"
INTERVAL = 6 * 3600
downloading = Lock()


def newer(version):
    return tuple(map(int, version.split("."))) > tuple(map(int, runtime.VERSION.split(".")))


def select(manifest, target):
    version = manifest["version"]
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        return
    if not newer(version):
        return
    asset = manifest["platforms"].get(target)
    if asset and re.fullmatch("[a-f0-9]{64}", asset["sha256"]):
        return dict(version=version, sha256=asset["sha256"], target=target)


def check(*, manual=False):
    if not runtime.FROZEN:
        return
    try:
        target = (runtime.ROOT / "target.txt").read_text("utf8")
        with urlopen(RELEASES + "/latest/download/updates.json", timeout=6) as response:
            return select(json.loads(response.read(65536)), target)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        if manual:
            raise ValueError("Update check failed") from None
        logging.info("No update information available")


def installer(item):
    name = f"YoYo-CopyCat-{item['version']}-{item['target']}-Setup{Path(sys.executable).suffix}"
    return runtime.STATE / "update" / name


def fetch(item):
    """Download the installer once. A finished download is reused after its digest is checked."""
    path = installer(item)
    with downloading:
        if path.is_file() and assets.digest(path) == item["sha256"]:
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        digest = hashlib.sha256()
        try:
            with urlopen(f"{RELEASES}/download/v{item['version']}/{path.name}", timeout=45) as response, \
                    part.open("wb") as out:
                while chunk := response.read(1024**2):
                    digest.update(chunk)
                    out.write(chunk)
            if digest.hexdigest() != item["sha256"]:
                raise ValueError("Incorrect installer checksum")
            part.chmod(0o700)
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)
        return path


def install(item):
    """Hand over to the installer, which waits for this process and reopens the app."""
    path = fetch(item)
    # Each version installs itself once, so a failed or undone update cannot repeat at every launch.
    runtime.store("update.json", dict(item, tried=True))
    subprocess.Popen([path, "/SILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/UPDATE=1", f"/DIR={runtime.HOME}"],
                     cwd=runtime.HOME)


def prepare(item):
    """Keep a new version ready for the next launch."""
    if item == {k: v for k, v in runtime.read("update.json").items() if k != "tried"}:
        return
    try:
        fetch(item)
    except (OSError, ValueError):
        logging.info("Update download failed, trying again later")
    else:
        runtime.store("update.json", dict(item, tried=False))


def resume():
    """Install the version downloaded in an earlier session. True when the app has to close for it."""
    item = runtime.read("update.json") if runtime.FROZEN else None
    if not item:
        return False
    if not item["tried"] and newer(item["version"]):
        path = installer(item)
        if path.is_file() and assets.digest(path) == item["sha256"]:
            try:
                install(item)
                return True
            except OSError:
                logging.exception("Update could not start")
        else:
            # Forget a damaged download, so that it is fetched again in the background.
            (runtime.STATE / "update.json").unlink()
    shutil.rmtree(runtime.STATE / "update", ignore_errors=True)
    return False
