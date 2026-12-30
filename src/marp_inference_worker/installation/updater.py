"""Download a released worker version and build it beside the one that is running.

A release is the small package the installer carries: the worker's source, the runtime
locks and the setup script. It is not a ready-made copy of the worker, because a runtime is
several gigabytes and differs from computer to computer. So an update does what setup does
-- it asks the setup script to build the version, here, for this computer -- and shares the
files of the running version that have not changed.

Nothing here touches the running version, and nothing here switches to the new one: the
launcher does that, checks that it answers, and goes back if it does not.
"""

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Callable

import httpx

from marp_inference_worker.installation.platform_info import current_platform


# How long the setup script may take. A new PyTorch is a 2.6 GB download, which on a slow
# home connection is hours; the jobs carry on meanwhile.
_PREPARE_TIMEOUT_S = 6 * 60 * 60


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


# version_key()
# A version as numbers, so 0.1.10 is newer than 0.1.9.
# Inputs: the version text. Output: a tuple of its numbers; empty when it has none.
def version_key(version: str) -> tuple[int, ...]:

    return tuple(int(part) for part in re.findall(r"\d+", str(version).split("+", 1)[0]))


# is_newer()
# Whether one version comes after another.
# Inputs: the two versions. Output: True when the first is newer.
# A worker only takes a release that is ahead of it. One installed from a newer build than
# the last release must not be "updated" backwards.
def is_newer(candidate: str, installed: str) -> bool:

    return version_key(candidate) > version_key(installed)


# run_setup()
# Has the package's own setup script build the version.
# Inputs: the unpacked package and the install folder.
# Output: none. Raises RuntimeError with what the script last said when it fails.
def run_setup(payload: Path, install_root: Path) -> None:

    if sys.platform != "win32":
        raise RuntimeError("only the Windows worker can update itself so far; run the newer installer")

    powershell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    finished = subprocess.run(
        [str(powershell), "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(payload / "bootstrap-windows.ps1"),
         "-PayloadRoot", str(payload), "-InstallRoot", str(install_root), "-PrepareOnly"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
        timeout=_PREPARE_TIMEOUT_S,
        # A volunteer should not see a console appear while they work.
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if finished.returncode != 0:
        said = " ".join((finished.stderr or finished.stdout or "").split())
        raise RuntimeError(f"setup stopped with exit code {finished.returncode}: {said[:600]}")


class UpdateInstaller:
    """Builds one verified release beside the running installation."""

    def __init__(self, state_dir: Path, install_root: Path | None = None,
                 setup: Callable[[Path, Path], None] = run_setup) -> None:
        local_app_data = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        self.install_root = install_root or Path(
            os.environ.get("MARP_WORKER_INSTALL_ROOT") or local_app_data / "MARP" / "Worker"
        )
        self.state_dir = state_dir
        self._setup = setup

    def prepare(self, release: dict[str, Any]) -> str:
        """Downloads, verifies and builds a release. Returns the folder name of the new version."""
        version = str(release["version"])
        if not re.fullmatch(r"[A-Za-z0-9._-]+", version):
            raise ValueError("release version is unsafe")
        staging_root = self.state_dir / "update-staging"
        if staging_root.exists():
            shutil.rmtree(staging_root)
        staging_root.mkdir(parents=True)
        prepared = self.state_dir / "prepared-update.json"
        prepared.unlink(missing_ok=True)

        try:
            archive = staging_root / "package.zip"
            self._download(release, archive)
            payload = staging_root / "payload"
            self._unpack(archive, payload, version)
            archive.unlink()
            self._setup(payload, self.install_root)
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)

        # What setup built, in its own words: it chooses the runtime, and a computer whose
        # graphics driver has been updated since may be given a different one this time.
        # `utf-8-sig`, because Windows PowerShell writes a byte-order mark.
        built = str(json.loads(prepared.read_text(encoding="utf-8-sig"))["release"])
        if not re.fullmatch(r"[A-Za-z0-9._-]+", built) or not built.startswith(f"{version}-"):
            raise ValueError(f"setup built {built!r}, not version {version}")
        if not (self.install_root / "versions" / built / "manifest.json").is_file():
            raise ValueError(f"setup said {built} is ready, and it is not there")
        return built

    def request_switch(self, built: str) -> None:
        """Asks the launcher to start a prepared version next, remembering which to go back to."""
        active_path = self.install_root / "active.json"
        # `utf-8-sig`, because the Windows installer writes these files with a byte-order
        # mark and plain `utf-8` dies on its first byte. Every update on every Windows
        # volunteer failed here with "Unexpected UTF-8 BOM"; the launcher beside this
        # already read them this way (2026-10-14).
        active = json.loads(active_path.read_text(encoding="utf-8-sig")) if active_path.is_file() else {}
        _atomic_json(self.state_dir / "pending-update.json", {
            "previous_release": active.get("release"),
            "target_release": built,
        })

    def _download(self, release: dict[str, Any], archive: Path) -> None:
        expected_size = int(release["size_bytes"])
        digest = hashlib.sha256()
        received = 0
        with httpx.stream("GET", str(release["download_url"]), follow_redirects=True, timeout=300) as response:
            response.raise_for_status()
            with archive.open("wb") as output:
                for chunk in response.iter_bytes():
                    received += len(chunk)
                    if received > expected_size:
                        raise ValueError("update exceeded its approved size")
                    digest.update(chunk)
                    output.write(chunk)
        if received != expected_size:
            raise ValueError(f"update size was {received}, expected {expected_size}")
        if digest.hexdigest() != str(release["sha256"]).lower():
            raise ValueError("update SHA-256 did not match the approved release")

    def _unpack(self, archive: Path, payload: Path, version: str) -> None:
        with zipfile.ZipFile(archive) as package:
            for member in package.infolist():
                normalized = member.filename.replace("\\", "/")
                relative = PurePosixPath(normalized)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"unsafe update path: {member.filename}")
                if stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError(f"update contains a symbolic link: {member.filename}")
                destination = payload.joinpath(*relative.parts)
                if normalized.endswith("/"):
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                with package.open(member) as source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output)

        manifest = json.loads((payload / "bootstrap-manifest.json").read_text(encoding="utf-8-sig"))
        system, architecture = current_platform()
        if manifest.get("version") != version:
            raise ValueError("package manifest version does not match release")
        if manifest.get("platform") != system or manifest.get("architecture") != architecture:
            raise ValueError("package is for another platform or architecture")
