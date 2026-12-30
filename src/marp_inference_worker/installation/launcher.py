"""Stable installed-worker launcher with health-gated switch and rollback."""

import json
import argparse
import os
import subprocess
import threading
import time
from pathlib import Path, PurePosixPath

import httpx

from marp_inference_worker.installation import server_trust
from marp_inference_worker.installation.versions import remove_old_versions
from marp_inference_worker.system import worker_log
from marp_inference_worker.system.worker_log import LOG


# How long a version has to answer after it is started. It loads PyTorch first, which on a
# slow disk takes over a minute; setup waits as long.
_HEALTHY_WITHIN_S = 180.0

# The tray icon this process put up, so it can be taken down before another replaces it.
_TRAY = None


def _read_json(path: Path) -> dict:
    # Windows PowerShell 5.1 writes `-Encoding utf8` with a BOM. Setup JSON is
    # read here before the worker can start, so accept both Windows and plain UTF-8.
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def _entrypoint(version_dir: Path) -> Path:
    manifest = _read_json(version_dir / "manifest.json")
    relative = PurePosixPath(str(manifest.get("entrypoint", "marp-worker.exe")).replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("release manifest has an unsafe entrypoint")
    executable = version_dir.joinpath(*relative.parts)
    if not executable.is_file():
        raise FileNotFoundError(f"worker entrypoint is missing: {executable}")
    return executable


def _start(version: str, install_root: Path, state_dir: Path, config: dict) -> subprocess.Popen:
    executable = _entrypoint(install_root / "versions" / version)
    environment = os.environ.copy()
    environment["MARP_WORKER_STATE_DIR"] = str(state_dir)
    environment["MARP_WORKER_INSTALL_ROOT"] = str(install_root)
    environment["MARP_COORDINATOR_URL"] = str(config["coordinator_url"])
    environment["MARP_WORKER_API_PORT"] = str(config.get("api_port", 8010))
    # Each version brings its own browser, and the one before it is removed.
    chromium = install_root / "versions" / version / "chromium" / "chrome.exe"
    if chromium.is_file():
        environment["MARP_CHROMIUM_PATH"] = str(chromium)
    return subprocess.Popen(
        [str(executable), "--screen", str(config.get("screen", "off"))],
        cwd=executable.parent,
        env=environment,
    )


def _healthy(process: subprocess.Popen, port: int, timeout_s: float = _HEALTHY_WITHIN_S) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    return False


def _set_running_screen_mode(port: int, mode: str) -> bool:
    """Update the sign-in worker instead of launching a duplicate instance."""
    try:
        response = httpx.post(
            f"http://127.0.0.1:{port}/status/screen",
            json={"mode": mode},
            timeout=2,
        )
        return response.status_code == 200
    except httpx.HTTPError:
        return False


# _tray_is_running()
# Whether this machine already has a tray icon up.
# Inputs: the state directory.
# Output: True when a live process holds the lock.
#
# The lock is a pid file rather than a flag, because a launcher that was killed
# cannot clean up after itself -- and a stale flag would mean no icon at all,
# which is the failure this whole file exists to avoid. A pid that no longer
# exists, or that belongs to something else now, is treated as no tray.
def _tray_is_running(state_dir: Path) -> bool:

    lock = state_dir / "tray.pid"
    try:
        pid = int(lock.read_text(encoding="utf-8-sig").strip())
    except (OSError, ValueError):
        return False

    try:
        import psutil

        return psutil.pid_exists(pid) and "python" in psutil.Process(pid).name().lower()
    except Exception:
        # Cannot tell. Say no: a second icon is untidy, no icon is the bug.
        return False


# _start_tray()
# Puts the worker's icon in the system tray, if this machine has one.
# Inputs: the worker's API port and the state directory.
# Output: the tray's thread, or None when one is already running.
#
# Runs on its own daemon thread so the supervision loop below is untouched by
# it. Every failure is swallowed deliberately (#57 R9): a headless machine, a
# Linux box with no status area, or a missing pystray must leave the worker
# running exactly as it did before. An icon is not worth a worker.
#
# Called on both paths out of main(), including the one that finds a worker
# already running and only retargets its screen. That path used to return
# before this, so a volunteer who opened the shortcut while the worker was up
# got no icon at all -- the exact complaint #57 was filed about.
def _start_tray(port: int, state_dir: Path):

    if _tray_is_running(state_dir):
        return None

    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        (state_dir / "tray.pid").write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        # Without the lock a second shortcut could add a second icon. Still
        # better than no icon, so carry on.
        pass

    def run() -> None:
        global _TRAY
        try:
            from marp_inference_worker.installation.tray import WorkerTray

            _TRAY = WorkerTray(port)
            _TRAY.run()
        except Exception:
            # Nowhere useful to report this: the worker's own log belongs to the
            # child process, and a volunteer cannot act on it either way.
            pass

    thread = threading.Thread(target=run, daemon=True, name="marp-tray")
    thread.start()
    return thread


# _Adopted
# A worker another launcher started, watched by this one.
# It is not this process's child, so there is no exit code to read. The files the worker
# leaves behind say whether it wants starting again, which is all the code was used for.
class _Adopted:

    # Inputs: the worker's process id.
    def __init__(self, pid: int) -> None:

        import psutil

        self._process = psutil.Process(pid)

    # poll()
    # Output: None while the worker runs, as a child process answers.
    def poll(self) -> int | None:

        return None if self._process.is_running() else 0

    # wait()
    # Waits for the worker to end.
    # Output: 75, "start me again"; the caller acts on it only when a file says why.
    def wait(self) -> int:

        self._process.wait()
        return 75


# _hand_over()
# Starts the new version's own launcher, to take over from this one.
# Inputs: the version, the install and state folders, the worker's process id, the arguments.
# Output: True once it is running.
#
# This process runs from the version being replaced, which Windows will not let anybody
# remove while it does. The new launcher watches the worker already running, so nothing is
# interrupted. If it cannot start, this one carries on and the old version simply stays.
def _hand_over(version: str, install_root: Path, state_dir: Path, worker_pid: int, args) -> bool:

    python = _entrypoint(install_root / "versions" / version).parent / "python.exe"
    if not python.is_file():
        return False
    environment = os.environ.copy()
    environment["MARP_WORKER_INSTALL_ROOT"] = str(install_root)
    environment["MARP_WORKER_STATE_DIR"] = str(state_dir)
    command = [str(python), "-m", "marp_inference_worker.installation.launcher",
               "--adopt", str(worker_pid), "--after", str(os.getpid())]
    if args.screen:
        command += ["--screen", args.screen]
    if args.no_tray:
        command += ["--no-tray"]
    try:
        successor = subprocess.Popen(
            command, env=environment, cwd=install_root, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        # One that is going to fail fails at once, on an import.
        time.sleep(3.0)
        return successor.poll() is None
    except OSError:
        return False


# _wait_until_gone()
# Waits for the launcher this one replaces to end, so its version can be removed.
# Inputs: its process id and how long to wait. Output: none.
def _wait_until_gone(pid: int, timeout_s: float = 30.0) -> None:

    import psutil

    try:
        psutil.Process(pid).wait(timeout=timeout_s)
    except (psutil.NoSuchProcess, psutil.TimeoutExpired):
        pass


# _tidy_when_healthy()
# Removes old versions once the running one has been seen to answer.
# Inputs: the worker's process, its port, the install and state folders.
# Output: none. Runs on a thread of its own: starting up can take minutes.
def _tidy_when_healthy(process, port: int, install_root: Path, state_dir: Path) -> None:

    def tidy() -> None:
        try:
            if _healthy(process, port):
                for removed in remove_old_versions(install_root, state_dir):
                    LOG.info("removed version %s, which is no longer used", removed)
            else:
                LOG.error("the worker has not answered in %d seconds", _HEALTHY_WITHIN_S)
        except Exception as error:
            # Disk space is not worth the launcher, which is what keeps the worker running.
            LOG.error("could not remove old versions: %s: %s", type(error).__name__, error)

    threading.Thread(target=tidy, daemon=True, name="marp-tidy").start()


def main() -> int:
    parser = argparse.ArgumentParser(description="Start the active MARP worker release")
    parser.add_argument("--screen", choices=("off", "window", "fullscreen"))
    parser.add_argument("--control", choices=("pause", "finish", "stop", "resume"))

    # The tray is on by default: a volunteer with no sign the worker is running
    # is the whole of #57. The switch is for a service account or a headless box
    # where there is nothing to put an icon in.
    parser.add_argument("--no-tray", action="store_true")

    # Given by the launcher of the version before, when it hands a running worker over.
    parser.add_argument("--adopt", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--after", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    local_app_data = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    install_root = Path(os.environ.get("MARP_WORKER_INSTALL_ROOT") or local_app_data / "MARP" / "Worker")
    state_dir = Path(os.environ.get("MARP_WORKER_STATE_DIR") or install_root / "state")
    config = _read_json(install_root / "config.json")
    # Trust the server this worker enrolled with, in this process and every one it starts:
    # the tray, the updater and the worker (#18). Remembers its certificate on the first
    # launch of a worker enrolled before the worker did that at enrolment.
    server_trust.apply(str(config["coordinator_url"]), state_dir)
    if args.screen:
        config["screen"] = args.screen
    active_path = install_root / "active.json"
    pending_path = state_dir / "pending-update.json"
    result_path = state_dir / "switch-result.json"
    port = int(config.get("api_port", 8010))

    if args.control:
        response = httpx.post(
            f"http://127.0.0.1:{port}/status/control",
            json={"action": args.control},
            timeout=5,
        )
        response.raise_for_status()
        return 0
    # Taking over from the launcher of the version before. It ends first, which frees its
    # tray icon and its files.
    if args.after:
        _wait_until_gone(args.after)

    # A worker is already up: retarget its screen, make sure it has an icon,
    # and stay alive only for as long as the tray needs. Returning straight
    # away here is what left a running worker with no icon.
    if args.adopt is None and args.screen and _set_running_screen_mode(port, args.screen):
        if args.no_tray:
            return 0

        tray = _start_tray(port, state_dir)
        if tray is None:
            return 0

        # Wait on the thread itself, not on the lock: the lock holds this
        # process's own pid, so reading it back would say "running" forever
        # even once the tray had gone.
        tray.join()
        return 0

    if not args.no_tray:
        _start_tray(port, state_dir)

    # A file of its own: two processes cannot share one that is replaced when it is full.
    worker_log.start(state_dir, "launcher", keep_for_marp=False)

    restart_path = state_dir / "restart-requested"
    adopted = _Adopted(args.adopt) if args.adopt is not None else None
    while True:
        # Read again on every start: "Change server..." in the tray rewrites the
        # address and restarts the worker through this loop (2026-12-24).
        config = _read_json(install_root / "config.json")
        if args.screen:
            config["screen"] = args.screen
        server_trust.apply(str(config["coordinator_url"]), state_dir)
        active = _read_json(active_path)
        pending = _read_json(pending_path) if pending_path.is_file() else None
        previous = str(pending.get("previous_release") or active["release"]) if pending else str(active["release"])
        selected = str(pending["target_release"]) if pending else previous

        if pending:
            _write_json(active_path, {"release": selected})
        if adopted is not None:
            process, adopted, pending = adopted, None, None
            LOG.info("watching over version %s, already running", selected)
        else:
            LOG.info("starting version %s", selected)
            process = _start(selected, install_root, state_dir, config)

        if pending:
            if _healthy(process, port):
                pending_path.unlink(missing_ok=True)
                _write_json(result_path, {"update_state": "succeeded", "version": selected})
                LOG.info("version %s answers; it replaces %s", selected, previous)
                if _hand_over(selected, install_root, state_dir, process.pid, args):
                    if _TRAY is not None:
                        _TRAY.stop()
                    return 0
            else:
                LOG.error("version %s did not answer; going back to %s", selected, previous)
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=10)
                _write_json(active_path, {"release": previous})
                pending_path.unlink(missing_ok=True)
                _write_json(result_path, {
                    "update_state": "rolled_back",
                    "version": previous,
                    # Which one failed, so the worker does not try it again in a minute.
                    "refused": selected,
                    "message": f"version {selected} did not acknowledge health",
                })
                process = _start(previous, install_root, state_dir, config)

        _tidy_when_healthy(process, port, install_root, state_dir)
        exit_code = process.wait()
        LOG.info("the worker ended with code %s", exit_code)
        # 75 is "start me again": for an update waiting to be switched to, or a
        # server change the worker asked for.
        if exit_code == 75 and (pending_path.is_file() or restart_path.is_file()):
            restart_path.unlink(missing_ok=True)
            continue
        return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
