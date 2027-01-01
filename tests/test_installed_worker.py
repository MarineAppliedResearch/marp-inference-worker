import hashlib
import io
import json
import sys
import time
import zipfile
from types import SimpleNamespace

import httpx
import pytest

from marp_inference_worker.installation import credential_store
from marp_inference_worker.installation import launcher
from marp_inference_worker.installation import operator_control
from marp_inference_worker.installation import updater
from marp_inference_worker.installation.platform_info import current_platform
from marp_inference_worker.installation.updater import UpdateInstaller, is_newer
from marp_inference_worker.installation.versions import remove_old_versions
from marp_inference_worker.jobs import runner as runner_module
from marp_inference_worker.jobs.runner import JobRunner
from marp_inference_worker.jobs.worker_state import WorkerState


def _package(version: str = "0.2.0", extra_name: str | None = None, platform: str | None = None) -> bytes:
    output = io.BytesIO()
    system, architecture = current_platform()
    with zipfile.ZipFile(output, "w") as archive:
        # As PowerShell writes it, byte-order mark and all.
        archive.writestr("bootstrap-manifest.json", b"\xef\xbb\xbf" + json.dumps({
            "version": version,
            "platform": platform or system,
            "architecture": architecture,
        }).encode())
        archive.writestr("bootstrap-windows.ps1", b"setup")
        # Windows PowerShell's zip writes folders with backslashes.
        archive.writestr("wheels\\cython_bbox.whl", b"wheel")
        if extra_name:
            archive.writestr(extra_name, b"must not escape")
    return output.getvalue()


def _release(package: bytes, version: str = "0.2.0") -> dict:
    return {
        "version": version,
        "platform": "windows",
        "architecture": "x86_64",
        "compute_runtime": "cuda12.6",
        "download_url": "https://github.com/MarineAppliedResearch/marp-inference-worker/releases/download/v0.2.0/worker.zip",
        "size_bytes": len(package),
        "sha256": hashlib.sha256(package).hexdigest(),
    }


# _setup()
# Stands in for the setup script: builds a version folder and says so, as setup does.
# Inputs: the state folder, the runtime it chooses, and a list to record what it was given.
def _setup(state_dir, runtime: str = "cu126", seen: list | None = None):
    def run(payload, install_root) -> None:
        if seen is not None:
            seen.extend(sorted(p.relative_to(payload).as_posix() for p in payload.rglob("*") if p.is_file()))
        version = json.loads((payload / "bootstrap-manifest.json").read_text(encoding="utf-8-sig"))["version"]
        built = install_root / "versions" / f"{version}-{runtime}"
        built.mkdir(parents=True)
        (built / "manifest.json").write_text("{}", encoding="utf-8")
        (state_dir / "prepared-update.json").write_bytes(
            b"\xef\xbb\xbf" + json.dumps({"release": f"{version}-{runtime}"}).encode())
    return run


def _serve(monkeypatch, package: bytes) -> httpx.Client:
    client = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, content=package, request=request)
    ))
    monkeypatch.setattr(httpx, "stream", client.stream)
    return client


# Asserts the round trip only. It used to also assert the stored bytes were not the secret,
# which stopped being true off Windows when #32 made the Linux store 0600 plaintext -- the
# protection there is the file mode, not encryption, and `tests/test_credential_store.py`
# asserts it. Renamed because the old name claimed something this no longer checks.
def test_credential_round_trip(tmp_path) -> None:
    path = tmp_path / "worker-credential.dpapi"
    secret = "svc_this-is-the-test-secret"
    credential_store.save(path, secret)

    assert credential_store.load(path) == secret


def test_launcher_reads_windows_powershell_utf8_json(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_bytes(b"\xef\xbb\xbf" + b'{"coordinator_url":"http://marp.test"}')

    assert launcher._read_json(path) == {"coordinator_url": "http://marp.test"}


def test_an_update_is_verified_and_built_beside_the_running_version(monkeypatch, tmp_path) -> None:
    package = _package()
    client = _serve(monkeypatch, package)
    install_root, state_dir = tmp_path / "install", tmp_path / "state"
    running = install_root / "versions" / "0.1.0-cu126"
    running.mkdir(parents=True)
    (install_root / "active.json").write_text('{"release":"0.1.0-cu126"}', encoding="utf-8")
    seen: list[str] = []

    try:
        built = UpdateInstaller(state_dir, install_root, setup=_setup(state_dir, seen=seen)).prepare(_release(package))
    finally:
        client.close()

    assert built == "0.2.0-cu126"
    assert seen == ["bootstrap-manifest.json", "bootstrap-windows.ps1", "wheels/cython_bbox.whl"]

    # The version running is untouched, and nothing has been told to change.
    assert running.is_dir()
    assert json.loads((install_root / "active.json").read_text())["release"] == "0.1.0-cu126"
    assert not (state_dir / "pending-update.json").exists()
    assert not (state_dir / "update-staging").exists()


def test_the_switch_remembers_which_version_to_go_back_to(tmp_path) -> None:
    """A byte-order mark in active.json must not stop an update.

    The Windows installer writes these files through PowerShell, which prefixes them with a
    byte-order mark. The updater read active.json as plain utf-8 and every update on every
    Windows volunteer failed with "Unexpected UTF-8 BOM" -- found by running a real update
    against an installed worker on 2026-10-14, not by reading the code.
    """
    (tmp_path / "active.json").write_bytes(b"\xef\xbb\xbf" + b'{"release":"0.1.0-cu126"}')

    UpdateInstaller(tmp_path / "state", tmp_path).request_switch("0.2.0-cu118")

    pending = json.loads((tmp_path / "state" / "pending-update.json").read_text(encoding="utf-8"))
    assert pending == {"previous_release": "0.1.0-cu126", "target_release": "0.2.0-cu118"}


@pytest.mark.parametrize("change, says", [
    ({"extra_name": "../outside.txt"}, "unsafe update path"),
    ({"platform": "somewhere-else"}, "another platform"),
    ({"version": "0.3.0"}, "does not match release"),
])
def test_a_package_that_is_not_what_it_should_be_is_refused(monkeypatch, tmp_path, change, says) -> None:
    package = _package(**change)
    client = _serve(monkeypatch, package)
    called = []
    try:
        with pytest.raises(ValueError, match=says):
            UpdateInstaller(tmp_path / "state", tmp_path / "install",
                            setup=lambda *given: called.append(given)).prepare(_release(package))
    finally:
        client.close()
    assert not called and not (tmp_path / "outside.txt").exists()


def test_update_rejects_bytes_that_do_not_match_approval(monkeypatch, tmp_path) -> None:
    package = _package()
    release = _release(package)
    release["sha256"] = "0" * 64
    client = _serve(monkeypatch, package)
    try:
        with pytest.raises(ValueError, match="SHA-256"):
            UpdateInstaller(tmp_path / "state", tmp_path / "install").prepare(release)
    finally:
        client.close()


@pytest.mark.parametrize("candidate, installed, newer", [
    ("0.1.10", "0.1.9", True), ("0.1.9", "0.1.10", False), ("0.1.40", "0.1.40", False),
    ("0.2", "0.1.99", True), ("0.1.40", "0.1.40+dirty", False),
])
def test_versions_are_compared_as_numbers(candidate, installed, newer) -> None:
    assert is_newer(candidate, installed) is newer


# --- What the worker does with the releases MARP names ----------------------------------


class _Marp:
    """Answers check-ins with the given releases, and records what the worker said."""

    def __init__(self, **releases) -> None:
        self.releases, self.said, self.heard = releases, [], []

    def check_in(self, *_args, update_state=None, update_message=None, operator_action=None, answered_resume=None):
        self.said.append((update_state, update_message))
        self.heard.append((operator_action, answered_resume))
        return self.releases


def _worker(monkeypatch, tmp_path, marp) -> JobRunner:
    monkeypatch.setenv("MARP_WORKER_INSTALL_ROOT", str(tmp_path / "install"))
    monkeypatch.setattr(runner_module, "worker_version", lambda: "0.1.40")
    runner = JobRunner(client=marp, state_dir=tmp_path, worker_state=WorkerState(), slot_count=1)
    runner.identity = SimpleNamespace(worker_id="268", local_id="here")
    return runner


# --- A worker stopped at its own computer, resumed from MARP ----------------------------


def _stopped(monkeypatch, tmp_path, marp) -> JobRunner:
    monkeypatch.setenv("MARP_WORKER_STATE_DIR", str(tmp_path))
    runner = _worker(monkeypatch, tmp_path, marp)
    operator_control.write_action("stop")
    runner._state.set_operator_action("stop")
    return runner


def test_marp_hears_of_a_stop_at_once_and_can_undo_it(monkeypatch, tmp_path) -> None:
    marp = _Marp()
    runner = _stopped(monkeypatch, tmp_path, marp)
    runner._state.set_operator_action("running")
    runner._check_for_update(force=True)
    runner._check_for_update()
    assert marp.heard == [("running", None)]

    # Told without waiting for the minute to pass.
    runner._state.set_operator_action("stop")
    marp.releases = {"resume_request": "2027-01-01T20:00:00.000Z"}
    runner._check_for_update()
    assert marp.heard[-1] == ("stop", None)
    assert runner.free_slots() > 0 and operator_control.read_action() == "running"
    assert runner._state.describe()["last_notice"] == "MARP resumed this worker"

    # And MARP hears at once that it was done.
    runner._check_for_update()
    assert marp.heard[-1] == ("running", "2027-01-01T20:00:00.000Z")


def test_a_stop_chosen_after_marp_resumed_it_stands(monkeypatch, tmp_path) -> None:
    marp = _Marp(resume_request="2027-01-01T20:00:00.000Z")
    runner = _stopped(monkeypatch, tmp_path, marp)
    runner._check_for_update(force=True)

    # Stopped again before MARP heard, so the same resume comes back, also after a restart.
    operator_control.write_action("stop")
    runner._state.set_operator_action("stop")
    runner._check_for_update()
    again = _worker(monkeypatch, tmp_path, marp)
    again._state.set_operator_action(operator_control.read_action())
    again._check_for_update(force=True)
    assert again.free_slots() == 0 and operator_control.read_action() == "stop"

    # A later press of Resume in MARP is a new one.
    marp.releases = {"resume_request": "2027-01-01T21:00:00.000Z"}
    again._check_for_update(force=True)
    assert again.free_slots() > 0 and operator_control.read_action() == "running"


def test_a_choice_made_while_marp_is_answering_stands(monkeypatch, tmp_path) -> None:
    marp = _Marp()
    runner = _stopped(monkeypatch, tmp_path, marp)
    runner._state.set_operator_action("finish")
    runner._obey_resume("2027-01-01T20:00:00.000Z", "stop")
    assert runner._state.operator_action() == "finish" and operator_control.read_action() == "finish"
    assert operator_control.answered_resume() == "2027-01-01T20:00:00.000Z"


def _wait_for(condition) -> None:
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline, "nothing happened in ten seconds"
        time.sleep(0.02)


def test_a_new_release_is_built_while_jobs_run_and_started_when_they_end(monkeypatch, tmp_path) -> None:
    built = []
    monkeypatch.setattr(updater.UpdateInstaller, "prepare",
                        lambda self, release: built.append(release["version"]) or f"{release['version']}-cu118")
    runner = _worker(monkeypatch, tmp_path, _Marp(latest_release={"version": "0.1.41"}))
    runner._jobs_by_slot = {0: SimpleNamespace()}

    runner._check_for_update(force=True)
    _wait_for(lambda: runner._update_built)

    # Ready, and a job is running: nothing new is taken, and nothing is switched.
    assert runner._service_update() is False and runner._draining_for_update
    assert runner._state.describe()["update"] == {"state": "waiting", "version": "0.1.41"}
    assert not (tmp_path / "pending-update.json").exists()

    runner._jobs_by_slot = {}
    assert runner._service_update() is True
    assert json.loads((tmp_path / "pending-update.json").read_text())["target_release"] == "0.1.41-cu118"
    assert built == ["0.1.41"]


def test_an_older_or_refused_release_is_left_alone(monkeypatch, tmp_path) -> None:
    runner = _worker(monkeypatch, tmp_path, _Marp())

    assert runner._release_to_install({"latest_release": {"version": "0.1.39"}}) is None
    assert runner._release_to_install({"latest_release": {"version": "0.1.40"}}) is None
    assert runner._release_to_install({"latest_release": {"version": "0.1.41"}})["version"] == "0.1.41"

    # Rolled back here once: not tried again by itself, but the next one is.
    (tmp_path / "switch-result.json").write_text(json.dumps(
        {"update_state": "rolled_back", "version": "0.1.40-cu118", "refused": "0.1.41-cu118", "message": "no answer"}))
    runner._check_for_update(force=True)
    assert runner._client.said == [("rolled_back", "no answer")]
    assert runner._release_to_install({"latest_release": {"version": "0.1.41"}}) is None
    assert runner._release_to_install({"latest_release": {"version": "0.1.42"}})["version"] == "0.1.42"

    # An operator who names a release means it, whichever way it goes.
    assert runner._release_to_install({"desired_release": {"version": "0.1.38"}})["version"] == "0.1.38"
    assert runner._release_to_install({"desired_release": {"version": "0.1.41"}})["version"] == "0.1.41"


def test_an_update_that_cannot_be_built_is_reported_and_work_goes_on(monkeypatch, tmp_path) -> None:
    def fail(self, release):
        raise RuntimeError("the connection dropped")

    monkeypatch.setattr(updater.UpdateInstaller, "prepare", fail)
    marp = _Marp(latest_release={"version": "0.1.41"})
    runner = _worker(monkeypatch, tmp_path, marp)
    runner._check_for_update(force=True)
    _wait_for(lambda: runner._update_error)

    assert runner._service_update() is False and not runner._draining_for_update
    assert marp.said[-1][0] == "failed" and "the connection dropped" in marp.said[-1][1]

    # Not again at once: MARP is asked every minute.
    runner._check_for_update(force=True)
    assert runner._update_release is None


def test_a_checkout_never_updates_itself(monkeypatch, tmp_path) -> None:
    runner = _worker(monkeypatch, tmp_path, _Marp())
    monkeypatch.delenv("MARP_WORKER_INSTALL_ROOT")
    assert runner._release_to_install({"latest_release": {"version": "9.9.9"}}) is None


# --- Old versions, and the launcher -----------------------------------------------------


def _versions(root, *names, active: str) -> None:
    for name in names:
        (root / "versions" / name / "runtime").mkdir(parents=True)
        (root / "versions" / name / "runtime" / "file").write_bytes(b"x")
    (root / "active.json").write_bytes(b"\xef\xbb\xbf" + json.dumps({"release": active}).encode())


def test_old_versions_are_removed_and_the_running_one_is_not(tmp_path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    _versions(tmp_path, "0.1.4-cu126", "0.1.39-cu118", ".removing-0.1.3-cpu", "0.1.40-cu118", active="0.1.40-cu118")

    removed = remove_old_versions(tmp_path, state)

    assert sorted(removed) == [".removing-0.1.3-cpu", "0.1.39-cu118", "0.1.4-cu126"]
    assert [p.name for p in (tmp_path / "versions").iterdir()] == ["0.1.40-cu118"]


def test_nothing_is_removed_while_there_may_be_a_need_to_go_back(monkeypatch, tmp_path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    _versions(tmp_path, "0.1.39-cu118", "0.1.40-cu118", active="0.1.40-cu118")

    # An update not yet known to work.
    (state / "pending-update.json").write_text("{}")
    assert remove_old_versions(tmp_path, state) == []
    (state / "pending-update.json").unlink()

    # This process running from the old version.
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "versions" / "0.1.39-cu118" / "runtime"))
    assert remove_old_versions(tmp_path, state) == []

    # An active version that is not there: something is wrong, so nothing is tidied.
    (tmp_path / "active.json").write_text('{"release": "0.1.50-cpu"}')
    monkeypatch.undo()
    assert remove_old_versions(tmp_path, state) == []


class _Process:
    """A worker process the launcher started."""

    pid = 4321

    def __init__(self, code: int = 0) -> None:
        self.code, self.stopped = code, False

    def poll(self):
        return None

    def wait(self, timeout=None):
        return self.code

    def terminate(self):
        self.stopped = True


def _launch(monkeypatch, tmp_path, healthy: bool) -> list[str]:
    """Runs the launcher with an update waiting, and returns the versions it started."""
    _versions(tmp_path, "0.1.40-cu118", "0.1.41-cu118", active="0.1.40-cu118")
    state = tmp_path / "state"
    state.mkdir()
    (tmp_path / "config.json").write_text('{"coordinator_url": "http://marp.invalid"}')
    (state / "pending-update.json").write_text(json.dumps(
        {"previous_release": "0.1.40-cu118", "target_release": "0.1.41-cu118"}))
    started: list[str] = []
    monkeypatch.setenv("MARP_WORKER_INSTALL_ROOT", str(tmp_path))
    monkeypatch.setenv("MARP_WORKER_STATE_DIR", str(state))
    monkeypatch.setattr(launcher.server_trust, "apply", lambda *_: None)
    monkeypatch.setattr(launcher, "_start", lambda version, *_: started.append(version) or _Process())
    monkeypatch.setattr(launcher, "_healthy", lambda *_args, **_kwargs: healthy)
    monkeypatch.setattr(launcher, "_tidy_when_healthy", lambda *_: None)
    monkeypatch.setattr(sys, "argv", ["launcher", "--no-tray"])
    return started


def test_a_version_that_answers_is_handed_to_its_own_launcher(monkeypatch, tmp_path) -> None:
    started = _launch(monkeypatch, tmp_path, healthy=True)
    handed = []
    monkeypatch.setattr(launcher, "_hand_over", lambda version, _root, _state, pid, _args: handed.append((version, pid)) or True)

    assert launcher.main() == 0
    assert started == ["0.1.41-cu118"] and handed == [("0.1.41-cu118", 4321)]
    assert json.loads((tmp_path / "active.json").read_text())["release"] == "0.1.41-cu118"
    assert not (tmp_path / "state" / "pending-update.json").exists()


def test_a_version_that_does_not_answer_is_undone(monkeypatch, tmp_path) -> None:
    started = _launch(monkeypatch, tmp_path, healthy=False)

    assert launcher.main() == 0
    assert started == ["0.1.41-cu118", "0.1.40-cu118"]
    assert json.loads((tmp_path / "active.json").read_text())["release"] == "0.1.40-cu118"
    result = json.loads((tmp_path / "state" / "switch-result.json").read_text())
    assert result["update_state"] == "rolled_back" and result["refused"] == "0.1.41-cu118"


def test_a_new_launcher_watches_a_worker_already_running(monkeypatch, tmp_path) -> None:
    started = _launch(monkeypatch, tmp_path, healthy=True)
    (tmp_path / "state" / "pending-update.json").unlink()
    adopted = []
    monkeypatch.setattr(launcher, "_Adopted", lambda pid: adopted.append(pid) or _Process(75))
    monkeypatch.setattr(sys, "argv", ["launcher", "--no-tray", "--adopt", "4321"])

    # The worker ends without asking to be started again.
    assert launcher.main() == 75
    assert adopted == [4321] and started == []


def test_the_tray_says_which_version_runs_and_what_is_coming() -> None:
    from marp_inference_worker.installation.tray import version_line

    assert version_line({"version": "0.1.40"}) == "Version 0.1.40"
    assert version_line({"version": "0.1.40", "update": {"state": "waiting", "version": "0.1.41"}}) \
        == "Version 0.1.40 - 0.1.41 starts after this job"
