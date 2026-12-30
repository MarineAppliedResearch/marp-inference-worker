# test_schedule.py
# Created: 2026-12-29
# Author: Isaac Travers
#
# When the owner of a computer lets the worker use it: the choice, whether it allows work
# now, and what happens to a running job when it stops doing so.
#
# What belongs here: the owner's times. Pause and the other buttons are
# test_volunteer_control.py.

# sys says whether this is Windows, which is the only system that can be asked about idle time.
import sys

# datetime builds the times of day.
from datetime import datetime

# SimpleNamespace stands in for a job and a server.
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from marp_inference_worker.installation import schedule
from marp_inference_worker.installation import tray as tray_module
from marp_inference_worker.jobs.runner import JobRunner
from marp_inference_worker.jobs.worker_state import WorkerState


# at()
# A time of day, on any day.
def at(text: str) -> datetime:

    return datetime.fromisoformat(f"2026-12-29T{text}")


# test_hours_run_over_midnight()
# Verifies nights work, which is the hours most people would lend a computer for.
@pytest.mark.parametrize("hours, now, allowed", [
    (("20:00", "07:00"), "23:30", True), (("20:00", "07:00"), "03:00", True),
    (("20:00", "07:00"), "07:00", False), (("20:00", "07:00"), "12:00", False),
    (("20:00", "07:00"), "20:00", True),
    (("09:00", "17:00"), "12:00", True), (("09:00", "17:00"), "17:00", False), (("09:00", "17:00"), "03:00", False),
])
def test_hours_run_over_midnight(hours, now, allowed) -> None:

    choice = {"only_when_idle": False, "hours": {"from": hours[0], "to": hours[1]}}
    assert (schedule.why_not_now(choice, at(now), None) is None) is allowed


# test_only_when_idle_waits_until_nobody_has_touched_the_computer_for_a_while()
def test_only_when_idle_waits_until_nobody_has_touched_the_computer_for_a_while() -> None:

    choice = {"only_when_idle": True, "hours": None}
    assert "nobody is using" in schedule.why_not_now(choice, at("12:00"), 10.0)
    assert schedule.why_not_now(choice, at("12:00"), schedule.IDLE_AFTER_S) is None

    # Where nobody can tell, it works: the other answer is a worker that never does.
    assert schedule.why_not_now(choice, at("12:00"), None) is None


# test_both_choices_have_to_allow_it()
def test_both_choices_have_to_allow_it() -> None:

    choice = {"only_when_idle": True, "hours": {"from": "20:00", "to": "07:00"}}
    assert schedule.why_not_now(choice, at("12:00"), 9999) == "waiting until 20:00"
    assert "nobody is using" in schedule.why_not_now(choice, at("22:00"), 1)
    assert schedule.why_not_now(choice, at("22:00"), 9999) is None


# test_a_choice_is_kept_and_a_bad_one_is_refused()
def test_a_choice_is_kept_and_a_bad_one_is_refused(tmp_path) -> None:

    assert schedule.read(tmp_path) == schedule.ANY_TIME
    schedule.write(tmp_path, {"only_when_idle": True, "hours": {"from": "8:00", "to": "17"}})
    assert schedule.read(tmp_path) == {"only_when_idle": True, "hours": {"from": "08:00", "to": "17:00"}}

    for hours in ({"from": "25:00", "to": "07:00"}, {"from": "eight", "to": "nine"}, {"from": "07:00", "to": "07:00"}):
        with pytest.raises(ValueError):
            schedule.write(tmp_path, {"hours": hours})
    assert schedule.read(tmp_path)["hours"] == {"from": "08:00", "to": "17:00"}


# test_windows_says_how_long_the_computer_has_been_idle()
# Verifies the real call answers with a sensible number.
@pytest.mark.skipif(sys.platform != "win32", reason="only Windows can be asked")
def test_windows_says_how_long_the_computer_has_been_idle() -> None:

    idle = schedule.idle_seconds()
    assert idle is not None and 0 <= idle < 50 * 24 * 3600


# Job
# Stands in for a running job, and records what it was told.
class Job:

    def __init__(self) -> None:

        self.attempt_id, self.stop_requested, self.told = "4868", False, []

    def request_pause(self) -> None:

        self.told.append("pause")

    def release_pause(self) -> None:

        self.told.append("go on")

    def request_yield(self) -> None:

        self.told.append("hand back")
        self.stop_requested = True


# worker()
# A runner with one job, on a computer idle for as long as the returned list says.
def worker(monkeypatch, tmp_path):

    idle = [9999.0]
    monkeypatch.setattr(schedule, "idle_seconds", lambda: idle[0])
    state = WorkerState()
    runner = JobRunner(client=SimpleNamespace(), state_dir=tmp_path, worker_state=state, slot_count=1)
    job = Job()
    runner._jobs_by_slot = {0: job}
    return runner, state, job, idle


# test_a_job_is_held_the_moment_somebody_comes_back_and_goes_on_when_they_leave()
def test_a_job_is_held_the_moment_somebody_comes_back_and_goes_on_when_they_leave(monkeypatch, tmp_path) -> None:

    runner, state, job, idle = worker(monkeypatch, tmp_path)
    schedule.write(tmp_path, {"only_when_idle": True})
    runner._keep_to_the_schedule()
    assert not state.is_paused() and "pause" not in job.told

    idle[0] = 0.5
    runner._keep_to_the_schedule()
    assert job.told[-1] == "pause" and runner.free_slots() == 0
    assert "nobody is using" in state.describe()["pause_reason"]

    idle[0] = 9999.0
    runner._keep_to_the_schedule()
    assert job.told[-1] == "go on" and not state.is_paused()


# test_a_job_held_too_long_goes_back_to_marp()
# Verifies the graphics card is given up, as it is for Pause, and no work is thrown away.
def test_a_job_held_too_long_goes_back_to_marp(monkeypatch, tmp_path) -> None:

    runner, state, job, idle = worker(monkeypatch, tmp_path)
    schedule.write(tmp_path, {"only_when_idle": True})
    idle[0] = 0.5
    runner._keep_to_the_schedule()
    monkeypatch.setattr(state, "suspended_for", lambda: 301.0)
    runner._apply_pause_to_running_jobs()

    assert job.told[-2:] == ["go on", "hand back"]


# test_pause_is_not_undone_by_the_owners_times()
# Verifies pressing Pause holds until it is lifted by hand, whatever the time.
def test_pause_is_not_undone_by_the_owners_times(monkeypatch, tmp_path) -> None:

    runner, state, job, idle = worker(monkeypatch, tmp_path)
    schedule.write(tmp_path, {"only_when_idle": True})
    state.set_operator_action("pause")
    idle[0] = 0.5
    runner._keep_to_the_schedule()
    idle[0] = 9999.0
    runner._keep_to_the_schedule()

    assert state.is_paused() and state.suspended_for() is not None


# test_the_control_page_takes_a_choice_and_says_why_it_waits()
def test_the_control_page_takes_a_choice_and_says_why_it_waits(monkeypatch, tmp_path) -> None:

    from marp_inference_worker.main import app

    monkeypatch.setenv("MARP_WORKER_STATE_DIR", str(tmp_path))
    client = TestClient(app)
    answer = client.post("/status/schedule", json={"only_when_idle": True, "hours": {"from": "20:00", "to": "07:00"}})

    assert answer.status_code == 200
    assert schedule.read(tmp_path) == {"only_when_idle": True, "hours": {"from": "20:00", "to": "07:00"}}
    assert client.post("/status/schedule", json={"hours": {"from": "late", "to": "early"}}).status_code == 400


# test_the_tray_offers_the_times_and_says_what_it_waits_for()
# Verifies the menu's choices reach the worker, and that waiting is not shown as Paused.
def test_the_tray_offers_the_times_and_says_what_it_waits_for(monkeypatch) -> None:

    monkeypatch.setattr(tray_module, "can_tell_idle", lambda: True)
    tray = tray_module.WorkerTray(port=8010)
    sent = []
    tray._post = lambda path, body: (sent.append((path, body)), True)[1]
    when = next(item for item in tray.build_menu() if str(item.text) == "When to run").submenu
    choices = {str(item.text): item for item in when}
    assert choices["Any time"].checked

    choices["Only when nobody is using this computer"](None)
    assert sent[-1] == ("/status/schedule", {"only_when_idle": True, "hours": None})

    # The hours chosen before stay when the other half is changed.
    tray._status = {"schedule": {"only_when_idle": True, "hours": {"from": "20:00", "to": "07:00"}}}
    choices["Only when nobody is using this computer"](None)
    assert sent[-1][1] == {"only_when_idle": False, "hours": {"from": "20:00", "to": "07:00"}}
    assert str(list(when)[2].text) == "Only from 20:00 to 07:00..."

    status = {"paused": True, "operator_action": "running", "screen_mode": "window", "schedule": {"waiting": "waiting until 20:00"}}
    assert tray_module.state_from_status(status) == "foreground"
    assert tray_module.tooltip_for("foreground", status) == "MARP worker - waiting until 20:00."
    assert tray_module.state_from_status({**status, "operator_action": "pause"}) == "paused"
