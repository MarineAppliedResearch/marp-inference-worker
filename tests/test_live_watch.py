# test_live_watch.py
# Created: 2026-12-29
# Author: Isaac Travers
#
# A job's live window follows what the volunteer chooses while the job runs (#83), a training
# job has one too, and no window moves because another job started (#89).
# No browser is opened here: a stand-in records what the job asked of its window.
#
# What belongs here: when a window exists. What it draws and how it is served is
# test_watch_display.py.

# json reads the file a job is told through.
import json

# re reads the page's own names out of it.
import re

# Path and SimpleNamespace build the stand-ins.
from pathlib import Path
from types import SimpleNamespace

import pytest

from marp_inference_worker.jobs.runner import JobRunner
from marp_inference_worker.jobs.worker_state import WorkerState
from marp_inference_worker.watch import switch
from marp_inference_worker.watch.switch import LiveWatch, read_screen, write_screen
from marp_inference_worker.watch.training import TrainingWatch


# Window
# Stands in for a WatchDisplay: up at once unless told otherwise.
class Window:

    def __init__(self, mode: str, connected: bool = True) -> None:

        self.mode, self.up, self.alive = mode, connected, True
        self.drawn, self.closed = [], False

    def connected(self) -> bool:

        return self.up

    def present(self, *args, **_kwargs) -> bool:

        self.drawn.append(args)
        return self.alive

    def close(self) -> None:

        self.closed = True


# opened()
# A place to collect the windows a LiveWatch opens, and the function that opens them.
# Inputs: whether a new window's browser is up at once.
# Output: (windows, open_window).
def opened(connected: bool = True):

    windows: list[Window] = []

    def open_window(mode: str) -> Window:

        windows.append(Window(mode, connected))
        return windows[-1]

    return windows, open_window


# look_every_time()
# Has a LiveWatch look at the file on every call, so a test need not wait a second.
@pytest.fixture(autouse=True)
def look_every_time(monkeypatch) -> None:

    monkeypatch.setattr(switch, "_LOOK_EVERY_S", 0.0)


# test_foreground_chosen_while_a_job_runs_opens_its_window()
# Verifies #83: a job that started in Background gets a window when one is asked for.
def test_foreground_chosen_while_a_job_runs_opens_its_window(tmp_path) -> None:

    windows, open_window = opened()
    write_screen(tmp_path, "off", 1)
    watch = LiveWatch(tmp_path, "off", open_window)
    assert not watch.showing() and windows == []

    write_screen(tmp_path, "window", 2)
    assert watch.showing()
    watch.present("a frame")
    assert windows[0].mode == "window" and windows[0].drawn == [("a frame",)]


# test_background_closes_the_window_and_foreground_brings_it_back()
# Verifies a job follows the choice both ways, as often as it is made.
def test_background_closes_the_window_and_foreground_brings_it_back(tmp_path) -> None:

    windows, open_window = opened()
    write_screen(tmp_path, "window", 1)
    watch = LiveWatch(tmp_path, "window", open_window)
    assert watch.showing()

    write_screen(tmp_path, "off", 2)
    assert not watch.showing() and windows[0].closed

    write_screen(tmp_path, "window", 3)
    assert watch.showing() and len(windows) == 2


# test_a_window_closed_by_hand_stays_closed_until_foreground_is_chosen_again()
# Verifies a job does not put back a window somebody closed, until they ask for it.
def test_a_window_closed_by_hand_stays_closed_until_foreground_is_chosen_again(tmp_path) -> None:

    windows, open_window = opened()
    write_screen(tmp_path, "window", 1)
    watch = LiveWatch(tmp_path, "window", open_window)

    # Closing it is what makes present() answer False.
    windows[0].alive = False
    watch.present("a frame")
    assert not watch.showing() and not watch.showing() and len(windows) == 1

    # The same mode again is a new request.
    write_screen(tmp_path, "window", 2)
    assert watch.showing() and len(windows) == 2


# test_a_job_does_not_wait_for_a_window_opened_part_way_through()
# Verifies frames are skipped, not held up, until a new window's browser is there.
def test_a_job_does_not_wait_for_a_window_opened_part_way_through(tmp_path) -> None:

    windows, open_window = opened(connected=False)
    write_screen(tmp_path, "off", 1)
    watch = LiveWatch(tmp_path, "off", open_window)
    write_screen(tmp_path, "window", 2)

    assert not watch.showing() and len(windows) == 1
    windows[0].up = True
    assert watch.showing()


# test_a_half_written_choice_leaves_things_as_they_are()
# Verifies an unreadable file is not taken for a choice.
def test_a_half_written_choice_leaves_things_as_they_are(tmp_path) -> None:

    (tmp_path / switch.SCREEN_FILE).write_text('{"mode": "win', encoding="utf-8")
    assert read_screen(tmp_path, ("off", 4)) == ("off", 4)


# test_choosing_a_mode_tells_every_running_job_at_once()
# Verifies the worker passes the choice on as it is made, not at the loop's next pass.
def test_choosing_a_mode_tells_every_running_job_at_once(tmp_path) -> None:

    state = WorkerState()
    runner = JobRunner(client=SimpleNamespace(), state_dir=tmp_path, worker_state=state, slot_count=2)
    jobs = [SimpleNamespace(attempt_id=str(n), workspace=tmp_path / "jobs" / str(n)) for n in (7, 8)]
    runner._jobs_by_slot = dict(enumerate(jobs))

    state.set_screen_mode("window")
    first = [json.loads((job.workspace / switch.SCREEN_FILE).read_text()) for job in jobs]
    state.set_screen_mode("window")
    again = json.loads((jobs[0].workspace / switch.SCREEN_FILE).read_text())

    assert [said["mode"] for said in first] == ["window", "window"]
    # Asked for twice, so a window closed in between comes back.
    assert again["asked"] > first[0]["asked"]


# test_window_places_never_shrink_and_are_remembered()
# Verifies #89: a job starting or ending does not change where windows go, and the next
# start of the worker lays them out the same way.
def test_window_places_never_shrink_and_are_remembered(tmp_path) -> None:

    def runner() -> JobRunner:

        return JobRunner(client=SimpleNamespace(), state_dir=tmp_path, worker_state=WorkerState(), slot_count=4)

    first = runner()
    first._effective_slots = 1
    assert first._window_places() == 1
    first._effective_slots = 3
    assert first._window_places() == 3

    # A job ends and the machine runs fewer: the layout stays.
    first._effective_slots = 1
    assert first._window_places() == 3

    second = runner()
    second._effective_slots = 1
    assert second._window_places() == 3


# test_a_training_job_shows_its_progress_scores_and_newest_picture()
# Verifies the training window is given what the engine already reports.
def test_a_training_job_shows_its_progress_scores_and_newest_picture(tmp_path) -> None:

    run = tmp_path / "work" / "train" / "run"
    run.mkdir(parents=True)
    spec = {"model": {"name": "starfish"}, "params": {"_job_id": "1083"}}
    watch = TrainingWatch(spec, tmp_path, warn=lambda _message: None)

    watch.heard("progress", {"done": 2, "total": 10, "unit": "epochs", "phase": "training"})
    watch.heard("metrics", {"step": 1, "phase": "training", "metrics": {"metrics/mAP50(B)": 0.41}})
    watch.heard("metrics", {"step": 2, "phase": "training", "metrics": {"metrics/mAP50(B)": 0.52}})
    watch.heard("metrics", {"step": 90, "phase": "training_batch",
                            "metrics": {"epoch": 3, "batch": 5, "batches_total": 50, "train/box_loss": 1.2}})
    assert watch.packet(1)["sample"] is None

    # The pictures it is learning from first, then the model's own answers once there are some.
    (run / "train_batch0.jpg").write_bytes(b"learning")
    assert watch.sample().name == "train_batch0.jpg"
    assert watch.packet(1)["sample_shows"] == "learning"
    (run / "val_batch0_pred.jpg").write_bytes(b"found")
    assert watch.sample().name == "val_batch0_pred.jpg"
    assert watch.packet(1)["sample_shows"] == "found"

    packet = json.loads(json.dumps(watch.packet(2)))
    assert packet["job_id"] == "1083" and packet["model_name"] == "starfish"
    assert packet["progress"]["done"] == 2 and packet["batch"]["batch"] == 5
    assert [row["epoch"] for row in packet["history"]] == [1, 2]
    assert packet["sample"] is not None


# test_the_training_page_has_every_element_it_reaches_for()
# Verifies the page's script against its own markup; nothing here runs it.
def test_the_training_page_has_every_element_it_reaches_for() -> None:

    page = (Path(switch.__file__).parent / "training.html").read_text(encoding="utf-8")
    wanted = set(re.findall(r"\bat\('([^']+)'\)", page))

    assert wanted and wanted <= set(re.findall(r'id="([^"]+)"', page))
    for field in ("progress", "batch", "history", "sample", "sample_shows", "elapsed_s", "job_id", "model_name"):
        assert field in page
