# training.py
# Created: 2026-12-29
# Author: Isaac Travers
#
# The live window of a training job (#83). A training run has no video to show, so it had no
# window at all and Foreground showed nothing for as long as it ran. This one shows how far
# the run has got, how the scores are moving, and the picture the trainer last drew.
#
# It listens to what the engine already reports to MARP and asks the engine for nothing, so
# every training engine gets a window and none of them knows it.
#
# What belongs here: gathering what the window shows. The page is training.html.

# threading keeps the window off the training loop.
import threading

# time measures how long the run has been going.
import time

# Path finds the pictures the trainer draws.
from pathlib import Path

# Any and Mapping type the job spec and the reported fields.
from typing import Any, Mapping

# LiveWatch opens and closes the window as the volunteer chooses.
from marp_inference_worker.watch.switch import LiveWatch


# How often the window is given fresh numbers, in seconds.
_EVERY_S = 1.0

# What Ultralytics draws in the run's folder, best first: the model's own answers on
# pictures it is tested with, then the pictures it is learning from. The first are drawn only
# when a run may be ending, so the second are what most of a run shows.
_SAMPLES = ("val_batch*_pred.jpg", "train_batch*.jpg")

# How many epochs of scores the window keeps.
_HISTORY = 1000


# TrainingWatch
# One training job's window, from its first report to its last.
class TrainingWatch:

    # __init__()
    # Inputs: the job's spec, its workspace, and warn(message) for a window that fails.
    # Output: a TrainingWatch that is not running yet; start() runs it.
    def __init__(self, spec: Mapping[str, Any], workspace: Path, warn) -> None:

        self._spec = spec
        self._workspace = Path(workspace)
        self._warn = warn
        self._started_at = time.time()

        # Guards what heard() writes and the window's thread reads.
        self._lock = threading.Lock()
        self._progress: dict[str, Any] = {}
        self._batch: dict[str, Any] = {}
        self._history: list[dict[str, Any]] = []

        # Stops the window's thread at the end of the job.
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="training-watch", daemon=True)

    # start()
    # Starts showing the run, if the volunteer is watching.
    def start(self) -> "TrainingWatch":

        self._thread.start()
        return self

    # heard()
    # Takes note of something the engine reported.
    # Inputs: the event's kind and its fields, exactly as they go to the worker.
    # Output: none.
    def heard(self, kind: str, fields: Mapping[str, Any]) -> None:

        with self._lock:
            if kind == "progress":
                self._progress = dict(fields)
            elif kind == "metrics":
                numbers = {k: v for k, v in dict(fields.get("metrics") or {}).items()
                           if isinstance(v, (int, float)) and not isinstance(v, bool)}
                if fields.get("phase") == "training":
                    # One finished epoch: a point on the chart.
                    self._history.append({"epoch": fields.get("step"), **numbers})
                    del self._history[:-_HISTORY]
                else:
                    # Many a second while an epoch runs: only the latest matters.
                    self._batch = {"phase": fields.get("phase"), **numbers}

    # sample()
    # The newest picture the trainer has drawn.
    # Inputs: none. Output: its path, or None before there is one.
    def sample(self) -> Path | None:

        for pattern in _SAMPLES:
            found = []
            for picture in (self._workspace / "work").rglob(pattern):
                try:
                    found.append((picture.stat().st_mtime, picture))
                except OSError:
                    continue
            if found:
                return max(found)[1]
        return None

    # packet()
    # What the page is given: everything it shows, every time.
    # Inputs: a number that rises with each packet.
    # Output: a JSON-safe mapping.
    # Whole rather than changes only, because a window may be opened or reloaded at any moment.
    def packet(self, number: int) -> dict[str, Any]:

        params = self._spec.get("params") or {}
        drawn = self.sample()
        try:
            drawn_at = drawn.stat().st_mtime if drawn is not None else None
        except OSError:
            drawn_at = None

        with self._lock:
            return {
                "frame_number": number,
                "job_id": params.get("_job_id"),
                "model_name": (self._spec.get("model") or {}).get("name"),
                "progress": dict(self._progress),
                "batch": dict(self._batch),
                "history": list(self._history),
                "elapsed_s": round(time.time() - self._started_at, 1),
                # Changes when there is a new picture, which is when the page asks for it.
                "sample": drawn_at,
                # Training pictures carry the right answers, not the model's, and the page says so.
                "sample_shows": None if drawn is None else "found" if drawn.name.startswith("val_") else "learning",
            }

    # _open()
    # Opens the window in the given mode.
    # Output: a started window, or None when it could not open.
    def _open(self, mode: str) -> Any:

        from marp_inference_worker.watch import WatchDisplay

        params = self._spec.get("params") or {}
        window = WatchDisplay(
            screen_mode=mode,
            workspace=self._workspace,
            warn=self._warn,
            job_id=str(params.get("_job_id") or "") or None,
            attempt_id=str(params.get("_attempt_id") or "") or None,
            slot_index=int(params.get("slot_index") or 0),
            slot_count=int(params.get("slot_count") or 1),
            profile_root=Path(str(params["watch_profile_root"])) if params.get("watch_profile_root") else None,
            page="training.html",
            sample=self.sample,
        )
        return window if window.start() else None

    # _run()
    # Keeps the window true until the job ends. Runs on its own thread.
    # A window is never worth a training run, so nothing raised here leaves this thread.
    def _run(self) -> None:

        watch = None
        number = 0
        try:
            mode = str((self._spec.get("params") or {}).get("_watch_screen_mode", "off"))
            watch = LiveWatch(self._workspace, mode, self._open, draw="present_packet")
            while not self._stop.wait(_EVERY_S):
                if watch.showing():
                    number += 1
                    watch.present(self.packet(number))
        except Exception as error:
            self._warn(f"the training window stopped: {type(error).__name__}: {error}")
        finally:
            if watch is not None:
                watch.close()

    # close()
    # Closes the window at the end of the job.
    def close(self) -> None:

        self._stop.set()
        self._thread.join(timeout=10.0)
