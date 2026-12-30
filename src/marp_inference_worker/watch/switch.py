# switch.py
# Created: 2026-12-29
# Author: Isaac Travers
#
# Opens and closes a running job's live window when the volunteer changes their mind (#83).
# A job used to read the machine's screen mode once, when it started, so choosing Foreground
# did nothing until the next job. The worker now leaves the choice in a small file in the
# job's workspace, and the job looks at it about once a second.
#
# What belongs here: whether a job has a window right now. What a window draws is
# display.py's and training.py's.

# json holds the choice in the file.
import json

# time spaces the looks at the file.
import time

# Path names the job's workspace.
from pathlib import Path

# Any and Callable type the window and the function that makes one.
from typing import Any, Callable


# The file in a job's workspace that says what the volunteer wants to see.
SCREEN_FILE = "SCREEN"

# How often a job looks at it, in seconds. "Within a few seconds" is what a person notices.
_LOOK_EVERY_S = 1.0

# How long a window opened mid-job has to connect before it is given up on, in seconds.
_CONNECT_WITHIN_S = 60.0


# write_screen()
# Tells one job what the volunteer wants to see. Called by the worker, never by the job.
# Inputs: the job's workspace, the screen mode, and how many times a mode has been chosen.
# Output: none.
# The count is what tells "still in Foreground" from "Foreground chosen again", which is how
# somebody who closed a window gets it back.
def write_screen(workspace: Path, mode: str, asked: int) -> None:

    workspace.mkdir(parents=True, exist_ok=True)
    temporary = workspace / f"{SCREEN_FILE}.tmp"
    temporary.write_text(json.dumps({"mode": mode, "asked": asked}), encoding="utf-8")
    temporary.replace(workspace / SCREEN_FILE)


# read_screen()
# What the volunteer wants to see, as the worker last said.
# Inputs: the job's workspace and the answer to give when nothing has been said.
# Output: (mode, asked).
def read_screen(workspace: Path, default: tuple[str, int]) -> tuple[str, int]:

    try:
        said = json.loads((workspace / SCREEN_FILE).read_text(encoding="utf-8"))
        return str(said["mode"]), int(said["asked"])
    except (OSError, ValueError, KeyError, TypeError):
        # Not written yet, or caught mid-replace: whatever was true before still is.
        return default


# LiveWatch
# One job's window, present or not as the volunteer last chose.
class LiveWatch:

    # __init__()
    # Inputs: the job's workspace, the mode it started in, open_window(mode), which returns a
    #   started window or None when it could not open, and which of the window's methods
    #   draws: `present` for a video frame, `present_packet` for anything else.
    # Output: a LiveWatch, with its window already open when the mode asks for one.
    def __init__(self, workspace: Path, mode: str, open_window: Callable[[str], Any],
                 draw: str = "present") -> None:

        self._workspace = Path(workspace)
        self._open_window = open_window
        self._draw = draw

        # The last answer from the file, and when it was read.
        self._wanted = read_screen(self._workspace, (mode, 0))
        self._looked_at = time.monotonic()

        # The window, or None. `_opened_at` is set only for one opened mid-job.
        self._window: Any = None
        self._opened_at: float | None = None

        # The choice whose window went away by itself: closed by hand, or it would not open.
        # It is not reopened until a mode is chosen again.
        self._gave_up_on: int | None = None

        if self._wanted[0] != "off":
            self._open()

    # _open()
    # Opens the window for the current choice, remembering a failure so it is not retried.
    def _open(self) -> None:

        self._window = self._open_window(self._wanted[0])
        if self._window is None:
            self._gave_up_on = self._wanted[1]

    # _drop()
    # Lets go of a window that has gone or did not come up.
    def _drop(self) -> None:

        self._window.close()
        self._window = None
        self._gave_up_on = self._wanted[1]

    # showing()
    # Whether there is a window to draw in, opening or closing it as the choice changed.
    # Inputs: none.
    # Output: True when a picture should be offered to present().
    # Use this before building what present() needs, so a job in Background pays nothing.
    def showing(self) -> bool:

        now = time.monotonic()
        if now - self._looked_at >= _LOOK_EVERY_S:
            self._looked_at = now
            self._wanted = read_screen(self._workspace, self._wanted)
            mode, asked = self._wanted
            if mode == "off" and self._window is not None:
                self._window.close()
                self._window = None
            elif mode != "off" and self._window is None and asked != self._gave_up_on:
                self._open()
                self._opened_at = now

        if self._window is None:
            return False

        # A window opened mid-job is not waited for: the job goes on, and draws once it is up.
        if self._opened_at is not None:
            if self._window.connected():
                self._opened_at = None
            elif now - self._opened_at > _CONNECT_WITHIN_S:
                self._drop()
                return False
            else:
                return False
        return True

    # present()
    # Offers one picture to the window.
    # Inputs: whatever the window's own drawing method takes.
    # Output: none. A window that has stopped answering is let go, and the job carries on.
    def present(self, *args: Any, **kwargs: Any) -> None:

        if self._window is not None and not getattr(self._window, self._draw)(*args, **kwargs):
            self._drop()

    # close()
    # Closes the window at the end of the job, if there is one.
    def close(self) -> None:

        if self._window is not None:
            self._window.close()
            self._window = None
