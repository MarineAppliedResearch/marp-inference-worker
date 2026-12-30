# schedule.py
# Created: 2026-12-29
# Author: Isaac Travers
#
# When the owner of this computer lets the worker use it: any time, only while nobody is
# using the computer, only between set hours, or both.
# The choice is kept in the state folder, so it outlives a restart and an update.
#
# What belongs here: the choice, and whether it allows work right now. Holding the jobs when
# it does not is worker_state.py's and the runner's, the same way as for Pause.

# json keeps the choice.
import json

# sys says which system to ask about the keyboard and mouse.
import sys

# datetime gives the time of day here, which is what a person means by "from eight".
from datetime import datetime

# Path names the state folder.
from pathlib import Path

# Any types the choice as it is kept and sent.
from typing import Any


# How long nobody must have touched the computer before it counts as not in use, in seconds.
# Long enough to read a page or take a call without the fans starting.
IDLE_AFTER_S = 5 * 60

# The file the choice is kept in.
_FILE = "when-to-run.json"

# What a worker does until somebody chooses: work whenever there is work.
ANY_TIME: dict[str, Any] = {"only_when_idle": False, "hours": None}


# _minutes()
# A time of day as minutes past midnight.
# Inputs: text such as "20:00" or "7:30". Output: the minutes.
# Raises ValueError for anything that is not a time of day.
def _minutes(text: str) -> int:

    hour, _, minute = str(text).strip().partition(":")
    try:
        hours, minutes = int(hour), int(minute or 0)
    except ValueError:
        raise ValueError(f"{text!r} is not a time of day; write it like 20:00") from None
    if not (0 <= hours <= 23 and 0 <= minutes <= 59):
        raise ValueError(f"{text!r} is not a time of day; write it like 20:00")
    return hours * 60 + minutes


# normalise()
# Checks a choice and puts it in the form it is kept in.
# Inputs: a mapping with `only_when_idle` and `hours`, either of which may be missing.
# Output: the choice, with times written as HH:MM.
# Raises ValueError for hours that are not a span of time.
def normalise(choice: dict[str, Any]) -> dict[str, Any]:

    hours = choice.get("hours")
    if hours:
        start, end = _minutes(hours.get("from")), _minutes(hours.get("to"))
        if start == end:
            raise ValueError("the two times are the same, so there is no time in between")
        hours = {"from": f"{start // 60:02d}:{start % 60:02d}", "to": f"{end // 60:02d}:{end % 60:02d}"}
    return {"only_when_idle": bool(choice.get("only_when_idle")), "hours": hours or None}


# read()
# The choice kept on this computer.
# Inputs: the state folder. Output: the choice; any time when none was made or it is unreadable.
def read(state_dir: Path) -> dict[str, Any]:

    try:
        return normalise(json.loads((Path(state_dir) / _FILE).read_text(encoding="utf-8-sig")))
    except (OSError, ValueError, AttributeError, TypeError):
        return dict(ANY_TIME)


# write()
# Keeps a choice.
# Inputs: the state folder and the choice. Output: the choice as kept.
def write(state_dir: Path, choice: dict[str, Any]) -> dict[str, Any]:

    kept = normalise(choice)
    path = Path(state_dir) / _FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(kept, indent=2), encoding="utf-8")
    temporary.replace(path)
    return kept


# idle_seconds()
# How long since anybody touched this computer's keyboard or mouse.
# Inputs: none.
# Output: seconds, or None where the system cannot say.
# Windows only so far. Linux has no one way to ask that works under Wayland.
def idle_seconds() -> float | None:

    if sys.platform != "win32":
        return None

    import ctypes

    # What Windows fills in: its own size, and when the last touch was.
    class _LastInput(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint), ("at", ctypes.c_uint)]

    last = _LastInput(size=ctypes.sizeof(_LastInput))
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(last)):
        return None

    # Both are milliseconds since Windows started, in 32 bits, which wrap every 49 days.
    now = ctypes.windll.kernel32.GetTickCount() & 0xFFFFFFFF
    return ((now - last.at) & 0xFFFFFFFF) / 1000.0


# can_tell_idle()
# Whether "only when nobody is using it" can be offered here.
# Inputs: none. Output: True when idle_seconds() has an answer.
def can_tell_idle() -> bool:

    return idle_seconds() is not None


# why_not_now()
# Why the choice does not allow work right now.
# Inputs: the choice, the time here, and how long the computer has been idle.
# Output: a short reason to show the owner, or None when work is allowed.
def why_not_now(choice: dict[str, Any], now: datetime, idle_s: float | None) -> str | None:

    hours = choice.get("hours")
    if hours:
        start, end = _minutes(hours["from"]), _minutes(hours["to"])
        at = now.hour * 60 + now.minute
        # Twenty to seven runs over midnight, which is the usual thing to want.
        inside = start <= at < end if start < end else at >= start or at < end
        if not inside:
            return f"waiting until {hours['from']}"

    # Where nobody can tell, the choice cannot be kept, and never working would be worse.
    if choice.get("only_when_idle") and idle_s is not None and idle_s < IDLE_AFTER_S:
        return "waiting until nobody is using this computer"
    return None
