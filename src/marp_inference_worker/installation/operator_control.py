"""Durable local control selected by the volunteer who owns this machine."""

import json
import os
from pathlib import Path


# "pause" is the volunteer's own, added for #57: suspend the job where it stands
# and give me my machine back. It is deliberately not "finish", which means the
# opposite -- let the running job complete and take nothing new after it.
VALID_ACTIONS = {"running", "pause", "finish", "stop"}


def state_path() -> Path:
    state_dir = Path(os.environ.get("MARP_WORKER_STATE_DIR") or Path("data") / "worker")
    return state_dir / "operator-control.json"


def read_action() -> str:
    path = state_path()
    if not path.is_file():
        return "running"
    try:
        # `utf-8-sig`: this file is the volunteer's, and anything on Windows that writes it
        # -- PowerShell, Notepad -- leaves a byte-order mark.
        action = str(json.loads(path.read_text(encoding="utf-8-sig")).get("action"))
    except (OSError, ValueError):
        return "finish"
    return action if action in VALID_ACTIONS else "finish"


# answered_resume()
# The last resume MARP asked for that this worker has answered, or None.
# Kept beside the choice, so a restart does not obey the same one again and undo a Stop
# chosen since.
def answered_resume() -> str | None:
    try:
        answered = json.loads(state_path().read_text(encoding="utf-8-sig")).get("answered_resume")
    except (OSError, ValueError, AttributeError):
        return None
    return str(answered) if answered else None


# write_action()
# Records what the worker should do from now on.
# Inputs: the action, and the resume from MARP it answers, when it does.
# Output: none.
def write_action(action: str, answers: str | None = None) -> None:
    if action not in VALID_ACTIONS:
        raise ValueError(f"unknown operator action: {action}")
    path = state_path()
    choice = {"action": action}
    answered = answers or answered_resume()
    if answered:
        choice["answered_resume"] = answered
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(choice, indent=2), encoding="utf-8")
    temporary.replace(path)
