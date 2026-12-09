# local_checkpoint.py
# Created: 2026-12-09
# Author: Isaac Travers
#
# Finds the training checkpoints earlier attempts left in this machine's job workspaces.
# A crash or a restart uploads nothing, so the only copy of a part-trained run is the
# `last.pt` in the attempt's own workspace. These functions decide which of those belong
# to a newly leased job, and which workspaces must survive the start-up sweep (#91).
# Only file reads and JSON live here: nothing opens a checkpoint, because the parent
# process does not import torch. The training engine decides whether one is usable.

# json reads the envelope each workspace was launched with.
import json

# Path types workspaces and checkpoints.
from pathlib import Path

# Any types the free-form envelope contents.
from typing import Any


# Where the training engine leaves its latest epoch inside an attempt's workspace.
# Fixed by `TrainingEngine.run()`: checkpoint_dir/train, run name "run", Ultralytics' weights/.
_LAST_CHECKPOINT = Path("work") / "train" / "run" / "weights" / "last.pt"


# _envelope_of()
# Reads the envelope an attempt's workspace was launched with.
# Inputs: the workspace directory.
# Output: the envelope mapping, or None when it is missing or unreadable.
def _envelope_of(workspace: Path) -> dict[str, Any] | None:

    try:
        envelope = json.loads((workspace / "envelope.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

    # A workspace is only evidence if its envelope has the shape the runner writes.
    return envelope if isinstance(envelope, dict) else None


# job_id_of()
# Says which job an attempt's workspace belonged to.
# Inputs: the workspace directory.
# Output: the job id as text, or None when the envelope does not say.
def job_id_of(workspace: Path) -> str | None:

    envelope = _envelope_of(workspace)
    if envelope is None:
        return None

    # The runner writes the job id into params; the envelope has no top-level copy.
    job_id = ((envelope.get("spec") or {}).get("params") or {}).get("_job_id")
    return str(job_id) if job_id is not None else None


# checkpoint_of()
# The latest-epoch checkpoint a training attempt left, if it left one.
# Inputs: the workspace directory.
# Output: the path to last.pt, or None.
# Use this to tell a training workspace worth keeping from any other leftover.
def checkpoint_of(workspace: Path) -> Path | None:

    last = workspace / _LAST_CHECKPOINT

    # An empty file is what a crash at the very start of a save can leave.
    try:
        return last if last.is_file() and last.stat().st_size > 0 else None
    except OSError:
        return None


# _hash_of()
# The sha256 a spec section names, or None when the section is absent.
# Inputs: a spec section mapping, or None.
# Output: the sha256 text, or None.
def _hash_of(section: Any) -> str | None:

    return section.get("sha256") if isinstance(section, dict) else None


# _same_run()
# Whether an earlier attempt's envelope describes the same training as a new lease.
# Inputs: the earlier attempt's spec, and the new lease's spec as JSON.
# Output: True when resuming from the earlier attempt continues the run now asked for.
#
# The starting checkpoint is part of it: an earlier attempt that began from the same
# ResumeRef (or from none) and wrote a last.pt is strictly further on than that ResumeRef,
# while a lease carrying a different one -- a later Pause -- is ahead of it (A5).
def _same_run(old: dict[str, Any], new: dict[str, Any]) -> bool:

    if old.get("engine") != new.get("engine"):
        return False

    if _hash_of(old.get("model")) != _hash_of(new.get("model")):
        return False

    if _hash_of(old.get("dataset")) != _hash_of(new.get("dataset")):
        return False

    if _hash_of(old.get("resume")) != _hash_of(new.get("resume")):
        return False

    # Every setting the coordinator sends now must be what the earlier attempt ran with.
    # The old params also hold keys the worker added, which are compared by absence here.
    old_params = old.get("params") or {}
    return all(old_params.get(name) == value for name, value in (new.get("params") or {}).items())


# find_local_checkpoints()
# The checkpoints on this machine an earlier attempt of the same run left.
# Inputs: the workspace root, the new attempt's id, its job id and its spec as JSON.
# Output: paths to last.pt files, newest first; empty when there are none.
# Use this while preparing a lease, before the new attempt's workspace exists.
def find_local_checkpoints(
    workspace_root: Path,
    attempt_id: str,
    job_id: str | None,
    spec: dict[str, Any],
) -> list[Path]:

    # Without a job id nothing can be matched safely, and nothing is guessed.
    if job_id is None or not workspace_root.is_dir():
        return []

    found: list[Path] = []
    for workspace in workspace_root.iterdir():

        # The new attempt's own workspace, if it exists already, is not an earlier one.
        if not workspace.is_dir() or workspace.name == str(attempt_id):
            continue

        last = checkpoint_of(workspace)
        if last is None or job_id_of(workspace) != str(job_id):
            continue

        envelope = _envelope_of(workspace) or {}
        if _same_run(envelope.get("spec") or {}, spec):
            found.append(last)

    # The newest is the furthest on: a later attempt of the same run resumed from an earlier one.
    return sorted(found, key=lambda path: path.stat().st_mtime, reverse=True)


# workspaces_to_keep()
# The workspaces the start-up sweep must leave, because a lost job may come back here.
# Inputs: the workspace root and the attempt ids the in-flight record named as lost.
# Output: the set of workspace directories to keep.
#
# Kept by job rather than by attempt: an attempt that resumed from an earlier one's
# checkpoint and crashed before finishing its first epoch has no last.pt of its own,
# and the earlier workspace is then the only copy of the run.
def workspaces_to_keep(workspace_root: Path, lost_attempt_ids: set[str]) -> set[Path]:

    if not lost_attempt_ids or not workspace_root.is_dir():
        return set()

    # Which jobs the lost attempts were running.
    lost_jobs = {
        job_id
        for attempt_id in lost_attempt_ids
        if (job_id := job_id_of(workspace_root / str(attempt_id))) is not None
    }

    return {
        workspace
        for workspace in workspace_root.iterdir()
        if workspace.is_dir()
        and checkpoint_of(workspace) is not None
        and job_id_of(workspace) in lost_jobs
    }
