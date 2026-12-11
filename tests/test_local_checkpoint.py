# test_local_checkpoint.py
# Created: 2026-12-09
# Author: Isaac Travers
#
# Tests for finding the training checkpoints earlier attempts left on this machine (#91).
# Pure file and JSON tests: workspaces are built the way the runner and the training
# engine lay them out, with no child process, no torch and no coordinator.

# json writes the envelope each fake workspace was launched with.
import json

# os sets file times, so "newest first" is decided by the test and not by the clock.
import os

# Path types the fake workspaces.
from pathlib import Path

# The module under test.
from marp_inference_worker.jobs import local_checkpoint


# The spec a training lease carries, as the runner dumps it to JSON.
def a_training_spec(**overrides) -> dict:

    spec = {
        "engine": "marp_training",
        "model": {"name": "m", "url": "/m", "sha256": "a" * 64},
        "dataset": {"url": "/d", "sha256": "b" * 64},
        "resume": None,
        "params": {"epochs": 30, "imgsz": 1280, "batch": 5},
    }
    spec.update(overrides)
    return spec


# a_workspace()
# Builds an attempt workspace as the runner and the training engine leave it.
# Inputs: the workspace root, attempt id, job id, the spec, and whether last.pt exists.
# Output: the workspace directory.
def a_workspace(root: Path, attempt_id: str, job_id: str, spec: dict, with_checkpoint: bool = True) -> Path:

    workspace = root / attempt_id

    # The runner adds its own keys to params before writing the envelope.
    stored = json.loads(json.dumps(spec))
    stored["params"] = {**stored["params"], "_job_id": job_id, "_attempt_id": attempt_id, "slot_index": 0}

    workspace.mkdir(parents=True)
    (workspace / "envelope.json").write_text(
        json.dumps({"attempt_id": attempt_id, "spec": stored}), encoding="utf-8"
    )

    if with_checkpoint:
        weights = workspace / "work" / "train" / "run" / "weights"
        weights.mkdir(parents=True)
        (weights / "last.pt").write_bytes(b"checkpoint")

    return workspace


# Verifies R2: an earlier attempt of the same run is found, and nothing else is.
def test_only_the_same_run_of_the_same_job_is_offered(tmp_path) -> None:

    spec = a_training_spec()
    same = a_workspace(tmp_path, "282", "467", spec)
    a_workspace(tmp_path, "283", "999", spec)
    a_workspace(tmp_path, "284", "467", a_training_spec(params={"epochs": 50, "imgsz": 1280, "batch": 5}))
    a_workspace(tmp_path, "285", "467", a_training_spec(dataset={"url": "/d", "sha256": "c" * 64}))
    a_workspace(tmp_path, "286", "467", a_training_spec(model={"name": "m", "url": "/m", "sha256": "d" * 64}))

    found = local_checkpoint.find_local_checkpoints(tmp_path, "290", "467", spec)

    assert found == [local_checkpoint.checkpoint_of(same)]


# Verifies A5: a lease carrying a later ResumeRef is not overtaken by an older local run.
def test_a_different_starting_checkpoint_is_a_different_run(tmp_path) -> None:

    started_fresh = a_training_spec()
    a_workspace(tmp_path, "282", "467", started_fresh)

    later_pause = a_training_spec(resume={"url": "/r", "sha256": "e" * 64})

    assert local_checkpoint.find_local_checkpoints(tmp_path, "290", "467", later_pause) == []
    assert local_checkpoint.find_local_checkpoints(tmp_path, "290", "467", started_fresh) != []


# Verifies a workspace with no checkpoint, or no job id to match, offers nothing.
def test_nothing_is_offered_without_a_checkpoint_or_a_job_id(tmp_path) -> None:

    spec = a_training_spec()
    a_workspace(tmp_path, "282", "467", spec, with_checkpoint=False)

    assert local_checkpoint.find_local_checkpoints(tmp_path, "290", "467", spec) == []
    assert local_checkpoint.find_local_checkpoints(tmp_path, "290", None, spec) == []


# Verifies a run that resumed and crashed again is offered before the attempt it resumed from.
def test_the_newest_checkpoint_comes_first(tmp_path) -> None:

    spec = a_training_spec()
    older = local_checkpoint.checkpoint_of(a_workspace(tmp_path, "282", "467", spec))
    newer = local_checkpoint.checkpoint_of(a_workspace(tmp_path, "290", "467", spec))
    os.utime(older, (1_000_000, 1_000_000))
    os.utime(newer, (2_000_000, 2_000_000))

    assert local_checkpoint.find_local_checkpoints(tmp_path, "291", "467", spec) == [newer, older]


# Verifies R1: a lost job's checkpoints are kept, including one an attempt without its own
# checkpoint resumed from, and nothing belonging to another job is.
def test_the_sweep_keeps_every_checkpoint_of_a_lost_job_and_nothing_else(tmp_path) -> None:

    spec = a_training_spec()
    first = a_workspace(tmp_path, "282", "467", spec)
    a_workspace(tmp_path, "290", "467", spec, with_checkpoint=False)
    a_workspace(tmp_path, "300", "500", spec)

    assert local_checkpoint.workspaces_to_keep(tmp_path, {"290"}) == {first}
    assert local_checkpoint.workspaces_to_keep(tmp_path, set()) == set()
