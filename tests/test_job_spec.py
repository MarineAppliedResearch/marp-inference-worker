# test_job_spec.py
# Created: 2026-10-15
# Author: Isaac Travers
#
# Job spec validation tests for the MARP Inference Worker.
# The spec is the contract with the coordinator, and it now describes two shapes
# of work rather than one. These tests hold both ends of that: a training job
# can be expressed at all, and an inference job is still refused when it is
# incomplete -- which is the half that a looser schema would have quietly lost.
#
# Pure validation. No engine, no coordinator, no network.

# pytest provides the raises helper the refusal cases need.
import pytest

# ValidationError is what pydantic raises out of model_validate.
from pydantic import ValidationError

# The models under test.
from marp_inference_worker.jobs.job_spec import JobSpec


# An inference job, complete, as the coordinator sends one.
INFERENCE = {
    "engine": "marp_tracking",
    "model": {"name": "rockfish.pt", "sha256": "a" * 64},
    "video": {"url": "http://media.invalid/v.mp4", "source_name": "v.mp4"},
    "range": {"start_frame": 0, "end_frame": 1000},
    "reduction": {"name": "v3_dirpad", "version": 1},
}


# A training job: a dataset to learn from, and weights to start from.
TRAINING = {
    "engine": "marp_training",
    "model": {"name": "yolo11m.pt", "sha256": "b" * 64},
    "dataset": {"url": "http://marp.invalid/datasets/7/archive",
                "sha256": "c" * 64,
                "name": "CAMPA_2024_Rockfish_v4",
                "dataset_id": 7},
    "params": {"epochs": 200, "imgsz": 640},
}


# test_an_inference_job_still_validates()
# Verifies the existing shape is untouched.
# Inputs: none.
# Output: pytest pass/fail result.
def test_an_inference_job_still_validates() -> None:

    spec = JobSpec.model_validate(INFERENCE)

    assert spec.video is not None
    assert spec.range.end_frame == 1000
    assert spec.dataset is None


# test_a_training_job_needs_no_video_or_range()
# Verifies a training job can be expressed at all.
# Inputs: none.
# Output: pytest pass/fail result.
#
# `video` and `range` were required fields, so this payload could not be
# validated at all before -- which is what made training impossible to express
# rather than merely unimplemented.
def test_a_training_job_needs_no_video_or_range() -> None:

    spec = JobSpec.model_validate(TRAINING)

    assert spec.dataset.dataset_id == 7
    assert spec.video is None
    assert spec.range is None
    assert spec.reduction is None
    assert spec.params["epochs"] == 200


# test_an_inference_job_is_still_refused_when_incomplete()
# Verifies the optional fields did not loosen the inference contract.
# Inputs: none.
# Output: pytest pass/fail result.
#
# This is the test that matters most. Making `video`, `range` and `reduction`
# optional so a training job could exist would, on its own, let a half-built
# inference lease through to fail inside a child process as something that reads
# like an engine fault.
@pytest.mark.parametrize("missing", ["video", "range", "reduction"])
def test_an_inference_job_is_still_refused_when_incomplete(missing: str) -> None:

    payload = {key: value for key, value in INFERENCE.items() if key != missing}

    with pytest.raises(ValidationError) as refused:
        JobSpec.model_validate(payload)

    assert missing in str(refused.value)


# test_a_job_cannot_be_both_shapes()
# Verifies an incoherent spec is named rather than silently resolved.
# Inputs: none.
# Output: pytest pass/fail result.
#
# Picking one of the two would mean a coordinator bug ran as a job rather than
# failing at the boundary, and whichever was picked would be wrong half the time.
def test_a_job_cannot_be_both_shapes() -> None:

    payload = {**TRAINING, "video": INFERENCE["video"], "range": INFERENCE["range"]}

    with pytest.raises(ValidationError) as refused:
        JobSpec.model_validate(payload)

    assert "dataset" in str(refused.value)


# test_a_dataset_must_say_where_it_is()
# Verifies an empty locator is refused at the boundary.
# Inputs: none.
# Output: pytest pass/fail result.
def test_a_dataset_must_say_where_it_is() -> None:

    payload = {**TRAINING, "dataset": {**TRAINING["dataset"], "url": ""}}

    with pytest.raises(ValidationError):
        JobSpec.model_validate(payload)


# test_a_handed_back_training_job_names_its_checkpoint()
# Verifies the checkpoint a paused run carries on from is part of the spec.
# Inputs: none.
# Output: pytest pass/fail result.
#
# MARP_API#319. Absent on a fresh job, present once the run has been handed back.
def test_a_handed_back_training_job_names_its_checkpoint() -> None:

    assert JobSpec.model_validate(TRAINING).resume is None

    spec = JobSpec.model_validate({**TRAINING, "resume": {"url": "/api/v2/gpu/artifacts/" + "d" * 64, "sha256": "d" * 64}})

    assert spec.resume.sha256 == "d" * 64
    assert spec.resume.url.endswith("d" * 64)


# A habitat job, as MARP sends one: the model carries its decision rules (MARP_API#287).
HABITAT = {
    "engine": "marp_habitat",
    "model": {"name": "habitat-feasibility-seed2", "sha256": "d" * 64, "ml_model_id": 178,
              "task": "habitat", "architecture": "vit_base_patch14_dinov2.lvd142m",
              "decision_rules": {"substrates": ["Rock", "Mud"], "cut_offs": {"Rock": 0.15, "Mud": 0.1},
                                 "crop": {"x0": 0.25, "x1": 0.75, "y0": 0.5, "y1": 1},
                                 "input_size": 518, "samples_per_second": 3, "average_s": 1,
                                 "min_stretch_s": 2, "bridge_s": 2, "exclusive": []}},
    "video": {"url": "http://media.invalid/v.mp4", "source_name": "v.mp4"},
    "range": {"start_frame": 0, "end_frame": 1000},
    "reduction": {"name": "habitat_stretches", "version": 1},
}


# test_a_habitat_models_decision_rules_reach_the_engine()
# Verifies the rules survive validation and the dump the job process is given.
# Inputs: none.
# Output: pytest pass/fail result.
#
# Pydantic drops a field the model does not declare, so the rules MARP sent were
# gone before the habitat engine looked for them, and every habitat job failed
# as "the model's decision rules are missing" on a spec that carried them.
def test_a_habitat_models_decision_rules_reach_the_engine() -> None:

    spec = JobSpec.model_validate(HABITAT)
    dumped = spec.model_dump(mode="json")

    assert dumped["model"]["decision_rules"] == HABITAT["model"]["decision_rules"]
