# job_spec.py
# Created: 2026-09-09
# Author: Isaac Travers
#
# Job spec schemas for the MARP Inference Worker.
# This file validates the job the coordinator hands down, and the attempt envelope
# that identifies the lease it belongs to. It is the worker side of the contract
# recorded as A1 in .marp/task.md.
# Only validation belongs here -- no HTTP, no execution, no engine knowledge.

# Pydantic validates the coordinator payload and gives a JSON-safe round trip.
from pydantic import BaseModel, Field, field_validator, model_validator

# Any types the deliberately free-form params mapping.
from typing import Any


# ModelRef
# Names the model a job needs and the hash it must have.
# The worker resolves the name to a local artifact and verifies the hash before
# use, so a wrong or truncated download cannot reach an engine (R13).
class ModelRef(BaseModel):

    # Coordinator-side model name, used as the cache identity.
    name: str

    # Expected sha256 of the model artifact, lower-case hex.
    sha256: str

    # Optional locator the worker may fetch from when the artifact is not cached.
    url: str | None = None

    # The coordinator's registered id for this model, required before a run can
    # be ingested: every observation records which model produced it.
    ml_model_id: int | None = None

    # The species this model is registered as trained on, from MARP's own
    # `model_species` rows.
    #
    # **Declared here or it does not arrive.** Pydantic drops unknown fields in
    # silence, which is how `session` reached the worker and vanished.
    #
    # The engine compares this against the class names inside the weights it
    # actually loaded, and refuses the attempt when they disagree. Absent means
    # the coordinator could not say -- a model with no `model_species` rows --
    # and is never itself a refusal.
    class_names: list[str] | None = None

    # What MARP's registry says the model is, e.g. "yolov8x" (MARP_API#321).
    # Absent when the registry does not know.
    architecture: str | None = None

    # The task as MARP names it: "detection", "classification" and so on.
    task: str | None = None

    # A habitat model's decision rules -- substrates, cut-offs, crop, sampling and
    # stretch lengths -- which the habitat engine turns scores into stretches with
    # (MARP_API#287). Undeclared, pydantic dropped them, and every habitat job
    # failed as missing rules on a spec that carried them. Absent for detectors.
    decision_rules: dict[str, Any] | None = None


# VideoRef
# Names the video a job runs over: how to open it, and what MARP calls it.
# The coordinator resolves the video and hands over a source the worker can
# open, so the worker knows nothing about MARP's library or about Jellyfin (A8).
# It does not search, does not score a filename match, and holds no media
# credential -- which also means a worker can process any reachable source.
class VideoRef(BaseModel):

    # The only thing the worker uses to open the video. Required, and refused
    # empty: a spec that cannot name its source must be rejected at the boundary
    # rather than by a child process that has already been launched for it.
    url: str = Field(min_length=1)

    # MARP `video_source` value, the filename as the database records it. This
    # is what appears as `video_source` on every observation.
    source_name: str

    # Opaque provenance, optional. Echoed into the observation output exactly as
    # received and never resolved, parsed or acted on -- the worker cannot tell
    # what kind of identifier it is, and a job given a bare url carries none.
    jellyfin_item_id: str | None = None

    # The video's nominal frame rate, as the coordinator read it from the media
    # server. Frame numbers are playback time times this rate, so a video whose
    # timestamps jump is still numbered on its own clock. Absent for a bare url,
    # when the rate the decoder reports is used instead.
    frame_rate: float | None = Field(default=None, gt=0)


# FrameRange
# The frame span this job covers, half-open: [start_frame, end_frame).
# A range is always present, even for a whole video, so nothing in the worker has
# to special-case "the entire thing" (R9).
#
# **Half-open is the agreed convention on both sides**, settled 2026-09-09 with
# MARP_API. Two reasons it is worth being exact about. The count is a plain
# subtraction, `end - start`, with no off-by-one to get wrong; and consecutive
# pieces share a bound, so a video split into pieces is just
# `[0,300) [300,600) [600,900)` with nothing to add or subtract between them.
#
# Inclusive-on-both-ends was the alternative and it drops one frame at every
# piece boundary -- silently, because each piece looks complete on its own. A
# ten-hour video split into ten pieces would lose nine frames and no test on
# either side would have noticed.
#
# A human-facing label may well read "frames 0-999" for `[0, 1000)`. That
# display is inclusive; the contract is not. Do not read a label back into a
# spec without subtracting.
class FrameRange(BaseModel):

    # First frame index this job is responsible for, inclusive.
    start_frame: int = Field(ge=0)

    # One past the last frame index this job is responsible for, exclusive.
    # This frame belongs to the NEXT piece, and this job must not process it.
    end_frame: int = Field(gt=0)

    # Where the job's own window begins, which is not where this attempt does.
    #
    # The coordinator moves `start_frame` forward to the resume point when it
    # leases a job somebody already worked on, so a resumed attempt is handed a
    # range that begins part-way in and cannot tell that from a fresh job. This
    # carries the original, for the watch window to draw the earlier attempt's
    # work as already covered (#60 R2).
    #
    # Optional, and declared here for a reason that is easy to miss: the runner
    # rebuilds the spec with `model_dump()`, so a field this model does not
    # declare is dropped between the lease and the job -- the coordinator would
    # send it, both sides' tests would pass, and the window would never see it.
    job_start_frame: int | None = Field(default=None, ge=0)

    # Reject an inverted or empty range at the boundary rather than mid-decode.
    @model_validator(mode="after")
    def _check_order(self) -> "FrameRange":

        # An empty or backwards range is a coordinator bug and must not run.
        if self.end_frame <= self.start_frame:
            raise ValueError("end_frame must be greater than start_frame")
        return self

    # frame_count
    # How many frames this job covers.
    # Inputs: none.
    # Output: frame count, used as the progress total.
    @property
    def frame_count(self) -> int:

        # Half-open, so the difference is the count.
        return self.end_frame - self.start_frame


# DatasetRef
# Names the training dataset a job runs over, and the hash it must have.
# The coordinator resolves the dataset and hands over something the worker can
# fetch, exactly as it already does for video (A8): the worker does not know what
# is serving the locator, holds no credential for it, and cannot tell a file
# server from the API answering directly. That is what lets the file server in
# `MarineAppliedResearch/MARP_API#120` arrive without the worker changing.
class DatasetRef(BaseModel):

    # The only thing the worker uses to fetch it. Refused empty for the same
    # reason `VideoRef.url` is: a spec that cannot name its source must fail at
    # the boundary rather than inside a child process launched for it.
    url: str = Field(min_length=1)

    # Expected sha256 of the archive, lower-case hex. Verified before anything
    # is unpacked, so a truncated download cannot become a training run that
    # looks finished and learned from half a dataset.
    sha256: str

    # What MARP calls this dataset, recorded with the run. The class names are
    # deliberately not here: they come from the dataset's own YAML, which is the
    # thing the training actually reads, and a second copy could disagree with it.
    name: str | None = None

    # MARP's `datasets.id`, when the job came from a registered dataset.
    dataset_id: int | None = None

    # The archive's size, so room is made before the fetch rather than the disk
    # filling during it (#320). Absent from coordinators before #320.
    size_bytes: int | None = None

    # The free disk this worker keeps, as MARP has it set for this machine (#320).
    # Absent means the worker's own default.
    keep_free_bytes: int | None = None


# ResumeRef
# The checkpoint a paused training run left, to carry on from (MARP_API#319).
# Present only on a training job that was handed back part way; the coordinator
# kept what the run uploaded when it yielded and names it here.
class ResumeRef(BaseModel):

    # Where to fetch it, coordinator-relative like a model artifact.
    url: str = Field(min_length=1)

    # Its sha256, verified before training resumes from it.
    sha256: str


# ReductionRef
# Names the keyframe reduction rule this job must use, and its version.
# Recorded with every observation the job produces, because the reduction is
# expected to change and a stored observation has to stay attributable to the
# rule that made it (R10b).
class ReductionRef(BaseModel):

    # Registered reduction name, such as "v3_dirpad".
    name: str

    # Version of that named reduction.
    version: str

    # Accept the version as a number as well as a string.
    #
    # The reduction registry keys on strings, but MARP's published job spec
    # documents `version` as an integer -- so a submission written against the
    # coordinator's own schema arrived as `1` and pydantic refused it, taking
    # the whole job with it. Normalized here, at the one place the two
    # vocabularies meet, rather than loosened everywhere downstream.
    @field_validator("version", mode="before")
    @classmethod
    def _version_as_text(cls, value: object) -> object:

        # Only integers are folded in; a float version would be a real mistake.
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
        return value


# SessionContext
# Where MARP will file this job's observations, in words rather than an id.
# Every field is optional and the whole object may be absent: the coordinator
# omits it when the session cannot be resolved, deliberately, because a worker
# refusing a lease over a missing dive name would be a worse bug than an
# unlabelled window.
#
# `session_id` is null when the spec named a session by
# `{project_id, dive, line, type}` -- that session does not exist until the
# ingest creates it, so there is no id yet.
#
# **Declared here or it does not exist.** Pydantic drops unknown fields
# silently, and `runner.py` hands the child `spec.model_dump()`, so a field
# MARP sends and this model does not name never reaches the engine and never
# reaches the screen -- with no error on either side.
class SessionContext(BaseModel):

    # The session's own id, once it has one.
    session_id: int | None = None

    # Project name, resolved from `project_id` by the coordinator.
    project: str | None = None

    # Dive and line, echoed from the session.
    dive: str | None = None
    line: str | None = None

    # `Fish`, `Invert` and the rest. What routes the ingest to a species list.
    type: str | None = None


# JobSpec
# One unit of work as the coordinator describes it.
# Everything an engine needs is here; nothing about MARP's transport is.
class JobSpec(BaseModel):

    # Engine that must run this job.
    engine: str

    # Model to run, with the hash the worker verifies.
    #
    # Required for every engine, mock included. This was briefly optional so a
    # machine with no weights could run `mock`, on the reasoning that an engine
    # performing no inference has none to name. That case does not exist: mock
    # is test scaffolding rather than something a volunteer runs, and the
    # worker's own tests already hand it a model. Isaac settled it -- every
    # engine takes a model, and mock takes a mock one.
    model: ModelRef

    # Video the frames come from. Absent on a training job, which has no video.
    video: VideoRef | None = None

    # Frame span this job owns. Absent on a training job for the same reason.
    range: FrameRange | None = None

    # The dataset a training job learns from. Absent on an inference job.
    dataset: DatasetRef | None = None

    # The checkpoint a paused training run carries on from (MARP_API#319).
    resume: ResumeRef | None = None

    # Free-form engine parameters. Deliberately unschema'd: confidence
    # thresholds, tracker settings and Ultralytics arguments differ per engine.
    params: dict[str, Any] = Field(default_factory=dict)

    # Keyframe reduction rule to apply to finished tracks. A training job
    # produces no tracks, so it carries none.
    reduction: ReductionRef | None = None


    # _check_shape()
    # Refuses a spec that is neither a whole inference job nor a whole training one.
    # Inputs: the validated model.
    # Output: the model, or a ValueError naming what is missing.
    #
    # **Optional here does not mean optional.** `video`, `range` and `reduction`
    # stopped being required fields so a training job could exist at all, and
    # without this check that would quietly loosen every inference job too --
    # a lease missing its range would validate and fail much later, inside a
    # child process, as something that reads like an engine bug.
    #
    # The two shapes are told apart by `dataset`, not by the engine name: the
    # engine is a free string the coordinator chooses, and a typo in it must not
    # decide which fields are checked.
    @model_validator(mode="after")
    def _check_shape(self) -> "JobSpec":

        if self.dataset is not None:
            # A training job. Carrying a frame range as well means the
            # coordinator built something incoherent; say so rather than
            # picking one.
            if self.video is not None or self.range is not None:
                raise ValueError("a training job carries a dataset, not a video and a range")
            return self

        # An inference job, held to exactly what it was held to before.
        missing = [name for name in ("video", "range", "reduction")
                   if getattr(self, name) is None]
        if missing:
            raise ValueError(
                "a job without a dataset is an inference job and needs "
                + ", ".join(missing)
            )
        return self

    # Where the observations will be filed, for the watch window to show.
    #
    # Decoration, not contract: nothing the worker does depends on it, and it is
    # absent on every lease minted before MARP started sending it.
    session_context: SessionContext | None = None


# AttemptEnvelope
# The lease identity every state-changing coordinator call must carry.
# A mismatch on any of the three is answered `abandon`, which is how the worker
# learns its lease was taken away while it was busy (A1).
class AttemptEnvelope(BaseModel):

    # Coordinator job identifier shown in the local viewer and ML dashboard.
    job_id: str | None = None

    # Coordinator's identifier for this attempt at this job.
    attempt_id: str

    # This worker's persistent identity.
    worker_id: str

    # Lease generation, bumped by the coordinator whenever the lease moves.
    lease_epoch: int

    # The work itself.
    spec: JobSpec

    # Accept the coordinator's integer identifiers.
    #
    # MARP issues `attempt_id` and `worker_id` as integers; the worker keeps
    # them as text because it also uses them as a workspace directory name and
    # a URL segment. Coerced on the way in and converted back on the way out
    # (see `coordinator_client.coordinator_id`), so the wire type is the
    # coordinator's everywhere and the local type is the worker's everywhere.
    # Without this the lease itself failed to validate and every offered job was
    # reported back as an invalid spec.
    @field_validator("job_id", "attempt_id", "worker_id", mode="before")
    @classmethod
    def _identifier_as_text(cls, value: object) -> object:

        # Only integers; anything else is passed through to normal validation.
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
        return value


# HeartbeatAction
# The actions a coordinator may return in a heartbeat response.
# Cancel, pause and abandon all arrive this way, so the worker never needs to be
# reachable from outside (R5).
_HEARTBEAT_ACTIONS = ("continue", "cancel", "pause", "abandon")


# is_stop_action()
# Says whether a heartbeat action means "stop running this job".
# Inputs: the action string from a heartbeat response.
# Output: True for cancel and abandon, False otherwise.
# Use this so the runner treats an unknown action as `continue` rather than
# guessing -- an old worker against a newer coordinator keeps working.
def is_stop_action(action: str) -> bool:

    # Pause stops the worker taking new work but leaves a running job alone (A5).
    return action in ("cancel", "abandon")
