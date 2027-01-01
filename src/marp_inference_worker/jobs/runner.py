# runner.py
# Created: 2026-09-09
# Author: Isaac Travers
#
# Job runner for the MARP Inference Worker.
# This is the loop the worker actually is: enrol, long-poll for work, lease a
# job, launch it in a child process pinned to a slot, heartbeat while it runs,
# act on what the heartbeat says, and report the terminal outcome. Nothing in
# here listens; every call is outbound (R1).
#
# It also owns the two things above a single job: how many jobs this host runs at
# once, and what happens to a job that was in flight when the worker restarted.
#
# Coordinator HTTP shape belongs in coordinator_client.py, and process handling
# in job_process.py. What belongs here is the decisions.

# json reads and writes the in-flight record used to report a lost job.
import json
import logging
import os
import socket

# time paces the loop and the heartbeat interval.
import time

# threading runs the one-off size record of old cache entries off the loop (#320).
import threading

# datetime is the time here, for the hours an owner chose.
from datetime import datetime

# contextlib shapes the upload keep-alive as a `with` block (MARP_API#319).
import contextlib

# shutil removes a finished attempt's workspace.
import shutil

from .worker_state import worker_version

# Path types the state and workspace directories.
from pathlib import Path

# SimpleNamespace names an earlier attempt's workspace for _discard_workspace() (#91).
from types import SimpleNamespace

# Any types the specs and payloads.
from typing import Any

# The engine registry supplies the engine list and resolves a model's needs.
from marp_inference_worker.engines import engine_registry

# The coordinator transport, and its error type.
from marp_inference_worker.jobs.coordinator_client import CoordinatorClient, CoordinatorError

# Worker identity, which has to survive a restart.
from marp_inference_worker.jobs.identity import (
    WorkerIdentity,
    load_or_create_identity,
    save_identity,
)

# One running job, and the thread that hands its per-epoch files over (MARP_API#391).
from marp_inference_worker.jobs.job_process import JobProcess
from marp_inference_worker.jobs.epoch_handover import EpochHandover
from marp_inference_worker.jobs.live_sender import LiveSender

# The job spec schema, and how a heartbeat action is read.
from marp_inference_worker.jobs.job_spec import AttemptEnvelope, is_stop_action

# What a crashed training attempt left on this machine to resume from (#91).
from marp_inference_worker.jobs import local_checkpoint
from marp_inference_worker.installation import schedule
from marp_inference_worker.installation.operator_control import answered_resume, write_action
from marp_inference_worker.installation.platform_info import current_platform, installed_compute_runtime

# Model caching, which verifies the artifact hash before use.
from marp_inference_worker.models import model_cache
from marp_inference_worker.models.model_spec import ArtifactSpec, ModelSpec

# Hardware discovery, so capabilities are discovered and not configured.
from marp_inference_worker.system import device as device_module
from marp_inference_worker.system.resource_monitor import get_gpu_telemetry, get_system_resources, read_gpu_load
from marp_inference_worker.system.worker_log import LOG

# The reduction registry, reported in capabilities.
from marp_inference_worker.reduction import keyframes as keyframe_reduction

# Where a running job looks for what the volunteer wants to see (#83).
from marp_inference_worker.watch.switch import write_screen


# How often a lease is held by heartbeat, in seconds.
# Cancel, pause and abandon arrive in the response, so this interval is also the
# worst-case delay before the worker acts on one (R5).
_HEARTBEAT_INTERVAL_S = 10.0


# How long to wait between polls when the long-poll returned nothing.
# The long-poll is the primary mechanism; this is the fallback for a coordinator
# that answers immediately, and keeps an idle worker from spinning (R4).
_POLL_FALLBACK_INTERVAL_S = 5.0


# How long to ask the coordinator to hold an idle poll open, in seconds.
# The coordinator caps this at its own ceiling, so asking for more is harmless.
# Only used when nothing is running -- see _poll_once().
_LONG_POLL_WAIT_S = 60.0


# How long to wait after a coordinator error before trying again.
# Longer than the fallback, because the usual cause is the coordinator being
# down or the home connection being out, and hammering it helps nobody.
_ERROR_BACKOFF_S = 30.0


# How long a stop request is given before the child is killed.
# A cooperative stop lands within one should_stop() check, so this is generous;
# a child still running after it is wedged, not slow.
_STOP_GRACE_S = 60.0

# How long a job may go without an accepted heartbeat before its lease is
# treated as lost (#73). The coordinator's lease is 60 s; a little longer, so a
# blip is not a loss. Past it the attempt is no longer this worker's to run:
# job 21953's first attempt kept downloading for minutes after MARP had taken
# the job back, and the next two attempts died fighting it for the file.
_LEASE_LOST_S = 90.0

# How long a job's preparation may take before it is moved off the loop (#84).
# A cached model is verified and ready well inside this, and those jobs start
# exactly as they always have. A download that takes longer goes on in the
# background while the loop goes on heartbeating and polling.
_PREPARE_INLINE_S = 2.0

# MARP's task names, as Ultralytics spells them, for the model cache's record.
_ULTRALYTICS_TASKS = {
    "detection": "detect",
    "classification": "classify",
    "segmentation": "segment",
    "pose": "pose",
    "obb": "obb",
}

_UPDATE_CHECK_INTERVAL_S = 60.0


# How often to check whether the owner's choice allows work, in seconds.
_SCHEDULE_LOOK_S = 1.0


# How long to wait after an update could not be built before trying again. Usually the
# connection dropped part way, and what arrived is kept.
_UPDATE_RETRY_S = 60.0 * 60.0


# How long a paused job is held before it is stopped and handed back.
# A volunteer pausing for a video call gets their machine back and keeps their
# job; one who walks away does not hold a GPU and an attempt indefinitely.
# Settled with Isaac on 2026-10-14 (#57 R7). The volunteer who wants their GPU
# now does not wait for this -- that is the release action, #57 R10.
_PAUSE_RELEASE_S = 300.0


# _artifact_landed_event()
# The event that tells MARP a per-epoch file is in its hands (MARP_API#391).
# Inputs: the artifact event the child emitted for the file.
# Output: an event of kind `artifact` whose payload is exactly {role, sha256,
#   size_bytes, epoch}, the contract MARP records the file from.
#
# It reuses the child's own seq. The child's artifact event is never sent upstream --
# the parent keeps it to find the file -- so that seq is unused at MARP and cannot
# collide with anything the child sends before or after it.
def _artifact_landed_event(artifact: dict[str, Any]) -> dict[str, Any]:

    return {
        "seq": artifact["seq"],
        "kind": "artifact",
        # When it landed, which is when MARP could first record it.
        "at": time.time(),
        "role": str(artifact["role"]),
        "sha256": str(artifact["sha256"]),
        "size_bytes": int(artifact.get("size_bytes", 0)),
        "epoch": int(artifact["epoch"]),
    }


# _what_it_is()
# Names a job's work for the log, in the terms a person knows it by.
# Inputs: the job's spec.
# Output: one line: the job, the engine, the project, dive and line, and the model.
def _what_it_is(spec: dict[str, Any]) -> str:

    session = spec.get("session_context") or {}
    where = " ".join(f"{name} {session[key]}" for key, name in (("project", "project"), ("dive", "dive"), ("line", "line"))
                     if session.get(key))
    return ", ".join(part for part in (
        f"job {(spec.get('params') or {}).get('_job_id')}", str(spec.get("engine")), where,
        str((spec.get("model") or {}).get("name") or ""),
    ) if part)


# _failure_reason()
# Builds the one-line explanation the coordinator records against an attempt.
# Inputs: the outcome name and the child's terminal payload.
# Output: a short string, or None for a success.
# Use this at the terminal report. `failure_reason` is a single text field and
# it is the only part of a failure the coordinator keeps on the attempt row, so
# it has to carry the reason rather than a shrug -- the full payload goes to the
# event stream alongside it.
def _failure_reason(outcome: str, payload: dict[str, Any]) -> str | None:

    # A success has nothing to explain, and neither does a yield: the operator
    # stopped it, which `completed_through_frame` already says better than a
    # sentence could. Filling the column anyway put "the worker reported
    # yielded" on the attempt row of every ordinary stop -- a failure reason
    # reading as a failure, on something that is not one.
    if outcome in ("succeeded", "yielded"):
        return None

    # Prefer what the engine actually said.
    parts = [str(payload[key]) for key in ("reason", "message") if payload.get(key)]

    # A cancellation usually has no message: it stopped because it was asked to.
    if not parts:
        parts = [f"the worker reported {outcome}"]

    return " | ".join(parts)[:2000]


# Roughly what one running job costs on the GPU, in bytes.
#
# Measured, not guessed: a 4500-frame tracking job held 941 MiB on an 8 GB 5060
# and the same order on a 16 GB 4080. Rounded up to 1.5 GiB so the estimate is
# wrong in the safe direction -- a model with a larger input size or a busier
# frame costs more, and over-committing a card is worse than leaving it idle.
_VRAM_PER_JOB_BYTES = 1536 * 1024 * 1024


# The most slots derived capacity will offer on its own.
#
# A ceiling, not a target: the worker starts at one job and only adds another
# while doing so raises its total throughput (`_live_slot_count()`). The old
# fixed four kept a 16 GB card at one or two jobs and 14% utilisation; Isaac,
# 2026-12-24: "run as fast as it can at as much utilization as possible."
_MAX_DERIVED_SLOTS = 16


# How much more total throughput one more job must buy to be kept (a fraction).
#
# The goal is the most frames per hour, not the busiest card (Isaac, 2027-01-01:
# "find the way to run the fastest throughput"). Utilisation was the old signal
# and it disagreed: ABYSS read 100% busy and did ~35 frames a second at three,
# four and five jobs alike, and KyleCAD did less at ten than at six to eight.
# Past saturation another job only slows the others, so it has to prove itself.
# The same margin judges a job given back, so the two directions agree.
_SLOT_GAIN_MARGIN = 0.05


# How long one speed measurement runs, in seconds.
#
# Long enough that a stretch of busy or empty seabed does not decide: a tracking
# job at six frames a second reads about 500 frames in this time.
_RATE_WINDOW_S = 90.0


# How long the count is left alone after a change did not help, in seconds.
#
# None: the other direction is tried straight away, so the count keeps adjusting
# to the work rather than sitting still (Isaac, 2027-01-01: fifteen minutes
# between tries was far too slow -- "adjust and try to run as fast as it can").
# At the fastest count this means trying one more and one fewer in turn, each
# for a few minutes, which is what finds a change in the work quickly.
_SLOT_HOLD_S = 0.0


# How often a worker at its most jobs tries one fewer, in seconds.
#
# At the ceiling there is no "one more" to try in between, so without this it
# tried one fewer back to back and spent more than half its time a job short --
# on a machine where every job had earned its place to get there.
_CEILING_RECHECK_S = 10 * 60.0


# How long a trial may wait for its new count to take effect, in seconds.
#
# Fewer jobs takes effect only when one finishes, which on a lightly loaded
# machine can take most of a job's length; more jobs waits on the queue.
_SLOT_TRIAL_TIMEOUT_S = 40 * 60.0


# How long a slot may stand empty before a measurement is thrown away, in seconds.
#
# A finished job's slot is refilled at the next poll, and a measurement should
# survive that. A slot that stays empty means the queue is short, and speeds
# taken with fewer jobs than counted would judge the wrong count.
_SLOT_REFILL_GRACE_S = 30.0


# Free GPU memory to keep in hand before taking another job, in bytes.
#
# A job that cannot get memory fails outright, which costs more than the idle
# capacity it was meant to use.
_GPU_MEMORY_RESERVE_BYTES = 2 * 1024 * 1024 * 1024


# Free GPU memory below which a job is given back, in bytes.
_GPU_MEMORY_FLOOR_BYTES = 1024 * 1024 * 1024


# How often to read the GPU between decisions, in seconds.
_GPU_SAMPLE_INTERVAL_S = 1.0


# How long between slot decisions, in seconds.
#
# **The reason this exists is a bug it caused.** The count was recomputed on
# every poll, so one reading changed it on every pass through the loop -- four
# slots to one in a few seconds, before a single job had a chance to respond.
# A decision has to be followed by enough running time to measure its effect,
# or it is a ratchet rather than a controller.
_SLOT_DECISION_INTERVAL_S = 45.0


# How long a job is left alone before its rate means anything, in seconds.
#
# Loading a model and opening a video take most of the first minute and produce
# a rate near zero. Reacting to that would shed every slot at the start of
# every run and never take them back.
_SLOT_WARMUP_S = 60.0


# derive_slot_count()
# The most jobs this machine will ever be asked to run at once.
# Inputs: none; reads the machine.
# Output: at least 1.
#
# **A ceiling, not a target.** The worker starts at one job and grows only
# while every running job stays above real time, so this number is the limit
# that growth stops at rather than the number of jobs taken on. That matters
# because hardware has predicted capacity badly every time it has been asked:
#
#   RTX 4080 SUPER 16 GiB   VRAM divisor said 4   measured ~3
#   RTX 5060 Laptop  8 GiB  VRAM divisor said 4   measured 1
#
# The 5060 ran a single job at 0.45x real time while using 941 MiB of 8146 and
# 9-18% of the card. Nothing about its memory or its core count predicted that;
# only running it did. Both figures are from 2026-09-18, on Windows, on two
# discrete Nvidia cards -- which is the whole of the evidence, and a machine
# with no CUDA device at all has never been measured.
#
# Three limits, and the smallest wins:
#   * GPU memory, at a measured cost per job
#   * physical CPU cores, because decode and tracking are CPU-side and a job
#     starved of cores is slower without using less GPU
#   * a ceiling, because measured throughput stops scaling before memory does
#
# A machine with no CUDA device still gets one slot, so it can run a CPU job
# that explicitly asked for CPU -- that much of the old behaviour was right.
def derive_slot_count() -> int:

    devices = device_module.describe_cuda_devices()

    if not devices:
        return 1

    # Total memory across the cards, since a slot is pinned to a device by
    # `resolve_device(slot_index)` and the work spreads over what is there.
    total_vram = sum(int(device.get("total_memory_bytes") or 0) for device in devices)

    by_vram = int(total_vram // _VRAM_PER_JOB_BYTES) if total_vram else 1

    # Half the cores at most: each job decodes video on the CPU, and the other
    # half keeps the computer usable for whoever is sitting at it.
    physical = os.cpu_count() or 2
    by_cpu = max(1, physical // 2)

    return max(1, min(by_vram, by_cpu, _MAX_DERIVED_SLOTS))


# JobRunner
# The worker's outbound loop.
# One instance per worker process. It is single-threaded on purpose: the only
# concurrency is one reader thread per running job, inside JobProcess.
# _PreparationStopped
# Raised out of a download to abandon it, when MARP took the attempt back (#84).
class _PreparationStopped(Exception):
    pass


# _Preparation
# One leased attempt whose model or checkpoint is being fetched (#84).
#
# The fetch used to run on the loop that sends every heartbeat and every poll, so
# a 546 MB checkpoint at 3 MB/s left the whole worker silent for three minutes:
# MARP abandoned the attempt it had just leased, then marked the machine offline.
# The fetch now runs on a thread of its own, and the loop heartbeats the attempt
# while it does.
class _Preparation:

    # __init__()
    # Inputs: the attempt envelope, its slot, and the function that prepares it.
    # Output: an unstarted preparation.
    def __init__(self, envelope: AttemptEnvelope, slot_index: int, prepare) -> None:

        self.envelope = envelope
        self.slot_index = slot_index

        # Set when MARP takes the attempt back; the download stops at its next chunk.
        self.stop = threading.Event()
        self.stop_action: str | None = None

        # What the heartbeat reports while the fetch runs.
        self.phase = "preparing"
        self.bytes_done = 0
        self.bytes_total: int | None = None

        # The outcome: params on success, the exception otherwise.
        self.params: dict[str, Any] | None = None
        self.error: BaseException | None = None

        # The lease began when the attempt was offered; judged lost from here (#73).
        self.heartbeat_accepted_at = time.monotonic()
        self.last_beat_at = time.monotonic()

        self._prepare = prepare
        self._thread = threading.Thread(target=self._run, name=f"prepare-{envelope.attempt_id}", daemon=True)

    def start(self) -> None:
        self._thread.start()

    # wait()
    # Inputs: seconds to wait.
    # Output: True once the preparation has finished, either way.
    def wait(self, timeout_s: float) -> bool:
        self._thread.join(timeout_s)
        return not self._thread.is_alive()

    def is_running(self) -> bool:
        return self._thread.is_alive()

    # progress()
    # Called with each chunk of a fetch. Raises to abandon it once stopped.
    # Inputs: the phase, bytes so far and the whole.
    # Output: none.
    def progress(self, phase: str, done: int, total: int | None) -> None:

        self.phase = phase
        self.bytes_done = done
        self.bytes_total = total
        if self.stop.is_set():
            raise _PreparationStopped()

    def _run(self) -> None:

        try:
            self.params = self._prepare(self.envelope, self.slot_index, on_progress=self.progress)
        except BaseException as error:
            self.error = error


class JobRunner:

    # __init__()
    # Builds a runner against one coordinator, with its state on local disk.
    # Inputs: the coordinator client, the state directory, the number of job
    # slots, and the shared worker state object the API reads.
    # Output: initialized JobRunner.
    # Use this once at worker start. `slot_count` defaults to the number of
    # CUDA devices found, so a host's capacity is discovered (R2, A4).
    def __init__(
        self,
        client: CoordinatorClient,
        state_dir: Path,
        worker_state: Any,
        slot_count: int | None = None,
        screen_mode: str = "off",
    ) -> None:

        # The only channel to MARP.
        self._client = client

        # Where identity, workspaces and the in-flight record live.
        self._state_dir = state_dir

        # The free-disk floor MARP last named for this machine (#320); None until
        # a job carries one, and then the dataset module's default applies.
        self._keep_free_bytes: int | None = None

        # Size records for cache entries unpacked before #320, written once in the
        # background so the first poll is not a walk of 310,520 files.
        threading.Thread(target=self._record_dataset_sizes, name="dataset-sizes", daemon=True).start()
        self._workspace_root = state_dir / "jobs"
        # The watch window's browser profiles, one per slot, kept for the life
        # of the worker rather than built and thrown away per attempt (#65 R1).
        self._profile_root = state_dir / "chromium-profiles"
        self._inflight_path = state_dir / "in-flight.json"

        # Results the coordinator would not take. Held here, written into the
        # in-flight record and retried at the next start.
        #
        # Without this a refused result vanished: the slot was freed, the
        # in-flight record was rewritten without the job, and the only trace was
        # a line in `last_error`. The attempt stayed leased upstream until the
        # lease and then the 24h cap decided for it, and nothing ever reported
        # it again. That is how an operator stop lost its work for weeks.
        self._unreported: list[dict[str, Any]] = []

        # The attempts the last run left unfinished, as `report_lost_job()` found
        # them. The start-up sweep keeps their training checkpoints (#91).
        self._lost_attempt_ids: set[str] = set()

        # The object the FastAPI app reads for /status and writes for pause.
        self._state = worker_state
        self._state.set_screen_mode(screen_mode)

        # The screen mode the loop last acted on, so a switch to off is seen once.
        self._shown_screen_mode = screen_mode

        # A mode chosen while jobs run reaches them at once, not at the next pass (#83).
        self._state.on_screen_change(self._tell_jobs_the_screen_mode)

        # How many jobs this machine will run at once.
        #
        # This used to be the number of CUDA devices, which meant a single-card
        # machine ran exactly one job however large the card was -- and measuring
        # it showed the card was never the constraint. A 16 GB 4080 running one
        # job sat at 14% utilisation and under 1 GB of VRAM; a second concurrent
        # job on the same card raised combined throughput from 28 to 47 frames
        # per second. So capacity here is about how much of the machine is free,
        # not how many GPUs are in it.
        self._slot_count = slot_count if slot_count is not None else derive_slot_count()

        # How many of those slots are actually in use, which is the measured
        # answer rather than the derived one. Starts at the full count and is
        # adjusted by `_live_slot_count()` from how fast the jobs are going.
        # The configured count stays the ceiling and the window layout, so the
        # tiles do not reshuffle every time a slot is shed or taken back.
        # **Starts at one and grows, rather than starting at the ceiling and
        # shedding.** Both directions converge on the same answer, but only one
        # of them is wrong quietly on the way: a machine that starts at four and
        # needs one spends minutes running four jobs badly, and every one of
        # those jobs is real work going at a quarter speed on somebody's donated
        # computer. Starting at one costs a fast machine a few minutes of ramp
        # and costs a slow machine nothing.
        #
        # Measured rather than predicted, which is the lesson of the evening:
        # `cuda_device_count` gave a machine with no GPU a slot it could not
        # use, the slot index as a device index failed seven jobs, and the VRAM
        # divisor said four for a 5060 that measures one. The machine says what
        # it can do if it is allowed to run once.
        self._effective_slots = 1 if slot_count is None else self._slot_count

        # Whether the count is found by measuring. An explicit --slots is believed
        # and held, apart from giving a job back when GPU memory runs out.
        self._slots_measured = slot_count is None

        # How many places the job windows are laid out in (#89). The most this machine
        # has run at once, remembered, so a window's place is the same all day.
        self._layout_path = state_dir / "watch-layout.json"
        self._layout_slots = self._read_layout_slots()

        # When a slot decision was last made. Zero so the first measurement
        # counts immediately; after that, one decision per interval so each is
        # followed by enough running time to see its effect.
        self._last_slot_decision_at = 0.0

        # GPU readings since the last decision: (utilisation %, least free bytes).
        # Only the free memory decides now; the readings guard against running out.
        self._gpu_samples: list[tuple[float, int]] = []
        self._last_gpu_sample_at = 0.0

        # The speed measurement under way: the count it is for, when it started,
        # and each measurable job's frames done at that moment.
        self._rate_window: dict[str, Any] | None = None

        # When a slot first stood empty during the measurement, or None while full.
        self._unfilled_since: float | None = None

        # The trial under way: which way the count moved, from what, and each
        # job's speed before the move. None between trials.
        self._slot_trial: dict[str, Any] | None = None

        # No new trial before this moment, after one that did not help.
        self._slot_hold_until = 0.0

        # Which way the next trial moves the count: up until more stops helping.
        self._next_trial_step = 1

        # When a worker at its ceiling last tried one fewer.
        self._last_ceiling_trial_at = 0.0

        # Publish the starting figure straight away. Left until the first
        # decision, `/status` fell back to the ceiling and reported three free
        # slots on a worker that had not yet agreed to take more than one.
        self._state.set_permitted_slots(self._effective_slots)

        # Slot index -> the job running on it. A slot absent from this mapping
        # is free.
        self._jobs_by_slot: dict[int, JobProcess] = {}

        # Attempt id -> the thread handing that job's per-epoch files to MARP while
        # it runs (MARP_API#391). Made when the first one appears.
        self._epoch_handovers: dict[str, EpochHandover] = {}

        # One live sender per running job, keyed by attempt (MARP_API#393).
        self._live_senders: dict[str, LiveSender] = {}

        # Leases for a job this machine is still running an earlier attempt of,
        # held until that child has gone (#73).
        self._deferred: list[AttemptEnvelope] = []

        # Slot index -> an attempt whose model or checkpoint is still being
        # fetched (#84). It owns its slot from the moment it is leased.
        self._preparing: dict[int, _Preparation] = {}

        # Set by stop() so the loop can be shut down from outside.
        self._should_exit = False

        # This worker's durable identity.
        self.identity: WorkerIdentity | None = None

        # An update in progress: the release, the version folder once it is built, and what
        # went wrong if it could not be. Written by the thread that builds it.
        self._draining_for_update = False
        self._update_release: dict[str, Any] | None = None
        self._update_built: str | None = None
        self._update_error: str | None = None
        self._update_not_before = 0.0
        self._last_update_check = 0.0

        # What MARP was last told had been chosen at this computer.
        self._told_action: str | None = None

    # capabilities()
    # Describes this machine, for enrolment and for /status.
    # Inputs: none.
    # Output: JSON-safe mapping.
    # Use this rather than any configured description. Hardware, GPU count,
    # VRAM, driver and disk are all read from the machine (R2).
    def capabilities(self) -> dict[str, Any]:

        # resource_monitor already reads CPU, memory, disk, torch and NVML.
        resources = get_system_resources()

        return {
            "slots": self._slot_count,
            "cuda_device_count": device_module.cuda_device_count(),
            "cuda_devices": device_module.describe_cuda_devices(),
            "engines": engine_registry.describe_engines(),
            "reductions": keyframe_reduction.available_reductions(),
            # The full hardware snapshot, so MARP sees the real machine.
            "resources": {
                **resources,
                "dataset_cache": self._dataset_cache_report(),
                # Beside the datasets, so a full disk is not blamed on those alone (#86).
                "model_cache": model_cache.cache_report(),
            },
        }

    # _dataset_cache_report()
    # What this machine's dataset cache holds, for MARP (#320).
    # Inputs: none.
    # Output: the report, or None when it cannot be read.
    # A report that fails must not cost the poll or the heartbeat it rides on.
    def _dataset_cache_report(self) -> dict[str, Any] | None:

        from marp_inference_worker.training.dataset import cache_report

        try:
            return cache_report(self._state_dir / "datasets", self._keep_free_bytes)
        except Exception:
            return None

    # _telemetry()
    # The heartbeat's reading, with the dataset cache beside cpu, memory and disk (#320).
    # Inputs: none.
    # Output: the telemetry mapping, or None.
    # A single-slot worker does not poll while it works, so the heartbeat is the
    # only way MARP sees the cache fill during a fetch.
    def _telemetry(self) -> dict[str, Any] | None:

        telemetry = get_gpu_telemetry()
        report = self._dataset_cache_report()
        if report is not None:
            # A machine with no GPU reading still has a disk worth reporting.
            telemetry = {**(telemetry or {}), "dataset_cache": report}
        return telemetry

    # _clear_dataset_cache()
    # Evicts every cached dataset not in use, when MARP asks (#320).
    # Inputs: none.
    # Output: none.
    def _clear_dataset_cache(self) -> None:

        from marp_inference_worker.training.dataset import clear_cache

        try:
            result = clear_cache(self._state_dir / "datasets")
        except Exception as error:
            self._state.note_error(f"clearing the dataset cache failed: {error}")
            return
        self._state.note(
            f"dataset cache cleared: {len(result['evicted'])} removed, "
            f"{result['freed_bytes'] / 1e9:.1f} GB freed, {len(result['kept_in_use'])} kept in use"
        )

    # _record_dataset_sizes()
    # Writes the size record of cache entries unpacked before #320, once.
    # Inputs: none.
    # Output: none.
    # Run on a background thread at start: a 20 GB entry is 310,520 files to walk.
    def _record_dataset_sizes(self) -> None:

        from marp_inference_worker.training.dataset import _entries, entry_bytes

        try:
            for unpacked in _entries(self._state_dir / "datasets"):
                entry_bytes(unpacked, walk=True)
        except Exception:
            return

    # ensure_enrolled()
    # Makes sure this worker has a coordinator-assigned id.
    # Inputs: none.
    # Output: none.
    # Use this at start, and again when a call is answered "unknown worker".
    # Re-enrolling with the same local_id is how a worker whose record the
    # coordinator has lost gets back in without being reconfigured (R3).
    def ensure_enrolled(self, force: bool = False) -> None:

        # Load or mint the durable identity first.
        identity_path = self._state_dir / "worker-identity.json"
        if self.identity is None:
            self.identity = load_or_create_identity(identity_path)

        # Nothing to do when already enrolled and not being forced.
        if self.identity.worker_id and not force:
            return

        # Enrol with the discovered hardware.
        #
        # Hostname plus a slice of the durable local id: readable in the pool
        # view, stable across restarts, and unique between two machines that
        # happen to share a hostname.
        display_name = f"{socket.gethostname()}-{self.identity.local_id[:8]}"
        record = self._client.enrol(
            self.identity.local_id,
            self.capabilities(),
            name=display_name,
            slot_count=self._slot_count,
            worker_version=worker_version(),
        )

        # Persist the assigned id, so a restart does not enrol again.
        self.identity.worker_id = str(record["worker_id"])
        save_identity(identity_path, self.identity)
        self._state.set_identity(self.identity.local_id, self.identity.worker_id)

    # _enrol_at_start()
    # Tries the start-up enrolment once.
    # Inputs: none.
    # Output: True when enrolled; False, with the reason shown in status, if not.
    # Use this only from run_forever(), which retries it until MARP answers.
    def _enrol_at_start(self) -> bool:

        try:
            self.ensure_enrolled(force=True)
            return True
        except Exception as error:
            # Shown in status, so a worker waiting on MARP does not look idle.
            self._state.note_error(f"waiting for MARP before taking work: {error}")
            return False

    # report_lost_job()
    # Tells the coordinator about a job that was running when the worker died.
    # Inputs: none.
    # Output: none.
    # Use this once, at start, before polling for new work.
    #
    # This is what makes a restart survivable (R15). The in-flight record is
    # written before a job starts and removed when it finishes, so a record
    # still present at start means the worker died mid-job. It is reported as
    # `lost` -- not silently forgotten -- so MARP can re-queue it. Silent loss
    # was the alternative and it is worse: the job sits leased until its lease
    # expires and nobody knows why nothing happened.
    def report_lost_job(self) -> None:

        # No record means the last shutdown was clean.
        if not self._inflight_path.is_file():
            return

        # A malformed record is still evidence something was running, but there
        # is nothing to report it against, so remove it and say so.
        try:
            record = json.loads(self._inflight_path.read_text(encoding="utf-8"))
        except Exception:
            self._inflight_path.unlink(missing_ok=True)
            return

        # Remembered for the sweep that follows, which must not delete a
        # checkpoint the same job could resume from when it comes back (#91).
        self._lost_attempt_ids = {
            str(attempt["attempt_id"])
            for attempt in record.get("attempts", [])
            if isinstance(attempt, dict) and attempt.get("attempt_id") is not None
        }

        # Report each attempt the record knew about.
        for attempt in record.get("attempts", []):
            try:
                # Reported as `failed`, with the loss named in the reason.
                #
                # `lost` is the worker's own word for it and the coordinator has
                # no such outcome -- its vocabulary is succeeded, failed and
                # cancelled -- so sending `lost` was answered 400 and the job
                # was left leased to a machine that no longer existed until the
                # lease timed out. `failed` is what puts it back in the queue
                # while attempts remain, which is what R15 needs; that it reads
                # as a failure rather than a loss is a presentation question and
                # is called out in the report.
                self._client.report_result(
                    attempt_id=str(attempt["attempt_id"]),
                    worker_id=str(attempt["worker_id"]),
                    lease_epoch=int(attempt["lease_epoch"]),
                    outcome="failed",
                    failure_reason=(
                        "Lost: the worker restarted while this job was running. "
                        f"Last known progress: {attempt.get('progress')}"
                    ),
                )
            except CoordinatorError:
                # A coordinator that will not take the report must not stop the
                # worker from coming back up; the lease will expire instead.
                pass

        # Then the results the coordinator refused last time, re-sent exactly
        # as they were. These are not losses: the work finished and MARP would
        # not take the answer, so the answer is offered again rather than
        # rewritten into something MARP prefers. The `yielded` mismatch is the
        # case this exists for -- once the coordinator learned the word, every
        # stop a worker had been unable to report becomes reportable, and
        # without this they were already gone.
        for owed in record.get("unreported", []):
            try:
                self._client.report_result(
                    attempt_id=str(owed["attempt_id"]),
                    worker_id=str(owed["worker_id"]),
                    lease_epoch=int(owed["lease_epoch"]),
                    outcome=str(owed["outcome"]),
                    artifacts=owed.get("artifacts") or [],
                    failure_reason=owed.get("failure_reason"),
                    completed_through_frame=owed.get("completed_through_frame"),
                )
            except CoordinatorError as error:
                # Still refused. Say so where the operator can see it, rather
                # than only in a coordinator event they cannot read.
                self._state.note_error(
                    f"still cannot report {owed.get('outcome')} for attempt "
                    f"{owed.get('attempt_id')}: {error}"
                )

        # Clear it either way, so the same job is not reported forever. A
        # result refused twice is dropped deliberately: retrying a permanent
        # refusal at every start is a loop, and `last_error` now carries it.
        self._inflight_path.unlink(missing_ok=True)

    # _write_inflight()
    # Records which attempts are currently running.
    # Inputs: none.
    # Output: none.
    # Use this whenever a job starts or finishes. Written before the child is
    # launched, so a crash in between still leaves the record.
    def _write_inflight(self) -> None:

        # Nothing running and nothing owed means no record at all, which is
        # what a clean idle worker should leave behind. A refused result counts
        # as owed: the file has to outlive the job it belongs to, or the retry
        # at the next start has nothing to read.
        if not self._jobs_by_slot and not self._unreported:
            self._inflight_path.unlink(missing_ok=True)
            return

        self._state_dir.mkdir(parents=True, exist_ok=True)
        self._inflight_path.write_text(
            json.dumps(
                {
                    "attempts": [
                        {
                            "attempt_id": job.attempt_id,
                            "worker_id": job.worker_id,
                            "lease_epoch": job.lease_epoch,
                            "slot_index": job.slot_index,
                            "progress": job.current_progress(),
                        }
                        for job in self._jobs_by_slot.values()
                    ],
                    "unreported": self._unreported,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # free_slots()
    # How many job slots are currently free.
    # Inputs: none.
    # Output: count of free slots.
    def free_slots(self) -> int:

        # A paused worker reports no free slots, which is how pause stops it
        # being offered work without needing a separate coordinator concept.
        if self._state.is_paused():
            return 0
        return self._live_slot_count() - len(self._jobs_by_slot) - len(self._preparing)

    # _live_slot_count()
    # How many jobs to run at once: as many as raise the total speed.
    # Inputs: none; reads the running jobs and the GPU.
    # Output: between 1 and the configured slot count.
    #
    # **Measured by speed, not by how busy the card looks.** The count moves one
    # job at a time as a trial: each job's frames per second is measured before
    # and after, and the move is kept only if total speed rose by
    # `_SLOT_GAIN_MARGIN`. A machine whose GPU reports nothing holds where it is.
    def _live_slot_count(self) -> int:

        now = time.monotonic()

        # Read the GPU about once a second; the poll calls this many times a second.
        if now - self._last_gpu_sample_at >= _GPU_SAMPLE_INTERVAL_S:
            self._last_gpu_sample_at = now
            try:
                reading = read_gpu_load()
            except Exception:
                reading = None
            if reading is not None:
                self._gpu_samples.append(reading)
                self._gpu_samples = self._gpu_samples[-60:]

        # With no GPU reading there is no memory guard, so the count is not moved.
        if not self._gpu_samples:
            return self._effective_slots
        free = min(sample[1] for sample in self._gpu_samples[-5:])

        # Out of memory costs a failed job, so give one back at once -- but only
        # once per interval, or one reading would shed every slot in seconds.
        if free < _GPU_MEMORY_FLOOR_BYTES and self._effective_slots > 1:
            if now - self._last_slot_decision_at >= _SLOT_DECISION_INTERVAL_S:
                self._last_slot_decision_at = now
                self._set_slots(self._effective_slots - 1, f"GPU memory down to {free / 2**30:.1f} GB free; taking {self._effective_slots - 1} at a time")
                self._slot_trial = None
                self._rate_window = None
                self._slot_hold_until = now + _SLOT_HOLD_S
            return self._effective_slots

        # An explicit --slots is held.
        if not self._slots_measured:
            return self._effective_slots

        # A trial whose count never took effect -- the queue ran short, or no
        # job finished -- is given up, back where it started.
        trial = self._slot_trial
        if trial is not None and now - trial["started"] > _SLOT_TRIAL_TIMEOUT_S:
            self._end_trial(now, kept=False, message=f"could not try {self._effective_slots} at a time; back to {trial['from']}")
            return self._effective_slots

        rates = self._measure_rates(now)
        if rates is None:
            return self._effective_slots

        # Between trials: start one, unless holding after one that did not help.
        if trial is None:
            if now >= self._slot_hold_until:
                self._start_trial(now, rates, free)
            return self._effective_slots

        # A trial's answer: how fast the jobs that ran through it go now, against
        # before. Comparing each job with itself keeps the mix of models out of
        # it -- a habitat job reads several times faster than a tracking job.
        common = [key for key in rates if key in trial["before"] and trial["before"][key] > 0]
        if not common:
            self._end_trial(now, kept=False, message=f"no job ran through the trial of {self._effective_slots}; back to {trial['from']}")
            return self._effective_slots
        ratios = sorted(rates[key] / trial["before"][key] for key in common)
        each = ratios[len(ratios) // 2] if len(ratios) % 2 else (ratios[len(ratios) // 2 - 1] + ratios[len(ratios) // 2]) / 2

        # Total speed at the new count against the old, counting each job as one
        # share: n jobs each at `each` of their old speed, against `from` jobs.
        moved_to = self._effective_slots
        gain = moved_to * each / trial["from"]
        if trial["step"] > 0:
            kept = gain >= 1 + _SLOT_GAIN_MARGIN
        else:
            kept = gain > 1 / (1 + _SLOT_GAIN_MARGIN)
        change = f"{(gain - 1) * 100:+.0f}%"
        if kept:
            message = f"{moved_to} at a time is {change} against {trial['from']}; keeping {moved_to}"
        else:
            message = f"{moved_to} at a time is {change} against {trial['from']}; back to {trial['from']}"
        self._end_trial(now, kept=kept, message=message)

        # A move that helped is followed straight away by another the same way,
        # measured from the speeds just taken.
        if kept:
            self._start_trial(now, rates, free)
        return self._effective_slots

    # _measure_rates()
    # Each running job's frames per second over the last window, once it is done.
    # Inputs: now, from time.monotonic(). Output: {attempt: frames per second},
    # or None while a window is still running or was thrown away.
    #
    # A window counts only while every slot is filled -- a slot empty for longer
    # than a refill would judge the wrong count -- and starts only once every job
    # is past its warm-up. Only jobs reading frames are measured.
    def _measure_rates(self, now: float) -> dict[str, float] | None:

        running = len(self._jobs_by_slot) + len(getattr(self, "_preparing", {}))

        # Fewer jobs than counted: allowed for a refill, not for longer.
        if running < self._effective_slots:
            if self._unfilled_since is None:
                self._unfilled_since = now
            if now - self._unfilled_since > _SLOT_REFILL_GRACE_S:
                self._rate_window = None
            return None
        self._unfilled_since = None

        # A job left over from a higher count, still finishing: wait for it.
        if running > self._effective_slots:
            self._rate_window = None
            return None

        # Frames done by each job that is reading frames now.
        done: dict[str, int] = {}
        warmed = True
        for job in self._jobs_by_slot.values():
            progress = job.current_progress()
            if float(progress.get("elapsed_s") or 0) <= _SLOT_WARMUP_S or not progress.get("done"):
                warmed = False
                continue
            if progress.get("phase", "inferring") == "inferring":
                done[str(getattr(job, "attempt_id", id(job)))] = int(progress["done"])

        # Start a window only with every job warmed up and something to measure.
        window = self._rate_window
        if window is None or window["count"] != self._effective_slots:
            self._rate_window = {"count": self._effective_slots, "start": now, "done": done} if warmed and done else None
            return None
        if now - window["start"] < _RATE_WINDOW_S:
            return None

        # Speeds of the jobs that read frames the whole window; the next window
        # starts here, so measurements follow on without a gap.
        elapsed = now - window["start"]
        rates = {
            key: (done[key] - window["done"][key]) / elapsed
            for key in done
            if key in window["done"] and done[key] > window["done"][key]
        }
        self._rate_window = {"count": self._effective_slots, "start": now, "done": done}
        return rates or None

    # _start_trial()
    # Moves the count one job, remembering each job's speed before the move.
    # Inputs: now, the speeds at the current count, and the least free GPU bytes.
    # Output: none. Holds instead when neither direction is possible.
    def _start_trial(self, now: float, rates: dict[str, float], free: int) -> None:

        step = self._next_trial_step
        can_grow = self._effective_slots < self._slot_count and free >= _GPU_MEMORY_RESERVE_BYTES
        can_shrink = self._effective_slots > 1

        # Try the other way when this one is closed: at the ceiling, or at one. At the
        # ceiling only now and then, since every job there earned its place.
        if step > 0 and not can_grow:
            if self._effective_slots >= self._slot_count:
                if now - self._last_ceiling_trial_at < _CEILING_RECHECK_S:
                    return
                self._last_ceiling_trial_at = now
            step = -1
        if step < 0 and not can_shrink:
            step = 1 if can_grow else 0
        if step == 0:
            self._slot_hold_until = now + _SLOT_HOLD_S
            return

        self._slot_trial = {"step": step, "from": self._effective_slots, "before": dict(rates), "started": now}
        self._rate_window = None
        self._set_slots(self._effective_slots + step)

    # _end_trial()
    # Keeps the trial's count or goes back, and says which.
    # Inputs: now, whether it is kept, and the line for the worker log.
    # Output: none.
    def _end_trial(self, now: float, kept: bool, message: str) -> None:

        trial = self._slot_trial
        self._slot_trial = None
        self._rate_window = None
        if kept:
            self._next_trial_step = trial["step"]
            self._state.note(message)
            return

        # Back, and the other direction next, in case the work has changed.
        self._set_slots(trial["from"], message)
        self._slot_hold_until = now + _SLOT_HOLD_S
        self._next_trial_step = -trial["step"]

    # _set_slots()
    # Sets how many jobs to run at once and publishes it.
    # Inputs: the count, and a line for the worker log if there is one.
    # Output: none.
    def _set_slots(self, count: int, message: str | None = None) -> None:

        self._effective_slots = max(1, min(self._slot_count, count))
        if message:
            self._state.note(message)

        # Published so `/status` reports free slots against what the worker will
        # actually take rather than against the ceiling.
        self._state.set_permitted_slots(self._effective_slots)

    # _read_layout_slots()
    # How many windows this machine was laid out for last time.
    # Inputs: none. Output: at least 1, and never more than the machine's slots.
    def _read_layout_slots(self) -> int:

        try:
            places = int(json.loads(self._layout_path.read_text(encoding="utf-8"))["places"])
        except (OSError, ValueError, KeyError, TypeError):
            return 1
        return max(1, min(places, self._slot_count))

    # _window_places()
    # How many places the job windows are laid out in.
    # Inputs: none. Output: at least 1.
    # It only grows, and is remembered across restarts (#89). Windows used to follow the
    # number of jobs running, so every one on screen moved whenever a job started or
    # ended. While a new machine is still finding out how many it can run, a window
    # already up keeps its place and the next job in its slot takes the new one.
    def _window_places(self) -> int:

        if self._effective_slots > self._layout_slots:
            self._layout_slots = self._effective_slots
            try:
                self._layout_path.parent.mkdir(parents=True, exist_ok=True)
                self._layout_path.write_text(json.dumps({"places": self._layout_slots}), encoding="utf-8")
            except OSError as error:
                self._state.note(f"could not remember the window layout: {error}")
        return self._layout_slots

    # _tell_jobs_the_screen_mode()
    # Tells every running job what the volunteer wants to see now (#83).
    # Inputs: none. Output: none.
    # Called from the control page's thread, so it works on a copy of the jobs.
    def _tell_jobs_the_screen_mode(self) -> None:

        mode, asked = self._state.screen_mode(), self._state.screen_asked()
        for job in list(self._jobs_by_slot.values()):
            try:
                write_screen(Path(job.workspace), mode, asked)
            except OSError as error:
                self._state.note(f"could not tell job {job.attempt_id} the screen mode: {error}")

    # _follow_the_schedule()
    # Keeps to the times the owner lets this worker work. Runs on its own thread.
    # Inputs: none. Output: none.
    # Looked at every second rather than by the loop, which can be ten seconds away:
    # somebody who sits down at their computer wants it now.
    def _follow_the_schedule(self) -> None:

        while not self._should_exit:
            self._keep_to_the_schedule()
            time.sleep(_SCHEDULE_LOOK_S)

    # _keep_to_the_schedule()
    # Checks the owner's choice once and acts on a change.
    # Inputs: none. Output: none.
    def _keep_to_the_schedule(self) -> None:

        try:
            choice = schedule.read(self._state_dir)
            reason = schedule.why_not_now(choice, datetime.now(), schedule.idle_seconds())
            if self._state.set_schedule(choice, reason):
                self._state.note(reason if reason else "working again: the owner's times allow it")
                self._apply_pause_to_running_jobs()
        except Exception as error:
            # Being unable to tell must not stop the worker, or this check.
            self._state.note_error(f"could not check when this worker may run: {type(error).__name__}: {error}")

    # _next_free_slot()
    # Returns the lowest free slot index.
    # Inputs: none.
    # Output: slot index, or None when all slots are busy.
    # Use this to pin a job. Lowest-first means slot 0 maps to cuda:0, which
    # makes a running job easy to find in nvidia-smi.
    def _next_free_slot(self) -> int | None:

        for slot_index in range(self._slot_count):
            if slot_index not in self._jobs_by_slot and slot_index not in self._preparing:
                return slot_index
        return None

    # _free_slot_indexes()
    # Which slot indexes are free right now.
    # Inputs: none.
    # Output: list of free slot indexes, lowest first.
    # Use this for the poll. The coordinator records the first of them on the
    # attempt, so a pool view can say which GPU a job is on -- a bare count
    # cannot, which is why the poll names the slots rather than counting them.
    def _free_slot_indexes(self) -> list[int]:

        # A paused worker has nothing free, however many slots it has.
        if self._state.is_paused():
            return []

        # Bounded by the live count, not the configured one, so a worker that
        # has shed a slot does not immediately offer it back on the next poll.
        live = self._live_slot_count()

        # Counted, not numbered: any free place up to the ceiling, as many as the
        # live count leaves room for. Numbered, a lower count took effect only when
        # the job in its top slot happened to finish, while the others were refilled.
        room = live - len(self._jobs_by_slot) - len(self._preparing)
        free = [index for index in range(self._slot_count) if index not in self._jobs_by_slot and index not in self._preparing]
        free = free[:max(0, room)]

        # A lease held back for an earlier attempt still owes a slot (#73).
        return free[:max(0, len(free) - len(self._deferred))]

    # stop()
    # Asks the loop to finish after the current iteration.
    # Inputs: none.
    # Output: none.
    # Use this from a signal handler or the API's shutdown path.
    def stop(self) -> None:

        self._should_exit = True

    # run_forever()
    # The worker's main loop.
    # Inputs: none.
    # Output: none.
    # Use this as the worker's job-taking process. It enrols, reports any lost
    # job, then alternates between servicing running jobs and polling for work.
    def run_forever(self) -> None:

        # Identity and enrolment first; nothing else can happen without them.
        # Enrol on every start, not only the first, so a machine that gained a
        # GPU, changed driver or installed an engine re-reports its hardware.
        # Enrolment is idempotent on the coordinator side (keyed on name), so
        # this refreshes the pool row rather than creating a second one. Found
        # live: this machine's pool entry still read "no GPU" after CUDA was
        # working, because capabilities had only ever been sent once.
        # Windows from a previous run of this worker, if it did not exit
        # cleanly. They cannot close themselves and nothing else will close
        # them, and a frozen window goes on showing the labels of whatever job
        # drew it last -- which reads as the current job labelled wrongly.
        try:
            from marp_inference_worker.watch.display import close_orphaned_windows

            # Both roots. The profile root is where they live now; the
            # workspace root is where a worker from before this change put
            # them, and its ghosts are still on the machine after an upgrade.
            orphans = sum(
                close_orphaned_windows(root)
                for root in (self._profile_root, self._workspace_root)
            )

            if orphans:
                self._state.note(f"closed {orphans} watch window(s) left by a previous run")
        except Exception as error:
            # Never fatal: a worker that cannot tidy up must still take work.
            self._state.note_error(f"could not close orphaned watch windows: {error}")

        # Enrol, and keep trying until MARP answers (#91). After a reboot the
        # worker can start before MARP is reachable -- on a machine that runs
        # MARP itself it always does. An enrolment that raised here used to end
        # this thread with no error shown: the worker sat idle for good, and the
        # crashed training it could have resumed was never taken back.
        # The owner's times hold from the first moment, joined or not.
        self._keep_to_the_schedule()
        threading.Thread(target=self._follow_the_schedule, name="schedule", daemon=True).start()

        while not self._enrol_at_start():
            if self._should_exit:
                return
            time.sleep(_ERROR_BACKOFF_S)

        # Report a job that did not survive the last restart, before taking new
        # work, so MARP can re-queue it promptly.
        self.report_lost_job()

        # Now that every attempt the last run left behind has been reported or
        # deliberately dropped, nothing in `jobs/` is owed to anyone, so the
        # leftovers go (#65 R6). Deliberately after `report_lost_job()` and not
        # before it: a workspace still named by the in-flight record is
        # evidence, and this used to be where a machine's disk went -- 31
        # directories found on one, the oldest months old.
        self._prune_workspaces()

        # Outside the loop's error handling, so a failure here must not end the
        # thread either; the loop checks again on its own interval.
        try:
            self._check_for_update(force=True)
        except Exception as error:
            self._state.note_error(f"could not check for an update at start: {error}")

        # The loop. Each pass services what is running and then, if there is
        # room, asks for one more job.
        while not self._should_exit:
            try:
                self._service_running_jobs()

                self._check_for_update()
                if self._service_update():
                    # The stable launcher owns switching versions and rollback. Exit 75 is
                    # its explicit instruction to consume pending-update.json.
                    os._exit(75)

                # Only ask for work when there is somewhere to put it.
                if not self._draining_for_update and self.free_slots() > 0:
                    took_work = self._poll_once()

                    # Nothing offered: wait before asking again. This is the
                    # interval-polling fallback behind the long poll (R4).
                    if not took_work:
                        time.sleep(_POLL_FALLBACK_INTERVAL_S)
                else:
                    # Full or paused: wait a heartbeat interval and service again.
                    time.sleep(_HEARTBEAT_INTERVAL_S)

            except CoordinatorError as error:
                # The coordinator is unreachable or unhappy. Back off and keep
                # the running jobs going; they do not depend on it moment to
                # moment, only on the lease not being reassigned.
                self._state.note_error(str(error))
                time.sleep(_ERROR_BACKOFF_S)

            except Exception as error:
                # This thread is the worker. Keep unexpected failures loud and
                # recoverable instead of leaving an idle-looking dead loop.
                self._state.note_error(f"{type(error).__name__}: {error}")
                time.sleep(_ERROR_BACKOFF_S)

    # _check_for_update()
    # Asks MARP whether there is a newer version, and starts building it when there is.
    # Inputs: True to ask now rather than on the interval.
    # Output: none.
    #
    # Two ways to be given one. An operator can name a release for this worker, older or
    # newer. Otherwise the worker takes the latest release MARP has for its kind of computer
    # as soon as there is one ahead of it, so an update reaches a volunteer without anybody
    # doing anything on their computer.
    def _check_for_update(self, force: bool = False) -> None:
        if self.identity is None or self.identity.worker_id is None:
            return
        now = time.monotonic()

        # A choice made at this computer is told to MARP at once, not on the interval.
        action = self._state.operator_action()
        waited = now - self._last_update_check >= _UPDATE_CHECK_INTERVAL_S
        if not force and not waited and action == self._told_action:
            return
        self._last_update_check = now
        report_path = self._state_dir / "switch-result.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
        response = self._check_in(
            report.get("update_state") or ("updating" if self._update_release else None),
            report.get("message"),
            action,
        )
        self._told_action = action
        self._obey_resume(response.get("resume_request"), action)
        if report:
            if report.get("refused"):
                self._refuse_release(str(report["refused"]))
            report_path.unlink(missing_ok=True)
            if report.get("update_state") == "succeeded":
                self._state.note(f"updated to version {worker_version()}")

        # One at a time, and not again straight after a failure.
        if self._update_release or now < self._update_not_before:
            return
        release = self._release_to_install(response)
        if release:
            self._start_preparing(release)

    # _check_in()
    # Tells MARP which version this is and how an update is going.
    # Inputs: the update state and a message, either of which may be None, and what was
    #   chosen at this computer.
    # Output: MARP's answer, which names the releases it has and any resume asked for.
    def _check_in(
        self, update_state: str | None = None, update_message: str | None = None, action: str | None = None,
    ) -> dict[str, Any]:

        system, architecture = current_platform()
        return self._client.check_in(
            self.identity.worker_id, worker_version(), system, architecture, installed_compute_runtime(),
            update_state=update_state, update_message=update_message,
            operator_action=action or self._state.operator_action(), answered_resume=answered_resume(),
        ) or {}

    # _obey_resume()
    # Takes work again when MARP asks it of a worker stopped at this computer.
    # Inputs: the resume MARP asks for, or None, and the choice MARP was told of.
    # Output: none.
    # Each is obeyed once. MARP goes on sending it until it hears it was answered, and the
    # person here may have chosen Stop again by then: the later choice stands.
    def _obey_resume(self, request: Any, told: str) -> None:

        if not request or str(request) == answered_resume():
            return
        action = self._state.operator_action()
        if action != told:
            write_action(action, answers=str(request))
            return
        write_action("running", answers=str(request))
        self._state.set_operator_action("running")
        self._state.note("MARP resumed this worker")

    # _release_to_install()
    # Which release this worker should move to, if any.
    # Inputs: MARP's answer to a check-in.
    # Output: the release, or None when this version is the right one.
    def _release_to_install(self, response: dict[str, Any]) -> dict[str, Any] | None:

        from marp_inference_worker.installation.updater import is_newer

        # Only an installed worker can update: a checkout is updated with git.
        if not os.environ.get("MARP_WORKER_INSTALL_ROOT"):
            return None

        # Named by an operator, who may want an older one, or one that failed before.
        desired = response.get("desired_release")
        if desired and str(desired.get("version")) != worker_version():
            return desired

        latest = response.get("latest_release")
        if latest and is_newer(str(latest.get("version")), worker_version()):
            if str(latest.get("version")) not in self._refused_versions():
                return latest
        return None

    # _refused_versions()
    # The versions that were tried on this computer and did not start.
    # Inputs: none. Output: a set of versions.
    def _refused_versions(self) -> set[str]:

        try:
            return set(json.loads((self._state_dir / "refused-updates.json").read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            return set()

    # _refuse_release()
    # Remembers that a version did not start here, so it is not tried over and over.
    # Inputs: the version folder's name, `<version>-<runtime>`.
    # Output: none. The next release is a different version, and is tried.
    def _refuse_release(self, release_key: str) -> None:

        refused = sorted(self._refused_versions() | {release_key.rsplit("-", 1)[0]})
        (self._state_dir / "refused-updates.json").write_text(json.dumps(refused), encoding="utf-8")

    # _start_preparing()
    # Builds a release beside this one, on a thread of its own.
    # Inputs: the release MARP described.
    # Output: none.
    # The jobs carry on: a new PyTorch can take hours to arrive on a slow connection, and
    # stopping work for that would cost more than the update is worth.
    def _start_preparing(self, release: dict[str, Any]) -> None:

        from marp_inference_worker.installation.updater import UpdateInstaller

        version = str(release.get("version"))
        self._update_release = release
        self._update_built = None
        self._update_error = None
        self._state.set_update("preparing", version)
        self._state.note(f"getting version {version} ready; jobs carry on meanwhile")

        def prepare() -> None:

            try:
                self._update_built = UpdateInstaller(self._state_dir).prepare(release)
            except Exception as error:
                self._update_error = f"{type(error).__name__}: {error}"

        threading.Thread(target=prepare, name="prepare-update", daemon=True).start()

    # _service_update()
    # Moves an update along: waits for the build, then for the jobs, then switches.
    # Inputs: none.
    # Output: True when this process is about to end so the new version can start.
    # Use this once per loop pass.
    def _service_update(self) -> bool:

        if not self._update_release:
            return False
        version = str(self._update_release.get("version"))

        if self._update_error:
            message, self._update_error, self._update_release = self._update_error, None, None
            self._update_not_before = time.monotonic() + _UPDATE_RETRY_S
            self._state.set_update(None, None)
            self._state.note_error(f"could not get version {version} ready: {message}")
            self._check_in("failed", message)
            return False

        if not self._update_built:
            return False

        # Ready. Take nothing new, and let what is running finish.
        if not self._draining_for_update:
            self._draining_for_update = True
            self._state.set_update("waiting", version)
            self._state.note(f"version {version} is ready; switching to it when the running jobs are done")
        if self._jobs_by_slot or self._preparing or self._deferred:
            return False

        from marp_inference_worker.installation.updater import UpdateInstaller

        self._state.set_update("switching", version)
        UpdateInstaller(self._state_dir).request_switch(self._update_built)
        return True

    # _poll_once()
    # Long-polls for one job and starts it if one was offered.
    # Inputs: none.
    # Output: True when a job was taken.
    # Use this from the loop. A 204 from the coordinator is not an error, it is
    # the long poll timing out with nothing queued.
    def _poll_once(self) -> bool:

        # Identity is set by ensure_enrolled() before the loop starts.
        assert self.identity is not None and self.identity.worker_id is not None

        # Hold the request open only while nothing is running. A long poll with
        # a job in flight delays the next heartbeat by however long it waits,
        # which both breaks R5's "within one heartbeat" and can outlast the
        # lease itself -- the coordinator would take the job away from a worker
        # that was busy doing it.
        wait_seconds = 0 if self._jobs_by_slot or self._preparing else int(_LONG_POLL_WAIT_S)

        # Say what this worker can take right now.
        offered = self._client.poll(
            worker_id=self.identity.worker_id,
            free_slot_indexes=self._free_slot_indexes(),
            capabilities=self.capabilities(),
            wait_seconds=wait_seconds,
        )

        # Cleared when MARP asks, whether or not a job came with the answer (#320).
        if "clear-dataset-cache" in getattr(self._client, "last_instructions", set()):
            self._clear_dataset_cache()

        # Nothing queued.
        if not offered:
            return False

        # The lease carries no worker id -- it is the answer to this worker's
        # own poll, so the only worker it could belong to is this one. Filled in
        # here so the envelope that every later call quotes is complete.
        offered = dict(offered)
        offered.setdefault("worker_id", self.identity.worker_id)

        # Validate the offer before acting on it. A malformed spec is refused
        # here rather than after a child process has been launched for it.
        try:
            envelope = AttemptEnvelope.model_validate(offered)
        except Exception as error:
            # Report it against whatever identity fields did arrive, so the
            # coordinator learns its offer was rejected rather than timing out.
            attempt_id = str(offered.get("attempt_id", ""))
            if attempt_id:
                self._client.report_result(
                    attempt_id=attempt_id,
                    worker_id=str(offered.get("worker_id", self.identity.worker_id)),
                    lease_epoch=int(offered.get("lease_epoch", 0)),
                    outcome="failed",
                    failure_reason=f"invalid_spec: {error}",
                )
            return False

        # **Not on top of an earlier attempt of the same job** (#73). Its child may
        # still be stopping -- the lease it lost is why this one exists -- and the
        # two would share the job's files. Held, and heartbeated, until it has gone.
        if envelope.job_id is not None and envelope.job_id in self._running_job_ids():
            self._state.note(f"holding {envelope.attempt_id}: an earlier attempt of job {envelope.job_id} is still stopping")
            self._deferred.append(envelope)
            return True

        # Start it.
        self._start_job(envelope)
        return True

    # _running_job_ids()
    # The coordinator job ids this machine has a child running for.
    # Inputs: none.
    # Output: a set of job ids.
    def _running_job_ids(self) -> set[str]:

        ids = set()
        for job in self._jobs_by_slot.values():
            params = job.spec.get("params") or {}
            job_id = params.get("_job_id", job.spec.get("_job_id"))
            if job_id is not None:
                ids.add(str(job_id))

        # One still fetching its model is running too, as far as a re-lease goes.
        for preparation in self._preparing.values():
            if preparation.envelope.job_id is not None:
                ids.add(str(preparation.envelope.job_id))
        return ids

    # _service_deferred()
    # Starts a held lease once its job's earlier child has gone, and keeps it alive meanwhile.
    # Inputs: none.
    # Output: none.
    def _service_deferred(self) -> None:

        for envelope in list(self._deferred):
            if envelope.job_id not in self._running_job_ids():
                self._deferred.remove(envelope)
                self._start_job(envelope)
                continue

            try:
                response = self._client.heartbeat(
                    attempt_id=envelope.attempt_id,
                    worker_id=envelope.worker_id,
                    lease_epoch=envelope.lease_epoch,
                    progress={"done": 0, "total": None, "unit": "frames", "phase": "waiting"},
                )
            except CoordinatorError:
                continue

            # Taken back while it waited: nothing was started, so nothing to stop.
            if is_stop_action(str(response.get("action", "continue"))):
                self._deferred.remove(envelope)

    # _start_job()
    # Prepares and launches one job.
    # Inputs: the validated attempt envelope.
    # Output: none.
    # Use this from _poll_once(). Everything that can be checked before the
    # child process exists is checked here, so a job that cannot run says why
    # immediately rather than starting and dying (R14).
    def _start_job(self, envelope: AttemptEnvelope) -> None:

        # There is a free slot: free_slots() was checked before polling.
        slot_index = self._next_free_slot()
        if slot_index is None:
            return

        # Fetch and hash-verify the model in the parent, on a thread of its own
        # (#84). A cached model is ready at once and the job starts here, as it
        # always has; a download carries on in the background, heartbeated by
        # _service_preparing() until it is done.
        preparation = _Preparation(envelope, slot_index, self._prepare_job_params)
        preparation.start()

        if not preparation.wait(_PREPARE_INLINE_S):
            self._state.note(f"fetching what {envelope.attempt_id} needs before it starts")
            self._preparing[slot_index] = preparation
            return

        self._launch_prepared(preparation)

    # _service_preparing()
    # Heartbeats the attempts still fetching, and starts the ones that are ready (#84).
    # Inputs: none.
    # Output: none.
    def _service_preparing(self) -> None:

        for slot_index, preparation in list(self._preparing.items()):

            # Done, one way or another: start it, refuse it, or let it go.
            if not preparation.is_running():
                del self._preparing[slot_index]
                self._launch_prepared(preparation)
                continue

            # Taken back already: the download stops at its next chunk.
            if preparation.stop.is_set():
                continue

            # The same cadence as a running job's beat.
            now = time.monotonic()
            if now - preparation.last_beat_at < _HEARTBEAT_INTERVAL_S:
                continue
            preparation.last_beat_at = now

            envelope = preparation.envelope
            try:
                response = self._client.heartbeat(
                    attempt_id=envelope.attempt_id,
                    worker_id=envelope.worker_id,
                    lease_epoch=envelope.lease_epoch,
                    progress={
                        "done": preparation.bytes_done,
                        "total": preparation.bytes_total,
                        "unit": "bytes",
                        "phase": preparation.phase,
                    },
                )
            except CoordinatorError as error:
                self._state.note_error(f"heartbeat failed for {envelope.attempt_id}: {error}")

                # A lease that has run out is not this worker's to go on fetching for (#73).
                if now - preparation.heartbeat_accepted_at > _LEASE_LOST_S:
                    self._state.note(f"lease lost for {envelope.attempt_id} while it was fetching; stopping it")
                    preparation.stop_action = "abandon"
                    preparation.stop.set()
                continue

            preparation.heartbeat_accepted_at = now
            action = str(response.get("action", "continue"))

            # Pause now, Retire, a cancel or an abandon: nothing has started, so
            # stopping the download is all there is to stop.
            if action == "yield" or is_stop_action(action):
                self._state.note(f"{action} received for {envelope.attempt_id} while it was fetching")
                self._stop_preparation(preparation, action)

    # _stop_preparation()
    # Abandons an attempt's fetch and tells MARP how it ended (#84).
    # Inputs: the preparation and the action that stopped it.
    # Output: none.
    #
    # A hand-back is reported as one, so MARP requeues it without spending an
    # attempt. A cancel is reported as cancelled. An abandoned lease is not
    # reported: MARP has already taken it back and would refuse the result.
    def _stop_preparation(self, preparation: _Preparation, action: str) -> None:

        preparation.stop_action = action
        preparation.stop.set()

        if action == "abandon":
            return

        envelope = preparation.envelope
        try:
            self._client.report_result(
                attempt_id=envelope.attempt_id,
                worker_id=envelope.worker_id,
                lease_epoch=envelope.lease_epoch,
                outcome="yielded" if action == "yield" else "cancelled",
            )
        except CoordinatorError as error:
            self._state.note_error(f"could not report {envelope.attempt_id} stopped while fetching: {error}")

    # _launch_prepared()
    # Starts a job whose preparation has finished, or reports why it cannot.
    # Inputs: the finished preparation.
    # Output: none.
    def _launch_prepared(self, preparation: _Preparation) -> None:

        envelope = preparation.envelope
        slot_index = preparation.slot_index

        # Stopped while it fetched; already reported, and nothing to start.
        if preparation.stop.is_set():
            return

        if preparation.error is not None:
            error = preparation.error
            # Refused before any work started, with the reason attached. It can
            # fail for reasons the coordinator should hear about as a refusal
            # rather than as a crashed child.
            self._client.report_result(
                attempt_id=envelope.attempt_id,
                worker_id=envelope.worker_id,
                lease_epoch=envelope.lease_epoch,
                outcome="failed",
                failure_reason=f"preparation_failed: {type(error).__name__}: {error}",
            )
            return

        prepared_params = preparation.params

        # Build the spec the child receives: the coordinator's spec with the
        # local model details merged into params. The engine reads these and
        # still learns nothing about MARP or the coordinator.
        spec = envelope.spec.model_dump(mode="json")
        spec["params"] = prepared_params
        # Either side can ask for a display, and one asking is enough.
        #
        # This used to need BOTH the machine's mode and the job's `watch` flag,
        # which made the screen saver opt-in per job: a volunteer running in
        # window mode saw nothing unless whoever queued the work had remembered
        # a flag they had no reason to set. Now the volunteer's mode is enough
        # on its own, and a job that asks is enough on its own.
        screen_mode = self._state.screen_mode()

        # A job asking to be watched on a machine with no mode set gets the
        # ordinary window. Fullscreen is only ever the volunteer's choice --
        # nothing queued remotely should be able to take over the screen.
        if screen_mode == "off" and prepared_params.get("watch") is True:
            screen_mode = "window"

        if screen_mode != "off":
            spec["params"]["_watch_screen_mode"] = screen_mode

        # Create and launch the child.
        job = JobProcess(
            envelope={
                "attempt_id": envelope.attempt_id,
                "worker_id": envelope.worker_id,
                "lease_epoch": envelope.lease_epoch,
                "spec": spec,
            },
            slot_index=slot_index,
            workspace_root=self._workspace_root,
            # Only for a job that has something to fetch, and only for the
            # coordinator's own origin -- `fetch_token_for` applies the same
            # same-origin test the model fetch uses.
            fetch_token=(
                self._client.fetch_token_for(envelope.spec.dataset.url)
                if envelope.spec.dataset is not None else None
            ),
        )
        self._jobs_by_slot[slot_index] = job

        # What the volunteer wants to see, where the job looks for it from now on (#83).
        try:
            write_screen(Path(job.workspace), screen_mode, self._state.screen_asked())
        except OSError as error:
            self._state.note(f"could not tell job {envelope.attempt_id} the screen mode: {error}")

        # The last moment MARP accepted this attempt's heartbeat; the lease is
        # judged lost from it (#73). The lease began just now.
        job.heartbeat_accepted_at = time.monotonic()

        # Record it as in-flight before launching, so a crash between the two
        # still leaves evidence for report_lost_job() (R15).
        self._write_inflight()

        job.start()

        # What it finds goes to MARP as it finds it, not only at the end (MARP_API#393).
        self._live_senders[job.attempt_id] = LiveSender(
            take=job.take_live,
            give_back=job.return_live_rows,
            send=lambda report, job=job: self._client.post_live(
                attempt_id=job.attempt_id,
                worker_id=job.worker_id,
                lease_epoch=job.lease_epoch,
                report=report,
            ),
            note=self._state.note,
            name=f"live-{job.attempt_id}",
        )
        self._state.set_jobs(self._describe_jobs())
        LOG.info("attempt %s started: %s", job.attempt_id, _what_it_is(spec))

    # _prepare_job_params()
    # Resolves everything the engine needs that only the worker can supply.
    # Inputs: the attempt envelope and the slot index.
    # Output: the params mapping the child receives.
    #
    # One thing happens here rather than in the engine, deliberately: the model
    # is fetched and its sha256 verified, so no engine can be handed unverified
    # weights (R13). The video is not resolved anywhere in the worker -- the
    # coordinator does that and the spec arrives carrying an openable url (A8).
    def _prepare_job_params(
        self,
        envelope: AttemptEnvelope,
        slot_index: int,
        on_progress=None,
    ) -> dict[str, Any]:

        # Each fetch says which it is, so a heartbeat can tell the two apart (#84).
        def reporting(phase: str):
            if on_progress is None:
                return None
            return lambda done, total: on_progress(phase, done, total)

        # Start from what the coordinator sent.
        params = dict(envelope.spec.params)

        # Tell the engine which slot it is pinned to, so device resolution can
        # map it to a GPU (R6).
        params["slot_index"] = slot_index
        # The windows' layout, which is not the number of jobs running now: a window
        # already on screen must not move because another job started (#89). Nor is it
        # the ceiling, which gave one job a quarter of an otherwise empty screen.
        params["slot_count"] = self._window_places()
        params["_job_id"] = envelope.job_id

        # And the attempt, so a watch window can tell which of several running
        # jobs is its own. Without it every window on a multi-slot machine
        # matched the first job in `/status` and showed that job's dive, line
        # and video -- wrong data, confidently displayed, with nothing to
        # suggest it was wrong.
        params["_attempt_id"] = envelope.attempt_id

        # And where this slot's browser profile lives. Outside the workspace, so
        # the next job in this slot reuses it instead of making Chromium fetch
        # its whole component set again -- 70 to 120 MB a job, which is what
        # filled a volunteer's disk (#65 R1).
        params["watch_profile_root"] = str(self._profile_root)

        # Fetch the model and verify it. A job spec's model always carries a
        # sha256, so this always verifies -- unlike the frame routes, where the
        # hash is optional.
        model = envelope.spec.model
        if not model.sha256:
            raise ValueError("job spec's model carried no sha256")

        artifact_url, artifact_headers = self._client.resolve_artifact_url(model.url or model.name)
        cache_state = model_cache.ensure_artifact_cached(
            ModelSpec(
                model_id=model.name,
                engine=envelope.spec.engine,
                # What MARP's registry says, where it knows (MARP_API#321).
                model_arch=model.architecture or "unknown",
                task=_ULTRALYTICS_TASKS.get(model.task or "", "detect"),
                artifact=ArtifactSpec(
                    url=artifact_url,
                    format="pt",
                    sha256=model.sha256,
                ),
            ),
            request_headers=artifact_headers,
            on_progress=reporting("fetching_model"),
        )
        params["model_path"] = cache_state["artifact_path"]
        params["model_sha256"] = cache_state["sha256"]

        # What MARP says this model was trained on. The engine checks it
        # against the weights it actually loads and refuses a mismatch.
        params["model_class_names"] = model.class_names

        # **A paused training run carries on from its checkpoint** (MARP_API#319):
        # fetched and verified like the model, so the engine resumes from a local
        # file whose bytes are the ones the run uploaded when it yielded.
        resume = envelope.spec.resume
        if resume is not None:
            resume_url, resume_headers = self._client.resolve_artifact_url(resume.url)
            resumed = model_cache.ensure_artifact_cached(
                ModelSpec(
                    model_id=f"resume-{resume.sha256[:16]}",
                    engine=envelope.spec.engine,
                    model_arch=model.architecture or "unknown",
                    task=_ULTRALYTICS_TASKS.get(model.task or "", "detect"),
                    artifact=ArtifactSpec(url=resume_url, format="pt", sha256=resume.sha256),
                ),
                request_headers=resume_headers,
                on_progress=reporting("fetching_checkpoint"),
            )
            params["resume_checkpoint"] = resumed["artifact_path"]

        # **A run stopped by a crash or a restart carries on too** (#91). Nothing
        # was uploaded, so the only copy is the last.pt an earlier attempt of the
        # same run left here. Offered newest first; the engine opens them and
        # falls back to the ResumeRef above when none is usable.
        local = local_checkpoint.find_local_checkpoints(
            self._workspace_root,
            envelope.attempt_id,
            envelope.job_id,
            envelope.spec.model_dump(mode="json"),
        )
        if local:
            params["local_checkpoints"] = [str(path) for path in local]

        # A training job names a dataset instead of a video. Only the locator is
        # resolved here; the bytes are fetched by the child, because a dataset is
        # gigabytes and this method runs on the loop that heartbeats every job on
        # the machine (#67 A8, R13).
        dataset = envelope.spec.dataset
        if dataset is not None:
            dataset_url, _ = self._client.resolve_artifact_url(dataset.url)
            params["dataset_url"] = dataset_url
            params["dataset_sha256"] = dataset.sha256

            # Room is made against these before the fetch (#320).
            params["dataset_size_bytes"] = dataset.size_bytes
            params["dataset_keep_free_bytes"] = dataset.keep_free_bytes
            if dataset.keep_free_bytes is not None:
                self._keep_free_bytes = dataset.keep_free_bytes

            # One cache for the machine, beside the rest of the worker's state.
            # Per attempt it would be tens of gigabytes of identical bytes, which
            # is the mistake #65 already records against the job workspace.
            params["dataset_cache"] = str(self._state_dir / "datasets")

        return params

    # _close_windows_on_background()
    # Closes every open live window the moment the screen mode turns to off.
    # Inputs: none; reads the worker's screen mode.
    # Output: none.
    # A job closes its own window when it is told (#83). This is for one whose job is
    # not looking just then, while it loads a model, say (marp-inference-worker#100).
    def _close_windows_on_background(self) -> None:

        mode = self._state.screen_mode()
        previous, self._shown_screen_mode = self._shown_screen_mode, mode
        if mode != "off" or previous == "off":
            return

        # Off the loop: finding and ending the browsers takes PowerShell seconds.
        # The jobs carry on headless; their windows stop answering and are dropped.
        def close() -> None:

            try:
                from marp_inference_worker.watch.display import close_orphaned_windows

                closed = close_orphaned_windows(self._profile_root)
                if closed:
                    self._state.note(f"closed {closed} watch window(s) for background mode")
            except Exception as error:
                # Never fatal: a window left up is untidy, a stopped worker is not.
                self._state.note_error(f"could not close watch windows for background mode: {error}")

        threading.Thread(target=close, name="close-watch-windows", daemon=True).start()

    # _service_running_jobs()
    # Heartbeats every running job and acts on the answers.
    # Inputs: none.
    # Output: none.
    # Use this once per loop pass. This is where cancel, pause and abandon are
    # received and acted on, and where a finished job is reported (R5).
    def _service_running_jobs(self) -> None:

        if self._state.operator_action() == "stop":
            for job in self._jobs_by_slot.values():
                if not job.stop_requested:
                    job.request_yield()
            for preparation in list(self._preparing.values()):
                if not preparation.stop.is_set():
                    self._stop_preparation(preparation, "yield")

        # Attempts still fetching their model are heartbeated like running ones (#84).
        if self._preparing:
            self._service_preparing()

        # Carry the worker's paused flag down to the jobs themselves. Pause used
        # to stop new work arriving and leave a running job on the GPU, which is
        # the opposite of why somebody presses it (#57 R5).
        self._apply_pause_to_running_jobs()

        # Background takes the windows down now, not when each job ends.
        self._close_windows_on_background()

        # Iterate over a copy: finishing a job mutates the mapping.
        for slot_index, job in list(self._jobs_by_slot.items()):

            # A job whose child has exited is reported and its slot freed.
            if not job.is_running():
                self._finish_job(slot_index, job)
                continue

            # A finished epoch's files leave now, off this loop, rather than at the
            # end of the run (MARP_API#391).
            self._pass_on_epoch_artifacts(job)

            # Send progress up and read the instruction that comes back. The
            # event batch rides along with it, so logging is not per-line HTTP.
            events: list[dict[str, Any]] = []
            try:
                events = job.take_events()

                # A child's warning has to reach the operator, not only MARP.
                #
                # Everything a job says travels to the coordinator's event
                # stream and stopped there, which a volunteer cannot read. The
                # watch window is what proved how bad that is: it failed to
                # start on every machine for the life of the feature, said so
                # in a warning, and every local surface reported healthy.
                self._surface_warnings(events)

                self._client.post_events(
                    attempt_id=job.attempt_id,
                    worker_id=job.worker_id,
                    lease_epoch=job.lease_epoch,
                    events=events,
                )
                # The GPU reading goes with the regular beat, which is the only
                # moment anything observes this machine while it is actually
                # working. NVML is read here rather than in the job process, so
                # a job that wedges still reports the hardware it is wedging.
                response = self._client.heartbeat(
                    attempt_id=job.attempt_id,
                    worker_id=job.worker_id,
                    lease_epoch=job.lease_epoch,
                    progress=job.current_progress(),
                    telemetry=self._telemetry(),
                )
            except CoordinatorError as error:
                # A failed heartbeat is not a reason to kill a running job: the
                # network may be back before the lease expires, and killing it
                # throws away work that is still valid.
                self._state.note_error(f"heartbeat failed for {job.attempt_id}: {error}")

                # A landed file's record goes again with the next batch: without it
                # MARP holds the bytes and no row naming them. Resending is safe,
                # because MARP keys every event on its seq.
                for event in events:
                    if event.get("kind") == "artifact":
                        job.queue_event(event)

                # **But a lease that has run out is** (#73). Past it MARP has taken
                # the job back and may lease it again, here or elsewhere, so this
                # child is working for nobody and holding files a new attempt needs.
                lost_for = time.monotonic() - getattr(job, "heartbeat_accepted_at", time.monotonic())
                if lost_for > _LEASE_LOST_S and not job.stop_requested:
                    self._state.note(
                        f"lease lost for {job.attempt_id}: no heartbeat accepted for {int(lost_for)}s; stopping it"
                    )
                    job.request_stop()

                # Fall through to the grace check, so a child that will not stop
                # is still killed while the coordinator cannot be reached.
                response = None

            else:
                job.heartbeat_accepted_at = time.monotonic()

            if response is None:
                if job.stop_requested and job.stop_elapsed_s() > _STOP_GRACE_S:
                    if not job.wait(timeout_s=0.1):
                        job.kill()
                continue

            # Read the instruction. An action this worker does not recognize is
            # treated as `continue`, so an old worker against a newer
            # coordinator keeps working rather than stopping on every job.
            action = str(response.get("action", "continue"))

            # Pause stops the worker taking new work and leaves the running job
            # alone. Abandoning a running job is the separate `abandon` action.
            if action == "pause":
                self._state.set_paused(True, reason="paused by coordinator")
                continue

            # **Yield hands this job back now** (MARP_API#319): Pause now or Retire on
            # the dashboard. The same hand-back the volunteer's own button makes -- the
            # resume point goes with it and no attempt is used -- so another machine, or
            # this one when resumed, carries on from there.
            if action == "yield" and not job.stop_requested:
                self._state.note(f"yield received for {job.attempt_id}")
                job.request_yield()

            # Cancel and abandon both stop this job.
            if is_stop_action(action) and not job.stop_requested:
                # A notice, not an error. The coordinator telling a worker to
                # stop is the control channel working; recording it as an error
                # left `/status` reporting a fault for the rest of the session
                # over a job that was cancelled exactly as intended.
                self._state.note(f"{action} received for {job.attempt_id}")
                job.request_stop()

            # A job that was asked to stop and has not is killed once the grace
            # period is up. It then reports nothing about itself, so _finish_job
            # decides the outcome on its behalf.
            if job.stop_requested and job.stop_elapsed_s() > _STOP_GRACE_S:
                if not job.wait(timeout_s=0.1):
                    job.kill()

        # A lease held for a job whose earlier child has now gone can start (#73).
        if self._deferred:
            self._service_deferred()

        # Refresh what /status reports.
        self._state.set_jobs(self._describe_jobs())

        # And refresh the in-flight record, so it carries how far each job had
        # actually got. Written once before launch it always said zero, so a job
        # lost to a restart was reported lost with no progress at all -- which
        # is most of what R15's report is for.
        if self._jobs_by_slot:
            self._write_inflight()

    # _surface_warnings()
    # Puts a child's warnings where the operator can see them.
    # Inputs: the events taken from one job this pass.
    # Output: none.
    # Use this before the batch is posted upstream. A warning is not a fault --
    # the job carries on -- so it lands in the notice rather than the error.
    # _apply_pause_to_running_jobs()
    # Suspends or resumes the jobs in flight to match the volunteer's choice.
    # Inputs: none; reads the shared state and the running jobs.
    # Output: none.
    # Runs on every service pass, so it is also what resumes a job when the
    # volunteer comes back, and what turns a pause nobody lifted into a proper
    # stop once it has been held past _PAUSE_RELEASE_S (#57 R5, R6, R7).
    def _apply_pause_to_running_jobs(self) -> None:

        paused_for = self._state.suspended_for()

        # Not paused: make sure nothing is left suspended. Releasing is cheap
        # and idempotent, and doing it unconditionally is what makes a missed
        # resume impossible rather than unlikely.
        # Copies, because the owner coming back calls this from its own thread.
        if paused_for is None:
            for job in list(self._jobs_by_slot.values()):
                job.release_pause()
            return

        # Held long enough that the attempt should go back rather than sit on a
        # GPU nobody is using.
        #
        # request_yield(), not request_stop(). They differ by one flag and that
        # flag is the whole meaning: a yield hands the attempt back with its
        # resume point, so this worker or another carries on from there, while a
        # bare stop is a cancel and the job dies with the work still in it.
        #
        # This read request_stop(), justified by a comment saying it was "the
        # same path a coordinator cancel takes" -- which is exactly why it was
        # wrong. A real five-minute pause left job 14372 `cancelled`, with
        # `yields_made = 0`, `resume_from_frame = None` and twelve thousand
        # frames thrown away. Measured 2026-10-15. The volunteer's own "Give me
        # my GPU now" already yields; a pause they merely walked away from must
        # not be treated more harshly than the button they pressed on purpose.
        if paused_for >= _PAUSE_RELEASE_S:
            for job in list(self._jobs_by_slot.values()):
                if not job.stop_requested:
                    self._state.note(
                        f"paused for {int(paused_for)}s; releasing {job.attempt_id} "
                        "back to the coordinator"
                    )
                    # Released, not suspended: the job has to run to unwind and
                    # write what it has, which it cannot do while blocked.
                    job.release_pause()
                    job.request_yield()
            return

        for job in list(self._jobs_by_slot.values()):
            # A job already asked to stop is left to finish doing it. Pausing it
            # now would block the unwind and lose the partial results.
            if not job.stop_requested:
                job.request_pause()


    def _surface_warnings(self, events: list[dict[str, Any]]) -> None:

        for event in events:
            if event.get("kind") != "log":
                continue

            # The child's `log` events carry their level in the payload the
            # context wrote; anything below a warning is ordinary chatter and
            # would drown the one line worth reading.
            if str(event.get("level", "info")).lower() not in ("warning", "error"):
                continue

            message = str(event.get("message") or "").strip()
            if message:
                self._state.note(message, warning=True)

    # _finish_job()
    # Reports one finished job's outcome and frees its slot.
    # Inputs: the slot index and the job.
    # Output: none.
    # Use this when the child has exited. The child's own terminal event is
    # preferred over its exit code, because an exit code cannot say why a job
    # was refused -- and a child that died without sending one is reported as a
    # crash with whatever it left on stderr.
    def _finish_job(self, slot_index: int, job: JobProcess) -> None:

        # Give the reader thread a moment to finish draining, or a fast job's
        # terminal event can still be in flight.
        job.wait(timeout_s=5.0)

        # The per-epoch files still on their way land first, so their records go in
        # the batch below: MARP takes no events for an attempt once its result is in
        # (MARP_API#391). Leases are kept while it waits, as for the final uploads.
        self._pass_on_epoch_artifacts(job)
        handover = self._epoch_handovers.pop(job.attempt_id, None)
        if handover is not None:
            with self._keepalive(job):
                handover.close()

        # The last live findings go before the result: MARP takes none after it.
        live = self._live_senders.pop(job.attempt_id, None)
        if live is not None:
            live.close()

        # Send the last events before the terminal report, so the coordinator
        # has the log that explains the outcome.
        try:
            self._client.post_events(
                attempt_id=job.attempt_id,
                worker_id=job.worker_id,
                lease_epoch=job.lease_epoch,
                events=job.take_events(),
            )
        except CoordinatorError:
            # Losing the tail of a log must not stop the result being reported.
            pass

        # One last heartbeat, carrying the progress the job finished on.
        #
        # Progress is overwritten in place on the attempt, and the last
        # heartbeat before this point was sent up to a heartbeat interval ago --
        # so a job shorter than that interval finished with its progress still
        # reading 0 of null, which is what the first live round trip showed for
        # a 300-frame job that had demonstrably processed all 300. `uploading`
        # is also the honest state here: the work is done and the bytes are
        # about to move.
        try:
            self._client.heartbeat(
                attempt_id=job.attempt_id,
                worker_id=job.worker_id,
                lease_epoch=job.lease_epoch,
                progress=job.current_progress(),
                state="uploading",
            )
        except CoordinatorError:
            # The answer does not matter -- this job is over either way.
            pass

        terminal = job.terminal
        if terminal is not None:
            outcome = str(terminal.get("outcome", "failed"))
            payload = dict(terminal.get("payload") or {})
        else:
            # No terminal event: the child was killed, or died in a way that
            # left nothing on stdout -- an OOM kill or a native crash.
            outcome = "cancelled" if job.stop_requested else "failed"
            payload = {
                "reason": "child_exited_without_report",
                "exit_code": job.exit_code(),
                "stderr": job.collect_stderr(),
            }

        # How far this attempt actually got, reported on **every** outcome that
        # did any work rather than only on a yield.
        #
        # It used to be computed inside the `yield_requested` branch below, so a
        # succeeded attempt said nothing about what it covered -- and a job
        # submitted 0-60,000 that finished at 22,320 because the video ran out
        # looked, from the record, exactly like one that had done all 60,000.
        # On the development database that left 3,042 succeeded attempts and
        # 3,739 failed ones with no coverage recorded at all, against 7 yielded
        # ones that had it (#62, MarineAppliedResearch/MARP_API#257).
        summary = payload.get("summary") or {}
        completed_through_frame = None

        processed_range = summary.get("processed_range") or {}
        if processed_range.get("end_frame") is not None:
            completed_through_frame = int(processed_range["end_frame"])
        elif summary.get("frames_processed") is not None:
            # An engine that reports a count but not an interval. Derivable only
            # while the frames are contiguous from the start of the range, which
            # is why the engine now states the interval instead.
            start_frame = int((job.spec.get("range") or {}).get("start_frame", 0))
            completed_through_frame = start_frame + int(summary["frames_processed"])

        if job.yield_requested:
            outcome = "yielded"

        # Offer the results file by hash before reporting the outcome. The
        # coordinator answers `already_have` or names somewhere to put it, so
        # the bytes only move when they are actually wanted (R11).
        #
        # The order matters and is not a preference: the coordinator refuses a
        # result naming an artifact it has not been handed, so the hand-off has
        # to complete first. Only what actually landed is named, so a success
        # never points at bytes MARP does not hold.
        delivered: list[dict[str, Any]] = []

        # **Heartbeats go on while the results upload** (MARP_API#319 run, 2026-11-05).
        # The upload runs here, on the loop that heartbeats every job, so nothing
        # heartbeated while it ran: a finished training's 520 MB checkpoint took
        # longer than the 60 s lease through the public address, MARP abandoned the
        # attempt, and the job trained again from the start with its result thrown
        # away. Every job on the machine waits on this loop, so all of them are kept.
        with self._keepalive(job):
            for role, artifact in job.artifacts.items():
                try:
                    handover = self._hand_over_artifact(job, artifact)
                    payload.setdefault("artifacts", {})[role] = handover

                    if handover.get("delivered"):
                        delivered.append({"sha256": str(artifact["sha256"]), "role": role})

                except CoordinatorError as error:
                    # Say the artifact exists and could not be delivered, rather
                    # than reporting a success with no result behind it.
                    payload.setdefault("artifacts", {})[role] = {
                        "sha256": artifact.get("sha256"),
                        "delivered": False,
                        "error": str(error),
                    }

        # Send the terminal payload as one last log event.
        #
        # The result route records an outcome, a failure reason and artifact
        # hashes, and nothing else -- so the engine's own summary, and a crash's
        # traceback, have nowhere to go on that call. Events are where durable
        # detail belongs (R12), and this is the only place a failure can be
        # diagnosed from afterwards.
        self._report_terminal_detail(job, outcome, payload)

        # Report the outcome. The route is idempotent, so a retry is safe.
        try:
            self._client.report_result(
                attempt_id=job.attempt_id,
                worker_id=job.worker_id,
                lease_epoch=job.lease_epoch,
                outcome=outcome,
                artifacts=delivered,
                failure_reason=_failure_reason(outcome, payload),
                completed_through_frame=completed_through_frame,
            )
            reported = True
        except CoordinatorError as error:
            reported = False
            self._state.note_error(f"could not report result for {job.attempt_id}: {error}")

            # Keep everything needed to say the same thing again. The outcome
            # is kept as it was -- a refused yield is retried as a yield, not
            # downgraded to a failure, because the coordinator refusing a word
            # today does not make the run a failure.
            self._unreported.append({
                "attempt_id": job.attempt_id,
                "worker_id": job.worker_id,
                "lease_epoch": job.lease_epoch,
                "outcome": outcome,
                "artifacts": delivered,
                "failure_reason": _failure_reason(outcome, payload),
                "completed_through_frame": completed_through_frame,
            })

        # The log's line for it. The whole reason is on the attempt in MARP; this is for
        # whoever is reading this computer's log to see what it was doing, and when.
        why = _failure_reason(outcome, payload)
        LOG.log(
            logging.ERROR if outcome == "failed" else logging.INFO,
            "attempt %s %s%s%s", job.attempt_id, outcome, f": {why}" if why else "",
            "" if reported else " (MARP has not taken the result yet)",
        )

        # Bank this job's tracks before its row goes: the running total is
        # finished jobs plus live ones, and a job that vanished without being
        # banked would take its share of the count with it.
        self._state.retire_job_tracks(
            (job.current_progress() or {}).get("tracks") or 0)

        # Free the slot and rewrite the in-flight record.
        self._jobs_by_slot.pop(slot_index, None)
        self._write_inflight()
        self._state.set_jobs(self._describe_jobs())

        # And throw the workspace away, now that everything in it has reached
        # MARP (#65). Only when the result was actually accepted: a refused one
        # is held in `_unreported` and retried at the next start, and that retry
        # re-offers the artifact by hash -- which it cannot do if the file it
        # names has been deleted.
        if reported:
            self._discard_workspace(job)

            # The run's earlier checkpoints go too, once it has ended for good (#91).
            # Not on a hand-back: one that yielded before its first epoch uploaded
            # nothing, so the earlier last.pt is still the furthest the run has got.
            if outcome != "yielded":
                self._discard_resumed_from(job)


    # _discard_workspace()
    # Removes a finished attempt's workspace.
    # Inputs: the job whose result MARP has accepted.
    # Output: none.
    #
    # The events, the failure reason and the artifacts have all reached the
    # coordinator by the time this runs, so what is left on disk is a duplicate
    # of things MARP already holds plus a Chromium profile. On a machine running
    # a hundred attempts in twelve hours that was 70 to 120 MB each, kept
    # forever, and it filled a volunteer's disk (#65).
    #
    # Never fatal. A workspace that cannot be removed -- a file still open, a
    # browser that has not quite exited -- is worth a note and nothing more: the
    # job is done and failing it now would turn a tidying problem into lost work.
    def _discard_workspace(self, job: JobProcess) -> None:

        workspace = Path(job.workspace)

        # Only ever inside our own root, and only a directory named for an
        # attempt. A path that is neither is a bug somewhere above, and deleting
        # whatever it points at is not the way to find out.
        try:
            inside = workspace.resolve().parent == self._workspace_root.resolve()
        except OSError:
            inside = False

        if not inside:
            self._state.note_error(f"refusing to remove {workspace}: not a job workspace")
            return

        try:
            shutil.rmtree(workspace, ignore_errors=False)
        except OSError as error:
            self._state.note(f"could not remove the workspace for {job.attempt_id}: {error}")

    # _discard_resumed_from()
    # Removes the workspaces whose checkpoints an ended attempt was offered (#91).
    # Inputs: the job whose result MARP has accepted.
    # Output: none.
    #
    # So a checkpoint that breaks the run costs one attempt rather than every one
    # left -- the rule MARP applies to the checkpoints it hands out -- and a job
    # that has finished does not leave a gigabyte behind until the next start.
    def _discard_resumed_from(self, job: JobProcess) -> None:

        offered = (job.spec.get("params") or {}).get("local_checkpoints") or []

        # A workspace whose result is still owed keeps what it holds (#65 R5).
        owed = {str(entry.get("attempt_id")) for entry in self._unreported}

        for checkpoint in offered:
            # last.pt -> weights -> run -> train -> work -> the attempt's workspace.
            workspace = Path(checkpoint).parents[4]
            if workspace.name in owed or not workspace.is_dir():
                continue
            self._discard_workspace(SimpleNamespace(workspace=workspace, attempt_id=workspace.name))

    # _prune_workspaces()
    # Removes job workspaces left by previous runs.
    # Inputs: none.
    # Output: none.
    # Use this once at start, after `report_lost_job()` has said what it owes.
    #
    # `_discard_workspace()` keeps this from accumulating from now on, but it
    # cannot reach what is already there: a worker upgrading into this change
    # has every workspace it ever made, and a worker killed mid-job leaves one
    # behind that no completion path will ever see.
    #
    # Never fatal, and a single failure does not stop the sweep -- one directory
    # held open by something must not keep the other thirty.
    def _prune_workspaces(self) -> None:

        if not self._workspace_root.is_dir():
            return

        removed = 0
        failed = 0

        # A lost training's checkpoint stays, for when its job is leased here again (#91).
        keep = local_checkpoint.workspaces_to_keep(self._workspace_root, self._lost_attempt_ids)

        for workspace in self._workspace_root.iterdir():
            if not workspace.is_dir() or workspace in keep:
                continue
            try:
                shutil.rmtree(workspace, ignore_errors=False)
                removed += 1
            except OSError:
                failed += 1

        if removed:
            self._state.note(f"removed {removed} leftover job workspace(s)")

        if keep:
            self._state.note(f"kept {len(keep)} job workspace(s) holding a training checkpoint to resume from")

        if failed:
            self._state.note_error(f"could not remove {failed} leftover job workspace(s)")

    # _pass_on_epoch_artifacts()
    # Queues a job's new per-epoch files on its hand-over thread (MARP_API#391).
    # Inputs: the job.
    # Output: none.
    # Use this on every pass and once more at finish. The thread is made with the first
    # file, so a job that publishes none -- every inference job -- never starts one.
    def _pass_on_epoch_artifacts(self, job: JobProcess) -> None:

        artifacts = job.take_epoch_artifacts()
        if not artifacts:
            return

        handover = self._epoch_handovers.get(job.attempt_id)
        if handover is None:
            handover = EpochHandover(
                hand_over=lambda artifact: self._hand_over_artifact(job, artifact),
                landed=lambda artifact: job.queue_event(_artifact_landed_event(artifact)),
                note=self._state.note,
                name=f"epoch-handover-{job.attempt_id}",
            )
            self._epoch_handovers[job.attempt_id] = handover

        for artifact in artifacts:
            handover.submit(artifact)

    # _keepalive()
    # Heartbeats the finishing job, and every other job here, while the loop is busy.
    # Inputs: the job whose results are being handed over.
    # Output: a context manager.
    # The answers are not acted on: the loop does that on its next pass, which comes
    # as soon as this block ends. Only the lease is kept.
    @contextlib.contextmanager
    def _keepalive(self, finishing: JobProcess):

        stop = threading.Event()

        def beat() -> None:
            while not stop.wait(_HEARTBEAT_INTERVAL_S):
                for job in [finishing, *[j for j in self._jobs_by_slot.values() if j is not finishing]]:
                    progress = dict(job.current_progress() or {})
                    if job is finishing:
                        progress["phase"] = "uploading"
                    try:
                        self._client.heartbeat(
                            attempt_id=job.attempt_id,
                            worker_id=job.worker_id,
                            lease_epoch=job.lease_epoch,
                            progress=progress,
                        )
                        job.heartbeat_accepted_at = time.monotonic()
                    except CoordinatorError:
                        continue

        thread = threading.Thread(target=beat, name="upload-keepalive", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=_HEARTBEAT_INTERVAL_S + 5.0)

    # _hand_over_artifact()
    # Offers one artifact by hash and uploads it only if asked.
    # Inputs: the job and the artifact event.
    # Output: mapping describing what happened.
    # Use this from _finish_job(), and from a job's EpochHandover thread for its
    # per-epoch files. Two steps, not one, so a results file the coordinator
    # already has is never sent twice.
    def _hand_over_artifact(self, job: JobProcess, artifact: dict[str, Any]) -> dict[str, Any]:

        sha256 = str(artifact["sha256"])

        # Offer it.
        answer = self._client.check_artifact(
            worker_id=job.worker_id,
            sha256=sha256,
            size_bytes=int(artifact.get("size_bytes", 0)),
        )

        # Already stored: nothing to send.
        if answer.get("already_have"):
            return {"sha256": sha256, "delivered": True, "upload": "not_needed"}

        # Otherwise the coordinator named somewhere to put it, as a plain path.
        upload_url = answer.get("upload_url")
        if not upload_url:
            return {
                "sha256": sha256,
                "delivered": False,
                "error": "coordinator neither had the artifact nor named an upload target",
            }

        self._client.upload_artifact(
            str(upload_url),
            Path(str(artifact["path"])),
            attempt_id=job.attempt_id,
        )
        return {"sha256": sha256, "delivered": True, "upload": "sent"}

    # _report_terminal_detail()
    # Sends the engine's terminal payload as one final log event.
    # Inputs: the job, the outcome name and the terminal payload.
    # Output: none.
    # Use this immediately before the terminal report, so the detail is already
    # recorded whichever way the result call goes.
    def _report_terminal_detail(
        self,
        job: JobProcess,
        outcome: str,
        payload: dict[str, Any],
    ) -> None:

        # A sequence number past everything the child sent. The child has
        # exited by now, so nothing else will claim it -- and a colliding seq
        # would be dropped silently by the coordinator's replay guard.
        event = {
            "seq": job.next_parent_seq(),
            "kind": "log",
            # Stamped like the child's own events, so the coordinator does not
            # have to fall back to its own clock for the one event that says how
            # the attempt ended.
            "at": time.time(),
            "level": "info",
            "message": f"attempt finished as {outcome}",
            "terminal": payload,
        }

        # Anything the child printed to stdout that was not an event goes here
        # too: it has no sequence number of its own and would otherwise be lost.
        stray = job.take_stray_output()
        if stray:
            event["stray_stdout"] = stray

        try:
            self._client.post_events(
                attempt_id=job.attempt_id,
                worker_id=job.worker_id,
                lease_epoch=job.lease_epoch,
                events=[event],
            )
        except CoordinatorError:
            # Detail is worth having and not worth failing the report over.
            pass

    # _describe_jobs()
    # Describes the running jobs for /status.
    # Inputs: none.
    # Output: list of JSON-safe job mappings.
    # Use this whenever the running set changes, so /status reports what is
    # actually true (R12).
    def _describe_jobs(self) -> list[dict[str, Any]]:

        return [
            {
                "attempt_id": job.attempt_id,
                "job_id": (job.spec.get("params") or {}).get("_job_id"),
                "slot_index": job.slot_index,
                "engine": job.spec.get("engine"),
                "range": job.spec.get("range"),
                "video_source": (job.spec.get("video") or {}).get("source_name"),
                # What this piece of work is, in the terms a person would know
                # it by. The coordinator resolves it at lease time and sends it
                # on the spec; the worker only passes it along, which is the
                # same boundary as everything else about a session.
                "model_name": (job.spec.get("model") or {}).get("name"),
                "session_context": job.spec.get("session_context"),
                "progress": job.current_progress(),
                "stop_requested": job.stop_requested,
                "yield_requested": job.yield_requested,
            }
            for job in self._jobs_by_slot.values()
        ]
