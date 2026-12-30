# worker_state.py
# Created: 2026-09-09
# Author: Isaac Travers
#
# Shared worker state for the MARP Inference Worker.
# The job runner writes this and the FastAPI app reads it, which is the only
# thing the two share. Keeping it in one small object means /status reports what
# the runner actually believes rather than a second, drifting copy.
#
# It is the answer to the /status literal: describe() is assembled from the
# runner's real identity, slots, jobs, hardware and engine list (R12).
#
# The pause flag lives here too, because pause is set from two directions -- the
# machine's own operator through the loopback API, and the coordinator through a
# heartbeat -- and both mean the same thing.

# threading guards the fields the runner and the API touch from different threads.
import threading

# time stamps the last error and the process start.
import time

# Any types the free-form job and hardware mappings.
from typing import Any

# The version reported to callers, read from the installed package.
from importlib.metadata import PackageNotFoundError, version as package_version

# What the operator is told is written down too, where the next message cannot replace it.
from marp_inference_worker.system.worker_log import LOG


# worker_version()
# Returns this worker's version.
# Inputs: none.
# Output: version string, or "unknown" when the package is not installed.
# Use this rather than a literal. The old /status hard-coded "0.1.0", which was
# already wrong the first time pyproject.toml's version moved.
def worker_version() -> str:

    # An editable install reports its version; a bare source checkout may not.
    try:
        return package_version("marp-inference-worker")
    except PackageNotFoundError:
        return "unknown"


# WorkerState
# What this worker currently is, as one object.
# Written by the runner, read by the API. Every mutator is guarded, because the
# runner loop and the API's request handlers are different threads.
class WorkerState:

    # __init__()
    # Builds an empty state for a worker that has not enrolled yet.
    # Inputs: none.
    # Output: initialized WorkerState.
    def __init__(self) -> None:

        # Guards every field below.
        self._lock = threading.Lock()

        # Identity, filled in once enrolment succeeds.
        self._local_id: str | None = None
        self._worker_id: str | None = None

        # Whether this worker is taking new work.
        self._paused = False
        self._operator_action = "running"
        self._pause_reason: str | None = None
        self._screen_mode = "off"

        # How many times a screen mode has been chosen, and who to tell when one is
        # (#83). Counted, so choosing Foreground again brings back a closed window.
        self._screen_asked = 0
        self._on_screen_change: Any = None

        # Whether the job in flight is suspended, which is narrower than being
        # paused. `finish` and `stop` also pause the worker and must NOT
        # suspend: `finish` means let the running job complete.
        self._suspended = False

        # When the suspension began, or None. The five-minute release is
        # measured from here rather than from a timer, so a worker that is
        # restarted while paused does not quietly get another five minutes.
        self._suspended_since: float | None = None

        # Why the owner's choice of when to run does not allow work now, or None. Apart from
        # Pause, because it ends by itself and must not be taken for something they pressed.
        self._held_because: str | None = None
        self._schedule: dict[str, Any] = {}

        # The jobs currently running, as the runner described them.
        self._jobs: list[dict[str, Any]] = []

        # Tracks from jobs that have already finished.
        #
        # Held separately because a running job's count lives on that job and
        # goes away with it. Adding the two is what makes the total a figure for
        # this worker since it started, rather than for whatever it happens to
        # be running now -- which would fall back to nothing every time a piece
        # rolled over.
        self._tracks_finished = 0

        # How many job slots this host has. The ceiling, not the working
        # number: it is what the machine could grow to if every job stayed
        # above real time.
        self._slot_count = 0

        # How many the worker has decided it can actually run, from measuring
        # the jobs it is running. Zero until the runner says, and then the
        # number `/status` and the poll both mean by "free".
        self._permitted_slots = 0

        # The capabilities snapshot, so /status does not re-read hardware on
        # every request -- NVML queries are not free.
        self._capabilities: dict[str, Any] = {}

        # The last thing that went wrong, and when. Kept because a worker that
        # cannot reach its coordinator looks identical to an idle one otherwise.
        self._last_error: str | None = None
        self._last_error_at: float | None = None

        # The last thing worth telling the operator that was not a fault.
        #
        # Separate from `_last_error` because they are read differently: a
        # coordinator cancel used to be written into the error field, so
        # `/status` reported an error long after a job had been stopped
        # perfectly correctly. An instruction obeyed is not a fault.
        self._last_notice: str | None = None
        self._last_notice_at: float | None = None

        # An update on its way: what it is doing, and to which version. None when there is none.
        self._update: dict[str, str] | None = None

        # When this process started, for an uptime a human can sanity-check.
        self._started_at = time.time()

    # set_identity()
    # Records the worker's identity after enrolment.
    # Inputs: the machine-local id and the coordinator's worker id.
    # Output: none.
    def set_identity(self, local_id: str, worker_id: str | None) -> None:

        with self._lock:
            self._local_id = local_id
            self._worker_id = worker_id

    # set_capabilities()
    # Records the hardware and engine snapshot.
    # Inputs: the capabilities mapping and the slot count.
    # Output: none.
    # Use this once at start. Hardware does not change while the process runs,
    # and re-reading NVML per request would make /status expensive.
    def set_capabilities(self, capabilities: dict[str, Any], slot_count: int) -> None:

        with self._lock:
            self._capabilities = capabilities
            self._slot_count = slot_count

    # set_permitted_slots()
    # Records how many jobs the worker will currently take on.
    # Inputs: the permitted count.
    # Output: none.
    # Use this from the runner whenever its measured count changes. Without it
    # `/status` reports free slots against the ceiling, so a machine running one
    # job of a possible four looks like it has three going spare when it has
    # decided it has none.
    def set_permitted_slots(self, permitted: int) -> None:

        with self._lock:
            self._permitted_slots = permitted

    # set_jobs()
    # Records the currently running jobs.
    # Inputs: the list of job mappings from the runner.
    # Output: none.
    def set_jobs(self, jobs: list[dict[str, Any]]) -> None:

        with self._lock:
            self._jobs = jobs

    # retire_job_tracks()
    # Banks a finished job's track count into the running total.
    # Inputs: the count that job reached.
    # Output: none.
    # Use this as a job ends, before its row leaves `set_jobs`.
    def retire_job_tracks(self, count: int) -> None:

        with self._lock:
            self._tracks_finished += max(0, int(count or 0))

    # tracks_total()
    # Every distinct animal this worker has tracked since it started.
    # Inputs: none.
    # Output: finished jobs plus whatever the running ones have reached.
    def tracks_total(self) -> int:

        with self._lock:
            running = sum(int((job.get("progress") or {}).get("tracks") or 0)
                          for job in self._jobs)
            return self._tracks_finished + running

    # set_paused()
    # Sets whether this worker takes new work.
    # Inputs: the flag and an optional reason.
    # Output: none.
    # Use this from the loopback API for the machine's own operator, and from
    # the runner when a heartbeat says pause. Pause stops new work; it does not
    # touch a job already running (A5). Suspending the running job is the
    # volunteer's own `pause` operator action, which is a different thing.
    def set_paused(self, paused: bool, reason: str | None = None) -> None:

        with self._lock:
            self._paused = paused
            self._pause_reason = reason if paused else None

    # is_paused()
    # Whether this worker is currently refusing new work.
    # Inputs: none.
    # Output: True when paused, or when this is not a time the owner lets it work.
    def is_paused(self) -> bool:

        with self._lock:
            return self._paused or self._held_because is not None

    # set_schedule()
    # Records when the owner lets this worker work, and whether that is now.
    # Inputs: the choice, and why it does not allow work now, or None when it does.
    # Output: True when whether it may work has changed.
    # A running job is suspended by it exactly as by Pause: held where it stands, and
    # handed back to MARP if it is held for too long.
    def set_schedule(self, schedule: dict[str, Any], held_because: str | None) -> bool:

        with self._lock:
            changed = (held_because is None) != (self._held_because is None)
            self._schedule = dict(schedule)
            self._held_because = held_because
            if held_because is None:
                if not self._suspended:
                    self._suspended_since = None
            elif self._suspended_since is None:
                self._suspended_since = time.time()
            return changed

    def set_operator_action(self, action: str) -> None:
        with self._lock:
            self._operator_action = action
            self._paused = action != "running"
            self._pause_reason = None if action == "running" else f"operator selected {action}"

            # Only the volunteer's own `pause` suspends the job in flight.
            self._suspended = action == "pause"
            if not self._suspended:
                if self._held_because is None:
                    self._suspended_since = None
            elif self._suspended_since is None:
                # Only the first pause starts the clock. Re-selecting pause, as
                # a repeated menu click does, must not extend the wait.
                self._suspended_since = time.time()


    # suspended_for()
    # How long the job in flight has been suspended, in seconds.
    # Inputs: none.
    # Output: the seconds, or None when nothing is suspended.
    # The runner uses this both to hold the job and to decide it has been held
    # long enough that the attempt should go back to the coordinator (#57 R7).
    def suspended_for(self) -> float | None:

        with self._lock:
            if self._suspended_since is None:
                return None
            return time.time() - self._suspended_since

    def operator_action(self) -> str:
        with self._lock:
            return self._operator_action

    def set_screen_mode(self, mode: str) -> None:
        if mode not in {"off", "window", "fullscreen"}:
            raise ValueError(f"unknown screen mode: {mode}")
        with self._lock:
            self._screen_mode = mode
            self._screen_asked += 1
            tell = self._on_screen_change

        # Outside the lock: whoever is told may read this object.
        if tell is not None:
            tell()

    # on_screen_change()
    # Names the function to call each time a screen mode is chosen.
    # Inputs: a function taking nothing. Output: none.
    def on_screen_change(self, tell: Any) -> None:

        with self._lock:
            self._on_screen_change = tell

    # screen_asked()
    # How many times a screen mode has been chosen since the worker started.
    # Inputs: none. Output: the count.
    def screen_asked(self) -> int:

        with self._lock:
            return self._screen_asked

    def screen_mode(self) -> str:
        with self._lock:
            return self._screen_mode

    # set_update()
    # Records where an update has got to.
    # Inputs: "preparing", "waiting" for jobs to finish or "switching", and the version;
    #   None when there is no update any more.
    # Output: none.
    def set_update(self, state: str | None, version: str | None) -> None:

        with self._lock:
            self._update = {"state": state, "version": str(version)} if state else None

    # note_error()
    # Records something that went wrong, for the operator to see.
    # Inputs: the message.
    # Output: none.
    # Use this for a coordinator failure the loop recovered from. A worker that
    # has been backing off for an hour must not look like an idle one.
    def note_error(self, message: str) -> None:

        with self._lock:
            self._last_error = message
            self._last_error_at = time.time()
        LOG.error("%s", message)

    # note()
    # Records something the operator should see that is not a fault.
    # Inputs: the message, and True for a job's warning, which the log marks as one.
    # Output: none.
    # Use this for instructions obeyed -- a cancel, a pause -- so they are
    # visible without reading as breakage.
    def note(self, message: str, warning: bool = False) -> None:

        with self._lock:
            self._last_notice = message
            self._last_notice_at = time.time()
        (LOG.warning if warning else LOG.info)("%s", message)

    # describe()
    # Returns what is actually true about this worker.
    # Inputs: none.
    # Output: JSON-safe mapping for /status.
    # Use this from the status route. Nothing in it is a literal: identity comes
    # from enrolment, slots and hardware from discovery, jobs from the runner,
    # and the version from the installed package (R12).
    def describe(self) -> dict[str, Any]:

        with self._lock:

            # State is derived rather than stored, so it cannot disagree with
            # the job list beside it.
            if self._jobs:
                status = "working"
            elif self._paused or self._held_because is not None:
                status = "paused"
            else:
                status = "idle"

            return {
                "worker_id": self._worker_id,
                "local_id": self._local_id,
                "enrolled": self._worker_id is not None,
                "status": status,
                "paused": self._paused or self._held_because is not None,
                "pause_reason": self._pause_reason or self._held_because,
                # When the owner lets it work, and why that is not now.
                "schedule": {**self._schedule, "waiting": self._held_because},
                "operator_action": self._operator_action,
                "screen_mode": self._screen_mode,
                "version": worker_version(),
                "update": self._update,
                "uptime_s": round(time.time() - self._started_at, 1),
                # `total` is the ceiling this machine will ever grow to;
                # `permitted` is what it has decided it can actually run at
                # real time, which is the number that means anything. Free is
                # computed from `permitted`, because reporting `total - busy`
                # advertised three free slots on a machine that had worked out
                # it had none -- two true numbers, only one of them useful.
                "tracks_total": (
                    self._tracks_finished
                    + sum(int((job.get("progress") or {}).get("tracks") or 0)
                          for job in self._jobs)
                ),
                "slots": {
                    "total": self._slot_count,
                    "permitted": self._permitted_slots or self._slot_count,
                    "busy": len(self._jobs),
                    "free": max(0, (self._permitted_slots or self._slot_count) - len(self._jobs)),
                },
                "active_jobs": self._jobs,
                "capabilities": self._capabilities,
                "last_error": self._last_error,
                "last_error_at": self._last_error_at,
                "last_notice": self._last_notice,
                "last_notice_at": self._last_notice_at,
            }


# The process-wide worker state.
# A module-level singleton because the FastAPI app and the runner are two parts
# of one process and both need the same object; passing it through FastAPI's
# dependency graph would buy nothing here.
WORKER_STATE = WorkerState()
