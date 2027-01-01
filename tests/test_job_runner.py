# test_job_runner.py
# Created: 2026-09-09
# Author: Isaac Travers
#
# Tests for the job runner in the MARP Inference Worker.
# These run the real loop against a fake coordinator: a real child process, real
# event lines over a real pipe, real heartbeats, real cancellation, real terminal
# reports. The engine is the mock one, so no GPU and no model file are needed.
#
# This is the tier that can observe the runner. The doctrine matters here: a unit
# test on the context class can prove that should_stop() reads a file, but only
# this tier can prove that a heartbeat answering `cancel` actually stops a job
# that is running -- the mechanism and the wiring are different things, and this
# repository has had defects reported twice because the first fix was verified at
# a tier that could not see the bug.
#
# What is still NOT covered here, and cannot be: real YOLO inference, real
# ByteTrack over real frames, GPU device selection, and a real Jellyfin stream.
# Those need a GPU and are listed as uncovered in .marp/verification.md.

# json reads back the in-flight record the runner writes.
import json

import pytest

# time waits for the child, with a deadline rather than a fixed sleep.
import time

# Path types the state directory.
from pathlib import Path

# Any types the fake coordinator's payloads.
from typing import Any, get_args

from marp_inference_worker.jobs.coordinator_client import CoordinatorError, coordinator_event
from marp_inference_worker.jobs.runner import JobRunner
from marp_inference_worker.jobs.worker_state import WorkerState


# How long a test will wait for a child process to reach a state.
# Generous, because launching a Python interpreter on Windows is not fast.
_DEADLINE_S = 60.0


# FakeCoordinator
# Stands in for MARP's coordinator routes.
# Records every call so a test can assert what the worker actually sent, and
# lets a test script the heartbeat answers -- which is how cancel, pause and
# abandon reach a worker (R5).
class FakeCoordinator:

    # __init__()
    # Builds a coordinator that offers a fixed list of jobs.
    # Inputs: the attempt envelopes to offer, in order.
    # Output: initialized FakeCoordinator.
    def __init__(self, offers: list[dict[str, Any]] | None = None) -> None:

        # Offered one per poll, then nothing.
        self._offers = list(offers or [])

        # Everything the worker sent, for assertions.
        self.enrolments: list[dict[str, Any]] = []
        self.polls: list[dict[str, Any]] = []
        self.heartbeats: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.artifact_checks: list[dict[str, Any]] = []
        self.uploads: list[Any] = []
        self.results: list[dict[str, Any]] = []

        # What each heartbeat should answer. A callable receives the heartbeat
        # count and returns an action, so a test can cancel on the third one.
        self.heartbeat_action = "continue"

        # Whether check_artifact claims to already hold the artifact.
        self.already_have_artifact = True

    # enrol()
    # Records the enrolment and assigns a worker id.
    def enrol(
        self,
        local_id: str,
        capabilities: dict[str, Any],
        name: str,
        slot_count: int,
        worker_version: str | None = None,
    ) -> dict[str, Any]:

        # Signature mirrors CoordinatorClient.enrol deliberately. It used to
        # take only (local_id, capabilities) and every test passed, while the
        # real coordinator answered 400 because `name` is required -- a fake
        # that has drifted from the contract tests nothing about it. Keyword
        # names matter here: the runner calls them by keyword.
        self.enrolments.append({
            "local_id": local_id,
            "capabilities": capabilities,
            "name": name,
            "slot_count": slot_count,
            "worker_version": worker_version,
        })
        # A number, as MARP issues them. A symbolic id here would let the runner
        # tests pass against something the real client refuses to put on the
        # wire, which is the same class of drift as the missing `name` was.
        return {"worker_id": 65}

    def resolve_artifact_url(self, locator: str) -> tuple[str, dict[str, str] | None]:
        return locator, None

    # poll()
    # Hands out the next offer, or None once they are exhausted.
    def poll(self, worker_id: str, free_slot_indexes: list[int], capabilities=None, wait_seconds: int = 0):

        self.polls.append({
            "worker_id": worker_id,
            "free_slot_indexes": free_slot_indexes,
            "capabilities": capabilities,
            "wait_seconds": wait_seconds,
        })
        if self._offers:
            return self._offers.pop(0)
        return None

    # heartbeat()
    # Records the heartbeat and returns the scripted action.
    #
    # `telemetry` is recorded as well as accepted. A fake that merely swallowed
    # the argument would let the runner stop sending the GPU reading without a
    # single test noticing, and that reading is the whole reason the field
    # exists -- it is the only observation of a machine taken while it works.
    def heartbeat(
        self, attempt_id, worker_id, lease_epoch, progress, state="running", telemetry=None
    ) -> dict[str, Any]:

        self.heartbeats.append(
            {
                "attempt_id": attempt_id,
                "worker_id": worker_id,
                "lease_epoch": lease_epoch,
                "progress": progress,
                "state": state,
                "telemetry": telemetry,
            }
        )

        # Callable actions let a test change its answer over time.
        action = self.heartbeat_action
        if callable(action):
            action = action(len(self.heartbeats))
        return {"action": action}

    # post_events()
    # Records a batch of log and metric events, in the coordinator's shape.
    #
    # Shaped through the real client's own translator rather than recorded raw.
    # The child writes its fields at the top level and calls a metric batch
    # `metrics`; the coordinator reads a `payload` object and accepts only
    # `metric` or `log`. A fake that recorded the raw event would let a test
    # assert a shape the coordinator never sees.
    def post_events(self, attempt_id, worker_id, lease_epoch, events) -> None:

        for event in events:
            shaped = coordinator_event(event)

            # None means the coordinator could not have keyed it, so it would
            # not have been sent at all.
            if shaped is None:
                continue

            self.events.append({"attempt_id": attempt_id, **shaped})

    # check_artifact()
    # Answers whether the artifact is already held.
    def check_artifact(self, worker_id, sha256, size_bytes):

        self.artifact_checks.append({
            "worker_id": worker_id,
            "sha256": sha256,
            "size_bytes": size_bytes,
        })
        if self.already_have_artifact:
            return {"already_have": True}

        # A plain path, which is what the coordinator actually answers with.
        return {
            "already_have": False,
            "upload_url": f"/api/v2/gpu/artifacts/upload/{sha256}",
        }

    # upload_artifact()
    # Records that an upload happened.
    def upload_artifact(self, upload_url, path, attempt_id=None) -> None:

        self.uploads.append({
            "url": upload_url,
            "attempt_id": attempt_id,
            "path": str(path),
            "bytes": path.stat().st_size,
            # Kept, because the real coordinator keeps them and because the
            # worker deletes its own copy once the result is accepted (#65).
            # A test asserting on the worker's leftover was asserting on
            # something MARP never sees.
            "content": path.read_bytes(),
        })

    # report_result()
    # Records the terminal report.
    def report_result(
        self,
        attempt_id,
        worker_id,
        lease_epoch,
        outcome,
        artifacts=None,
        failure_reason=None,
        completed_through_frame=None,
    ) -> dict[str, Any]:

        self.results.append(
            {
                "attempt_id": attempt_id,
                "worker_id": worker_id,
                "lease_epoch": lease_epoch,
                "outcome": outcome,
                "artifacts": list(artifacts or []),
                "failure_reason": failure_reason,
                "completed_through_frame": completed_through_frame,
            }
        )
        return {"accepted": True, "idempotent": False}

    # terminal_detail()
    # Returns the terminal payload one attempt reported, out of the events.
    # Inputs: the attempt id.
    # Output: the engine's terminal payload, or None if it never arrived.
    # Use this rather than looking on the result: the result route records an
    # outcome, a reason and artifact hashes and nothing else, so the engine's
    # own summary travels as an event.
    def terminal_detail(self, attempt_id) -> dict[str, Any] | None:

        for event in reversed(self.events):
            if event["attempt_id"] == attempt_id and "terminal" in (event.get("payload") or {}):
                return event["payload"]["terminal"]
        return None

    # close()
    # Present so the runner can shut the client down.
    def close(self) -> None:
        pass


# _fake_model_file()
# Writes a stand-in model artifact and returns its path and real sha256.
# Inputs: the directory to write into and unique contents.
# Output: the path and its lower-case hex sha256.
#
# A real file with a real hash, not a placeholder. The runner fetches and
# verifies every job's model before launching anything (R13), so a job spec
# carrying a hash that does not match its bytes is correctly refused -- which
# means a test that wants a job to run has to supply a matching pair.
def _fake_model_file(
    directory: Path,
    contents: bytes = b"stand-in model bytes",
    name: str = "test-model.pt",
):

    import hashlib

    # A distinct filename per job, deliberately. An earlier version of this
    # helper reused one path, so building three offers up front left the file
    # holding the third job's bytes -- and the runner then refused the first two
    # on a hash mismatch, correctly. The check was right and the fixture was
    # wrong, which is worth remembering before relaxing anything here.
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / name
    model_path.write_bytes(contents)
    return model_path, hashlib.sha256(contents).hexdigest()


# _mock_job()
# Builds an attempt envelope for the mock engine.
# Inputs: attempt id, the model file and its hash, the frame count, and an
# optional per-frame delay.
# Output: the offer mapping a coordinator would return from /poll.
# Use a delay when the test needs the job still running so it can be cancelled.
def _mock_job(
    attempt_id: str,
    model_path: Path,
    model_sha256: str,
    frames: int = 5,
    frame_delay_s: float = 0.0,
    start_frame: int = 1000,
) -> dict[str, Any]:

    return {
        "attempt_id": attempt_id,
        "worker_id": "worker-for-test",
        "lease_epoch": 3,
        "spec": {
            "engine": "mock",
            # A local path rather than an http url: the fetch path is a copy,
            # so the test needs no network, and the hash is still verified.
            "model": {
                "name": f"test-model-{attempt_id}",
                "sha256": model_sha256,
                "url": str(model_path),
            },
            # The coordinator resolved the video, so the spec carries the url
            # outright (A8). The mock engine never opens it.
            "video": {
                "url": "file:///not-opened-by-the-mock-engine.mp4",
                "source_name": "20240727_185645 Fwd.mp4",
                "jellyfin_item_id": "item-1",
            },
            # A range is always present, even for a whole video (R9), and it is
            # half-open: this job owns start_frame up to but NOT end_frame.
            "range": {"start_frame": start_frame, "end_frame": start_frame + frames},
            "params": {"frame_delay_s": frame_delay_s},
            "reduction": {"name": "v3_dirpad", "version": "1"},
        },
    }


# _job_for()
# Builds a mock job with a fresh model file under the test's own directory.
# Inputs: the pytest temporary directory, attempt id, frames and delay.
# Output: the offer mapping.
# Use this in tests that do not care about the model, which is most of them.
def _job_for(
    tmp_path: Path,
    attempt_id: str,
    frames: int = 5,
    frame_delay_s: float = 0.0,
    start_frame: int = 1000,
    console_bar: bool = False,
) -> dict[str, Any]:

    # Contents keyed by attempt id, so each job gets its own cache entry and
    # tests cannot pass by reusing a previous run's cached artifact.
    model_path, model_sha256 = _fake_model_file(
        tmp_path / "models",
        contents=f"model for {attempt_id}".encode(),
        name=f"{attempt_id}.pt",
    )
    job = _mock_job(
        attempt_id, model_path, model_sha256, frames, frame_delay_s, start_frame
    )
    if console_bar:
        job["spec"]["params"]["console_bar"] = True
    return job


# _runner()
# Builds a runner against a fake coordinator.
# Inputs: the fake coordinator, the temporary state directory, and slot count.
# Output: the runner and its worker state.
def _runner(
    coordinator: FakeCoordinator,
    tmp_path: Path,
    slots: int = 1,
    screen_mode: str = "off",
):

    state = WorkerState()
    runner = JobRunner(
        client=coordinator,
        state_dir=tmp_path / "state",
        worker_state=state,
        slot_count=slots,
        screen_mode=screen_mode,
    )
    return runner, state


# _wait_until()
# Waits for a condition, servicing the runner while it waits.
# Inputs: the runner, the predicate, and a deadline.
# Output: True when the condition became true.
# Use this rather than a fixed sleep: a fixed sleep either flakes on a slow
# machine or wastes time on a fast one.
def _wait_until(runner: JobRunner, predicate, deadline_s: float = _DEADLINE_S) -> bool:

    started = time.monotonic()
    while time.monotonic() - started < deadline_s:
        runner._service_running_jobs()
        if predicate():
            return True
        time.sleep(0.05)
    return False


# test_worker_enrols_with_its_real_discovered_hardware()
# Verifies enrolment.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Proves R2 and R3. The worker is configured by a token alone -- nothing about
# its hardware is passed in -- and what it reports is read off the machine.
def test_worker_enrols_with_its_real_discovered_hardware(tmp_path: Path) -> None:

    coordinator = FakeCoordinator()
    runner, state = _runner(coordinator, tmp_path)

    runner.ensure_enrolled()

    # Exactly one enrolment, carrying discovered capabilities.
    assert len(coordinator.enrolments) == 1
    capabilities = coordinator.enrolments[0]["capabilities"]

    # Slot count, CUDA devices, engines and reductions are all discovered.
    assert capabilities["slots"] == 1
    assert "cuda_device_count" in capabilities
    assert {"name": "v3_dirpad", "version": "1"} in capabilities["reductions"]
    assert any(entry["engine"] == "marp_tracking" for entry in capabilities["engines"])

    # The real hardware snapshot is included, not a description of it.
    assert "cpu" in capabilities["resources"]
    assert "memory" in capabilities["resources"]

    # The assigned id is recorded in the worker's state.
    assert state.describe()["enrolled"] is True


# test_identity_survives_a_restart(tmp_path)
# Verifies that a restarted worker is the same worker.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Proves R3's persistence clause. A worker that re-enrolled on every restart
# would appear in MARP as a new machine each time the service bounced.
def test_identity_survives_a_restart(tmp_path: Path) -> None:

    first = FakeCoordinator()
    runner_one, _ = _runner(first, tmp_path)
    runner_one.ensure_enrolled()
    first_identity = runner_one.identity.local_id
    first_worker_id = runner_one.identity.worker_id

    # A second runner over the same state directory is a restarted worker.
    second = FakeCoordinator()
    runner_two, _ = _runner(second, tmp_path)
    runner_two.ensure_enrolled()

    # Same identity, and it did not enrol again.
    assert runner_two.identity.local_id == first_identity
    assert runner_two.identity.worker_id == first_worker_id
    assert second.enrolments == []


# test_re_enrolment_keeps_the_local_id(tmp_path)
# Verifies re-enrolment when the coordinator has lost the worker's record.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
# Proves R3's second clause. The machine-local id is stable, so MARP can
# recognize the same machine coming back rather than accumulating duplicates.
def test_re_enrolment_keeps_the_local_id(tmp_path: Path) -> None:

    coordinator = FakeCoordinator()
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()
    local_id = runner.identity.local_id

    # Forced, as it would be when a call is answered "unknown worker".
    runner.ensure_enrolled(force=True)

    assert len(coordinator.enrolments) == 2
    assert coordinator.enrolments[0]["local_id"] == local_id
    assert coordinator.enrolments[1]["local_id"] == local_id


# test_job_runs_in_a_child_process_and_reports_success(tmp_path)
# Verifies the whole happy path.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Proves R4, R6, R7 and R11 together, at the only tier that can see them: a real
# child process runs the engine through run(ctx, spec), its progress arrives over
# the pipe, its results file is handed over by hash, and the outcome is reported.
def test_job_runs_in_a_child_process_and_reports_success(tmp_path: Path) -> None:

    coordinator = FakeCoordinator(offers=[_job_for(tmp_path, "attempt-happy", frames=5)])
    runner, state = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()

    # Take the job.
    assert runner._poll_once() is True

    # It is pinned to a slot, and /status can see it.
    assert len(state.describe()["active_jobs"]) == 1
    assert state.describe()["active_jobs"][0]["slot_index"] == 0

    # Wait for it to finish, servicing heartbeats as a real loop would.
    assert _wait_until(runner, lambda: len(coordinator.results) == 1), "job never reported"

    # It succeeded.
    result = coordinator.results[0]
    assert result["outcome"] == "succeeded"
    assert result["attempt_id"] == "attempt-happy"

    # The lease fields went with the report, all three of them.
    assert result["worker_id"] == "worker-for-test"
    assert result["lease_epoch"] == 3

    # The engine processed the whole range. Read off the event stream, which is
    # where the engine's summary travels -- the result route records only an
    # outcome, a reason and artifact hashes.
    summary = coordinator.terminal_detail("attempt-happy")["summary"]
    assert summary["frames_expected"] == 5
    assert summary["frames_processed"] == 5
    assert summary["stopped_early"] is False

    # The result names the artifact by hash, which is what ties the job to its
    # bytes; per-frame detections are nowhere on the call.
    assert result["artifacts"] == [{"sha256": summary["results"]["sha256"], "role": "observations"}]

    # The results file was offered by hash, and no detections travelled inline.
    assert len(coordinator.artifact_checks) == 1
    check = coordinator.artifact_checks[0]
    assert check["worker_id"] == "worker-for-test"
    assert len(check["sha256"]) == 64
    assert check["size_bytes"] > 0
    assert "detections" not in str(result)

    # The slot is free again.
    assert state.describe()["active_jobs"] == []
    assert runner.free_slots() == 1


# test_artifact_is_uploaded_only_when_the_coordinator_asks(tmp_path)
# Verifies the two-step artifact hand-off.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Proves R11's point. The hash is offered first; the bytes move only if the
# coordinator does not already have them. A worker that always uploaded would
# resend the same results file for every retried attempt.
def test_artifact_is_uploaded_only_when_the_coordinator_asks(tmp_path: Path) -> None:

    coordinator = FakeCoordinator(offers=[_job_for(tmp_path, "attempt-upload", frames=3)])
    coordinator.already_have_artifact = False

    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()
    runner._poll_once()
    assert _wait_until(runner, lambda: len(coordinator.results) == 1)

    # Checked, then uploaded, because the coordinator said it did not have it.
    assert len(coordinator.artifact_checks) == 1
    assert len(coordinator.uploads) == 1
    assert coordinator.uploads[0]["bytes"] > 0

    # It went to the path the check answered with, quoting the attempt.
    assert coordinator.uploads[0]["url"].endswith(coordinator.artifact_checks[0]["sha256"])
    assert coordinator.uploads[0]["attempt_id"] == "attempt-upload"

    # And the report names it, so the coordinator can record it against the job.
    assert coordinator.results[0]["artifacts"] == [
        {"sha256": coordinator.artifact_checks[0]["sha256"], "role": "observations"}
    ]
    detail = coordinator.terminal_detail("attempt-upload")
    assert detail["artifacts"]["observations"]["upload"] == "sent"


# test_artifact_is_not_uploaded_when_already_held(tmp_path)
# Verifies the other branch of the hand-off.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
# Proves the saving is real: nothing is sent when the coordinator says it has it.
def test_artifact_is_not_uploaded_when_already_held(tmp_path: Path) -> None:

    coordinator = FakeCoordinator(offers=[_job_for(tmp_path, "attempt-cached", frames=3)])
    coordinator.already_have_artifact = True

    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()
    runner._poll_once()
    assert _wait_until(runner, lambda: len(coordinator.results) == 1)

    assert coordinator.uploads == []
    detail = coordinator.terminal_detail("attempt-cached")
    assert detail["artifacts"]["observations"]["upload"] == "not_needed"

    # Named on the result even though nothing was sent: the coordinator already
    # holds the bytes, so the job can still point at them.
    assert coordinator.results[0]["artifacts"] == [
        {"sha256": coordinator.artifact_checks[0]["sha256"], "role": "observations"}
    ]


# test_cancel_in_a_heartbeat_stops_a_running_job(tmp_path)
# Verifies cancellation of a job that is actually running.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Proves R5, and this is the test the doctrine is about. A unit test can show
# that should_stop() reads a file; only this one shows that a heartbeat
# answering `cancel` reaches a live child process, stops it, and has it report
# itself cancelled with the work it had already done.
#
# The job is paced so it is genuinely mid-run when the cancel lands -- a job
# that had already finished would pass this test while cancelling nothing.
def test_cancel_in_a_heartbeat_stops_a_running_job(tmp_path: Path) -> None:

    # 2000 frames at 5ms each: about ten seconds of work, far longer than the
    # test needs, so the cancel certainly arrives mid-run.
    coordinator = FakeCoordinator(
        offers=[_job_for(tmp_path, "attempt-cancel", frames=2000, frame_delay_s=0.005)]
    )

    # Answer `continue` for the first heartbeat, then `cancel`.
    coordinator.heartbeat_action = lambda count: "continue" if count < 2 else "cancel"

    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()
    runner._poll_once()

    # The job is running before anything is cancelled.
    job = runner._jobs_by_slot[0]
    assert job.is_running()

    # Service until it reports. The runner sends heartbeats, gets `cancel`, and
    # creates the stop file the child is checking.
    assert _wait_until(runner, lambda: len(coordinator.results) == 1), "cancelled job never reported"

    result = coordinator.results[0]

    # Reported as cancelled, not failed and not succeeded.
    assert result["outcome"] == "cancelled"

    # The engine noticed and unwound rather than being killed.
    summary = coordinator.terminal_detail("attempt-cancel")["summary"]
    assert summary["stopped_early"] is True

    # It stopped part way: some work done, but not all of it. This is the
    # assertion that makes the test about cancellation rather than about
    # completion -- 2000 of 2000 frames would mean nothing was cancelled.
    assert 0 < summary["frames_processed"] < 2000

    # And the partial work was still handed over rather than thrown away.
    assert len(coordinator.artifact_checks) == 1
    assert summary["results"]["line_count"] == summary["frames_processed"]


# test_abandon_in_a_heartbeat_also_stops_the_job(tmp_path)
# Verifies the second stop action.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
# Proves R5 for `abandon`, which is what a lease-epoch mismatch is answered
# with -- a worker that ignored it would keep running work it no longer owns.
def test_abandon_in_a_heartbeat_also_stops_the_job(tmp_path: Path) -> None:

    coordinator = FakeCoordinator(
        offers=[_job_for(tmp_path, "attempt-abandon", frames=2000, frame_delay_s=0.005)]
    )
    coordinator.heartbeat_action = "abandon"

    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()
    runner._poll_once()
    assert _wait_until(runner, lambda: len(coordinator.results) == 1)

    assert coordinator.results[0]["outcome"] == "cancelled"
    assert coordinator.terminal_detail("attempt-abandon")["summary"]["frames_processed"] < 2000


# test_pause_in_a_heartbeat_leaves_the_running_job_alone(tmp_path)
# Verifies that pause is not a stop.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Proves A5's settled answer. Pause stops the worker taking NEW work; a job
# already running finishes. Conflating the two would mean an operator freeing
# their GPU silently discarded an hour of somebody's inference.
def test_pause_in_a_heartbeat_leaves_the_running_job_alone(tmp_path: Path) -> None:

    coordinator = FakeCoordinator(offers=[_job_for(tmp_path, "attempt-pause", frames=10)])
    coordinator.heartbeat_action = "pause"

    runner, state = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()
    runner._poll_once()

    assert _wait_until(runner, lambda: len(coordinator.results) == 1)

    # The job ran to completion despite the pause.
    assert coordinator.results[0]["outcome"] == "succeeded"
    assert coordinator.terminal_detail("attempt-pause")["summary"]["frames_processed"] == 10

    # And the worker is now paused, so it will not be offered more.
    assert state.is_paused() is True
    assert runner.free_slots() == 0


# test_paused_worker_reports_no_free_slots(tmp_path)
# Verifies how pause reaches the coordinator.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
# Proves R1's operator half joins up with R4: a paused worker asks for nothing,
# which needs no separate coordinator concept.
def test_paused_worker_reports_no_free_slots(tmp_path: Path) -> None:

    coordinator = FakeCoordinator()
    runner, state = _runner(coordinator, tmp_path, slots=2)

    assert runner.free_slots() == 2

    state.set_paused(True, reason="operator needs the GPU")
    assert runner.free_slots() == 0

    state.set_paused(False)
    assert runner.free_slots() == 2


def test_watch_display_is_decidable_by_either_side(tmp_path: Path) -> None:
    # Both middle cases used to assert None, because the old gate needed the
    # machine AND the job to agree. Either one is now enough: a volunteer in a
    # display mode is running a screen saver and did not ask per job, and a job
    # that asks is honoured on a machine that set no mode. Only the first case
    # -- nobody asking -- draws nothing. Fullscreen stays the volunteer's own
    # choice, so a job asking on an `off` machine gets a window, not the screen.
    cases = [
        ("off", False, None),
        ("off", True, "window"),
        ("fullscreen", False, "fullscreen"),
        ("fullscreen", True, "fullscreen"),
    ]

    for index, (screen_mode, requested, expected) in enumerate(cases):
        offer = _job_for(
            tmp_path,
            f"attempt-watch-gate-{index}",
            frames=100,
            frame_delay_s=0.1,
        )
        offer["spec"]["params"]["watch"] = requested
        coordinator = FakeCoordinator(offers=[offer])
        runner, _state = _runner(coordinator, tmp_path / f"case-{index}", screen_mode=screen_mode)
        runner.ensure_enrolled()

        assert runner._poll_once() is True
        job = runner._jobs_by_slot[0]
        assert job.spec["params"].get("_watch_screen_mode") == expected

        job.kill(grace_s=1)
        runner._service_running_jobs()


# test_unknown_heartbeat_action_is_treated_as_continue(tmp_path)
# Verifies forward compatibility.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
# Proves a deliberate choice: an older worker against a newer coordinator keeps
# working rather than stopping every job on an action it does not recognize.
def test_unknown_heartbeat_action_is_treated_as_continue(tmp_path: Path) -> None:

    coordinator = FakeCoordinator(offers=[_job_for(tmp_path, "attempt-future", frames=5)])
    coordinator.heartbeat_action = "throttle_to_half_speed"

    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()
    runner._poll_once()
    assert _wait_until(runner, lambda: len(coordinator.results) == 1)

    assert coordinator.results[0]["outcome"] == "succeeded"


# test_job_that_cannot_run_is_refused_before_it_starts(tmp_path)
# Verifies immediate refusal.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Proves R14. A job naming an engine this worker does not have is reported
# failed with the reason, and the child process still exits cleanly rather than
# the runner losing track of it.
def test_job_that_cannot_run_is_refused_before_it_starts(tmp_path: Path) -> None:

    offer = _job_for(tmp_path, "attempt-no-engine", frames=5)
    offer["spec"]["engine"] = "an_engine_this_worker_does_not_have"

    coordinator = FakeCoordinator(offers=[offer])
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()
    runner._poll_once()

    assert _wait_until(runner, lambda: len(coordinator.results) == 1)

    result = coordinator.results[0]
    assert result["outcome"] == "failed"

    # And it says why, by name, rather than reporting an opaque failure. On the
    # result itself, because `failure_reason` is the only part of a failure the
    # coordinator keeps on the attempt row.
    assert "an_engine_this_worker_does_not_have" in result["failure_reason"]


# test_malformed_spec_is_rejected_without_launching_anything(tmp_path)
# Verifies validation of the coordinator's offer.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Proves the boundary check in R9. An inverted range is refused at the schema,
# before a child process exists for it -- rather than after a job has seeked to
# a frame past its own end and read nothing.
def test_malformed_spec_is_rejected_without_launching_anything(tmp_path: Path) -> None:

    offer = _job_for(tmp_path, "attempt-bad-range", frames=5)
    offer["spec"]["range"] = {"start_frame": 5000, "end_frame": 1000}

    coordinator = FakeCoordinator(offers=[offer])
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()

    # Nothing was taken.
    assert runner._poll_once() is False
    assert runner._jobs_by_slot == {}

    # And the coordinator was told, rather than being left to time the lease out.
    assert len(coordinator.results) == 1
    assert coordinator.results[0]["outcome"] == "failed"
    assert coordinator.results[0]["failure_reason"].startswith("invalid_spec")


# test_a_job_in_flight_at_restart_is_reported_lost(tmp_path)
# Verifies restart survival.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Proves R15. The worker writes an in-flight record before launching a job and
# clears it when the job finishes, so a record still present at start means the
# worker died mid-job. It is reported `lost` so MARP can re-queue it -- silent
# forgetting is the alternative and it is worse: the job sits leased until the
# lease expires and nobody knows why nothing happened.
def test_a_job_in_flight_at_restart_is_reported_lost(tmp_path: Path) -> None:

    import json

    # Stand in for what the previous run left behind when it was killed.
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "in-flight.json").write_text(
        json.dumps(
            {
                "attempts": [
                    {
                        "attempt_id": "attempt-was-running",
                        "worker_id": "worker-for-test",
                        "lease_epoch": 9,
                        "slot_index": 0,
                        "progress": {"done": 431, "total": 1800, "unit": "frames"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    coordinator = FakeCoordinator()
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()

    runner.report_lost_job()

    # Reported lost, with the lease it was running under and how far it got.
    assert len(coordinator.results) == 1
    report = coordinator.results[0]
    # `failed`, not `lost`: the coordinator's outcome vocabulary is succeeded,
    # failed and cancelled, and `lost` was answered 400 -- so the job stayed
    # leased to a dead machine until its lease timed out. Reported as a failure
    # with the loss named, which is what returns it to the queue (R15).
    assert report["outcome"] == "failed"
    assert "Lost" in report["failure_reason"]
    assert report["attempt_id"] == "attempt-was-running"
    assert report["lease_epoch"] == 9
    assert "'done': 431" in report["failure_reason"]

    # The record is cleared, so the same job is not reported lost forever.
    assert not (state_dir / "in-flight.json").is_file()

    # And the worker goes on to take work.
    assert runner._poll_once() is False
    assert len(coordinator.polls) == 1


# test_in_flight_record_is_written_and_cleared_around_a_job(tmp_path)
# Verifies the record's lifecycle.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
# Proves the other half of R15: a clean run leaves nothing behind, so the next
# start does not report a job lost that actually completed.
def test_in_flight_record_is_written_and_cleared_around_a_job(tmp_path: Path) -> None:

    coordinator = FakeCoordinator(offers=[_job_for(tmp_path, "attempt-lifecycle", frames=200, frame_delay_s=0.002)])
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()

    inflight = tmp_path / "state" / "in-flight.json"
    assert not inflight.is_file()

    runner._poll_once()

    # Written before the child was launched.
    assert inflight.is_file()

    assert _wait_until(runner, lambda: len(coordinator.results) == 1)

    # Cleared once it finished.
    assert not inflight.is_file()


# test_progress_reaches_the_coordinator_and_advances(tmp_path)
# Verifies that heartbeats carry real progress.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Proves R4's heartbeat clause and one of the acceptance criteria: progress that
# advances. A worker reporting a constant zero would satisfy every other test
# here, so this asserts movement rather than presence.
def test_progress_reaches_the_coordinator_and_advances(tmp_path: Path) -> None:

    coordinator = FakeCoordinator(
        offers=[_job_for(tmp_path, "attempt-progress", frames=600, frame_delay_s=0.005)]
    )
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()
    runner._poll_once()

    # Wait until progress is actually non-zero. The first heartbeats read zero
    # legitimately -- launching a Python interpreter on Windows takes about a
    # second and the loop heartbeats far faster than that -- so comparing the
    # earliest two would be asserting startup latency, not progress.
    assert _wait_until(
        runner,
        lambda: any(beat["progress"]["done"] > 0 for beat in coordinator.heartbeats),
    ), "progress never became non-zero"

    first_nonzero = next(
        index
        for index, beat in enumerate(coordinator.heartbeats)
        if beat["progress"]["done"] > 0
    )
    baseline = coordinator.heartbeats[first_nonzero]["progress"]["done"]

    # Then wait for it to move past that point.
    assert _wait_until(
        runner,
        lambda: any(
            beat["progress"]["done"] > baseline
            for beat in coordinator.heartbeats[first_nonzero:]
        )
        or len(coordinator.results) == 1,
    ), "progress never advanced"

    dones = [beat["progress"]["done"] for beat in coordinator.heartbeats]

    # It moved. Strictly greater, so a stuck counter fails.
    assert max(dones) > baseline or len(coordinator.results) == 1

    # And each heartbeat says which slot the job is on and how long it has run.
    assert coordinator.heartbeats[0]["progress"]["slot_index"] == 0
    assert coordinator.heartbeats[0]["progress"]["elapsed_s"] >= 0
    assert all(beat["progress"]["total"] == 600 for beat in coordinator.heartbeats)
    assert all(beat["progress"]["phase"] for beat in coordinator.heartbeats)

    # Clean up the still-running job so it does not outlive the test.
    runner._jobs_by_slot[0].request_stop()
    _wait_until(runner, lambda: len(coordinator.results) == 1)


# test_engine_logs_reach_the_coordinator_as_events(tmp_path)
# Verifies the event channel.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
# Proves that ctx.log() from inside a child process ends up at the coordinator,
# batched and keyed by seq -- the path a real job's narrative takes.
def test_engine_logs_reach_the_coordinator_as_events(tmp_path: Path) -> None:

    # Long enough to cross the engine's metric cadence more than once, so the
    # rate below is measured rather than guessed at.
    coordinator = FakeCoordinator(offers=[_job_for(tmp_path, "attempt-events", frames=90)])
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()
    runner._poll_once()
    assert _wait_until(runner, lambda: len(coordinator.results) == 1)

    # The mock engine logs the range it was given; that line must have arrived.
    # Under `payload`, which is where the coordinator reads an event's contents
    # -- the child writes its fields at the top level and they were being sent
    # there, so every log line arrived with a null payload and no message.
    logs = [event for event in coordinator.events if event.get("kind") == "log"]
    assert any("1000..1090" in (event["payload"].get("message") or "") for event in logs)

    # The metric batch arrived as `metric`, the kind the coordinator accepts.
    # The child calls it `metrics`, which was refused -- and one refused event
    # fails the whole batch, so a single metric lost every log line with it.
    metrics = [event for event in coordinator.events if event.get("kind") == "metric"]
    assert metrics, "the engine's metrics never reached the coordinator"
    assert metrics[0]["payload"]["phase"] == "mock"

    # And there is one metric per interval, not one per frame. Each is a durable
    # row: per-frame emission put 38,000 rows in the coordinator's event table
    # for 46,000 frames of mock work, which is not a rate a real video can
    # afford. 90 frames at one per 30, plus the first, is four.
    assert len(metrics) == 4, [event["payload"] for event in metrics]

    # Every event carries a seq, so a resent batch can be deduplicated, and an
    # `at` the coordinator can put in a timestamp column rather than a float.
    assert all("seq" in event for event in coordinator.events)
    assert all(isinstance(event["at"], str) for event in coordinator.events)


# test_metrics_survive_a_progress_bar_on_stdout(tmp_path)
# Verifies that console output from a library cannot swallow the job's events.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# MARP_API#277 / #295. Ultralytics draws its training bar on stdout, redrawn
# with a carriage return and no newline, and stdout was the event channel. Each
# event written mid-epoch landed on the end of a bar line, failed to parse, and
# was dropped as stray output: job 21956 wrote about 66,000 per-batch samples
# and the coordinator received 101, the ones that happened to follow a newline.
def test_metrics_survive_a_progress_bar_on_stdout(tmp_path: Path) -> None:

    coordinator = FakeCoordinator(
        offers=[_job_for(tmp_path, "attempt-bar", frames=90, console_bar=True)]
    )
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()
    runner._poll_once()
    assert _wait_until(runner, lambda: len(coordinator.results) == 1)

    # The same four as without the bar: the first frame, then one per 30.
    metrics = [event for event in coordinator.events if event.get("kind") == "metric"]
    assert len(metrics) == 4, [event["payload"] for event in metrics]

    # And the bar itself is not passed off as job output.
    assert not any("mock bar" in str(event.get("payload")) for event in coordinator.events)


# test_slots_limit_how_many_jobs_run_at_once(tmp_path)
# Verifies the slot accounting.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Proves R6's host-level half: the host owns how many jobs run at once, and a
# job is pinned to a distinct slot. Two jobs on one slot would mean two
# processes on one GPU, which is how a worker runs out of VRAM.
def test_slots_limit_how_many_jobs_run_at_once(tmp_path: Path) -> None:

    coordinator = FakeCoordinator(
        offers=[
            _job_for(tmp_path, "attempt-a", frames=400, frame_delay_s=0.005),
            _job_for(tmp_path, "attempt-b", frames=400, frame_delay_s=0.005),
            _job_for(tmp_path, "attempt-c", frames=400, frame_delay_s=0.005),
        ]
    )
    runner, _ = _runner(coordinator, tmp_path, slots=2)
    runner.ensure_enrolled()

    # Two jobs fit.
    assert runner._poll_once() is True
    assert runner._poll_once() is True
    assert runner.free_slots() == 0

    # On distinct slots.
    assert sorted(runner._jobs_by_slot) == [0, 1]

    # The third has nowhere to go, and the loop does not ask for it.
    assert runner.free_slots() == 0

    # Clean up: stop both so nothing outlives the test.
    for job in list(runner._jobs_by_slot.values()):
        job.request_stop()
    assert _wait_until(runner, lambda: len(coordinator.results) == 2)


# _spec_model()
# Returns the model behind one of JobSpec's fields, seeing through `X | None`.
# Inputs: the field name on JobSpec.
# Output: the nested pydantic model class.
# Use this rather than reading `.annotation` directly: a job is either an
# inference job or a training one, so the fields belonging to each shape are
# optional and their annotation is a union rather than the model itself.
def _spec_model(field_name: str):

    # Imported here, as the test below imports it, so the contract test keeps
    # owning when the spec module is first loaded.
    from marp_inference_worker.jobs.job_spec import JobSpec

    annotation = JobSpec.model_fields[field_name].annotation

    # `VideoRef | None` is a union; pick the half that is not NoneType.
    args = [arg for arg in get_args(annotation) if arg is not type(None)]
    return args[0] if args else annotation



# test_worker_never_receives_a_push_address(tmp_path)
# Verifies that push is unrepresentable.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Proves R1 structurally rather than behaviourally. The decision was that push
# be unrepresentable -- no host, url or port field anywhere in the contract --
# so this asserts the job spec schema has nowhere to put one. A behavioural test
# cannot show the absence of a capability; a schema check can.
def test_worker_never_receives_a_push_address(tmp_path: Path) -> None:

    from marp_inference_worker.jobs.job_spec import AttemptEnvelope, JobSpec

    # Names that would let MARP say "connect back to me here". None of these may
    # appear anywhere in the contract, at any nesting level.
    forbidden = {
        "host",
        "hostname",
        "port",
        "callback",
        "callback_url",
        "endpoint",
        "worker_url",
        "worker_host",
        "reply_to",
        "webhook",
    }

    for model in (JobSpec, AttemptEnvelope):
        assert not (set(model.model_fields) & forbidden), model.__name__

    # Nor in the nested models the spec is built from. Unwrapped, because a
    # training job carries no video, range or reduction and an inference job
    # carries no dataset, so all four are `X | None` now.
    for nested in ("model", "video", "range", "reduction", "dataset"):
        assert not (set(_spec_model(nested).model_fields) & forbidden), nested

    # There are exactly two urls in the whole contract and both are outbound
    # fetches: where the worker GOES to get a model artifact, and where it GOES
    # to read the video (A8). Direction is the distinction that matters -- a
    # locator the worker reads from cannot be used to reach the worker, whereas
    # a callback address could. This allowance was widened from one url to two
    # when A8 moved video resolution to the coordinator; it must not be widened
    # again without the same argument about direction.
    model_ref = _spec_model("model")
    assert "url" in model_ref.model_fields

    video_ref = _spec_model("video")
    assert "url" in video_ref.model_fields

    # Three now, and the argument is the one this test demands rather than a
    # bumped number: a dataset locator is somewhere the worker GOES to fetch
    # from, exactly like the model artifact and the video. It is resolved by
    # the coordinator, the worker holds no credential for it and cannot tell
    # what is serving it, and nothing about it can be used to reach the worker.
    # Same direction, same reasoning as A8's widening from one url to two.
    dataset_ref = _spec_model("dataset")
    assert "url" in dataset_ref.model_fields

    urls_elsewhere = [
        (name, field)
        for name, field in list(JobSpec.model_fields.items())
        + list(AttemptEnvelope.model_fields.items())
        if "url" in name.lower()
    ]
    assert urls_elsewhere == [], urls_elsewhere

    # And nowhere else at all: those three are the only ones.
    for nested in ("range", "reduction"):
        assert not [name for name in _spec_model(nested).model_fields
                    if "url" in name.lower()], nested

    # One url each, and no more -- a second url field on either would be
    # somewhere to hide a callback address.
    assert [name for name in video_ref.model_fields if "url" in name.lower()] == ["url"]
    assert [name for name in dataset_ref.model_fields if "url" in name.lower()] == ["url"]


# test_two_piece_split_covers_every_frame_exactly_once(tmp_path)
# Verifies the half-open range convention across a piece boundary.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Proves R9's convention rather than merely documenting it: a range is
# [start_frame, end_frame), so consecutive pieces share a bound and the union of
# two adjacent pieces is exactly their span with nothing dropped and nothing
# done twice.
#
# This is the test that would have caught a divergence between the worker and
# the coordinator, and until now nothing on either side would have. MARP_API had
# implemented both bounds inclusive, which drops one frame at every piece
# boundary -- silently, because each piece looks complete on its own, and a
# ten-hour video in ten pieces would lose nine frames with every other test
# still green. The convention was settled half-open on 2026-09-09.
#
# Run at the `runner` tier deliberately. The schema can only reject an inverted
# range; whether a job actually processes end_frame is a question about what the
# engine did, so it has to be read off two real jobs' results.
def test_two_piece_split_covers_every_frame_exactly_once(tmp_path: Path) -> None:

    import json

    # One video split at 300. The two pieces share that bound: the first ends
    # where the second begins, and 300 belongs to the second alone.
    pieces = [
        _job_for(tmp_path, "attempt-piece-one", frames=300, start_frame=0),
        _job_for(tmp_path, "attempt-piece-two", frames=300, start_frame=300),
    ]

    # The ranges are adjacent, which is what makes this a split rather than two
    # unrelated jobs. Asserted so a later edit to the fixture cannot quietly
    # turn it into a test of two disjoint ranges.
    assert pieces[0]["spec"]["range"] == {"start_frame": 0, "end_frame": 300}
    assert pieces[1]["spec"]["range"] == {"start_frame": 300, "end_frame": 600}
    assert pieces[0]["spec"]["range"]["end_frame"] == pieces[1]["spec"]["range"]["start_frame"]

    coordinator = FakeCoordinator(offers=list(pieces))

    # Make the hand-off actually transfer. The fake claims to hold every
    # artifact already, which is right for most tests and wrong here: this one
    # reads the observations back, and they only cross if MARP asks for them.
    coordinator.already_have_artifact = False

    # Two slots, so both pieces run as they would on two workers.
    runner, _ = _runner(coordinator, tmp_path, slots=2)
    runner.ensure_enrolled()

    assert runner._poll_once() is True
    assert runner._poll_once() is True

    assert _wait_until(runner, lambda: len(coordinator.results) == 2), "both pieces never reported"

    # Both succeeded, and each processed exactly its own count -- which for a
    # half-open range is end minus start, a plain subtraction.
    frames_by_attempt = {}
    for result in coordinator.results:
        assert result["outcome"] == "succeeded", result
        summary = coordinator.terminal_detail(result["attempt_id"])["summary"]
        assert summary["frames_expected"] == 300
        assert summary["frames_processed"] == 300
        frames_by_attempt[result["attempt_id"]] = summary

    assert set(frames_by_attempt) == {"attempt-piece-one", "attempt-piece-two"}

    # Now read the frame indices each piece actually produced. The summary
    # counts could both be 300 while overlapping or skipping, so the counts
    # alone do not settle it -- the indices do.
    #
    # Read from what the coordinator received rather than from the worker's
    # own disk. The workspace is removed once MARP accepts the result (#65),
    # and the uploaded copy is the better evidence anyway: it is the one MARP
    # will build observations from.
    indices_by_attempt: dict[str, list[int]] = {}
    for attempt_id in frames_by_attempt:
        uploaded = [
            upload for upload in coordinator.uploads
            if upload["attempt_id"] == attempt_id
            and upload["path"].endswith("observations.jsonl")
        ]
        assert len(uploaded) == 1, f"no observations reached MARP for {attempt_id}"

        indices_by_attempt[attempt_id] = [
            json.loads(line)["frame"]
            for line in uploaded[0]["content"].decode("utf-8").splitlines()
            if line.strip()
        ]

    first = indices_by_attempt["attempt-piece-one"]
    second = indices_by_attempt["attempt-piece-two"]

    # Each piece stayed inside its own half-open range. The upper bound is the
    # assertion that matters: the first piece must NOT have touched frame 300.
    assert min(first) == 0 and max(first) == 299
    assert min(second) == 300 and max(second) == 599
    assert 300 not in first, "first piece processed its end_frame; the range is half-open"

    # No frame was done twice, within a piece or across the boundary.
    assert len(first) == len(set(first))
    assert len(second) == len(set(second))
    assert not (set(first) & set(second)), "pieces overlap at the boundary"

    # And the union is exactly the whole span, so nothing was dropped. This
    # single assertion is what an inclusive coordinator would have failed:
    # frame 300 would be missing from both pieces.
    assert sorted(first + second) == list(range(600))


# test_the_fake_coordinator_matches_the_real_client()
# Verifies the fake in this file against the real CoordinatorClient.
# Inputs: none.
# Output: pytest pass/fail result.
#
# **A mechanical guard against the drift that has already happened twice.**
# `FakeCoordinator.enrol()` once took two arguments where the real client needs
# five, and all 138 tests passed against it while the real coordinator answered
# 400. Then the whole poll, heartbeat, artifact and result surface diverged the
# same way, and again nothing failed.
#
# Checked in both directions: a fake missing a parameter the runner passes fails
# at call time, but a fake that still accepts a parameter the real client has
# dropped keeps a stale test alive, and only comparing both ways catches it.
def test_the_fake_coordinator_matches_the_real_client() -> None:

    import inspect

    from marp_inference_worker.jobs.coordinator_client import CoordinatorClient

    # Every method the runner calls on its client.
    methods = [
        "enrol",
        "poll",
        "heartbeat",
        "post_events",
        "check_artifact",
        "upload_artifact",
        "report_result",
        "close",
        "resolve_artifact_url",
    ]

    fake = FakeCoordinator()

    for name in methods:
        real_signature = inspect.signature(getattr(CoordinatorClient, name))
        fake_signature = inspect.signature(getattr(FakeCoordinator, name))

        real_parameters = [
            parameter for parameter in real_signature.parameters if parameter != "self"
        ]
        fake_parameters = [
            parameter for parameter in fake_signature.parameters if parameter != "self"
        ]

        # Names and order both, because the runner calls these by keyword and a
        # renamed parameter is as breaking as a missing one.
        assert fake_parameters == real_parameters, (
            f"FakeCoordinator.{name} has drifted from CoordinatorClient.{name}: "
            f"fake takes {fake_parameters}, the real client takes {real_parameters}"
        )

        assert hasattr(fake, name)


# test_poll_does_not_wait_while_a_job_is_running(tmp_path)
# Verifies the long poll is not used while there is work in flight.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# A poll held open for a minute is a minute without a heartbeat. The lease is
# sixty seconds, so on a machine with a spare slot the coordinator would take a
# job away from the worker that was busy running it -- and cancel, which arrives
# only in a heartbeat response, would be up to a minute late instead of the one
# interval R5 promises.
def test_poll_does_not_wait_while_a_job_is_running(tmp_path: Path) -> None:

    coordinator = FakeCoordinator(
        offers=[
            _job_for(tmp_path, "attempt-wait-one", frames=400, frame_delay_s=0.005),
            _job_for(tmp_path, "attempt-wait-two", frames=400, frame_delay_s=0.005),
        ]
    )

    # Two slots, so the worker still has somewhere to put a second job and will
    # go on polling while the first one runs.
    runner, _ = _runner(coordinator, tmp_path, slots=2)
    runner.ensure_enrolled()

    # Idle: it asks to be held open, which is what makes the long poll a long
    # poll at all.
    assert runner._poll_once() is True
    assert coordinator.polls[0]["wait_seconds"] > 0

    # Busy: it asks for an immediate answer instead.
    assert runner._poll_once() is True
    assert coordinator.polls[1]["wait_seconds"] == 0

    # And it named the slot it intends to use, not merely how many were free.
    assert coordinator.polls[0]["free_slot_indexes"] == [0, 1]
    assert coordinator.polls[1]["free_slot_indexes"] == [1]

    _wait_until(runner, lambda: len(coordinator.results) == 2)


# test_a_finished_attempt_reports_the_progress_it_finished_on(tmp_path)
# Verifies the final heartbeat.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Progress is overwritten in place on the attempt, and heartbeats are ten
# seconds apart, so a job shorter than that finished with its progress still
# reading zero of nothing. Seen for real: a 300-frame job that had demonstrably
# written 300 rows was recorded as 0 of null, which is what a job that leased
# and never started looks like.
def test_a_finished_attempt_reports_the_progress_it_finished_on(tmp_path: Path) -> None:

    coordinator = FakeCoordinator(offers=[_job_for(tmp_path, "attempt-final", frames=40)])
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()
    runner._poll_once()

    assert _wait_until(runner, lambda: len(coordinator.results) == 1)

    # The last heartbeat carries the count the job actually finished on.
    last = coordinator.heartbeats[-1]
    assert last["progress"]["done"] == 40
    assert last["progress"]["total"] == 40
    assert last["progress"]["phase"] == "publishing"

    # And says the work is done and the bytes are moving, which is the only
    # thing that ever puts an attempt into `uploading`.
    assert last["state"] == "uploading"

    # Transitions remain as structured log events after the latest snapshot has
    # been overwritten, so the attempt retains its phase history.
    phase_events = [
        event["payload"]["phase"]
        for event in coordinator.events
        if event["kind"] == "log" and "phase" in event["payload"]
    ]
    assert phase_events == ["starting", "inferring", "publishing"]


# test_the_in_flight_record_carries_live_progress(tmp_path)
# Verifies the record a lost job is reported from is kept current.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# The record is what R15's lost report is built out of. Written once before the
# child was launched, it always said `done: 0` -- and an elapsed time measured
# from a start that had not happened yet, which came out as the whole Unix
# epoch. So a job lost to a restart was reported lost with no idea how far it
# had got, which is most of what the report is for.
def test_the_in_flight_record_carries_live_progress(tmp_path: Path) -> None:

    import json as json_module

    coordinator = FakeCoordinator(
        offers=[_job_for(tmp_path, "attempt-inflight-progress", frames=400, frame_delay_s=0.005)]
    )
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()
    runner._poll_once()

    record_path = tmp_path / "state" / "in-flight.json"

    # Written before the child was launched, so it exists immediately -- and at
    # that moment it honestly knows nothing.
    assert record_path.is_file()
    written_before_launch = json_module.loads(record_path.read_text(encoding="utf-8"))
    assert written_before_launch["attempts"][0]["progress"]["done"] == 0

    # An elapsed time of zero rather than the epoch. Asserted because the wrong
    # value is a plausible-looking large number, not an obvious error.
    assert written_before_launch["attempts"][0]["progress"]["elapsed_s"] == 0.0

    # Once the job is actually reporting, the record follows it.
    assert _wait_until(
        runner,
        lambda: json_module.loads(record_path.read_text(encoding="utf-8"))
        ["attempts"][0]["progress"]["done"] > 0,
        deadline_s=30.0,
    ), "the in-flight record never picked up the job's progress"

    record = json_module.loads(record_path.read_text(encoding="utf-8"))
    progress = record["attempts"][0]["progress"]

    assert progress["total"] == 400
    assert 0 < progress["elapsed_s"] < 300, progress["elapsed_s"]

    _wait_until(runner, lambda: len(coordinator.results) == 1)


# test_a_spec_without_a_video_url_is_refused_without_launching_anything(tmp_path)
# Verifies the video contract at the boundary.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Proves A8's required-url clause where an inverted range is already proved: the
# coordinator resolves the video and guarantees a url, so a spec that arrives
# without one is a coordinator bug and is refused at the schema -- before a
# child process exists that would open nothing and fail on its first read.
def test_a_spec_without_a_video_url_is_refused_without_launching_anything(
    tmp_path: Path,
) -> None:

    offer = _job_for(tmp_path, "attempt-no-url", frames=5)
    del offer["spec"]["video"]["url"]

    coordinator = FakeCoordinator(offers=[offer])
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()

    # Nothing was taken and nothing was launched.
    assert runner._poll_once() is False
    assert runner._jobs_by_slot == {}

    # And the coordinator was told which field was missing, not just that the
    # spec was bad -- the other half of this contract is a separate repository.
    assert len(coordinator.results) == 1
    assert coordinator.results[0]["outcome"] == "failed"
    assert coordinator.results[0]["failure_reason"].startswith("invalid_spec")
    assert "url" in coordinator.results[0]["failure_reason"]


# test_an_empty_video_url_is_refused_too(tmp_path)
# Verifies the url is refused empty as well as absent.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Proves the same clause against the shape a bug actually produces. A missing
# key is the obvious case; a coordinator that resolved a video and got nothing
# back is far more likely to send an empty string, which would pass a presence
# check and then fail inside a child as an unopenable source.
def test_an_empty_video_url_is_refused_too(tmp_path: Path) -> None:

    offer = _job_for(tmp_path, "attempt-empty-url", frames=5)
    offer["spec"]["video"]["url"] = ""

    coordinator = FakeCoordinator(offers=[offer])
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()

    assert runner._poll_once() is False
    assert runner._jobs_by_slot == {}
    assert coordinator.results[0]["failure_reason"].startswith("invalid_spec")


# test_a_job_runs_with_no_jellyfin_item_id_at_all(tmp_path)
# Verifies the item id really is optional end to end.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Proves A8's "opaque provenance, optional" clause at the tier that can see it.
# A worker must be able to process any reachable source, so a spec carrying only
# a url and a source name has to run -- and this runs the real loop and a real
# child process rather than only validating the schema.
def test_a_job_runs_with_no_jellyfin_item_id_at_all(tmp_path: Path) -> None:

    offer = _job_for(tmp_path, "attempt-bare-url", frames=5)
    del offer["spec"]["video"]["jellyfin_item_id"]

    coordinator = FakeCoordinator(offers=[offer])
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()

    # Taken, not refused.
    assert runner._poll_once() is True

    assert _wait_until(runner, lambda: len(coordinator.results) == 1)
    assert coordinator.results[0]["outcome"] == "succeeded"


# _job_path_module_paths()
# Returns every source file of the worker package except the two legacy media
# modules that are allowed to know what Jellyfin is.
# Inputs: none.
# Output: list of (path, module name) pairs.
# Use this for the boundary checks below.
def _job_path_module_paths() -> list[tuple[Path, str]]:

    import marp_inference_worker

    package_root = Path(marp_inference_worker.__file__).resolve().parent

    # The two files that stay on disk for the legacy dataset and training
    # scripts in src/old_scripts/ and scripts/, both outside the package.
    legacy = {"jellyfin_client.py", "video_source_resolver.py"}

    found: list[tuple[Path, str]] = []
    for path in sorted(package_root.rglob("*.py")):
        if path.name in legacy:
            continue
        relative = path.relative_to(package_root).with_suffix("")
        found.append((path, "marp_inference_worker." + ".".join(relative.parts)))
    return found


# test_the_legacy_media_modules_are_still_on_disk()
# Verifies the two modules were moved off the job path, not deleted.
# Inputs: none.
# Output: pytest pass/fail result.
#
# Proves the other half of A8's consequence. The legacy dataset and training
# scripts still import both, so deleting them breaks work that has nothing to do
# with the job path -- and without this the check below would pass trivially if
# somebody removed the files instead of the imports.
def test_the_legacy_media_modules_are_still_on_disk() -> None:

    import marp_inference_worker

    media_root = Path(marp_inference_worker.__file__).resolve().parent / "media"

    assert (media_root / "jellyfin_client.py").is_file()
    assert (media_root / "video_source_resolver.py").is_file()


# test_nothing_on_the_job_path_imports_jellyfin()
# Verifies the boundary is closed at the import level, package-wide.
# Inputs: none.
# Output: pytest pass/fail result.
#
# Proves A8 structurally, and it is the assertion that actually holds the
# decision. The worker knows nothing about MARP or Jellyfin: the coordinator
# resolves the video and hands over a url. An import is how that would come
# back -- the previous version authenticated to Jellyfin and searched it by
# filename with fuzzy match scoring, which can resolve two similarly named dives
# to the wrong video with nothing to say so. A structural check fails at the
# moment somebody adds the import, rather than after a job depends on it.
#
# Same pattern as test_engine_contract's engine-level check, widened from the
# engines to every module in the package.
def test_nothing_on_the_job_path_imports_jellyfin() -> None:

    import ast

    forbidden_modules = {
        "marp_inference_worker.media.jellyfin_client",
        "marp_inference_worker.media.video_source_resolver",
    }

    checked = _job_path_module_paths()

    # The walk found something, so a mistyped root cannot pass as clean.
    assert len(checked) > 20, f"only {len(checked)} modules found"

    for path, module_name in checked:
        tree = ast.parse(path.read_text(encoding="utf-8"))

        for node in ast.walk(tree):

            # `import x.y.z`
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in forbidden_modules, (
                        f"{module_name} imports {alias.name}"
                    )
                    assert "jellyfin" not in alias.name.lower(), (
                        f"{module_name} imports {alias.name}"
                    )

            # `from x.y import z`
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module not in forbidden_modules, (
                    f"{module_name} imports {node.module}"
                )
                assert "jellyfin" not in node.module.lower(), (
                    f"{module_name} imports {node.module}"
                )

                # And no name pulled out of any module, by any spelling.
                for alias in node.names:
                    assert "jellyfin" not in alias.name.lower(), (
                        f"{module_name} imports {alias.name} from {node.module}"
                    )


# test_the_video_source_url_back_door_is_gone()
# Verifies the params escape hatch was removed, not merely unused.
# Inputs: none.
# Output: pytest pass/fail result.
#
# Proves the last clause of A8. `params.video_source_url` was how the worker
# opened a video when no resolver was configured, and every runner test supplied
# it -- which is exactly why the resolver defect survived into production code:
# the tests never took the path that used the resolver. The field is gone, and a
# name check is what stops it being reintroduced as a convenience.
def test_the_video_source_url_back_door_is_gone() -> None:

    for path, module_name in _job_path_module_paths():
        source = path.read_text(encoding="utf-8")
        assert "video_source_url" not in source, f"{module_name} still names video_source_url"


# test_an_operator_stop_reports_yielded_with_the_frame_it_reached(tmp_path)
# Verifies what the worker actually sends when a volunteer presses stop.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Nothing tested the stop path at all, which is how the worker came to report
# an outcome the coordinator had never accepted: it answered 400, the attempt
# was never published, and the frames the run had really done were lost. Both
# suites were green throughout, each against its own idea of the vocabulary.
#
# Three things are asserted together because they are one contract:
# the word, the frame, and the absence of a failure reason. MARP_API's matching
# test proves it accepts exactly this.
def test_an_operator_stop_reports_yielded_with_the_frame_it_reached(tmp_path: Path) -> None:

    offer = _job_for(tmp_path, "attempt-yield", frames=400, frame_delay_s=0.05, start_frame=1000)
    coordinator = FakeCoordinator(offers=[offer])
    runner, state = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()

    assert runner._poll_once() is True
    job = runner._jobs_by_slot[0]

    # Let it do some real work first. A stop at frame zero would pass even if
    # the frame count were hard-coded, and the number is half the point.
    assert _wait_until(runner, lambda: (job.progress or {}).get("done", 0) >= 5)

    # The volunteer's own control, through the durable file the operator API
    # writes -- not by calling request_yield() directly, so the whole path from
    # "stop" to the report is what is under test.
    state.set_operator_action("stop")
    assert _wait_until(runner, lambda: bool(coordinator.results))

    result = coordinator.results[0]

    # The word. This is the one that was wrong.
    assert result["outcome"] == "yielded"

    # The frame. Exclusive, and therefore already the next start_frame under
    # the half-open convention -- MARP resumes from exactly this number, so an
    # off-by-one here silently skips or repeats a frame on every hand-over.
    reached = result["completed_through_frame"]
    assert reached is not None
    assert 1000 < reached <= 1400

    # A stop is not a failure and must not describe itself as one. The column
    # carried "the worker reported yielded" on every ordinary stop.
    assert result["failure_reason"] is None


# test_a_refused_result_survives_to_be_reported_at_the_next_start(tmp_path)
# Verifies a result the coordinator would not take is kept and re-sent.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# The hole this closes: a refused result used to be swallowed into last_error,
# the slot freed, and the in-flight record rewritten without the job -- so the
# attempt was never retried, never reported at restart, and stayed leased until
# the lease and then the 24h cap decided for it. That is exactly what happened
# to every operator stop while `yielded` was refused, and the work was gone.
def test_a_refused_result_survives_to_be_reported_at_the_next_start(tmp_path: Path) -> None:

    class RefusingCoordinator(FakeCoordinator):
        refuse = True

        def report_result(self, *args, **kwargs):
            if self.refuse:
                raise CoordinatorError("400: outcome is not one this coordinator accepts")
            return super().report_result(*args, **kwargs)

    offer = _job_for(tmp_path, "attempt-refused", frames=5)
    coordinator = RefusingCoordinator(offers=[offer])
    state_dir = tmp_path / "shared-state"
    runner, _state = _runner(coordinator, state_dir)
    runner.ensure_enrolled()

    assert runner._poll_once() is True
    job = runner._jobs_by_slot[0]
    assert _wait_until(runner, lambda: not job.is_running())
    runner._service_running_jobs()

    # Refused, so nothing was recorded upstream and the slot is free again.
    assert coordinator.results == []
    assert runner._jobs_by_slot == {}

    # But the record survives the job it belonged to. Under the old behaviour
    # this file was deleted here, which is what made the loss permanent.
    inflight = json.loads((state_dir / "state" / "in-flight.json").read_text(encoding="utf-8"))
    assert inflight["attempts"] == []
    assert [owed["attempt_id"] for owed in inflight["unreported"]] == ["attempt-refused"]

    # A second worker start, against a coordinator that now accepts it -- the
    # real sequence, where MARP learned the word after the worker had already
    # tried to use it.
    coordinator.refuse = False
    restarted, _state = _runner(coordinator, state_dir)
    restarted.report_lost_job()

    assert len(coordinator.results) == 1
    resent = coordinator.results[0]
    assert resent["attempt_id"] == "attempt-refused"

    # Re-sent as what it was. A refused outcome must not be downgraded to
    # `failed` on the way out: MARP refusing a word today does not make the run
    # a failure, and rewriting it would put a wrong answer in the record.
    assert resent["outcome"] == "succeeded"


# test_a_coordinator_cancel_is_a_notice_not_an_error(tmp_path)
# Verifies an instruction obeyed does not report as a fault.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# A coordinator cancel was written into `last_error`, so `/status` reported an
# error for the rest of the session over a job that had been stopped exactly as
# intended -- and a real fault arriving later was indistinguishable from it.
def test_a_coordinator_cancel_is_a_notice_not_an_error(tmp_path: Path) -> None:

    offer = _job_for(tmp_path, "attempt-cancelled", frames=200, frame_delay_s=0.05)
    coordinator = FakeCoordinator(offers=[offer])
    coordinator.heartbeat_action = "cancel"
    runner, state = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()

    assert runner._poll_once() is True
    job = runner._jobs_by_slot[0]
    assert _wait_until(runner, lambda: job.stop_requested)

    described = state.describe()
    assert described["last_error"] is None, described["last_error"]
    assert "cancel" in (described["last_notice"] or "")

    job.kill(grace_s=1)
    runner._service_running_jobs()


# test_a_childs_warning_reaches_the_operator_not_only_the_coordinator(tmp_path)
# Verifies a warning from inside a job is visible locally.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# The watch window is why this exists. It failed to start on every machine for
# the whole life of the feature, said so in exactly this kind of warning, and
# the warning went only to the coordinator's event stream -- which a volunteer
# cannot read. `/status` said healthy, the job succeeded, and the feature had
# never once run. A warning nobody can see is the same as no warning.
def test_a_childs_warning_reaches_the_operator_not_only_the_coordinator(tmp_path: Path) -> None:

    coordinator = FakeCoordinator()
    runner, state = _runner(coordinator, tmp_path)

    runner._surface_warnings([
        {"seq": 1, "kind": "log", "level": "info", "message": "opened video 1920x1080"},
        {"seq": 2, "kind": "log", "level": "warning", "message": "Chromium is missing at C:/x"},
    ])

    described = state.describe()
    assert described["last_notice"] == "Chromium is missing at C:/x"

    # A warning is not a fault -- the job carries on headless -- so it must not
    # land in the error field, where it would be indistinguishable from one.
    assert described["last_error"] is None

    # Ordinary chatter must not overwrite it, or the one line worth reading is
    # gone by the time anybody looks.
    runner._surface_warnings([
        {"seq": 3, "kind": "log", "level": "info", "message": "frame 400"},
    ])
    assert state.describe()["last_notice"] == "Chromium is missing at C:/x"


# _State
# The worker state the slot rule touches, recording what it was told.
class _State:

    def __init__(self) -> None:

        self.notes = []
        self.permitted = None

    def is_paused(self):

        return False

    def note(self, message):

        self.notes.append(message)

    def set_permitted_slots(self, permitted):

        self.permitted = permitted


# _slot_runner()
# A JobRunner with only the slot rule's state, at a given ceiling and count.
def _slot_runner(ceiling: int, effective: int, measured: bool = True):

    from marp_inference_worker.jobs import runner as runner_module

    live = runner_module.JobRunner.__new__(runner_module.JobRunner)
    live._slot_count = ceiling
    live._effective_slots = effective
    live._slots_measured = measured
    live._last_slot_decision_at = 0.0
    live._gpu_samples = []
    live._last_gpu_sample_at = 0.0
    live._rate_window = None
    live._unfilled_since = None
    live._slot_trial = None
    live._slot_hold_until = 0.0
    live._next_trial_step = 1
    live._last_ceiling_trial_at = 0.0
    live._jobs_by_slot = {}
    live._preparing = {}
    live._deferred = []
    live._state = _State()
    return live


# _SimJob
# A running job on a simulated machine: loads for a while, then reads frames at
# whatever speed the machine gives it, scaled by its own base speed.
class _SimJob:

    def __init__(self, attempt_id: str, started: float, base: float, frames: int) -> None:

        self.attempt_id = attempt_id
        self.started = started
        self.base = base
        self.frames = frames
        self.done = 0.0
        self.now = started

    def warmed(self) -> bool:

        return self.now - self.started > 75

    def current_progress(self):

        warmed = self.warmed()
        return {
            "done": int(self.done),
            "elapsed_s": self.now - self.started,
            "phase": "inferring" if warmed else "loading_model",
        }


# _simulate()
# Runs the slot rule against a machine whose total speed at n jobs is curve(n).
# Inputs: the runner, monkeypatch, the curve (shares per second), how long, and
# the base speeds jobs are drawn from. Output: the count at each second.
#
# Speed is in shares: each job reads at base * curve(n) / n frames a second, so a
# habitat job (base 5) reads five times faster than a tracking job (base 1) under
# the same load. Each job's speed also wanders minute to minute, like real video.
def _simulate(live, monkeypatch, curve, seconds: int, bases=(1.0,), free_gb: float = 10.0) -> list[int]:

    import random
    from types import SimpleNamespace
    from marp_inference_worker.jobs import runner as runner_module

    clock = [0.0]
    monkeypatch.setattr(runner_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(runner_module, "read_gpu_load", lambda: (60.0, int(free_gb * 1024 ** 3)))
    rng = random.Random(7)
    counts: list[int] = []
    wander: dict[str, float] = {}
    made = 0

    for second in range(seconds):
        clock[0] = float(second)

        # Every warmed job shares the machine's speed at the current load.
        jobs = live._jobs_by_slot
        reading = [job for job in jobs.values() if job.warmed()]
        for job in jobs.values():
            job.now = clock[0]
        for job in reading:
            if second % 60 == 0 or job.attempt_id not in wander:
                wander[job.attempt_id] = rng.uniform(0.93, 1.07)
            job.done += job.base * curve(len(reading)) / len(reading) * wander[job.attempt_id]

        # Finished jobs leave; the rule is asked several times, as the poll does.
        for slot in [slot for slot, job in jobs.items() if job.done >= job.frames * job.base]:
            del jobs[slot]
        for _ in range(3):
            live._live_slot_count()

        # Free places are filled up to the count, like leases from a long queue,
        # using the runner's own choice of place.
        for slot in live._free_slot_indexes():
            made += 1
            jobs[slot] = _SimJob(str(made), clock[0], rng.choice(bases), 7500)

            # Jobs already running at the start are part-way through, not in step:
            # a real machine took them one at a time.
            if second == 0:
                jobs[slot].started -= 100
                jobs[slot].done = jobs[slot].frames * jobs[slot].base * rng.random()
        counts.append(live._effective_slots)
    return counts


# _settled_at()
# The count the last hour of a simulation spent most of its time at.
def _settled_at(counts: list[int]) -> int:

    from collections import Counter

    return Counter(counts[-3600:]).most_common(1)[0][0]


# A machine like ABYSS today: faster up to three jobs, then flat and falling.
def _peaks_at_three(n: int) -> float:

    return {1: 16, 2: 26, 3: 35, 4: 36, 5: 36, 6: 35}.get(n, 34)


# test_the_worker_settles_at_the_fastest_count_not_the_busiest()
# Verifies the count stops where more jobs stop adding speed.
# Inputs: monkeypatch. Output: pytest pass/fail.
#
# Isaac, 2027-01-01: "find the way to run the fastest throughput". The GPU-busy
# rule ran ABYSS at five jobs for the same ~35 frames a second it did at three;
# here a fourth job adds 3%, under the 5% it must buy, so three is the answer.
def test_the_worker_settles_at_the_fastest_count_not_the_busiest(monkeypatch) -> None:

    live = _slot_runner(ceiling=10, effective=1)
    counts = _simulate(live, monkeypatch, _peaks_at_three, seconds=4 * 3600)
    assert _settled_at(counts) == 3
    assert max(counts) <= 4
    assert any("keeping 3" in note for note in live._state.notes)
    assert any("back to 3" in note for note in live._state.notes)


# test_a_mix_of_fast_and_slow_jobs_does_not_fool_it()
# Verifies the measure is not thrown by which models happen to be running.
#
# Why frames per second was dropped before: a habitat job reads several times
# faster than a tracking job, so a total moved with the mix, not the load. Each
# job is compared with itself, so the mix cancels out.
def test_a_mix_of_fast_and_slow_jobs_does_not_fool_it(monkeypatch) -> None:

    live = _slot_runner(ceiling=10, effective=1)
    counts = _simulate(live, monkeypatch, _peaks_at_three, seconds=4 * 3600, bases=(1.0, 5.0))
    assert _settled_at(counts) == 3


# test_a_machine_that_keeps_getting_faster_grows_to_its_ceiling()
# Verifies growth continues while each job still adds speed, one step at a time.
#
# Also the first version's bug: the count was recomputed on every poll, four to
# one in seconds. Each step here is at least one measurement apart.
def test_a_machine_that_keeps_getting_faster_grows_to_its_ceiling(monkeypatch) -> None:

    from marp_inference_worker.jobs import runner as runner_module

    live = _slot_runner(ceiling=6, effective=1)
    counts = _simulate(live, monkeypatch, lambda n: 12.0 * n, seconds=3600)
    assert _settled_at(counts) == 6
    changes = [second for second in range(1, len(counts)) if counts[second] != counts[second - 1]]
    assert all(later - earlier >= runner_module._RATE_WINDOW_S for earlier, later in zip(changes, changes[1:]))
    assert all(abs(counts[second] - counts[second - 1]) == 1 for second in changes)


# test_too_many_jobs_are_given_back_until_speed_would_drop()
# Verifies the count also comes down when fewer jobs go as fast.
#
# KyleCAD today did less at ten jobs than at six to eight. Fewer jobs at the same
# speed is better -- less memory, and less half-done work if the machine stops.
# Trying one more and one fewer in turn keeps it moving between one and three on
# this machine, where those cost nothing; it must not drift back up to six.
def test_too_many_jobs_are_given_back_until_speed_would_drop(monkeypatch) -> None:

    live = _slot_runner(ceiling=6, effective=6)
    counts = _simulate(live, monkeypatch, lambda n: 16.0 if n == 1 else 30.0, seconds=4 * 3600)
    last_hour = counts[-3600:]
    assert max(last_hour) <= 4
    assert sum(1 for count in last_hour if count <= 3) >= 0.8 * len(last_hour)
    assert any("keeping 2" in note for note in live._state.notes)


# test_low_gpu_memory_sheds_a_job_whatever_the_speed()
# Verifies running out of memory still gives a job back straight away.
#
# A job that cannot get memory fails outright, which costs more than any speed.
def test_low_gpu_memory_sheds_a_job_whatever_the_speed(monkeypatch) -> None:

    live = _slot_runner(ceiling=6, effective=4)
    counts = _simulate(live, monkeypatch, lambda n: 12.0 * n, seconds=120, free_gb=0.5)
    assert counts[-1] < 4
    assert "memory" in live._state.notes[0]


# test_a_machine_whose_gpu_reports_nothing_holds()
# Verifies a CPU-only machine, or one NVML cannot read, keeps its count.
#
# With no reading there is no guard against running out of memory.
def test_a_machine_whose_gpu_reports_nothing_holds(monkeypatch) -> None:

    from marp_inference_worker.jobs import runner as runner_module

    live = _slot_runner(ceiling=4, effective=1)
    live._jobs_by_slot = {0: _SimJob("1", -500.0, 1.0, 4000)}
    monkeypatch.setattr(runner_module, "read_gpu_load", lambda: None)
    for _ in range(200):
        assert live._live_slot_count() == 1


# test_an_explicit_slot_count_is_held()
# Verifies --slots is believed: a machine that would go faster is not grown.
def test_an_explicit_slot_count_is_held(monkeypatch) -> None:

    live = _slot_runner(ceiling=6, effective=2, measured=False)
    counts = _simulate(live, monkeypatch, lambda n: 12.0 * n, seconds=1800)
    assert set(counts) == {2}


# test_a_succeeded_attempt_reports_what_it_covered()
# Verifies coverage is reported on success, not only on a yield.
# Inputs: tmp_path. Output: pytest pass/fail.
#
# `completed_through_frame` used to be computed inside the yield branch, so a
# succeeded attempt said nothing about what it had covered. On the development
# database that left 3,042 succeeded attempts and 3,739 failed ones with no
# coverage recorded at all, against 7 yielded ones that had it -- and a job
# submitted 0-60,000 that finished at 22,320 because the video ran out was
# indistinguishable, in the record, from one that did all 60,000.
#
# The mock engine reports a frame count and no interval, so this also covers
# the fallback for an engine that has not been taught to state one.
#
# Refs #62, MarineAppliedResearch/MARP_API#257.
def test_a_succeeded_attempt_reports_what_it_covered(tmp_path: Path) -> None:

    coordinator = FakeCoordinator(offers=[_job_for(tmp_path, "attempt-covered", frames=5)])
    runner, _state = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()

    assert runner._poll_once() is True
    assert _wait_until(runner, lambda: len(coordinator.results) == 1), "job never reported"

    result = coordinator.results[0]
    assert result["outcome"] == "succeeded"

    # Half-open and absolute: the mock job starts at frame 1000 and does 5.
    # This is the number MARP resumes from, so an off-by-one here silently
    # skips or repeats a frame on every hand-over.
    assert result["completed_through_frame"] == 1005


# test_the_fetch_credential_never_reaches_the_envelope()
# Verifies the child's credential is passed in memory, not written to disk.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# The child needs the worker's token to fetch a multi-gigabyte dataset, and the
# obvious way to give it one is the envelope -- it is already a file the parent
# writes and the child reads. That is the thing this test exists to stop. A
# workspace lives as long as the job and, when MARP refuses the result, until
# some later start -- so a token written into one would sit in plaintext on a
# volunteer's machine for as long as that takes (#65).
#
# It goes in the child's environment instead, which dies with the process and is
# not visible in a process listing. The envelope stays exactly what it was.
def test_the_fetch_credential_never_reaches_the_envelope(tmp_path) -> None:

    from marp_inference_worker.jobs.job_process import JobProcess

    secret = "tok_this-must-never-be-written-down"

    job = JobProcess(
        envelope={
            "attempt_id": "228",
            "worker_id": "65",
            "lease_epoch": 1,
            "spec": {
                "engine": "mock",
                "model": {"name": "m.pt", "sha256": "a" * 64},
                "dataset": {"url": "/api/v2/gpu/datasets/294/archive", "sha256": "b" * 64},
                "params": {"dataset_url": "http://marp.invalid/d", "dataset_sha256": "b" * 64},
            },
        },
        slot_index=0,
        workspace_root=tmp_path,
        fetch_token=secret,
    )

    try:
        job.start()

        # Written before the child is launched, so it is on disk by now whatever
        # the child goes on to do.
        envelope_text = (job.workspace / "envelope.json").read_text(encoding="utf-8")

        assert secret not in envelope_text
        assert "Authorization" not in envelope_text
        assert "MARP_FETCH_TOKEN" not in envelope_text

        # And nowhere else in the workspace either.
        for path in job.workspace.rglob("*"):
            if path.is_file():
                assert secret not in path.read_text(encoding="utf-8", errors="ignore"), path
    finally:
        job.kill(grace_s=2.0)


# test_an_accepted_result_takes_its_workspace_with_it(tmp_path)
# Verifies a finished attempt leaves nothing on disk (#65 R5).
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# This is what filled a volunteer's disk. Every attempt got a directory under
# `<state>/jobs` and nothing ever removed one: 31 were found on a single
# machine, 86 to 101 attempts a day were being made, and the directories held
# a browser profile each. Once MARP has the events, the failure reason and the
# artifacts, what is left is a duplicate of things MARP already holds.
def test_an_accepted_result_takes_its_workspace_with_it(tmp_path: Path) -> None:

    coordinator = FakeCoordinator(offers=[_job_for(tmp_path, "attempt-tidied", frames=5)])
    runner, _state = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()

    assert runner._poll_once() is True
    workspace = Path(runner._jobs_by_slot[0].workspace)
    assert workspace.is_dir(), "the job never got a workspace"

    assert _wait_until(runner, lambda: len(coordinator.results) == 1), "job never reported"

    assert coordinator.results[0]["outcome"] == "succeeded"
    assert not workspace.exists(), f"{workspace} survived an accepted result"


# test_a_refused_result_keeps_the_workspace_it_still_needs(tmp_path)
# Verifies tidying never destroys work MARP has not taken (#65 R5).
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# The other half of the rule, and the one worth having a test for. A refused
# result is held and re-offered at the next start, and that retry names its
# artifacts by hash -- so deleting the workspace on the way out would turn a
# coordinator that was briefly unhappy into work that cannot be re-sent.
def test_a_refused_result_keeps_the_workspace_it_still_needs(tmp_path: Path) -> None:

    class RefusingCoordinator(FakeCoordinator):
        def report_result(self, *args, **kwargs):
            raise CoordinatorError("400: outcome is not one this coordinator accepts")

    coordinator = RefusingCoordinator(offers=[_job_for(tmp_path, "attempt-owed", frames=5)])
    runner, _state = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()

    assert runner._poll_once() is True
    job = runner._jobs_by_slot[0]
    workspace = Path(job.workspace)

    assert _wait_until(runner, lambda: not job.is_running())
    runner._service_running_jobs()

    # Refused, so the slot is free but the evidence is not.
    assert coordinator.results == []
    assert runner._jobs_by_slot == {}
    assert workspace.is_dir(), "a workspace was removed while its result was still owed"


# test_leftover_workspaces_are_pruned_at_start(tmp_path)
# Verifies a worker cleans up what previous runs left (#65 R6).
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Removing a workspace as each job finishes cannot reach what is already there,
# and that is most of the problem on a machine that has been running for
# months. A worker killed mid-job also leaves one behind that no completion
# path will ever see.
def test_leftover_workspaces_are_pruned_at_start(tmp_path: Path) -> None:

    state_dir = tmp_path / "state"
    workspaces = state_dir / "jobs"

    # Three attempts from runs that are long over, with a profile each.
    for attempt in ("attempt-old-1", "attempt-old-2", "attempt-old-3"):
        profile = workspaces / attempt / "chromium-profile" / "Default"
        profile.mkdir(parents=True)
        (profile / "Cookies").write_bytes(b"x" * 64)

    coordinator = FakeCoordinator()
    runner, state = _runner(coordinator, tmp_path)

    # Through the real start sequence, so this proves the wiring and not just
    # the method: the sweep has to happen after `report_lost_job()` has said
    # what it still owes, and asserting on a direct call could not see that.
    # The loop is told to exit at once, and the update check is stubbed because
    # the fake coordinator has no check-in route.
    runner._check_for_update = lambda force=False: None
    runner._should_exit = True
    runner.run_forever()

    assert list(workspaces.iterdir()) == []
    assert "3 leftover job workspace" in (state.describe()["last_notice"] or "")


# test_tidying_never_reaches_outside_the_workspace_root(tmp_path)
# Verifies the guard on a destructive operation (#65 R7).
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# `_discard_workspace()` runs `rmtree`. A job whose workspace is not under the
# worker's own root is a bug somewhere above it, and deleting whatever the path
# points at is not the way to find out.
def test_tidying_never_reaches_outside_the_workspace_root(tmp_path: Path) -> None:

    from types import SimpleNamespace

    elsewhere = tmp_path / "not-ours"
    elsewhere.mkdir()
    (elsewhere / "keep-me").write_text("important", encoding="utf-8")

    coordinator = FakeCoordinator()
    runner, state = _runner(coordinator, tmp_path)

    runner._discard_workspace(SimpleNamespace(workspace=elsewhere, attempt_id="attempt-odd"))

    assert (elsewhere / "keep-me").is_file()
    assert "refusing to remove" in (state.describe()["last_error"] or "")


# test_a_lost_lease_stops_the_child(tmp_path)
# Verifies a job whose heartbeats stop being accepted is stopped (#73).
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Job 21953's first attempt kept downloading after MARP had taken the job back,
# because a failed heartbeat skipped every stop check. Past the lease the child
# is working for nobody; it has to stop and free its slot.
def test_a_lost_lease_stops_the_child(tmp_path: Path, monkeypatch) -> None:

    from marp_inference_worker.jobs import runner as runner_module

    # Lost after half a second rather than ninety.
    monkeypatch.setattr(runner_module, "_LEASE_LOST_S", 0.5)

    class Unreachable(FakeCoordinator):
        def heartbeat(self, *args, **kwargs):
            super().heartbeat(*args, **kwargs)
            raise CoordinatorError("/heartbeat could not be reached: ConnectError")

    coordinator = Unreachable(
        offers=[_job_for(tmp_path, "attempt-lost", frames=2000, frame_delay_s=0.005)]
    )
    runner, state = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()
    runner._poll_once()

    job = runner._jobs_by_slot[0]
    assert job.is_running()

    # It stops, reports, and its slot is free again.
    assert _wait_until(runner, lambda: 0 not in runner._jobs_by_slot), "child kept running with its lease gone"
    assert job.stop_requested
    assert not job.is_running()

    summary = coordinator.terminal_detail("attempt-lost")["summary"]
    assert 0 < summary["frames_processed"] < 2000


# test_a_heartbeat_failure_inside_the_lease_does_not_stop_the_child(tmp_path)
# Verifies a blip is not a lost lease (#73).
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
def test_a_heartbeat_failure_inside_the_lease_does_not_stop_the_child(tmp_path: Path) -> None:

    class Flaky(FakeCoordinator):
        def heartbeat(self, *args, **kwargs):
            answer = super().heartbeat(*args, **kwargs)
            if len(self.heartbeats) == 2:
                raise CoordinatorError("/heartbeat returned 502: bad gateway")
            return answer

    coordinator = Flaky(offers=[_job_for(tmp_path, "attempt-blip", frames=20, frame_delay_s=0.01)])
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()
    runner._poll_once()

    assert _wait_until(runner, lambda: len(coordinator.results) == 1)
    assert coordinator.results[0]["outcome"] == "succeeded"


# test_a_second_lease_for_a_running_job_waits_for_the_first(tmp_path)
# Verifies a new attempt is not started on top of an earlier one (#73).
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# MARP re-leases a job whose lease expired, possibly to the same machine, while
# the old child is still unwinding. The two would share the job's files.
def test_a_second_lease_for_a_running_job_waits_for_the_first(tmp_path: Path) -> None:

    first = _job_for(tmp_path, "attempt-old", frames=2000, frame_delay_s=0.005)
    second = _job_for(tmp_path, "attempt-new", frames=5)
    first["job_id"] = second["job_id"] = "21953"

    class Reclaiming(FakeCoordinator):
        def heartbeat(self, attempt_id, *args, **kwargs):
            super().heartbeat(attempt_id, *args, **kwargs)
            # The old attempt is taken back once the new one has been leased.
            if attempt_id == "attempt-old" and runner._deferred:
                return {"action": "abandon"}
            return {"action": "continue"}

    coordinator = Reclaiming(offers=[first, second])
    runner, state = _runner(coordinator, tmp_path, slots=2)
    runner.ensure_enrolled()
    runner._poll_once()
    runner._poll_once()

    # Held, not started beside the old child.
    assert [job.attempt_id for job in runner._jobs_by_slot.values()] == ["attempt-old"]
    assert [envelope.attempt_id for envelope in runner._deferred] == ["attempt-new"]

    # Both finish, the old one first, and the new one only after it had gone.
    order: list[str] = []

    def watch():
        for job in runner._jobs_by_slot.values():
            if job.attempt_id not in order:
                order.append(job.attempt_id)
        return len(coordinator.results) == 2

    assert _wait_until(runner, watch), "the held lease never started"
    assert [result["attempt_id"] for result in coordinator.results] == ["attempt-old", "attempt-new"]
    assert coordinator.results[1]["outcome"] == "succeeded"

    # The held lease was kept alive while it waited.
    assert any(beat["attempt_id"] == "attempt-new" and beat["progress"]["phase"] == "waiting"
               for beat in coordinator.heartbeats)


# _cache_one()
# Puts one finished, idle dataset in a runner's cache (#320).
# Inputs: the runner's state directory and a tmp directory for the archive.
# Output: the dataset's sha256.
def _cache_one(state_dir: Path, tmp_path: Path) -> str:

    import hashlib
    import tarfile

    from marp_inference_worker.training.dataset import ensure_dataset

    staging = tmp_path / "ds"
    (staging / "train").mkdir(parents=True)
    (staging / "train" / "cls").mkdir()
    (staging / "train" / "cls" / "a.jpg").write_bytes(b"x" * 500)
    archive = tmp_path / "ds.tar"
    with tarfile.open(archive, "w") as tar:
        tar.add(staging / "train", arcname="train")
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()

    def copy(url, destination, headers=None, on_progress=None):
        destination.write_bytes(archive.read_bytes())

    result = ensure_dataset("http://marp.invalid/d", sha, state_dir / "datasets", download=copy)
    for marker in Path(result["path"]).glob(".marp-in-use-*"):
        marker.unlink()
    return sha


# test_the_poll_reports_the_dataset_cache(tmp_path)
# Verifies an idle worker tells MARP what its dataset cache holds (#320).
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
def test_the_poll_reports_the_dataset_cache(tmp_path: Path) -> None:

    coordinator = FakeCoordinator()
    runner, _ = _runner(coordinator, tmp_path)
    sha = _cache_one(tmp_path / "state", tmp_path)

    runner.ensure_enrolled()
    runner._poll_once()

    report = coordinator.polls[-1]["capabilities"]["resources"]["dataset_cache"]
    assert [entry["sha256"] for entry in report["entries"]] == [sha]
    assert report["bytes"] > 0
    assert report["disk"]["free_bytes"] > 0


# test_the_heartbeat_carries_the_dataset_cache(tmp_path)
# Verifies a busy single-slot worker still reports its cache, through the heartbeat (#320).
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
def test_the_heartbeat_carries_the_dataset_cache(tmp_path: Path) -> None:

    coordinator = FakeCoordinator(offers=[_job_for(tmp_path, "attempt-cache", frames=200, frame_delay_s=0.01)])
    runner, _ = _runner(coordinator, tmp_path)
    _cache_one(tmp_path / "state", tmp_path)

    runner.ensure_enrolled()
    runner._poll_once()

    assert _wait_until(runner, lambda: len(coordinator.heartbeats) >= 1)
    telemetry = coordinator.heartbeats[0]["telemetry"]
    assert len(telemetry["dataset_cache"]["entries"]) == 1


# test_marp_asking_clears_the_dataset_cache(tmp_path)
# Verifies the poll instruction empties the cache of datasets not in use (#320).
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
def test_marp_asking_clears_the_dataset_cache(tmp_path: Path) -> None:

    from marp_inference_worker.training.dataset import cache_entry

    coordinator = FakeCoordinator()
    runner, state = _runner(coordinator, tmp_path)
    sha = _cache_one(tmp_path / "state", tmp_path)

    runner.ensure_enrolled()

    # Not asked: kept.
    runner._poll_once()
    assert cache_entry(tmp_path / "state" / "datasets", sha).is_dir()

    # Asked, on an empty poll.
    coordinator.last_instructions = {"clear-dataset-cache"}
    runner._poll_once()

    assert not cache_entry(tmp_path / "state" / "datasets", sha).exists()


# test_the_child_fetches_with_the_size_and_floor_marp_named(tmp_path)
# Verifies the archive size and the worker's floor reach ensure_dataset (#320).
# Inputs: pytest temporary directory, monkeypatch.
# Output: pytest pass/fail result.
def test_the_child_fetches_with_the_size_and_floor_marp_named(tmp_path: Path, monkeypatch) -> None:

    from marp_inference_worker import training
    from marp_inference_worker.jobs import child_main
    from marp_inference_worker.jobs.job_spec import AttemptEnvelope

    # The coordinator's spec carries both, and the envelope accepts them.
    envelope = AttemptEnvelope.model_validate({
        "attempt_id": "9", "worker_id": "65", "lease_epoch": 1,
        "spec": {
            "engine": "mock",
            "model": {"name": "m.pt", "sha256": "a" * 64},
            "dataset": {"url": "/d", "sha256": "b" * 64, "size_bytes": 123, "keep_free_bytes": 456},
        },
    })
    assert envelope.spec.dataset.size_bytes == 123
    assert envelope.spec.dataset.keep_free_bytes == 456

    seen = {}

    def fake_ensure(**kwargs):
        seen.update(kwargs)
        return {"path": tmp_path, "data_yaml": None, "fetched": True}

    monkeypatch.setattr(training, "ensure_dataset", fake_ensure)

    class _Ctx:
        def report_progress(self, *args, **kwargs):
            pass

        def log(self, *args, **kwargs):
            pass

    child_main._fetch_dataset_if_named(_Ctx(), {"params": {
        "dataset_url": "http://marp.invalid/d", "dataset_sha256": "b" * 64,
        "dataset_cache": str(tmp_path), "dataset_size_bytes": 123, "dataset_keep_free_bytes": 456,
    }})

    assert seen["size_bytes"] == 123
    assert seen["keep_free_bytes"] == 456


# test_the_model_cache_is_told_the_registry_architecture_and_task(tmp_path)
# Verifies the worker records what MARP says a model is, not "unknown" (MARP_API#321).
# Inputs: pytest temporary directory, monkeypatch.
# Output: pytest pass/fail result.
def test_the_model_cache_is_told_the_registry_architecture_and_task(tmp_path: Path, monkeypatch) -> None:

    from marp_inference_worker.jobs import runner as runner_module
    from marp_inference_worker.jobs.job_spec import AttemptEnvelope

    seen = []

    def fake_cache(spec, request_headers=None, on_progress=None):
        seen.append(spec)
        return {"artifact_path": str(tmp_path / "m.pt"), "sha256": "a" * 64}

    monkeypatch.setattr(runner_module.model_cache, "ensure_artifact_cached", fake_cache)
    runner, _ = _runner(FakeCoordinator(), tmp_path)

    for model, expected in (
        ({"architecture": "yolo11m-cls", "task": "classification"}, ("yolo11m-cls", "classify")),
        ({}, ("unknown", "detect")),
    ):
        envelope = AttemptEnvelope.model_validate({
            "attempt_id": "9", "worker_id": "65", "lease_epoch": 1,
            "spec": {
                "engine": "mock",
                "model": {"name": "m.pt", "sha256": "a" * 64, **model},
                # A training spec, so it needs no video.
                "dataset": {"url": "/d", "sha256": "b" * 64},
            },
        })
        runner._prepare_job_params(envelope, 0)
        assert (seen[-1].model_arch, seen[-1].task) == expected


# test_a_yield_answer_hands_the_job_back_with_its_frame(tmp_path)
# Verifies MARP's Pause now reaches a running job as a neutral hand-back (MARP_API#319).
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
def test_a_yield_answer_hands_the_job_back_with_its_frame(tmp_path: Path) -> None:

    offer = _job_for(tmp_path, "attempt-yield-answer", frames=400, frame_delay_s=0.05, start_frame=1000)
    coordinator = FakeCoordinator(offers=[offer])

    # Work for a few beats, then MARP says to yield, as it does for a paused or retired worker.
    coordinator.heartbeat_action = lambda count: "continue" if count < 3 else "yield"
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()

    assert runner._poll_once() is True
    assert _wait_until(runner, lambda: bool(coordinator.results))

    result = coordinator.results[0]
    assert result["outcome"] == "yielded", "handed back, not cancelled: no attempt is used"
    assert 1000 < result["completed_through_frame"] < 1400


# test_a_slow_result_upload_keeps_the_lease(tmp_path)
# Verifies a finished job heartbeats while its results upload (MARP_API#319 run).
# Inputs: pytest temporary directory, monkeypatch.
# Output: pytest pass/fail result.
#
# Found live on 2026-11-05: a finished training's 520 MB checkpoint took longer
# than the 60 s lease to upload, nothing heartbeated meanwhile, and MARP threw the
# result away and trained the job again from the start.
def test_a_slow_result_upload_keeps_the_lease(tmp_path: Path, monkeypatch) -> None:

    from marp_inference_worker.jobs import runner as runner_module

    monkeypatch.setattr(runner_module, "_HEARTBEAT_INTERVAL_S", 0.1)

    class SlowUpload(FakeCoordinator):
        def upload_artifact(self, upload_url, path, attempt_id=None):
            self.upload_started = len(self.heartbeats)
            time.sleep(1.0)
            super().upload_artifact(upload_url, path, attempt_id)
            self.upload_ended = len(self.heartbeats)

    coordinator = SlowUpload(offers=[_job_for(tmp_path, "attempt-slow-upload", frames=5)])
    coordinator.already_have_artifact = False
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()
    runner._poll_once()

    assert _wait_until(runner, lambda: bool(coordinator.results))
    assert coordinator.uploads, "the result was uploaded"

    during = coordinator.heartbeats[coordinator.upload_started:coordinator.upload_ended]
    assert len(during) >= 5, "heartbeats went on through a one-second upload at 0.1 s"
    assert all(beat["progress"].get("phase") == "uploading" for beat in during)
    assert coordinator.results[0]["outcome"] == "succeeded"


# a_slow_model_fetch()
# Swaps the model cache for one whose download takes a while (#84).
# Inputs: monkeypatch and the number of chunks it reports before finishing.
# Output: a record of the chunks it reported and whether it was abandoned.
def a_slow_model_fetch(monkeypatch, chunks: int = 30) -> dict[str, Any]:

    from marp_inference_worker.jobs import runner as runner_module

    real = runner_module.model_cache.ensure_artifact_cached
    seen = {"chunks": 0, "stopped": False}

    def slow(spec, request_headers=None, on_progress=None):
        for chunk in range(chunks):
            try:
                on_progress((chunk + 1) * 1000, chunks * 1000)
            except Exception:
                seen["stopped"] = True
                raise
            seen["chunks"] += 1
            time.sleep(0.05)
        return real(spec, request_headers=request_headers)

    monkeypatch.setattr(runner_module.model_cache, "ensure_artifact_cached", slow)

    # Moved off the loop at once, and beaten every pass, so the test is quick.
    monkeypatch.setattr(runner_module, "_PREPARE_INLINE_S", 0.05)
    monkeypatch.setattr(runner_module, "_HEARTBEAT_INTERVAL_S", 0.0)
    return seen


# test_a_slow_model_download_is_heartbeated_and_then_runs(tmp_path)
# Verifies the worker goes on heartbeating while a job's model downloads (#84).
# Inputs: pytest temporary directory and monkeypatch.
# Output: pytest pass/fail result.
#
# Found live on 2026-11-05: a 546 MB checkpoint at 3 MB/s was fetched on the loop
# that heartbeats, so MARP heard nothing for three minutes, abandoned the attempt
# it had just leased and marked the machine offline.
def test_a_slow_model_download_is_heartbeated_and_then_runs(tmp_path: Path, monkeypatch) -> None:

    seen = a_slow_model_fetch(monkeypatch)
    coordinator = FakeCoordinator(offers=[_job_for(tmp_path, "attempt-slow-fetch", frames=3)])
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()

    # Taken, and the poll returns while the model is still arriving.
    assert runner._poll_once() is True
    assert seen["chunks"] < 30
    assert runner.free_slots() == 0

    assert _wait_until(runner, lambda: len(coordinator.results) == 1), "job never reported"

    # MARP heard about the fetch while it ran, in bytes, under its own phase.
    fetching = [beat for beat in coordinator.heartbeats if beat["progress"].get("phase") == "fetching_model"]
    assert fetching, "no heartbeat while the model downloaded"
    assert fetching[-1]["progress"]["unit"] == "bytes"
    assert fetching[-1]["progress"]["total"] == 30_000

    # And the job ran once it had arrived.
    assert coordinator.results[0]["outcome"] == "succeeded"
    assert seen["chunks"] == 30
    assert runner.free_slots() == 1


# test_a_job_taken_back_while_its_model_downloads_never_starts(tmp_path, action, outcome)
# Verifies a cancel or a hand-back stops the download and starts nothing (#84).
# Inputs: pytest temporary directory, monkeypatch, the heartbeat action and what is reported.
# Output: pytest pass/fail result.
@pytest.mark.parametrize("action, outcome", [("cancel", "cancelled"), ("yield", "yielded"), ("abandon", None)])
def test_a_job_taken_back_while_its_model_downloads_never_starts(tmp_path: Path, monkeypatch, action, outcome) -> None:

    seen = a_slow_model_fetch(monkeypatch, chunks=200)
    coordinator = FakeCoordinator(offers=[_job_for(tmp_path, f"attempt-{action}-fetch", frames=3)])
    coordinator.heartbeat_action = action
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()

    assert runner._poll_once() is True
    assert _wait_until(runner, lambda: runner.free_slots() == 1, deadline_s=10), "slot never freed"

    # The download stopped at its next chunk rather than running to the end.
    assert seen["stopped"] is True
    assert seen["chunks"] < 200

    # A hand-back is reported as one, a cancel as cancelled; an abandoned lease is
    # MARP's already and is not reported at all.
    assert [result["outcome"] for result in coordinator.results] == ([outcome] if outcome else [])


# _a_crashed_attempt()
# Builds the workspace a training attempt leaves when the machine restarts under it (#91).
# Inputs: the state directory, attempt id, job id, and the spec it was running.
# Output: the path to the last.pt it left.
def _a_crashed_attempt(state_dir: Path, attempt_id: str, job_id: str, spec: dict[str, Any]) -> Path:

    workspace = state_dir / "jobs" / attempt_id
    stored = json.loads(json.dumps(spec))
    stored["params"] = {**stored.get("params", {}), "_job_id": job_id, "_attempt_id": attempt_id}

    weights = workspace / "work" / "train" / "run" / "weights"
    weights.mkdir(parents=True)
    (workspace / "envelope.json").write_text(
        json.dumps({"attempt_id": attempt_id, "spec": stored}), encoding="utf-8"
    )
    (weights / "last.pt").write_bytes(b"21 epochs of training")
    return weights / "last.pt"


# test_a_lost_trainings_checkpoint_survives_the_start(tmp_path)
# Verifies R1 through the real start sequence: the lost job's checkpoint is kept, nothing else.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# #91: the sweep that tidies `jobs/` at start (#65 R6) deleted the only copy of a run
# a Windows restart had stopped after 21 epochs, before anything could resume from it.
def test_a_lost_trainings_checkpoint_survives_the_start(tmp_path: Path) -> None:

    state_dir = tmp_path / "state"
    spec = _job_for(tmp_path, "282")["spec"]
    kept = _a_crashed_attempt(state_dir, "282", "467", spec)
    other_job = _a_crashed_attempt(state_dir, "250", "400", spec)
    (state_dir / "jobs" / "251").mkdir()

    (state_dir / "in-flight.json").write_text(
        json.dumps({"attempts": [{"attempt_id": "282", "worker_id": "worker-for-test", "lease_epoch": 1}]}),
        encoding="utf-8",
    )

    coordinator = FakeCoordinator()
    runner, state = _runner(coordinator, tmp_path)
    runner._check_for_update = lambda force=False: None
    runner._should_exit = True
    runner.run_forever()

    assert kept.is_file(), "the lost training's checkpoint was swept away"
    assert not other_job.exists(), "a checkpoint of a job that was not lost was kept"
    assert sorted(p.name for p in (state_dir / "jobs").iterdir()) == ["282"]
    assert coordinator.results[0]["attempt_id"] == "282"


# test_a_start_before_marp_is_up_waits_for_it(tmp_path, monkeypatch)
# Verifies the 2026-12-10 reboot: MARP was unreachable when the worker started.
# Inputs: pytest temporary directory and monkeypatch.
# Output: pytest pass/fail result.
# The enrolment failure used to end the job thread silently; the worker then
# sat idle and never took its crashed training back.
def test_a_start_before_marp_is_up_waits_for_it(tmp_path: Path, monkeypatch) -> None:

    from marp_inference_worker.jobs import runner as runner_module

    # No real waiting between tries.
    monkeypatch.setattr(runner_module, "_ERROR_BACKOFF_S", 0.0)

    state_dir = tmp_path / "state"
    spec = _job_for(tmp_path, "282")["spec"]
    kept = _a_crashed_attempt(state_dir, "282", "467", spec)
    (state_dir / "in-flight.json").write_text(
        json.dumps({"attempts": [{"attempt_id": "282", "worker_id": "worker-for-test", "lease_epoch": 1}]}),
        encoding="utf-8",
    )

    coordinator = FakeCoordinator()
    runner, state = _runner(coordinator, tmp_path)
    runner._check_for_update = lambda force=False: None

    # MARP refuses the first two enrolments, as it does while it is still down.
    real_enrol = coordinator.enrol
    tries: list[str] = []

    def enrol_once_marp_is_up(*args, **kwargs):

        tries.append("try")
        if len(tries) <= 2:
            raise CoordinatorError("/workers/enrol could not be reached: ConnectError")
        errors.append(state.describe()["last_error"])
        runner._should_exit = True
        return real_enrol(*args, **kwargs)

    errors: list[str | None] = []
    coordinator.enrol = enrol_once_marp_is_up

    runner.run_forever()

    assert len(tries) == 3, "the worker gave up instead of waiting for MARP"
    assert errors and "waiting for MARP" in str(errors[0]), "the wait was not shown in status"
    assert runner.identity.worker_id, "never enrolled"
    assert coordinator.results and coordinator.results[0]["attempt_id"] == "282", "the lost job was never reported"
    assert kept.is_file(), "the crashed training's checkpoint was swept away"


# test_the_job_back_is_offered_its_checkpoint_and_tidies_it_after(tmp_path)
# Verifies R2 and R5 through a real child: the lease finds it, and an ended run removes it.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
def test_the_job_back_is_offered_its_checkpoint_and_tidies_it_after(tmp_path: Path) -> None:

    offer = _job_for(tmp_path, "290")
    offer["job_id"] = "467"
    left = _a_crashed_attempt(tmp_path / "state", "282", "467", offer["spec"])

    coordinator = FakeCoordinator(offers=[offer])
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()

    assert runner._poll_once() is True
    assert runner._jobs_by_slot[0].spec["params"]["local_checkpoints"] == [str(left)]

    assert _wait_until(runner, lambda: len(coordinator.results) == 1), "job never reported"
    assert coordinator.results[0]["outcome"] == "succeeded"
    assert not left.parents[4].exists(), "a finished job left its earlier checkpoint behind"


# test_a_hand_back_keeps_the_checkpoint_it_was_offered(tmp_path)
# Verifies R5's exception: a yield may have uploaded nothing, so the earlier last.pt stays.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
def test_a_hand_back_keeps_the_checkpoint_it_was_offered(tmp_path: Path) -> None:

    offer = _job_for(tmp_path, "290", frames=400, frame_delay_s=0.05)
    offer["job_id"] = "467"
    left = _a_crashed_attempt(tmp_path / "state", "282", "467", offer["spec"])

    coordinator = FakeCoordinator(offers=[offer])
    coordinator.heartbeat_action = lambda count: "continue" if count < 2 else "yield"
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()

    assert runner._poll_once() is True
    assert _wait_until(runner, lambda: bool(coordinator.results))

    assert coordinator.results[0]["outcome"] == "yielded"
    assert left.is_file(), "a hand-back removed the furthest checkpoint the run had"


# test_a_different_job_is_not_offered_the_checkpoint(tmp_path)
# Verifies R2 and R6: a lease for another job gets no local checkpoint.
# Inputs: pytest temporary directory, monkeypatch.
# Output: pytest pass/fail result.
def test_a_different_job_is_not_offered_the_checkpoint(tmp_path: Path) -> None:

    offer = _job_for(tmp_path, "290")
    offer["job_id"] = "468"
    left = _a_crashed_attempt(tmp_path / "state", "282", "467", offer["spec"])

    from marp_inference_worker.jobs.job_spec import AttemptEnvelope

    runner, _ = _runner(FakeCoordinator(), tmp_path)
    params = runner._prepare_job_params(AttemptEnvelope.model_validate(offer), 0)

    assert "local_checkpoints" not in params
    assert left.is_file()


# _a_training_job_mid_run()
# A job whose child is "running" and has just published one epoch's two files.
# Inputs: the runner and the pytest temporary directory.
# Output: the JobProcess, already in a slot, and the two artifact events it emitted.
#
# No child process: the events are folded in exactly as the reader thread folds the
# child's stdout lines, so what is under test is the runner's handling of them -- which
# a real training cannot be made to produce without a GPU (MARP_API#391).
def _a_training_job_mid_run(runner: JobRunner, tmp_path: Path):

    from marp_inference_worker.engines.training_engine import _EPOCH_WEIGHTS_ROLE, _RESUME_ROLE
    from marp_inference_worker.jobs.context import hash_file
    from marp_inference_worker.jobs.job_process import JobProcess

    job = JobProcess(_job_for(tmp_path, "attempt-epochs"), 0, runner._workspace_root)
    job.workspace.mkdir(parents=True)
    job.is_running = lambda: True

    folder = job.workspace / "work" / "epochs"
    folder.mkdir(parents=True)
    emitted = []
    for seq, (role, contents) in enumerate(
        [(_EPOCH_WEIGHTS_ROLE, b"weights after epoch 4"), (_RESUME_ROLE, b"checkpoint after epoch 4")],
        start=40,
    ):
        path = folder / f"epoch0004-{role}.pt"
        path.write_bytes(contents)
        event = {"seq": seq, "kind": "artifact", "at": time.time(), "role": role,
                 "path": str(path), "sha256": hash_file(path), "size_bytes": len(contents), "epoch": 4}
        job._handle_event(event)
        emitted.append(event)

    runner._jobs_by_slot[0] = job
    return job, emitted


# test_each_epochs_files_are_handed_over_while_the_job_runs()
# Verifies MARP_API#391 item 4: per-epoch files go now, and MARP is then told.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Before #391 every file waited for _finish_job, so a run that ended any other way left
# nothing in MARP. Here the job never finishes, and both files must still arrive, each
# followed by an `artifact` event in exactly the contract's payload.
def test_each_epochs_files_are_handed_over_while_the_job_runs(tmp_path: Path) -> None:

    coordinator = FakeCoordinator()
    coordinator.already_have_artifact = False
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()
    job, emitted = _a_training_job_mid_run(runner, tmp_path)

    records = lambda: [event for event in coordinator.events if event["kind"] == "artifact"]
    assert _wait_until(runner, lambda: len(records()) == 2, deadline_s=10.0)

    # Uploaded, in epoch order, while the job is still running and nothing is reported.
    assert [upload["content"] for upload in coordinator.uploads] == [
        b"weights after epoch 4", b"checkpoint after epoch 4",
    ]
    assert coordinator.results == []

    # The contract: {role, sha256, size_bytes, epoch}, under the child's own seq.
    for record, artifact in zip(records(), emitted):
        assert record["seq"] == artifact["seq"]
        assert record["payload"] == {
            "role": artifact["role"], "sha256": artifact["sha256"],
            "size_bytes": artifact["size_bytes"], "epoch": 4,
        }

    # The copies are gone once handed over, and nothing was kept for the end.
    assert not any(Path(artifact["path"]).exists() for artifact in emitted)
    assert job.artifacts == {}

    runner._epoch_handovers.pop(job.attempt_id).close()


# test_a_file_still_uploading_lands_before_the_result()
# Verifies a finishing job's last epoch is recorded before its attempt ends.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# MARP takes no events for an attempt once its result is in, so _finish_job has to
# wait for the hand-over and send its records first.
def test_a_file_still_uploading_lands_before_the_result(tmp_path: Path) -> None:

    calls: list[str] = []

    class SlowUpload(FakeCoordinator):
        def upload_artifact(self, upload_url, path, attempt_id=None):
            time.sleep(0.5)
            super().upload_artifact(upload_url, path, attempt_id)

        def post_events(self, attempt_id, worker_id, lease_epoch, events):
            calls.extend(f"event:{event['kind']}" for event in events)
            super().post_events(attempt_id, worker_id, lease_epoch, events)

        def report_result(self, *args, **kwargs):
            calls.append("result")
            return super().report_result(*args, **kwargs)

    coordinator = SlowUpload()
    coordinator.already_have_artifact = False
    runner, _ = _runner(coordinator, tmp_path)
    runner.ensure_enrolled()
    job, _ = _a_training_job_mid_run(runner, tmp_path)

    # The child exits at once: the runner finds it finished on its first pass.
    job.is_running = lambda: False
    job.terminal = {"outcome": "succeeded", "payload": {}}
    runner._service_running_jobs()

    assert len(coordinator.uploads) == 2
    assert calls.index("result") > max(i for i, call in enumerate(calls) if call == "event:artifact")
    assert calls.count("event:artifact") == 2

    # The end-of-run report is as before: per-epoch files are not named in it.
    assert coordinator.results[0]["artifacts"] == []
    assert runner._epoch_handovers == {}
