# test_worker_log.py
# Created: 2026-12-29
# Author: Isaac Travers
#
# The worker's log file, and getting it to MARP: nothing secret in it, nothing lost when MARP
# or the worker goes away, and one line for something said a thousand times.
#
# What belongs here: writing lines down and sending them. What a line says is tested where
# it is said.

# json reads the lines kept for MARP.
import json

# threading raises an error nobody catches.
import threading

# Path finds the home folder that must not be written down.
from pathlib import Path

import pytest

from marp_inference_worker.jobs.worker_state import WorkerState
from marp_inference_worker.system import worker_log
from marp_inference_worker.system.worker_log import LOG, LogSender


# state_dir()
# A folder to log in, with the log's files closed and Python's own hooks restored afterwards.
@pytest.fixture
def state_dir(tmp_path, monkeypatch):

    monkeypatch.setattr("sys.excepthook", worker_log.sys.excepthook)
    monkeypatch.setattr("threading.excepthook", threading.excepthook)
    yield tmp_path
    for handler in list(LOG.handlers):
        LOG.removeHandler(handler)
        handler.close()
    for existing in list(LOG.filters):
        LOG.removeFilter(existing)


# text()
# What is in the log file.
def text(state_dir: Path) -> str:

    return (state_dir / "logs" / "worker.log").read_text(encoding="utf-8")


# test_what_the_operator_is_told_is_written_down_and_kept_for_marp()
# Verifies an error stays in the log after the next one has replaced it in /status.
def test_what_the_operator_is_told_is_written_down_and_kept_for_marp(state_dir) -> None:

    outbox = worker_log.start(state_dir)
    state = WorkerState()
    state.note_error("the first thing that went wrong")
    state.note_error("the second")
    state.note("two jobs at a time")

    assert state.describe()["last_error"] == "the second"
    assert "ERROR   the first thing that went wrong" in text(state_dir)
    assert [(line["level"], line["message"]) for line in outbox.waiting()] == [
        ("error", "the first thing that went wrong"), ("error", "the second"), ("info", "two jobs at a time")]


# test_no_secret_and_no_name_reaches_the_log()
# Verifies keys, credentials and the owner's name are taken out before anything is written.
def test_no_secret_and_no_name_reaches_the_log(state_dir) -> None:

    outbox = worker_log.start(state_dir)
    home = str(Path.home())
    LOG.error("could not open https://video.example/Videos/1/stream?static=true&api_key=0123abcdef")
    LOG.error("refused: Authorization: Bearer svc_AbCdEf0123456789")
    LOG.error("no such file: %s", home + "\\AppData\\model.pt")

    everything = text(state_dir) + json.dumps(outbox.waiting()) \
        + (state_dir / "logs" / "worker-unsent.jsonl").read_text(encoding="utf-8")
    for secret in ("0123abcdef", "AbCdEf0123456789", home, home.replace("\\", "\\\\")):
        assert secret not in everything
    assert "api_key=..." in everything and "static=true" in everything


# test_a_line_said_over_and_over_is_written_once()
# Verifies a worker that cannot reach MARP does not fill its log saying so.
def test_a_line_said_over_and_over_is_written_once(state_dir) -> None:

    worker_log.start(state_dir)
    for _ in range(500):
        LOG.error("MARP could not be reached")
    LOG.info("back again")

    assert text(state_dir).count("MARP could not be reached") == 1
    assert "said 499 more times" in text(state_dir)


# test_an_error_nobody_caught_is_in_the_log_with_where_it_happened()
# Verifies the line most worth having is there.
def test_an_error_nobody_caught_is_in_the_log_with_where_it_happened(state_dir) -> None:

    worker_log.start(state_dir)

    def fail() -> None:

        raise RuntimeError("the loop broke")

    thread = threading.Thread(target=fail, name="marp-job-runner")
    thread.start()
    thread.join()

    assert "marp-job-runner stopped on an error" in text(state_dir)
    assert "RuntimeError: the loop broke" in text(state_dir) and "in fail" in text(state_dir)


# test_lines_wait_for_marp_and_outlive_the_worker()
# Verifies nothing is lost while MARP is away, even when the worker is restarted meanwhile.
def test_lines_wait_for_marp_and_outlive_the_worker(state_dir) -> None:

    taken = []

    def away(_lines) -> None:

        raise RuntimeError("could not be reached")

    outbox = worker_log.start(state_dir)
    LOG.info("before the restart")
    LogSender(outbox, away).send_once()

    again = worker_log.start(state_dir)
    LOG.info("after it")
    LogSender(again, taken.extend).send_once()

    assert [line["message"] for line in taken] == ["before the restart", "after it"]
    # Two runs, so the first line of each is not taken for the same line.
    assert taken[0]["seq"] == taken[1]["seq"] == 0 and taken[0]["run"] != taken[1]["run"]
    assert again.waiting() == []
    assert (state_dir / "logs" / "worker-unsent.jsonl").read_text(encoding="utf-8") == ""


# test_a_marp_without_logs_is_left_alone_for_a_while()
# Verifies an older server is not asked every ten seconds, and the lines are kept.
def test_a_marp_without_logs_is_left_alone_for_a_while(state_dir) -> None:

    def older(_lines) -> None:

        raise RuntimeError("/workers/268/logs returned 404: Not Found")

    outbox = worker_log.start(state_dir)
    LOG.info("a line")

    assert LogSender(outbox, older).send_once() == worker_log._UNSUPPORTED_WAIT_S
    assert len(outbox.waiting()) == 1


# test_the_oldest_lines_go_when_too_many_are_waiting()
# Verifies a worker without MARP for a month does not fill the disk.
def test_the_oldest_lines_go_when_too_many_are_waiting(state_dir, monkeypatch) -> None:

    monkeypatch.setattr(worker_log, "_HELD_LINES", 5)
    outbox = worker_log.start(state_dir)
    for number in range(20):
        LOG.info("line %d", number)

    assert [line["message"] for line in outbox.waiting()] == [f"line {n}" for n in range(15, 20)]
