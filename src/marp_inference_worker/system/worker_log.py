# worker_log.py
# Created: 2026-12-29
# Author: Isaac Travers
#
# The worker's log: a file on this computer, and the same lines sent to MARP.
# A worker had nowhere to look when something went wrong. It kept one last error in memory,
# which the next one replaced, and on a volunteer's computer nobody could see even that.
#
# Every line goes to `state/logs/worker.log`, which is kept to a fixed size. The same lines
# are sent to MARP a few at a time, and kept on disk until MARP has them, so what a worker
# said before it stopped is sent when it starts again.
#
# What belongs here: writing lines down and getting them to MARP. Deciding what is worth
# saying belongs to whoever says it. A job's own log goes to MARP with the job, not here.

# deque holds the lines MARP has not had yet.
from collections import deque

# datetime stamps a line with the time it was said.
from datetime import datetime, timezone

# json keeps unsent lines on disk.
import json

# logging does the writing, and its handlers the keeping to size.
import logging
from logging.handlers import RotatingFileHandler

# re takes secrets out of a line.
import re

# sys and threading are where Python reports an error nobody caught.
import sys
import threading

# time spaces the sending.
import time

# uuid names one run of the worker.
import uuid

# Path names the log folder.
from pathlib import Path

# Any and Callable type the pieces passed in.
from typing import Any, Callable


# The logger every part of the worker writes to.
LOG = logging.getLogger("marp.worker")

# The log file's size, and how many full ones are kept beside it: 20 MB in all.
_FILE_BYTES = 4 * 1000 * 1000
_FILES_KEPT = 4

# The most lines held for MARP while it cannot be reached. The oldest go first.
_HELD_LINES = 2000

# How many lines go in one request, and how often one goes, in seconds.
_BATCH_LINES = 200
_SEND_EVERY_S = 10.0

# How long to leave a MARP that does not take logs before asking again, in seconds.
_UNSUPPORTED_WAIT_S = 60.0 * 60.0

# The longest one line may be when it is sent. A traceback is a few thousand characters.
_LINE_CHARS = 8000

# How long the same line is counted rather than written again, in seconds.
_REPEAT_S = 10.0 * 60.0


# What must never be written down: a video link's key, a credential, a token header.
_SECRETS = (
    (re.compile(r"(?i)((?:api[_-]?key|access[_-]?token|token|password|secret)=)[^&\s\"']+"), r"\1..."),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+"), r"\1..."),
    (re.compile(r"\b(svc|activate)_[A-Za-z0-9_-]{8,}"), r"\1_..."),
)


# clean()
# Takes secrets, and the name of whoever owns this computer, out of a line.
# Inputs: the text. Output: the text, safe to write down and to send.
# A path such as C:\Users\Somebody\... is all over an error, and whose computer it is is
# not MARP's business.
def clean(text: str) -> str:

    for pattern, instead in _SECRETS:
        text = pattern.sub(instead, text)
    home = str(Path.home())
    for spelling in {home, home.replace("\\", "/"), home.replace("\\", "\\\\")}:
        if len(spelling) > 3:
            text = re.sub(re.escape(spelling), "~", text, flags=re.IGNORECASE)
    return text


# _Clean
# Prepares each line before any handler sees it.
class _Clean(logging.Filter):

    # Takes secrets out, and counts a line said over and over rather than repeating it: a
    # worker that cannot reach MARP says so every thirty seconds, for days if need be.
    def __init__(self) -> None:

        super().__init__()
        self._last: tuple[int, str] | None = None
        self._last_at = 0.0
        self._skipped = 0

    # filter()
    # Inputs: the record. Output: False for a repeat, True otherwise.
    def filter(self, record: logging.LogRecord) -> bool:

        said = record.getMessage()
        if record.exc_info:
            said = f"{said}\n{logging.Formatter().formatException(record.exc_info)}"
            record.exc_info = None
            record.exc_text = None
        said = clean(said)

        now = time.monotonic()
        if (record.levelno, said) == self._last and now - self._last_at < _REPEAT_S:
            self._skipped += 1
            return False
        if self._skipped and (record.levelno, said) == self._last:
            record.msg = f"{said} (said {self._skipped} more times since)"
        elif self._skipped:
            record.msg = f"{said}\n(the line before was said {self._skipped} more times)"
        else:
            record.msg = said
        record.args = None
        self._last, self._last_at, self._skipped = (record.levelno, said), now, 0
        return True


# _Forward
# Passes on what the control page's own server says when something goes wrong in it.
class _Forward(logging.Handler):

    def emit(self, record: logging.LogRecord) -> None:

        LOG.log(record.levelno, "control page: %s", record.getMessage(), exc_info=record.exc_info)


# Outbox
# Lines MARP has not had yet, in memory and on disk.
class Outbox(logging.Handler):

    # Inputs: the file that keeps them between runs.
    def __init__(self, path: Path) -> None:

        super().__init__(level=logging.INFO)
        self._path = path
        self._lines: deque[dict[str, Any]] = deque(maxlen=_HELD_LINES)

        # This run, and the next line's number in it. MARP keys a line on both, so one
        # sent twice is recorded once.
        self._run = uuid.uuid4().hex
        self._next = 0

        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    self._lines.append(json.loads(line))
                except ValueError:
                    # Cut short when the worker was stopped.
                    continue
        except OSError:
            pass

    # emit()
    # Keeps one line. Called by logging, which holds this handler's lock.
    def emit(self, record: logging.LogRecord) -> None:

        try:
            line = {
                "run": self._run,
                "seq": self._next,
                "at": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
                "level": record.levelname.lower(),
                "message": record.getMessage()[:_LINE_CHARS],
            }
            self._next += 1
            self._lines.append(line)
            with self._path.open("a", encoding="utf-8") as kept:
                kept.write(json.dumps(line) + "\n")
        except Exception:
            self.handleError(record)

    # waiting()
    # The next lines to send.
    # Inputs: none. Output: a list, oldest first; empty when MARP has everything.
    def waiting(self) -> list[dict[str, Any]]:

        with self.lock:
            return list(self._lines)[:_BATCH_LINES]

    # sent()
    # Forgets lines MARP has taken.
    # Inputs: the lines, as waiting() gave them. Output: none.
    def sent(self, lines: list[dict[str, Any]]) -> None:

        with self.lock:
            taken = {(line["run"], line["seq"]) for line in lines}
            left = [line for line in self._lines if (line["run"], line["seq"]) not in taken]
            self._lines = deque(left, maxlen=_HELD_LINES)
            try:
                self._path.write_text("".join(json.dumps(line) + "\n" for line in left), encoding="utf-8")
            except OSError:
                # Still on disk, so they may go twice; MARP keeps one.
                pass


# start()
# Starts writing the log.
# Inputs: the worker's state folder, and the file's name.
# Output: the outbox MARP is sent lines from; None for a file that is not sent.
# Use this once, first thing in a process, so nothing it says is lost.
def start(state_dir: Path, name: str = "worker", keep_for_marp: bool = True) -> Outbox | None:

    folder = Path(state_dir) / "logs"
    folder.mkdir(parents=True, exist_ok=True)

    LOG.setLevel(logging.INFO)
    LOG.propagate = False
    for handler in list(LOG.handlers):
        LOG.removeHandler(handler)
        handler.close()
    for existing in list(LOG.filters):
        LOG.removeFilter(existing)
    LOG.addFilter(_Clean())

    written = RotatingFileHandler(folder / f"{name}.log", maxBytes=_FILE_BYTES, backupCount=_FILES_KEPT,
                                  encoding="utf-8")
    written.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    LOG.addHandler(written)

    outbox = None
    if keep_for_marp:
        outbox = Outbox(folder / f"{name}-unsent.jsonl")
        LOG.addHandler(outbox)

        # One of these, however often this is called.
        server = logging.getLogger("uvicorn.error")
        for handler in [h for h in server.handlers if isinstance(h, _Forward)]:
            server.removeHandler(handler)
        server.addHandler(_Forward(level=logging.WARNING))

    # Whatever ends a thread, or the process, is the line most worth having.
    sys.excepthook = lambda kind, error, trace: LOG.critical("the worker stopped on an error", exc_info=(kind, error, trace))
    threading.excepthook = lambda what: LOG.error(
        "%s stopped on an error", what.thread.name if what.thread else "a thread",
        exc_info=(what.exc_type, what.exc_value, what.exc_traceback),
    )
    return outbox


# LogSender
# Sends the outbox to MARP, a batch at a time.
class LogSender:

    # Inputs: the outbox, and send(lines), which posts them and raises when it could not.
    def __init__(self, outbox: Outbox, send: Callable[[list[dict[str, Any]]], Any]) -> None:

        self._outbox = outbox
        self._send = send
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="log-sender", daemon=True)

    # start()
    # Begins sending. Output: this sender.
    def start(self) -> "LogSender":

        self._thread.start()
        return self

    # send_once()
    # Sends one batch.
    # Inputs: none.
    # Output: how long to wait before the next, in seconds.
    # A failure is not itself logged: a line about not being able to send lines would be one
    # more line to send.
    def send_once(self) -> float:

        lines = self._outbox.waiting()
        if not lines:
            return _SEND_EVERY_S
        try:
            self._send(lines)
        except Exception as error:
            # A MARP from before this has no such address. The file on disk still has it all.
            return _UNSUPPORTED_WAIT_S if "returned 404" in str(error) else _SEND_EVERY_S
        self._outbox.sent(lines)
        return 0.0 if len(lines) == _BATCH_LINES else _SEND_EVERY_S

    # _run()
    # Sends until stopped. Runs on its own thread.
    def _run(self) -> None:

        wait = 1.0
        while not self._stop.wait(wait):
            wait = max(self.send_once(), 0.2)

    # stop()
    # Sends what is left, once, and ends.
    def stop(self) -> None:

        self._stop.set()
        self._thread.join(timeout=5.0)
        self.send_once()
