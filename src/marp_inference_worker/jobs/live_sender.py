# live_sender.py
# Created: 2026-12-17
# Author: Isaac Travers
#
# Sends a running job's findings to MARP about once a second (MarineAppliedResearch/MARP_API#393).
# The engine finishes each observation the moment it can -- a species track when it ends, a
# habitat stretch when it is settled -- and used to keep them all for the results file at
# the end of the piece, so MARP saw a piece's work in one burst minutes late. This sends
# them as they come, with what the engine is tracking now and how far it has got, so MARP
# writes them at once and the Dive map can show them live.
# The results file is still handed over at the end and is still the record: MARP adds only
# what these reports did not already write. So a report that never arrives loses nothing.
# One thread per running job, so neither the engine nor the runner's 10-second loop waits
# on the network.

# threading runs the sender off the runner's loop.
import threading

# Any and Callable type the reports and the callables passed in.
from typing import Any, Callable


# How often a report goes, in seconds. A second of video takes about that long to process.
_EVERY_S = 1.0

# How long to wait after MARP could not be reached before trying again.
_RETRY_AFTER_S = 5.0


# LiveSender
# Sends one job's live reports until the job finishes.
class LiveSender:

    # __init__()
    # Starts the sender thread for one job.
    # Inputs: take(), which returns the next report or None (JobProcess.take_live);
    #   give_back(rows), for rows MARP did not take (JobProcess.return_live_rows);
    #   send(report), which posts it and raises on failure; note(text), for a warning the
    #   operator should see; and a name for the thread.
    # Output: initialized LiveSender, with its thread running.
    def __init__(
        self,
        take: Callable[[], dict[str, Any] | None],
        give_back: Callable[[list[dict[str, Any]]], None],
        send: Callable[[dict[str, Any]], Any],
        note: Callable[[str], None],
        name: str = "live-sender",
    ) -> None:

        self._take = take
        self._give_back = give_back
        self._send = send
        self._note = note
        self._stop = threading.Event()

        # Set once MARP says it has no such route: an older MARP, which takes the
        # results at the end as it always did. Nothing more is tried for this job.
        self.unsupported = False
        self.sent = 0

        # Said once per job, so a report MARP keeps refusing is seen rather than retried quietly.
        self._failure_noted = False

        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    # _run()
    # Sends whatever is new, every second, until closed.
    def _run(self) -> None:

        while not self._stop.wait(_EVERY_S):
            if not self.send_once() and not self.unsupported:
                self._stop.wait(_RETRY_AFTER_S)
            if self.unsupported:
                return

    # send_once()
    # Sends the next report, if there is one.
    # Inputs: none.
    # Output: False when it could not be delivered, True otherwise.
    def send_once(self) -> bool:

        report = self._take()
        if report is None:
            return True
        try:
            self._send(report)
        except Exception as error:  # noqa: BLE001 -- every failure is handled the same way
            self._give_back(report.get("rows") or [])
            if " 404" in str(error) or "returned 404" in str(error):
                self.unsupported = True
                self._note("MARP does not take live reports; this job's results go at the end")
            elif not self._failure_noted:
                self._failure_noted = True
                self._note(f"a live report did not reach MARP; retrying: {error}")
            return False
        self.sent += 1
        return True

    # close()
    # Stops the thread and sends what is left, once.
    # Inputs: none.
    # Output: none.
    # Use this when the job's child has exited, before the result is reported: MARP takes no
    # live report for an attempt once its result is in.
    def close(self) -> None:

        self._stop.set()
        self._thread.join(timeout=_RETRY_AFTER_S + 2.0)
        if not self.unsupported:
            self.send_once()
