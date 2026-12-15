# epoch_handover.py
# Created: 2026-12-15
# Author: Isaac Travers
#
# Hands a running training's per-epoch files to MARP while the training goes on.
# Each finished epoch publishes its weights and its resume point (MARP_API#391), and
# they have to reach MARP straight away rather than at the end of the run: a run that
# is abandoned, crashes or loses power otherwise leaves nothing behind (MARP_API#390).
# One background thread per running job does the offering and uploading, so neither the
# training nor the runner's heartbeat loop waits on a file that can take minutes to send.
# What belongs here is the queue and its thread. How a file is offered and uploaded is
# the runner's, passed in, so this module never talks to the coordinator itself.

# threading runs the hand-overs off the runner's loop and guards the queue.
import threading

# Path removes a per-epoch copy once it has been handed over.
from pathlib import Path

# Any and Callable type the artifact events and the callables passed in.
from typing import Any, Callable


# How long a failed hand-over waits before it is tried again, in seconds.
# The usual cause is MARP or the connection being down, and epochs are long, so
# there is no hurry -- the same reasoning as the runner's own error backoff.
_RETRY_AFTER_S = 30.0


# EpochHandover
# The per-epoch files of one running job, handed over one at a time, in order.
# Built by the runner when a job publishes its first per-epoch file, and closed when
# the job finishes, which waits for everything still queued to have been tried.
class EpochHandover:

    # __init__()
    # Starts the hand-over thread for one job.
    # Inputs: hand_over(artifact) -> {"delivered": bool, ...}, which offers and uploads
    #   one file; landed(artifact), called once a file is in MARP's hands; note(text),
    #   for a warning the operator should see; and a name for the thread.
    # Output: initialized EpochHandover, with its thread running.
    def __init__(
        self,
        hand_over: Callable[[dict[str, Any]], dict[str, Any]],
        landed: Callable[[dict[str, Any]], None],
        note: Callable[[str], None],
        name: str = "epoch-handover",
    ) -> None:

        # The three things the runner supplies, kept so this class never needs it.
        self._hand_over = hand_over
        self._landed = landed
        self._note = note

        # Files waiting, oldest first. Kept in order so a run's epochs land in order.
        self._queue: list[dict[str, Any]] = []

        # Set by close(): nothing more is coming, so each file left gets one last try.
        self._closing = False

        # One condition guards the queue and wakes the thread for new work or a close.
        self._condition = threading.Condition()

        # A daemon, so a worker shutting down is never held by an upload in flight.
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    # submit()
    # Queues one per-epoch artifact event to be handed over.
    # Inputs: the artifact event the child emitted (role, path, sha256, size_bytes, epoch).
    # Output: none.
    def submit(self, artifact: dict[str, Any]) -> None:

        with self._condition:
            self._queue.append(artifact)
            self._condition.notify_all()

    # close()
    # Waits for every queued file to have been handed over or given up on.
    # Inputs: none.
    # Output: none.
    # Use this when the job's child has exited, before its result is reported: MARP
    # refuses events for an attempt that has ended, so they must all be sent first.
    def close(self) -> None:

        with self._condition:
            self._closing = True
            self._condition.notify_all()

        # No timeout, the same as the end-of-run uploads: the runner keeps every lease
        # alive while this waits, and the client's own timeouts end a call that hangs.
        self._thread.join()

    # _run()
    # The thread body: hands over the oldest file, retrying it after a pause on failure.
    # Inputs: none.
    # Output: none. Never raises: a hand-over that fails is a warning, never a crash.
    def _run(self) -> None:

        while True:
            with self._condition:
                while not self._queue and not self._closing:
                    self._condition.wait()

                # Closing with nothing left is the only way out.
                if not self._queue:
                    return

                artifact = self._queue[0]

                # Once closing, nothing will retry, so this try is the last.
                last_try = self._closing

            landed = self._try(artifact)

            if landed or last_try:
                with self._condition:
                    self._queue.pop(0)

                if not landed:
                    self._note(
                        f"gave up handing over {artifact.get('role')} for epoch "
                        f"{artifact.get('epoch')}; it is not recorded in MARP"
                    )

                # The copy was made only to be handed over, and keeping one per epoch
                # would fill the disk on a long run.
                self._discard(artifact)
                continue

            # Head of the line waits, so the epochs still land in order. A close cuts
            # the wait short and gets the file its last try at once.
            with self._condition:
                self._condition.wait_for(lambda: self._closing, timeout=_RETRY_AFTER_S)

    # _try()
    # Offers and uploads one file, and reports it as landed when MARP has it.
    # Inputs: the artifact event.
    # Output: True when the file is in MARP's hands.
    def _try(self, artifact: dict[str, Any]) -> bool:

        try:
            handover = self._hand_over(artifact)
        except Exception as error:
            self._note(
                f"could not hand over {artifact.get('role')} for epoch {artifact.get('epoch')}: "
                f"{type(error).__name__}: {error}"
            )
            return False

        if not handover.get("delivered"):
            self._note(
                f"could not hand over {artifact.get('role')} for epoch {artifact.get('epoch')}: "
                f"{handover.get('error') or 'not delivered'}"
            )
            return False

        # Said only after the bytes are there, so MARP never records a file it lacks.
        try:
            self._landed(artifact)
        except Exception as error:
            self._note(f"could not queue the record of a handed-over file: {type(error).__name__}: {error}")

        return True

    # _discard()
    # Removes a per-epoch copy from disk.
    # Inputs: the artifact event naming it.
    # Output: none. A file that cannot be removed is left for the workspace sweep.
    def _discard(self, artifact: dict[str, Any]) -> None:

        try:
            Path(str(artifact["path"])).unlink(missing_ok=True)
        except (KeyError, OSError):
            pass
