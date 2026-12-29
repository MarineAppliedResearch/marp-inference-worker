# File: frame_prefetch.py
# Created: 2026-12-24
# Author: Isaac Travers
#
# Reads ahead of a frame generator on a background thread, so the next frames
# are decoded on the CPU while the GPU runs the detector on the current one.
# Without it each job alternated -- decode, then detect, then track -- and the
# card sat idle for every decode (Isaac, 2026-12-24: the GPU "as close to 100%
# utilization as possible"). OpenCV releases the interpreter lock while it
# decodes, so the thread really does run alongside the detector.
#
# Belongs here: the read-ahead and its clean shutdown. Not here: what a frame is
# or how a range is sought, which are frame_range_reader's.

# Standard library: the reader thread and the bounded hand-over between them.
import queue
import threading
from typing import Iterable, Iterator, TypeVar

# Whatever the wrapped generator yields; frames, in practice.
T = TypeVar("T")

# Marks the end of the stream on the queue; never a real item.
_END = object()


# _Failure
# Carries an exception from the reader thread to the consumer, which raises it.
class _Failure:

    def __init__(self, error: BaseException) -> None:

        self.error = error


# prefetch()
# Yields the items of `source` in order, read up to `depth` items ahead.
# Inputs: any iterable, and how many items may wait decoded.
# Output: the same items, in the same order.
# An error in `source` is raised in the consumer at the point it was reached.
# Closing the generator -- a job stopping early -- stops the reader too, and
# nothing more is read than the queue already held.
def prefetch(source: Iterable[T], depth: int = 8) -> Iterator[T]:

    # Bounded, so a fast decoder never holds more than `depth` frames in memory.
    items: "queue.Queue[object]" = queue.Queue(maxsize=max(1, depth))
    stop = threading.Event()

    def read() -> None:

        try:
            for item in source:
                # Wait for room, but notice a consumer that has gone away.
                while not stop.is_set():
                    try:
                        items.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    return
            items.put(_END)
        except BaseException as error:
            items.put(_Failure(error))

    # Daemon, so a worker that exits mid-job is never held open by its reader.
    reader = threading.Thread(target=read, name="marp-frame-prefetch", daemon=True)
    reader.start()

    try:
        while True:
            item = items.get()
            if item is _END:
                return
            if isinstance(item, _Failure):
                raise item.error
            yield item
    finally:
        # Stop the reader, and free anything it is blocked putting.
        stop.set()
        while True:
            try:
                items.get_nowait()
            except queue.Empty:
                break
        reader.join(timeout=5)
