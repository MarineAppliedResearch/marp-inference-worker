# File: test_frame_prefetch.py
# Created: 2026-12-24
# Author: Isaac Travers
#
# Tests for reading frames ahead on a thread (media/frame_prefetch.py): order is
# kept, an error reaches the consumer, and stopping early stops the reader.

# Standard library: timing the reader and watching its thread.
import threading
import time

# pytest for the raised error.
import pytest

# The read-ahead under test.
from marp_inference_worker.media.frame_prefetch import prefetch


# test_items_come_out_in_order_and_complete()
# Verifies nothing is reordered, dropped or repeated.
def test_items_come_out_in_order_and_complete() -> None:

    assert list(prefetch(range(1000), depth=4)) == list(range(1000))


# test_the_reader_runs_ahead_while_the_consumer_works()
# Verifies decoding overlaps work: the reader fills the queue during a slow step.
def test_the_reader_runs_ahead_while_the_consumer_works() -> None:

    read = []

    def source():
        for i in range(20):
            read.append(i)
            yield i

    stream = prefetch(source(), depth=5)
    assert next(stream) == 0
    time.sleep(0.3)                     # the detector, busy on frame 0
    # Frame 0 was taken, and up to five more decoded meanwhile.
    assert len(read) >= 5
    stream.close()


# test_an_error_in_the_source_reaches_the_consumer()
# Verifies a failed decode fails the job where it happened, not silently.
def test_an_error_in_the_source_reaches_the_consumer() -> None:

    def source():
        yield 1
        raise OSError("decoder failed")

    stream = prefetch(source(), depth=2)
    assert next(stream) == 1
    with pytest.raises(OSError, match="decoder failed"):
        next(stream)


# test_stopping_early_stops_the_reader()
# Verifies a job that stops does not leave a thread decoding the rest of the video.
def test_stopping_early_stops_the_reader() -> None:

    read = []

    def source():
        for i in range(100000):
            read.append(i)
            yield i

    stream = prefetch(source(), depth=3)
    assert next(stream) == 0
    stream.close()
    time.sleep(0.5)
    count = len(read)
    time.sleep(0.3)
    assert len(read) == count            # nothing more read after stopping
    assert count < 20
    assert not any(t.name == "marp-frame-prefetch" and t.is_alive() for t in threading.enumerate())
