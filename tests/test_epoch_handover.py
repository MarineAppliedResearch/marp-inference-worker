# test_epoch_handover.py
# Created: 2026-12-15
# Author: Isaac Travers
#
# Tests for the per-epoch hand-over thread in the MARP Inference Worker (MARP_API#391).
# The runner's own tests prove a file goes over and is recorded; these prove what the
# thread does when MARP cannot be reached: it retries, and at the end it gives up
# cleanly instead of hanging the finish or leaving copies on disk.

# time measures that a close does not wait out the retry pause.
import time

# Path builds the per-epoch copies.
from pathlib import Path

# The module under test, for its retry pause, and the thread itself.
from marp_inference_worker.jobs import epoch_handover
from marp_inference_worker.jobs.epoch_handover import EpochHandover


# _a_copy()
# Writes one per-epoch copy and returns its artifact event.
# Inputs: the directory and the epoch.
# Output: the artifact event, as the child emits it.
def _a_copy(directory: Path, epoch: int) -> dict:

    path = directory / f"epoch{epoch:04d}-resume.pt"
    path.write_bytes(b"checkpoint")
    return {"seq": epoch, "role": "resume", "path": str(path), "sha256": "a" * 64,
            "size_bytes": 10, "epoch": epoch}


# test_a_failed_hand_over_is_retried_until_it_lands()
# Verifies a hand-over that fails once goes again, and is recorded once it lands.
# Inputs: pytest temporary directory and monkeypatch.
# Output: pytest pass/fail result.
def test_a_failed_hand_over_is_retried_until_it_lands(tmp_path: Path, monkeypatch) -> None:

    monkeypatch.setattr(epoch_handover, "_RETRY_AFTER_S", 0.05)
    attempts: list[int] = []
    landed: list[int] = []

    # hand_over()
    # MARP unreachable the first time, there the second.
    def hand_over(artifact):
        attempts.append(artifact["epoch"])
        if len(attempts) == 1:
            raise RuntimeError("connection refused")
        return {"delivered": True}

    handover = EpochHandover(hand_over, lambda a: landed.append(a["epoch"]), lambda _text: None)
    artifact = _a_copy(tmp_path, 3)
    handover.submit(artifact)

    deadline = time.monotonic() + 5.0
    while not landed and time.monotonic() < deadline:
        time.sleep(0.01)
    handover.close()

    assert attempts == [3, 3]
    assert landed == [3]
    assert not Path(artifact["path"]).exists()


# test_a_close_gives_each_file_one_last_try_and_then_gives_up()
# Verifies the finish is never held for the retry pause, and nothing is left on disk.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
def test_a_close_gives_each_file_one_last_try_and_then_gives_up(tmp_path: Path) -> None:

    notes: list[str] = []
    landed: list[int] = []

    # The real pause, which a close must cut short.
    handover = EpochHandover(
        lambda _artifact: {"delivered": False, "error": "no upload target"},
        lambda a: landed.append(a["epoch"]),
        notes.append,
    )
    artifact = _a_copy(tmp_path, 5)
    handover.submit(artifact)

    started = time.monotonic()
    handover.close()

    assert time.monotonic() - started < epoch_handover._RETRY_AFTER_S
    assert landed == []
    assert any("gave up" in note and "epoch 5" in note for note in notes)
    assert not Path(artifact["path"]).exists()
