# test_live_reporting.py
# Created: 2026-12-17
# Author: Isaac Travers
#
# Tests for sending a job's findings to MARP while it runs (MarineAppliedResearch/MARP_API#393).
# What they pin:
#   - the tracking engine reports each animal's row the moment its track ends, not at the end
#     of the range, and the rows it reports are exactly the results file's;
#   - while an animal is in view it is reported as being tracked;
#   - the first-undecided frame only moves forward, and ends at the end of the range;
#   - the runner keeps rows MARP did not take and sends them first next time, and stops
#     trying against a MARP without the route.

import json
from pathlib import Path
from types import SimpleNamespace

from marp_inference_worker.jobs.job_process import JobProcess
from marp_inference_worker.jobs.live_sender import LiveSender

# numpy makes the blank frame the fake decoder yields; the tile sampler crops from it.
import numpy as np

# A small blank frame, so the engine's tile sampler has pixels to cut (MARP_API#443).
FRAME = np.zeros((108, 192, 3), dtype=np.uint8)


# _animal()
# One animal crossing the frame for frames 0..59, then nothing.
def _animal(frame_index: int) -> list[dict]:

    if frame_index >= 60:
        return []
    x1 = 200.0 + frame_index * 4.0
    y1 = 300.0 + frame_index * 6.0
    return [{"bbox_xyxy": [x1, y1, x1 + 120.0, y1 + 90.0], "confidence": 0.85, "class_id": 0}]


# test_the_tracking_engine_reports_each_animal_as_its_track_ends()
def test_the_tracking_engine_reports_each_animal_as_its_track_ends(tmp_path: Path, monkeypatch) -> None:

    from marp_inference_worker.engines import tracking_engine
    from marp_inference_worker.media.frame_range_reader import DecodedFrame, VideoGeometry

    reports = []

    class Context:
        def __init__(self):
            self.params = {"model_path": str(tmp_path / "model.pt"), "device": "cpu", "track_buffer": 30}
            self.checkpoint_dir = tmp_path

        def log(self, _message, level="info"):
            return None

        def report_progress(self, *_args, **_kwargs):
            return None

        def report_metrics(self, **_fields):
            return None

        def report_settings(self, _engine, _settings, _ignored):
            return None

        def report_live(self, through_frame, rows=None, tracks=None, growing=None, frame=None):
            reports.append({"through": through_frame, "rows": list(rows or []), "tracks": list(tracks or [])})

        def should_stop(self):
            return False

        def wait_while_paused(self, while_waiting=None):
            return None

        def publish_artifact(self, _path, _kind):
            return "0" * 64

    class Detector:
        def load_weights(self, _path, _device):
            return SimpleNamespace(names={0: "Rockfish"})

        def infer_stream(self, _model, frames, _confidence, _predict_options=None):
            for frame in frames:
                yield SimpleNamespace(frame=frame, detections=_animal(frame.index))

        def unload_all(self):
            return None

    class Capture:
        def release(self):
            return None

    def frame_stream(_capture, _geometry, start, end, on_seek_complete=None):
        on_seek_complete()
        for index in range(start, end):
            yield DecodedFrame(index=index, time_s=index / 25.0, image=FRAME)

    monkeypatch.setattr(tracking_engine, "resolve_device", lambda *_args: "cpu")
    monkeypatch.setattr(tracking_engine, "open_video", lambda _source: (Capture(), VideoGeometry(1920, 1080, 25.0, 200)))
    monkeypatch.setattr(tracking_engine, "iter_frame_range", frame_stream)

    ctx = Context()
    engine = tracking_engine.TrackingEngine()
    engine._detector = Detector()
    engine.run(ctx, {
        "range": {"start_frame": 0, "end_frame": 200},
        "video": {"url": "fake://video", "source_name": "video.mp4"},
        "params": ctx.params,
        "reduction": {"name": "v3_dirpad", "version": "1"},
    })

    written = [json.loads(line) for line in (tmp_path / "observations.jsonl").read_text().splitlines()]
    sent = [row for r in reports for row in r["rows"]]
    assert len(written) == 1
    # Each row sent carries its tile (MARP_API#443); the results file does not.
    assert [{k: v for k, v in row.items() if k != "thumbnail"} for row in sent] == written
    assert sent[0]["thumbnail"]["framenum"] == written[0]["observation_frame"]

    # Sent when the track aged out, 30 frames after the animal left at 59 -- not at 200.
    carrying = next(r for r in reports if r["rows"])
    assert carrying["through"] <= 100

    # While it was in view, it was reported as being tracked, by species.
    assert any(t["comname"] == "Rockfish" for r in reports if r["through"] <= 60 for t in r["tracks"])

    # The first undecided frame only moves forward, to the end of the range.
    throughs = [r["through"] for r in reports]
    assert throughs == sorted(throughs)
    assert throughs[-1] == 200


# _job()
# A JobProcess built without starting a child, for its event handling.
def _job(tmp_path: Path) -> JobProcess:

    return JobProcess(
        envelope={"attempt_id": "7", "worker_id": "3", "lease_epoch": 1,
                  "spec": {"engine": "mock", "range": {"start_frame": 0, "end_frame": 100}}},
        slot_index=0,
        workspace_root=tmp_path,
    )


# test_live_rows_wait_until_marp_takes_them()
def test_live_rows_wait_until_marp_takes_them(tmp_path: Path) -> None:

    job = _job(tmp_path)
    assert job.take_live() is None

    job._handle_event({"kind": "live", "through_frame": 10, "rows": [{"track_id": 1}], "tracks": [{"track_id": 2}]})
    job._handle_event({"kind": "live", "through_frame": 20, "rows": [{"track_id": 3}], "tracks": []})
    report = job.take_live()
    assert report["through_frame"] == 20
    assert report["rows"] == [{"track_id": 1}, {"track_id": 3}]
    assert report["tracks"] == []
    assert job.take_live() is None

    # Not taken: they go first, with whatever came since.
    job.return_live_rows(report["rows"])
    job._handle_event({"kind": "live", "through_frame": 30, "rows": [{"track_id": 4}], "tracks": []})
    again = job.take_live()
    assert again["rows"] == [{"track_id": 1}, {"track_id": 3}, {"track_id": 4}]
    assert again["through_frame"] == 30


# test_the_sender_gives_rows_back_and_stops_against_an_older_marp()
def test_the_sender_gives_rows_back_and_stops_against_an_older_marp(tmp_path: Path) -> None:

    job = _job(tmp_path)
    notes = []
    answers = ["/gpu/attempts/7/live could not be reached: ConnectError", None]
    sent = []

    def send(report):
        answer = answers.pop(0) if answers else None
        if answer:
            raise RuntimeError(answer)
        sent.append(report)

    sender = LiveSender(take=job.take_live, give_back=job.return_live_rows, send=send, note=notes.append)
    sender._stop.set()   # driven by hand below, not by its timer

    job._handle_event({"kind": "live", "through_frame": 10, "rows": [{"track_id": 1}], "tracks": []})
    assert sender.send_once() is False          # MARP unreachable: the row is kept
    assert any("did not reach MARP" in n for n in notes)
    assert sender.send_once() is True
    assert sent[0]["rows"] == [{"track_id": 1}]

    older = LiveSender(take=job.take_live, give_back=job.return_live_rows,
                       send=lambda _r: (_ for _ in ()).throw(RuntimeError("/gpu/attempts/7/live returned 404: Not Found")),
                       note=notes.append)
    older._stop.set()
    job._handle_event({"kind": "live", "through_frame": 20, "rows": [{"track_id": 2}], "tracks": []})
    assert older.send_once() is False
    assert older.unsupported
    assert any("does not take live reports" in n for n in notes)
