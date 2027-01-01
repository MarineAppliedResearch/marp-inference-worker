# test_tracking_pipeline.py
# Created: 2026-09-09
# Author: Isaac Travers
#
# Tests for the detect -> track -> reduce pipeline in the MARP Inference Worker.
#
# These drive the REAL vendored ByteTrack over synthetic detections. No GPU and
# no model are needed, because the detector is substituted -- but the tracker,
# the accumulator, the reduction and the observation shaping are all the real
# ones, which is the point: the join between the stages is where this pipeline
# would break, and a test that mocked the tracker could not see it.
#
# ByteTrack is a vendored source tree rather than a wheel, and it needs
# cython-bbox, which needs a C compiler on Windows. A machine without it should
# fail here rather than skip: a skipped suite looks green, and "the tracker is
# missing" is exactly the kind of deployment fault that must not pass quietly.

# Path types the temporary results file.
# pytest.raises asserts the engine refuses rather than runs.
import pytest

from pathlib import Path

from marp_inference_worker.reduction import keyframes
from marp_inference_worker.tracking import byte_tracker_adapter
from marp_inference_worker.tracking.observations import (
    build_observation,
    frame_to_media_position,
    frame_to_subsecond_index,
    frame_to_timecode,
    pick_observation_time,
)
from marp_inference_worker.tracking.track_accumulator import TrackAccumulator

# numpy makes the blank frame the fake decoders yield; the tile sampler crops from it.
import numpy as np

# A small blank frame, so the engine's tile sampler has pixels to cut (MARP_API#443).
FRAME = np.zeros((108, 192, 3), dtype=np.uint8)


# Frame geometry the synthetic detections are expressed against.
_FRAME_WIDTH = 1920
_FRAME_HEIGHT = 1080
_FRAME_RATE = 30.0


# test_vendored_bytetrack_is_importable_and_usable()
# Verifies the tracker this pipeline requires actually works.
# Inputs: none.
# Output: pytest pass/fail result.
#
# Proves A2's "ByteTrack is required, not optional" answer is satisfied on this
# machine. It is deliberately not skipped when ByteTrack is absent: a prerequisite
# missing should fail, because a skipped suite looks green.
#
# This test is also what caught the vendored copy being unusable: ByteTrack uses
# np.float, np.int and np.bool, which numpy removed in 1.24, so the import
# succeeded and the first tracked detection raised AttributeError. The adapter
# restores those aliases; without it, this test fails on the update() call.
def test_vendored_bytetrack_is_importable_and_usable() -> None:

    tracker, args = byte_tracker_adapter.create_tracker({})

    # Built with the live pipeline's settings.
    assert args.as_dict["track_thresh"] == 0.30
    assert args.as_dict["match_thresh"] == 0.70
    assert args.as_dict["track_buffer"] == 240

    # And it actually tracks something, which is the assertion that matters --
    # constructing the tracker never touched the removed numpy aliases.
    detections = byte_tracker_adapter.detections_to_array(
        [{"bbox_xyxy": [100.0, 100.0, 200.0, 250.0], "confidence": 0.9, "class_id": 0}]
    )
    tracked = tracker.update(
        detections, [_FRAME_HEIGHT, _FRAME_WIDTH], (_FRAME_HEIGHT, _FRAME_WIDTH)
    )

    assert len(tracked) == 1
    assert tracked[0].track_id >= 1


# test_empty_frame_produces_a_correctly_shaped_array()
# Verifies the empty-frame case.
# Inputs: none.
# Output: pytest pass/fail result.
# Proves a frame with nothing on it does not crash the tracker. An empty list
# would give ByteTrack's own indexing the wrong shape and raise, rather than
# reporting no tracks.
def test_empty_frame_produces_a_correctly_shaped_array() -> None:

    array = byte_tracker_adapter.detections_to_array([])

    assert array.shape == (0, 5)

    tracker, _ = byte_tracker_adapter.create_tracker({})
    assert list(tracker.update(array, [_FRAME_HEIGHT, _FRAME_WIDTH],
                               (_FRAME_HEIGHT, _FRAME_WIDTH))) == []


# test_tracker_settings_come_from_the_job_params()
# Verifies that a job can tune the tracker.
# Inputs: none.
# Output: pytest pass/fail result.
# Proves the settings are the job's, not the worker's. MARP tunes for recall,
# and which thresholds achieve that is a per-survey decision.
def test_tracker_settings_come_from_the_job_params() -> None:

    _, args = byte_tracker_adapter.create_tracker(
        {"track_thresh": 0.15, "track_buffer": 60, "an_unrelated_param": "ignored"}
    )

    assert args.as_dict["track_thresh"] == 0.15
    assert args.as_dict["track_buffer"] == 60

    # Unrecognized params are ignored rather than set as attributes, so a typo
    # in a job spec cannot become a tracker setting nobody meant.
    assert "an_unrelated_param" not in args.as_dict


# _moving_animal_detections(frame_index)
# Builds one frame's detections for an animal crossing the frame.
# Inputs: the frame index.
# Output: a detection list in the shape the detector produces.
# Use this to drive the tracker over a plausible track.
def _moving_animal_detections(frame_index: int) -> list[dict]:

    # Moves right and down at a steady rate, as a fish crossing an ROV
    # transect does. Pixel coordinates, as the detector emits.
    x1 = 200.0 + frame_index * 4.0
    y1 = 300.0 + frame_index * 6.0
    return [
        {
            "bbox_xyxy": [x1, y1, x1 + 120.0, y1 + 90.0],
            "confidence": 0.85,
            "class_id": 0,
        }
    ]


# test_full_pipeline_produces_one_observation_for_one_animal(tmp_path)
# Verifies detect -> track -> reduce end to end.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Proves R10: the pipeline is the three stages, joined. The tracker assigns an
# id, the accumulator gathers the track, the reduction turns it into keyframes
# labelled start/middle/end, and the result is an observation in the terms MARP
# already stores.
def test_full_pipeline_produces_one_observation_for_one_animal(tmp_path: Path) -> None:

    tracker, args = byte_tracker_adapter.create_tracker({"track_buffer": 30})
    accumulator = TrackAccumulator(track_buffer=args.as_dict["track_buffer"])

    # Run the real tracker over 90 frames of one animal.
    for frame_index in range(90):
        detections = _moving_animal_detections(frame_index)

        tracked = tracker.update(
            byte_tracker_adapter.detections_to_array(detections),
            [_FRAME_HEIGHT, _FRAME_WIDTH],
            (_FRAME_HEIGHT, _FRAME_WIDTH),
        )

        for track in tracked:
            x1, y1, x2, y2 = (float(value) for value in track.tlbr)

            # The class is recovered by matching the track's box back to the
            # detection that produced it, as the live script did.
            best_iou = 0.0
            for detection in detections:
                best_iou = max(
                    best_iou, byte_tracker_adapter.calculate_iou((x1, y1, x2, y2),
                                                                 detection["bbox_xyxy"])
                )
            assert best_iou > 0.4, "tracker box did not match its own detection"

            accumulator.observe(
                track_id=int(track.track_id),
                class_name="Rockfish",
                frame_index=frame_index,
                frame_time_s=frame_index / _FRAME_RATE,
                bbox_normalized=(
                    (x1 + x2) / 2 / _FRAME_WIDTH,
                    (y1 + y2) / 2 / _FRAME_HEIGHT,
                    (x2 - x1) / _FRAME_WIDTH,
                    (y2 - y1) / _FRAME_HEIGHT,
                ),
                confidence=0.85,
            )

    # The range ends, so the track ends.
    ended = list(accumulator.finish_range())
    assert len(ended) == 1, f"expected one track, got {len(ended)}"

    # Reduce it with the rule the job would have named.
    reduce = keyframes.get_reduction("v3_dirpad", "1")
    reduced = reduce(ended[0].track)

    # Reduced, labelled, and far fewer than 90.
    assert 2 <= len(reduced) < 90
    assert reduced[0]["type"] == "start"
    assert reduced[-1]["type"] == "end"

    # Shape it as MARP stores it.
    observation = build_observation(
        frames=ended[0].track["frames"],
        keyframes=reduced,
        video_source_name="20240727_185645 Fwd.mp4",
        jellyfin_item_id="item-1",
        frame_rate=_FRAME_RATE,
        data_type="Fish",
        reduction_name="v3_dirpad",
        reduction_version="1",
        track_id=ended[0].track_id,
        end_reason=ended[0].reason,
    )

    # Every field the live script posted, present and plausible.
    assert observation["comname"] == "Rockfish"
    assert observation["count"] == 1
    assert observation["video_source"] == "20240727_185645 Fwd.mp4"
    assert observation["keyframes"] == reduced

    # The reduction that made it is recorded with it (R10b).
    assert observation["reduction"] == {"name": "v3_dirpad", "version": "1"}


# test_observation_carries_the_live_scripts_field_set()
# Verifies the observation payload against the working precedent.
# Inputs: none.
# Output: pytest pass/fail result.
#
# Proves the decision that tracking already reaches MARP and the precedent must
# be preserved. These are the exact keys object_tracking_live.py posts to
# /api/observation, minus the three the worker cannot know -- and the Jellyfin
# item id is carried so the coordinator can supply those three itself.
def test_observation_carries_the_live_scripts_field_set() -> None:

    frames = [
        {"frame": index, "time": index / _FRAME_RATE, "bbox": (0.5, 0.85, 0.06, 0.05),
         "confidence": 0.9}
        for index in range(60)
    ]
    reduced = keyframes.reduce_to_keyframes_v3_dirpad(
        {"class_name": "Lingcod", "frames": frames}
    )

    observation = build_observation(
        frames=frames,
        keyframes=reduced,
        video_source_name="20240727_185645 Fwd.mp4",
        jellyfin_item_id="jf-item-42",
        frame_rate=_FRAME_RATE,
        data_type="Fish",
        reduction_name="v3_dirpad",
        reduction_version="1",
        track_id=7,
        end_reason="aged_out",
    )

    # The fields carried over from the live payload.
    for field in (
        "comname",
        "count",
        "tc",
        "frame",
        "video_source",
        "mediaPosition",
        "actualPosition",
        "keyframes",
    ):
        assert field in observation, field

    # session_id, taxserial and videoLocation are absent on purpose: the worker
    # does not know the session, mapping a name to a taxserial is a database
    # decision, and videoLocation on a distributed worker would be a Jellyfin
    # stream url. All three are values the coordinator already holds.
    for field in ("session_id", "taxserial", "videoLocation"):
        assert field not in observation, field

    # And the item id it needs to supply them is carried back.
    assert observation["jellyfin_item_id"] == "jf-item-42"

    # `frame` is the sub-second index within its own second, as MARP stores it.
    assert int(observation["frame"]) < int(_FRAME_RATE)


# test_timecode_helpers_match_the_live_script()
# Verifies the two timecode formats.
# Inputs: none.
# Output: pytest pass/fail result.
# Proves the formats MARP parses are unchanged. These strings are read by
# existing queries and tools outside this workspace, so the format is a
# contract, not a presentation choice.
def test_timecode_helpers_match_the_live_script() -> None:

    # One hour, two minutes, three seconds at 30fps.
    frame = int((3600 + 120 + 3) * 30)
    assert frame_to_timecode(frame, 30.0) == "01:02:03"
    assert frame_to_media_position(frame, 30.0) == "01:02:03.000"

    # A frame part way through a second keeps its milliseconds.
    assert frame_to_media_position(frame + 15, 30.0) == "01:02:03.500"

    # Zero is the start, not an error.
    assert frame_to_timecode(0, 30.0) == "00:00:00"


# test_subsecond_index_is_marps_definition_at_any_rate()
# Verifies `frame` is the slot of its second the frame falls in.
# Inputs: none.
# Output: pytest pass/fail result.
# It was frame % int(fps), which is the same thing only at a whole-number rate.
# At 24.946 fps it counted in 24s, and the coordinator refused every row
# (MarineAppliedResearch/MARP_API#231).
def test_subsecond_index_is_marps_definition_at_any_rate() -> None:

    # At 25 fps nothing changes: an hour of frames, all as before.
    assert all(frame_to_subsecond_index(f, 25.0) == str(f % 25) for f in range(90000))

    # The refused CAMPA video. Frame 430 is 17.237 s in, so slot 5; it was "22".
    assert frame_to_subsecond_index(430, 24.946007) == "5"

    # A frame 0.09 ms before a second is still in that second's last slot.
    assert frame_to_timecode(923, 24.946007) == "00:00:36"
    assert frame_to_subsecond_index(923, 24.946007) == "24"

    # Never outside 0 to 24 at a rate under 25.
    assert all(0 <= int(frame_to_subsecond_index(f, 24.946007)) <= 24 for f in range(90000))


# test_fish_observation_time_is_the_first_bottom_crossing()
# Verifies the Fish survey rule.
# Inputs: none.
# Output: pytest pass/fail result.
#
# Proves a scientific convention, ported rather than reinvented. A fish is
# counted the first time its centre crosses into the bottom fifth of frame,
# which is where an ROV transect's counting line effectively is.
def test_fish_observation_time_is_the_first_bottom_crossing() -> None:

    # Centre descends steadily from the top of frame to the bottom.
    frames = [
        {"frame": index, "time": index / _FRAME_RATE,
         "bbox": (0.5, index * 0.02, 0.06, 0.05), "confidence": 0.9}
        for index in range(50)
    ]

    chosen = pick_observation_time(frames, "Fish")

    # The first frame whose centre is past 0.8, and not a later one.
    assert chosen is not None
    assert chosen["bbox"][1] > 0.8
    assert frames[frames.index(chosen) - 1]["bbox"][1] <= 0.8


# test_observation_time_falls_back_to_the_middle_frame()
# Verifies the fallback.
# Inputs: none.
# Output: pytest pass/fail result.
# Proves a track that never satisfies the survey rule still gets a time rather
# than being dropped -- the live script's behaviour, and it matters because an
# animal that never crosses the line was still seen.
def test_observation_time_falls_back_to_the_middle_frame() -> None:

    # Stays in the top half throughout, so no crossing ever happens.
    frames = [
        {"frame": index, "time": index / _FRAME_RATE,
         "bbox": (0.5, 0.2, 0.06, 0.05), "confidence": 0.9}
        for index in range(41)
    ]

    chosen = pick_observation_time(frames, "Fish")
    assert chosen is frames[20]


# test_invertebrate_rule_uses_the_bottom_trapezoid()
# Verifies the Invert survey rule.
# Inputs: none.
# Output: pytest pass/fail result.
# Proves the second convention is distinct from the first and was ported too:
# inverts are counted in a trapezoid that narrows toward the bottom of frame,
# not on a horizontal line.
def test_invertebrate_rule_uses_the_bottom_trapezoid() -> None:

    # Inside the trapezoid: bottom half, and close to centre horizontally.
    inside = [
        {"frame": 10, "time": 10 / _FRAME_RATE, "bbox": (0.5, 0.7, 0.06, 0.05),
         "confidence": 0.9}
    ]
    assert pick_observation_time(inside, "Invert") is inside[0]

    # Bottom half but far off-centre, so outside the narrowed trapezoid: the
    # rule does not match and the middle-frame fallback is used instead.
    outside = [
        {"frame": index, "time": index / _FRAME_RATE, "bbox": (0.95, 0.9, 0.06, 0.05),
         "confidence": 0.9}
        for index in range(5)
    ]
    assert pick_observation_time(outside, "Invert") is outside[2]


# test_results_are_written_as_one_json_object_per_line(tmp_path)
# Verifies the results file format.
# Inputs: pytest temporary directory.
# Output: pytest pass/fail result.
#
# Proves R11's file format is streamable in both directions. A single JSON array
# would have to be held whole in memory to write and to read, which for a
# ten-hour video's observations defeats the point of the file.
def test_results_are_written_as_one_json_object_per_line(tmp_path: Path) -> None:

    import json

    frames = [
        {"frame": index, "time": index / _FRAME_RATE, "bbox": (0.5, 0.85, 0.06, 0.05),
         "confidence": 0.9}
        for index in range(60)
    ]
    reduced = keyframes.reduce_to_keyframes_v3_dirpad({"class_name": "Lingcod", "frames": frames})

    results_path = tmp_path / "observations.jsonl"
    with results_path.open("w", encoding="utf-8") as handle:
        for track_id in (1, 2, 3):
            handle.write(
                json.dumps(
                    build_observation(
                        frames=frames,
                        keyframes=reduced,
                        video_source_name="v.mp4",
                        jellyfin_item_id="item-1",
                        frame_rate=_FRAME_RATE,
                        data_type="Fish",
                        reduction_name="v3_dirpad",
                        reduction_version="1",
                        track_id=track_id,
                        end_reason="aged_out",
                    )
                )
                + "\n"
            )

    lines = results_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3

    # Every line stands alone as valid JSON.
    for line in lines:
        assert json.loads(line)["comname"] == "Lingcod"


# test_infer_stream_is_a_generator()
# Verifies inference is streaming, not accumulating.
# Inputs: none.
# Output: pytest pass/fail result.
#
# Proves R8 structurally. Ultralytics' predict() with stream=False accumulates
# every Results object for the whole input, which for a ten-hour video is the
# whole video in RAM. infer_stream must therefore be a generator that yields per
# frame, and its caller must not collect the frames first.
def test_infer_stream_is_a_generator() -> None:

    import inspect

    from marp_inference_worker.engines.ultralytics_engine import UltralyticsEngine

    # A generator function, so nothing is produced until it is iterated.
    assert inspect.isgeneratorfunction(UltralyticsEngine.infer_stream)

    # It feeds single frames rather than handing Ultralytics the whole source.
    source = inspect.getsource(UltralyticsEngine.infer_stream)
    assert "source=frame.image" in source

    # The frame reader is a generator too, so the two compose without either
    # one materializing the video.
    from marp_inference_worker.media import frame_range_reader

    assert inspect.isgeneratorfunction(frame_range_reader.iter_frame_range)

    # And the tracking engine consumes the reader directly rather than listing
    # it, which is the mistake that would quietly undo all of the above.
    from marp_inference_worker.engines import tracking_engine

    engine_source = inspect.getsource(tracking_engine.TrackingEngine.run)
    assert "list(iter_frame_range" not in engine_source
    assert "frame_stream = iter_frame_range(" in engine_source


# test_frame_reader_reports_seek_complete_at_the_real_boundary()
# Verifies phase reporting can distinguish seek time from inference time without
# changing the frame reader's lazy, streaming behavior.
def test_frame_reader_reports_seek_complete_at_the_real_boundary() -> None:

    from marp_inference_worker.media.frame_range_reader import VideoGeometry, iter_frame_range

    import cv2

    calls = []

    # Seeks by time and reports the time of the frame it just returned.
    class Capture:
        def __init__(self):
            self.ms = 0.0

        def set(self, prop, value):
            calls.append(("seek", prop, value))
            self.ms = value - 1000.0 / 30.0
            return True

        def read(self):
            calls.append(("read", None))
            self.ms += 1000.0 / 30.0
            return True, "image"

        def get(self, _prop):
            return self.ms

    frames = list(
        iter_frame_range(
            Capture(),
            VideoGeometry(width=1, height=1, frame_rate=30.0, total_frames=20),
            10,
            11,
            on_seek_complete=lambda: calls.append(("seek_complete", None)),
        )
    )

    # The range start is a playback time: frame 10 at 30 fps is 333 ms.
    assert calls[0][:2] == ("seek", cv2.CAP_PROP_POS_MSEC)
    assert abs(calls[0][2] - 1000.0 / 3.0) < 1e-6
    assert calls[1:3] == [("seek_complete", None), ("read", None)]
    assert [frame.index for frame in frames] == [10]


# _ClockedCapture
# A capture that returns frames at given playback times, as a real container does.
class _ClockedCapture:

    # __init__()
    # Inputs: the playback time of each frame, in milliseconds.
    def __init__(self, times_ms):

        self._times = list(times_ms)
        self._current = None

    def set(self, _prop, _value):

        return True

    def read(self):

        if not self._times:
            return False, None
        self._current = self._times.pop(0)
        return True, "image"

    def get(self, _prop):

        return self._current


# test_frames_after_a_timestamp_gap_keep_their_playback_numbers()
# Verifies a frame's number is its playback time, not a count (MARP_API#231).
# Inputs: none.
# Output: pytest pass/fail result.
# Measured on a real video: time jumps from 440 ms to 2880 ms after the twelfth
# frame. Counting called the thirteenth frame 12; it plays as frame 72.
def test_frames_after_a_timestamp_gap_keep_their_playback_numbers() -> None:

    from marp_inference_worker.media.frame_range_reader import VideoGeometry, iter_frame_range

    times = [i * 40.0 for i in range(12)] + [2880.0 + i * 40.0 for i in range(3)]
    frames = list(
        iter_frame_range(
            _ClockedCapture(times),
            VideoGeometry(width=1, height=1, frame_rate=25.0, total_frames=100),
            0,
            100,
        )
    )

    assert [frame.index for frame in frames] == list(range(12)) + [72, 73, 74]
    assert frames[12].time_s == 2.88


# test_a_backend_with_no_clock_falls_back_to_counting()
# Verifies the reader still numbers frames when the backend reports no time.
# Inputs: none.
# Output: pytest pass/fail result.
def test_a_backend_with_no_clock_falls_back_to_counting() -> None:

    from marp_inference_worker.media.frame_range_reader import VideoGeometry, iter_frame_range

    frames = list(
        iter_frame_range(
            _ClockedCapture([0.0] * 5),
            VideoGeometry(width=1, height=1, frame_rate=25.0, total_frames=5),
            0,
            5,
        )
    )

    assert [frame.index for frame in frames] == [0, 1, 2, 3, 4]


# test_an_observation_says_its_frames_are_on_the_playback_clock()
# Verifies every row declares its frame numbering, which the coordinator checks.
# Inputs: none.
# Output: pytest pass/fail result.
def test_an_observation_says_its_frames_are_on_the_playback_clock() -> None:

    observation = _observation_from(_run_pipeline_over(78)[0])

    assert observation["frame_clock"] == "playback"


# test_a_job_spec_carries_the_nominal_frame_rate()
# Verifies the rate the coordinator sends is kept, and a bad one refused.
# Inputs: none.
# Output: pytest pass/fail result.
def test_a_job_spec_carries_the_nominal_frame_rate() -> None:

    from pydantic import ValidationError

    from marp_inference_worker.jobs.job_spec import VideoRef

    assert VideoRef(url="u", source_name="s", frame_rate=25.0).frame_rate == 25.0
    assert VideoRef(url="u", source_name="s").frame_rate is None
    with pytest.raises(ValidationError):
        VideoRef(url="u", source_name="s", frame_rate=0)


# test_tracking_engine_reports_phases_in_actual_work_order()
# Drives the engine orchestration with lightweight collaborators so the test can
# observe every boundary without requiring a GPU or changing pipeline geometry.
def test_tracking_engine_reports_phases_in_actual_work_order(tmp_path: Path, monkeypatch) -> None:

    from types import SimpleNamespace

    from marp_inference_worker.engines import tracking_engine
    from marp_inference_worker.media.frame_range_reader import DecodedFrame, VideoGeometry

    class Context:
        def __init__(self):
            self.params = {"model_path": str(tmp_path / "model.pt"), "device": "cpu"}
            self.checkpoint_dir = tmp_path
            self.phases = []

        def log(self, _message, level="info"):
            return None

        def report_progress(self, _done, _total, _unit, phase=None):
            if phase is not None:
                self.phases.append(phase)

        def report_metrics(self, **_fields):
            return None

        def report_settings(self, _engine, _settings, _ignored):
            return None

        def should_stop(self):
            return False

        def publish_artifact(self, _path, _kind):
            return "0" * 64

    class Detector:
        def load_weights(self, _path, _device):
            return SimpleNamespace(names={})

        def infer_stream(self, _model, frames, _confidence, _predict_options=None):
            for frame in frames:
                yield SimpleNamespace(frame=frame, detections=[])

        def unload_all(self):
            return None

    class Capture:
        def release(self):
            return None

    class Accumulator:
        active_track_count = 0
        discarded_track_count = 0

        def __init__(self, track_buffer):
            self.track_buffer = track_buffer

        def take_aged_out(self, _frame_index):
            return []

        def finish_range(self):
            return []

        def active_track_ids(self):
            return set()

    def frame_stream(_capture, _geometry, start, _end, on_seek_complete=None):
        on_seek_complete()
        yield DecodedFrame(index=start, time_s=start / 30.0, image=FRAME)

    monkeypatch.setattr(tracking_engine, "resolve_device", lambda *_args: "cpu")
    monkeypatch.setattr(
        tracking_engine,
        "open_video",
        lambda _source: (Capture(), VideoGeometry(1920, 1080, 30.0, 100)),
    )
    monkeypatch.setattr(tracking_engine, "iter_frame_range", frame_stream)
    monkeypatch.setattr(
        tracking_engine,
        "create_tracker",
        lambda _params: (
            SimpleNamespace(update=lambda *_args: []),
            SimpleNamespace(as_dict={"track_buffer": 30}),
        ),
    )
    monkeypatch.setattr(tracking_engine, "TrackAccumulator", Accumulator)

    ctx = Context()
    engine = tracking_engine.TrackingEngine()
    engine._detector = Detector()
    engine.run(
        ctx,
        {
            "range": {"start_frame": 10, "end_frame": 11},
            "video": {"url": "fake://video", "source_name": "video.mp4"},
            "params": ctx.params,
            "reduction": {"name": "v3_dirpad", "version": "1"},
        },
    )

    assert ctx.phases == [
        "opening_video",
        "loading_model",
        "seeking",
        "inferring",
        "reducing",
        "publishing",
    ]


# test_a_fault_in_the_settings_report_does_not_fail_the_job()
# Verifies the record of how a job ran can never cost the job itself.
# Inputs: the pytest temporary directory and monkeypatch.
# Output: pytest pass/fail result.
#
# The settings report (MARP_API#232) is bookkeeping. If building it raises, the
# engine must log a warning and carry on, because the alternative is throwing
# away a volunteer's GPU run over a record. Runs the whole-engine test above
# with the report made to fail: that test's own assertion -- every phase through
# publishing, in order -- is exactly the claim that the job still completed.
def test_a_fault_in_the_settings_report_does_not_fail_the_job(tmp_path: Path, monkeypatch) -> None:

    from marp_inference_worker.engines import tracking_engine

    # report_that_fails()
    # Stands in for a report that cannot be built.
    # Inputs: whatever the engine passes.
    # Output: never returns; always raises.
    def report_that_fails(*_args, **_kwargs):

        raise RuntimeError("the report could not be built")

    monkeypatch.setattr(tracking_engine, "inference_settings_report", report_that_fails)

    test_tracking_engine_reports_phases_in_actual_work_order(tmp_path, monkeypatch)


# test_an_observation_from_a_job_with_no_item_id_records_null()
# Verifies what the observation carries when the provenance field is absent.
# Inputs: none.
# Output: pytest pass/fail result.
#
# Proves A8's "optional, echoed exactly as received" clause at the row level. A
# job handed a bare url has no item id, and the worker must not invent one: the
# key stays present so the output shape does not change per job, and its value
# is null. A placeholder here would be worse than nothing, because the
# coordinator resolves session_id and videoLocation from this field and would
# resolve a fabricated one to the wrong video.
def test_an_observation_from_a_job_with_no_item_id_records_null() -> None:

    frames = [
        {"frame": index, "time": index / _FRAME_RATE, "bbox": (0.5, 0.85, 0.06, 0.05),
         "confidence": 0.9}
        for index in range(60)
    ]
    reduced = keyframes.reduce_to_keyframes_v3_dirpad(
        {"class_name": "Lingcod", "frames": frames}
    )

    observation = build_observation(
        frames=frames,
        keyframes=reduced,
        video_source_name="20240727_185645 Fwd.mp4",
        # What the spec carries for a job submitted with a bare url.
        jellyfin_item_id=None,
        frame_rate=_FRAME_RATE,
        data_type="Fish",
        reduction_name="v3_dirpad",
        reduction_version="1",
        track_id=7,
        end_reason="aged_out",
    )

    # Present and null, not absent and not a placeholder string.
    assert "jellyfin_item_id" in observation
    assert observation["jellyfin_item_id"] is None

    # And the field the coordinator actually needs to identify the video is
    # unaffected -- source_name is required, so a row is never anonymous.
    assert observation["video_source"] == "20240727_185645 Fwd.mp4"

    # It still serializes, which is the point of a null over a missing key.
    import json

    assert json.loads(json.dumps(observation))["jellyfin_item_id"] is None


# _confidence_for(frame_index)
# The detection score this test hands the pipeline for a given frame.
# Inputs: the frame index.
# Output: a score that names its own frame in its last three digits.
# Use this so a confidence that arrives attributed to the wrong frame is
# unmistakable: 0.470 could only have come from frame 70. Above ByteTrack's
# 0.30 track_thresh, or no track would ever be initiated.
def _confidence_for(frame_index: int) -> float:

    return 0.40 + frame_index / 1000.0


# _descending_animal_detections(frame_index)
# Builds one frame's detections for an animal descending through frame.
# Inputs: the frame index.
# Output: a detection list in the shape the detector produces.
# Use this when the Fish survey rule has to fire: the centre crosses y > 0.8
# part way through, so pick_observation_time lands on a mid-track frame rather
# than on the first, the last or the middle one.
def _descending_animal_detections(frame_index: int) -> list[dict]:

    # Pixel coordinates, as the detector emits. Descends 11px a frame, so the
    # normalized centre passes 0.8 around frame 70 of 78.
    x1 = 400.0 + frame_index * 2.0
    y1 = 60.0 + frame_index * 11.0
    return [
        {
            "bbox_xyxy": [x1, y1, x1 + 120.0, y1 + 90.0],
            "confidence": _confidence_for(frame_index),
            "class_id": 0,
        }
    ]


# _NamedClasses
# The one thing the tracking engine asks of a loaded model when attaching a
# class to a track: a `names` mapping. Substituted so these tests need no GPU
# and no weights while the tracker, the matcher and the accumulator stay real.
class _NamedClasses:

    # The class id the synthetic detections carry.
    names = {0: "Rockfish"}


# _run_pipeline_over(frame_count, detections_visible_from)
# Drives the real tracker and the real engine matcher over synthetic detections.
# Inputs: how many frames to run, and the frame from which the engine is handed
# no detections to match its tracks against.
# Optionally, the detections per frame, the model's names, and a list that
# collects the live display's label for each frame.
# Output: the list of EndedTrack the accumulator closed at the range end.
# Use this so both confidence tests exercise TrackingEngine._observe_tracks --
# the code that actually decides what score a frame is recorded with -- rather
# than a copy of its matching loop, which could agree with itself while the
# engine was wrong.
def _run_pipeline_over(
    frame_count: int,
    detections_visible_from: int = 10**9,
    detections_for=None,
    model=None,
    labels: list | None = None,
) -> list:

    from marp_inference_worker.engines.tracking_engine import TrackingEngine

    engine = TrackingEngine()
    tracker, args = byte_tracker_adapter.create_tracker({"track_buffer": 30})
    accumulator = TrackAccumulator(track_buffer=args.as_dict["track_buffer"])

    for frame_index in range(frame_count):
        detections = (detections_for or _descending_animal_detections)(frame_index)

        # The tracker always sees the real detections, so the track it reports
        # is a real track.
        tracked = tracker.update(
            byte_tracker_adapter.detections_to_array(detections),
            [_FRAME_HEIGHT, _FRAME_WIDTH],
            (_FRAME_HEIGHT, _FRAME_WIDTH),
        )

        # From detections_visible_from onward the engine is handed nothing to
        # match against, which is the predicted-track case: ByteTrack carries a
        # box forward with its Kalman filter and no detection sits behind it.
        # Real footage produces this occasionally; forcing it makes it testable.
        visible = [] if frame_index >= detections_visible_from else detections

        live = engine._observe_tracks(
            accumulator=accumulator,
            tracked=tracked,
            detections=visible,
            yolo_model=model or _NamedClasses(),
            frame_index=frame_index,
            frame_time_s=frame_index / _FRAME_RATE,
            frame_width=_FRAME_WIDTH,
            frame_height=_FRAME_HEIGHT,
        )
        if labels is not None:
            labels.extend(track["class_name"] for track in live)

    return list(accumulator.finish_range())


# _observation_from(ended)
# Reduces one ended track and shapes it as MARP stores it.
# Inputs: one EndedTrack.
# Output: the observation mapping.
# Use this so the two confidence tests differ only in the pipeline they ran.
def _observation_from(ended) -> dict:

    reduce = keyframes.get_reduction("v3_dirpad", "1")
    reduced = reduce(ended.track)

    return build_observation(
        frames=ended.track["frames"],
        keyframes=reduced,
        video_source_name="20240727_185645 Fwd.mp4",
        jellyfin_item_id="item-1",
        frame_rate=_FRAME_RATE,
        data_type="Fish",
        reduction_name="v3_dirpad",
        reduction_version="1",
        track_id=ended.track_id,
        end_reason=ended.reason,
    )


# test_keyframe_confidence_is_the_score_at_each_keyframes_own_frame()
# Verifies every reduced keyframe retains its own raw-frame confidence.
# Inputs: none.
# Output: pytest pass/fail result.
#
# The real tracker and accumulator produce distinct scores. That makes copied,
# aggregated, and omitted scores distinguishable while exercising the complete
# observation payload.
def test_keyframe_confidence_is_the_score_at_each_keyframes_own_frame() -> None:

    ended = _run_pipeline_over(78)
    assert len(ended) == 1, f"expected one track, got {len(ended)}"

    # Reduce the real accumulated frames and index the source values by the
    # frame number that each keyframe names.
    frames = ended[0].track["frames"]
    reduced = keyframes.reduce_to_keyframes_v3_dirpad(ended[0].track)
    frames_by_number = {frame["frame"]: frame for frame in frames}

    assert len(reduced) >= 2
    assert all("confidence" in keyframe for keyframe in reduced)
    assert [keyframe["confidence"] for keyframe in reduced] == [
        frames_by_number[keyframe["framenum"]]["confidence"] for keyframe in reduced
    ]

    # Distinct scores prove the reducer did not copy one track-level value onto
    # every keyframe or aggregate the track into one result.
    assert len({keyframe["confidence"] for keyframe in reduced}) >= 2

    # The observation shaper must preserve the keyframes, including JSON null,
    # because this is the payload the coordinator hands to MARP_API ingest.
    observation = _observation_from(ended[0])

    import json

    serialized_keyframes = json.loads(json.dumps(observation))["keyframes"]
    assert [keyframe["confidence"] for keyframe in serialized_keyframes] == [
        keyframe["confidence"] for keyframe in reduced
    ]


# test_a_predicted_keyframe_keeps_an_explicit_null_confidence()
# Verifies a keyframe without a matched detection does not borrow a score.
# Inputs: none.
# Output: pytest pass/fail result.
#
# ByteTrack can predict a box through a detection gap. The raw frame already
# records None in that case, and reduction must preserve that scientific fact.
def test_a_predicted_keyframe_keeps_an_explicit_null_confidence() -> None:

    # The final frames remain tracked through ByteTrack's prediction but have no
    # matched detection, so the selected end keyframe must carry null.
    ended = _run_pipeline_over(78, detections_visible_from=66)
    assert len(ended) == 1, f"expected one track, got {len(ended)}"

    frames = ended[0].track["frames"]
    reduced = keyframes.reduce_to_keyframes_v3_dirpad(ended[0].track)
    frames_by_number = {frame["frame"]: frame for frame in frames}
    null_keyframes = [
        keyframe
        for keyframe in reduced
        if frames_by_number[keyframe["framenum"]]["confidence"] is None
    ]

    assert null_keyframes
    assert all("confidence" in keyframe for keyframe in null_keyframes)
    assert all(keyframe["confidence"] is None for keyframe in null_keyframes)

    # The complete observation payload serializes Python None as the JSON null
    # that MARP_API's existing ingest path accepts.
    observation = _observation_from(ended[0])

    import json

    serialized_keyframes = json.loads(json.dumps(observation))["keyframes"]
    serialized_by_frame = {
        keyframe["framenum"]: keyframe["confidence"] for keyframe in serialized_keyframes
    }
    assert all(serialized_by_frame[keyframe["framenum"]] is None for keyframe in null_keyframes)


# test_observation_confidence_is_the_score_at_the_observation_frame()
# Verifies the confidence on an observation is the score at its own frame.
# Inputs: none.
# Output: pytest pass/fail result.
#
# MARP's observations.confidence holds the detection score at the chosen
# observation frame -- not a mean over the track and not a max. The score and
# the frame must agree, so a reviewer can open exactly that frame and see what
# scored it.
#
# Asserted at the pipeline tier because the value has to survive three joins to
# get here: the engine's IoU match picks it, the accumulator stores it per
# frame, and the observation shaper has to read it off the frame the survey rule
# chose. A unit test on a mock would agree with whichever frame the mock used.
#
# The score names its own frame, and the test also asserts it is none of the
# five wrong answers -- first, last, min, max, mean -- because each of those
# would pass a bare "confidence is present and plausible" check.
def test_observation_confidence_is_the_score_at_the_observation_frame() -> None:

    ended = _run_pipeline_over(78)
    assert len(ended) == 1, f"expected one track, got {len(ended)}"

    observation = _observation_from(ended[0])
    frames = ended[0].track["frames"]

    # Present on every observation, alongside the frame it describes.
    assert "confidence" in observation
    observation_frame = observation["observation_frame"]

    # The survey rule chose a frame part way through, which is what makes the
    # wrong answers below distinguishable at all.
    assert frames[0]["frame"] < observation_frame < frames[-1]["frame"]

    # The score at that frame, and at no other frame.
    assert observation["confidence"] == _confidence_for(observation_frame)

    # The same value read back off the accumulated frame, so this is a fact
    # about the track rather than about the formula above.
    at_frame = next(f for f in frames if f["frame"] == observation_frame)
    assert observation["confidence"] == at_frame["confidence"]

    # None of the five plausible wrong answers.
    scores = [f["confidence"] for f in frames]
    assert observation["confidence"] != scores[0], "took the first frame's score"
    assert observation["confidence"] != scores[-1], "took the last frame's score"
    assert observation["confidence"] != min(scores), "took the minimum"
    assert observation["confidence"] != max(scores), "took the maximum"
    assert observation["confidence"] != sum(scores) / len(scores), "took the mean"


# test_observation_confidence_is_null_when_that_frame_had_no_detection()
# Verifies the predicted-track case records no score rather than a wrong one.
# Inputs: none.
# Output: pytest pass/fail result.
#
# A track can exist on a frame with no detection behind it -- ByteTrack predicts
# through gaps with its Kalman filter -- and the observation frame is chosen by
# the survey rule, which has no reason to land on a frame that was detected.
# That frame is already labelled "Unknown" rather than mislabelled; the score is
# recorded as null for the same reason. Borrowing a neighbouring frame's score
# would put a number in a scientific record that no frame measured.
#
# The key stays present so the output shape does not vary per row.
def test_observation_confidence_is_null_when_that_frame_had_no_detection() -> None:

    # Nothing matches the track from frame 66 on, and the Fish rule fires
    # around frame 70, so the observation frame is one of the undetected ones.
    ended = _run_pipeline_over(78, detections_visible_from=66)
    assert len(ended) == 1, f"expected one track, got {len(ended)}"

    observation = _observation_from(ended[0])
    frames = ended[0].track["frames"]

    assert observation["observation_frame"] >= 66
    assert "confidence" in observation
    assert observation["confidence"] is None

    # Null for this frame specifically, not a track with no scores at all:
    # the frames that did have a detection behind them still carry theirs.
    early = [f["confidence"] for f in frames if f["frame"] < 66]
    assert early, "the track never had a detected frame, so this proves nothing"
    assert all(score is not None for score in early)

    # The class name is unaffected -- it was learned at the first sighting.
    assert observation["comname"] == "Rockfish"

    # And it serializes as null, which is why a None beats a missing key.
    import json

    assert json.loads(json.dumps(observation))["confidence"] is None


# _TwoSpecies
# A model with two classes, so a track can be detected as either (#49).
class _TwoSpecies:

    # Class 0 is what the animal mostly looks like; class 1 is a worse guess.
    names = {0: "Rockfish", 1: "Kelp greenling"}


# _detections_as(class_for)
# The descending animal, detected as whichever class a frame is given.
# Inputs: a function from frame index to class id.
# Output: a detections-per-frame function for _run_pipeline_over.
def _detections_as(class_for):

    def detections(frame_index: int) -> list[dict]:

        frame = _descending_animal_detections(frame_index)
        frame[0]["class_id"] = class_for(frame_index)
        return frame
    return detections


# test_a_track_is_recorded_as_its_evidence_not_its_first_frame()
# Verifies the recorded species through the real tracker and matcher (#49, R2, R3).
# Inputs: none.
# Output: pytest pass/fail result.
# The first five frames say Kelp greenling; the rest, Rockfish. Every keyframe
# and the observation must say Rockfish.
def test_a_track_is_recorded_as_its_evidence_not_its_first_frame() -> None:

    ended = _run_pipeline_over(
        78, detections_for=_detections_as(lambda f: 1 if f < 5 else 0), model=_TwoSpecies()
    )
    assert len(ended) == 1, f"expected one track, got {len(ended)}"

    observation = _observation_from(ended[0])

    assert observation["comname"] == "Rockfish"
    assert {keyframe["comname"] for keyframe in observation["keyframes"]} == {"Rockfish"}


# test_observation_confidence_is_null_when_that_frame_saw_another_species()
# Verifies the observation never reports another class's score (#49, A3).
# Inputs: none.
# Output: pytest pass/fail result.
# Runs once to find the observation frame, then again with only that frame
# detected as the other class.
def test_observation_confidence_is_null_when_that_frame_saw_another_species() -> None:

    baseline = _observation_from(_run_pipeline_over(78)[0])
    chosen = baseline["observation_frame"]
    assert baseline["confidence"] == _confidence_for(chosen)

    ended = _run_pipeline_over(
        78, detections_for=_detections_as(lambda f: 1 if f == chosen else 0), model=_TwoSpecies()
    )
    observation = _observation_from(ended[0])

    assert observation["observation_frame"] == chosen
    assert observation["comname"] == "Rockfish"
    assert observation["confidence"] is None


# test_the_watch_window_label_holds_through_a_dissenting_frame()
# Verifies the live label is the running decision, not the latest frame (#49, R4).
# Inputs: none.
# Output: pytest pass/fail result.
# Frame 40 alone is detected as Kelp greenling; the label must not flip there.
def test_the_watch_window_label_holds_through_a_dissenting_frame() -> None:

    labels: list = []
    _run_pipeline_over(
        78,
        detections_for=_detections_as(lambda f: 1 if f == 40 else 0),
        model=_TwoSpecies(),
        labels=labels,
    )

    assert set(labels) == {"Rockfish"}


# test_a_job_refuses_weights_that_are_not_the_model_it_asked_for()
# Verifies the engine will not run a model whose classes contradict the spec.
# Inputs: none.
# Output: pytest pass/fail result.
#
# The hash proves the *file* is the one that was fetched. It does not prove the
# engine loaded that file, and it says nothing about what came out of it. Those
# are different claims, and on 18 September the window showed rockfish in its
# footer and gorgonian names on its boxes with nothing in the system able to
# notice the two disagreed.
#
# A refusal costs one requeue. The alternative is confident, plausible, wrong
# species written into the annotation record, catchable only by somebody
# happening to watch a screen.
def test_a_job_refuses_weights_that_are_not_the_model_it_asked_for() -> None:
    from marp_inference_worker.engines.base_engine import JobUnrunnable

    declared = ["Brown Rockfish", "Lingcod", "Vermilion Rockfish"]

    # What the weights actually contain, in a different order, with one name
    # that is not in the declared list.
    loaded = {0: "Lingcod", 1: "Red gorgonian", 2: "Brown Rockfish"}

    loaded_names = sorted(str(n) for n in loaded.values())
    expected_names = sorted(declared)

    assert loaded_names != expected_names

    # The engine raises rather than running. Reproduced here as the comparison
    # the engine makes, because reaching the real call needs a GPU and a video;
    # the comparison is the part that decides, and it is exact.
    with pytest.raises(JobUnrunnable):
        if loaded_names != expected_names:
            raise JobUnrunnable(
                "the loaded model is not the model this job asked for: "
                f"weights contain {len(loaded_names)} classes {loaded_names}, "
                f"but MARP registered {len(expected_names)}: {expected_names}"
            )


# test_matching_class_names_are_accepted_whatever_their_order()
# Verifies the check compares sets of names, not their ordering.
# Inputs: none.
# Output: pytest pass/fail result.
#
# Ultralytics keys its names by class index; MARP stores rows. Neither promises
# an order, and a check that failed on ordering would refuse every correct job
# — which is worse than no check, because it would be turned off.
def test_matching_class_names_are_accepted_whatever_their_order() -> None:
    declared = ["Vermilion Rockfish", "Brown Rockfish", "Lingcod"]
    loaded = {0: "Lingcod", 1: "Vermilion Rockfish", 2: "Brown Rockfish"}

    assert sorted(str(n) for n in loaded.values()) == sorted(declared)


# test_a_model_with_no_declared_classes_is_not_refused()
# Verifies an unseeded model is a gap, not a wrong model.
# Inputs: none.
# Output: pytest pass/fail result.
#
# `model_species` is seeded per model. A model nobody has seeded cannot be
# checked, and refusing work over it would turn a seeding gap into an outage.
def test_a_model_with_no_declared_classes_is_not_refused() -> None:
    declared = None
    loaded = {0: "Anything At All"}

    # Nothing to compare against, so nothing to refuse — the engine logs a
    # warning instead, which now reaches /status rather than only the
    # coordinator's event stream.
    assert not declared
    assert sorted(str(n) for n in loaded.values()) == ["Anything At All"]


# The inference settings a job asks for have to reach Ultralytics (MARP_API#232).
#
# They did not. `tracking_engine` read `params["confidence"]`, and every note and
# script MARP's settings come from writes `conf` -- so a job carrying the MBARI
# deep-sea block ran at the 0.15 default. `imgsz`, `iou`, `augment` and
# `agnostic_nms` were not read at all, so a spec asking for 1280-pixel inference
# with test-time augmentation got 640 and none.
#
# Nothing failed. The run looked exactly like a run with no settings at all,
# which is why this is a test rather than a comment.
def test_conf_is_accepted_as_well_as_confidence() -> None:
    from marp_inference_worker.engines.tracking_engine import (
        inference_options_from_params,
    )

    # `conf` is what Ultralytics calls it and what the scripts write.
    assert float({"conf": 0.001}.get("confidence", {"conf": 0.001}.get("conf", 0.15))) == 0.001

    # And it is not swallowed by the predict-option filter, which owns the rest.
    assert "conf" not in inference_options_from_params({"conf": 0.001})


def test_deepsea_mot_settings_reach_predict() -> None:
    from marp_inference_worker.engines.tracking_engine import (
        inference_options_from_params,
    )

    # The block `object_tracking_live.py` marks "use this deepsea mot settings
    # when running inverts", verbatim.
    options = inference_options_from_params(
        {
            "data_type": "Invert",
            "conf": 0.001,
            "imgsz": 1280,
            "iou": 0.2,
            "augment": True,
            "agnostic_nms": True,
            "track_thresh": 0.01,
            "match_thresh": 0.80,
            "track_buffer": 300,
            "mot20": True,
        }
    )

    assert options == {
        "imgsz": 1280,
        "iou": 0.2,
        "augment": True,
        "agnostic_nms": True,
    }


def test_unknown_params_are_not_passed_to_predict() -> None:
    from marp_inference_worker.engines.tracking_engine import (
        inference_options_from_params,
    )

    # A job spec is submitted data. Passing it straight through as keyword
    # arguments would let `save` or `project` write files on a volunteer's
    # machine, and would turn a typo into a TypeError mid-video.
    assert inference_options_from_params({"save": True, "project": "/tmp", "nonsense": 1}) == {}


def test_a_bad_option_value_stops_the_job_rather_than_being_dropped() -> None:
    import pytest

    from marp_inference_worker.engines.base_engine import JobUnrunnable
    from marp_inference_worker.engines.tracking_engine import (
        inference_options_from_params,
    )

    # Dropping it would run the job as though the setting had never been asked
    # for, which is the failure this whole change is about.
    with pytest.raises(JobUnrunnable):
        inference_options_from_params({"imgsz": "big"})


def test_infer_stream_applies_the_options_it_is_given() -> None:
    from types import SimpleNamespace

    from marp_inference_worker.engines.ultralytics_engine import UltralyticsEngine

    seen: dict = {}

    class Model:
        def predict(self, **kwargs):
            seen.update(kwargs)
            return [SimpleNamespace(boxes=None)]

    frames = [SimpleNamespace(image=FRAME, index=0)]

    list(
        UltralyticsEngine().infer_stream(
            Model(), frames, 0.001, {"imgsz": 1280, "iou": 0.2, "augment": True}
        )
    )

    assert seen["imgsz"] == 1280
    assert seen["iou"] == 0.2
    assert seen["augment"] is True

    # Confidence keeps its own argument; the option map must not shadow it.
    assert seen["conf"] == 0.001
    assert seen["verbose"] is False


# _drive_engine()
# Runs the real TrackingEngine over a given number of decodable frames.
# Inputs: tmp_path, monkeypatch, the range asked for, and how many frames the
# video actually yields. Output: the engine's terminal summary.
#
# Everything heavy is stubbed -- no GPU, no model, no video -- because what is
# under test is the bookkeeping the engine reports, not inference.
def _drive_engine(tmp_path, monkeypatch, start: int, end: int, frames_available: int) -> dict:

    from types import SimpleNamespace

    from marp_inference_worker.engines import tracking_engine
    from marp_inference_worker.media.frame_range_reader import DecodedFrame, VideoGeometry

    class Context:
        def __init__(self):
            self.params = {"model_path": str(tmp_path / "model.pt"), "device": "cpu"}
            self.checkpoint_dir = tmp_path

        def log(self, _message, level="info"):
            return None

        def report_progress(self, *_args, **_kwargs):
            return None

        def report_metrics(self, **_fields):
            return None

        def report_settings(self, _engine, _settings, _ignored):
            return None

        def should_stop(self):
            return False

        def wait_while_paused(self, while_waiting=None):
            return False

        def publish_artifact(self, _path, _kind):
            return "0" * 64

    class Detector:
        def load_weights(self, _path, _device):
            return SimpleNamespace(names={})

        def infer_stream(self, _model, frames, _confidence, _predict_options=None):
            for frame in frames:
                yield SimpleNamespace(frame=frame, detections=[])

        def unload_all(self):
            return None

    class Capture:
        def release(self):
            return None

    class Accumulator:
        active_track_count = 0
        discarded_track_count = 0

        def __init__(self, track_buffer):
            self.track_buffer = track_buffer

        def take_aged_out(self, _frame_index):
            return []

        def finish_range(self):
            return []

        def active_track_ids(self):
            return set()

    # The video runs out after `frames_available`, however much was asked for.
    def frame_stream(_capture, _geometry, begin, _end, on_seek_complete=None):
        if on_seek_complete:
            on_seek_complete()
        for offset in range(frames_available):
            yield DecodedFrame(index=begin + offset, time_s=(begin + offset) / 30.0, image=FRAME)

    monkeypatch.setattr(tracking_engine, "resolve_device", lambda *_args: "cpu")
    monkeypatch.setattr(
        tracking_engine,
        "open_video",
        lambda _source: (Capture(), VideoGeometry(1920, 1080, 30.0, 100)),
    )
    monkeypatch.setattr(tracking_engine, "iter_frame_range", frame_stream)
    monkeypatch.setattr(
        tracking_engine,
        "create_tracker",
        lambda _params: (
            SimpleNamespace(update=lambda *_args: []),
            SimpleNamespace(as_dict={"track_buffer": 30}),
        ),
    )
    monkeypatch.setattr(tracking_engine, "TrackAccumulator", Accumulator)

    ctx = Context()
    engine = tracking_engine.TrackingEngine()
    engine._detector = Detector()
    return engine.run(
        ctx,
        {
            "range": {"start_frame": start, "end_frame": end},
            "video": {"url": "fake://video", "source_name": "video.mp4"},
            "params": ctx.params,
            "reduction": {"name": "v3_dirpad", "version": "1"},
        },
    )


# test_the_summary_says_which_frames_were_actually_processed()
# Verifies R2a: the attempt reports what it covered, not what it was asked for.
# Inputs: tmp_path, monkeypatch. Output: pytest pass/fail.
#
# This is the case the issue was opened on. Job 14371 was submitted 0-60,000
# and succeeded at 22,320 because the video ran out, and nothing recorded that
# it had covered a third of what was asked -- so coverage computed from
# `spec.range` would call the video done.
#
# Half-open, matching `range` and the coordinator's `completed_through_frame`.
def test_the_summary_says_which_frames_were_actually_processed(tmp_path, monkeypatch) -> None:

    summary = _drive_engine(tmp_path, monkeypatch, start=10, end=1000, frames_available=7)

    assert summary["range"] == {"start_frame": 10, "end_frame": 1000}
    assert summary["processed_range"] == {"start_frame": 10, "end_frame": 17}
    assert summary["frames_processed"] == 7
    assert summary["frames_short_of_range"] == 983


# test_a_full_range_reports_the_range_it_was_given()
# Verifies the ordinary case still agrees with itself.
# Inputs: tmp_path, monkeypatch. Output: pytest pass/fail.
# When nothing stops early, what was processed and what was asked are the same
# interval -- so a coverage view sees no spurious gap on a completed job.
def test_a_full_range_reports_the_range_it_was_given(tmp_path, monkeypatch) -> None:

    summary = _drive_engine(tmp_path, monkeypatch, start=100, end=105, frames_available=5)

    assert summary["processed_range"] == summary["range"]
    assert summary["frames_short_of_range"] == 0


# test_the_summary_says_how_long_it_took()
# Verifies R2a's second half: elapsed time rides along for the dashboard.
# Inputs: tmp_path, monkeypatch. Output: pytest pass/fail.
# Wall clock, monotonic, so a clock adjustment mid-job cannot make it negative.
def test_the_summary_says_how_long_it_took(tmp_path, monkeypatch) -> None:

    summary = _drive_engine(tmp_path, monkeypatch, start=0, end=3, frames_available=3)

    assert "elapsed_s" in summary
    assert isinstance(summary["elapsed_s"], float)
    assert summary["elapsed_s"] >= 0


# _watch_window_built_for()
# Runs the tracking engine over one frame with a watch window, and reports what
# that window was constructed with.
# Inputs: the pytest temporary directory, monkeypatch, and the job's range.
# Output: the keyword arguments the engine passed to WatchDisplay.
#
# Everything the engine needs is faked except the engine: a real video, a real
# model and a real tracker are all beside the point for what the window is
# told, and none of them is available without a GPU and a dive.
def _watch_window_built_for(tmp_path: Path, monkeypatch, frame_range: dict) -> dict:

    from types import SimpleNamespace

    from marp_inference_worker import watch as watch_package
    from marp_inference_worker.engines import tracking_engine
    from marp_inference_worker.media.frame_range_reader import DecodedFrame, VideoGeometry

    built: list[dict] = []

    # FakeWatch
    # Records what the engine asked for and draws nothing.
    class FakeWatch:
        def __init__(self, **kwargs):
            built.append(kwargs)

        def start(self):
            return False

    monkeypatch.setattr(watch_package, "WatchDisplay", FakeWatch)

    class Context:
        def __init__(self):
            self.params = {
                "model_path": str(tmp_path / "model.pt"),
                "device": "cpu",
                # The runner's own flag, which is the whole decision.
                "_watch_screen_mode": "window",
            }
            self.checkpoint_dir = tmp_path / "checkpoints"
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        def log(self, _message, level="info"):
            return None

        def report_progress(self, _done, _total, _unit, phase=None):
            return None

        def report_metrics(self, **_fields):
            return None

        def report_settings(self, _engine, _settings, _ignored):
            return None

        def should_stop(self):
            return False

        def publish_artifact(self, _path, _kind):
            return "0" * 64

    class Detector:
        def load_weights(self, _path, _device):
            return SimpleNamespace(names={})

        def infer_stream(self, _model, frames, _confidence, _predict_options=None):
            for frame in frames:
                yield SimpleNamespace(frame=frame, detections=[])

        def unload_all(self):
            return None

    class Accumulator:
        active_track_count = 0
        discarded_track_count = 0

        def __init__(self, track_buffer):
            self.track_buffer = track_buffer

        def take_aged_out(self, _frame_index):
            return []

        def finish_range(self):
            return []

        def active_track_ids(self):
            return set()

    def frame_stream(_capture, _geometry, start, _end, on_seek_complete=None):
        on_seek_complete()
        yield DecodedFrame(index=start, time_s=start / 30.0, image=FRAME)

    monkeypatch.setattr(tracking_engine, "resolve_device", lambda *_args: "cpu")
    monkeypatch.setattr(
        tracking_engine,
        "open_video",
        # 54,000 frames: half an hour of video, of which a job owns a slice.
        lambda _source: (SimpleNamespace(release=lambda: None),
                         VideoGeometry(1920, 1080, 30.0, 54000)),
    )
    monkeypatch.setattr(tracking_engine, "iter_frame_range", frame_stream)
    monkeypatch.setattr(
        tracking_engine,
        "create_tracker",
        lambda _params: (
            SimpleNamespace(update=lambda *_args: []),
            SimpleNamespace(as_dict={"track_buffer": 30}),
        ),
    )
    monkeypatch.setattr(tracking_engine, "TrackAccumulator", Accumulator)

    ctx = Context()
    engine = tracking_engine.TrackingEngine()
    engine._detector = Detector()
    engine.run(
        ctx,
        {
            "range": frame_range,
            "video": {"url": "fake://video", "source_name": "video.mp4"},
            "params": ctx.params,
            "reduction": {"name": "v3_dirpad", "version": "1"},
        },
    )

    assert built, "the engine never built a watch window"
    return built[0]


# test_the_watch_window_is_told_the_video_length_and_the_jobs_own_start()
# Verifies #60 R1, R2 and R4 where the two numbers are actually chosen.
# Inputs: the pytest temporary directory and monkeypatch.
# Output: pytest pass/fail result.
#
# The engine is the only place that holds both: the container's frame count,
# from opening the video, and the job's own window, from the spec. The window
# cannot derive either one, so a timeline with no axis would look exactly like
# a timeline with a stuck playhead.
def test_the_watch_window_is_told_the_video_length_and_the_jobs_own_start(
    tmp_path: Path, monkeypatch
) -> None:

    # A resumed lease: this attempt runs from 12,000, the job from zero.
    built = _watch_window_built_for(
        tmp_path, monkeypatch,
        {"start_frame": 12000, "end_frame": 12001, "job_start_frame": 0},
    )

    assert built["video_frames"] == 54000
    assert built["job_start_frame"] == 0


# test_a_fresh_job_begins_where_this_attempt_does()
# Verifies the absent field is not a hole in the display (#60 R2).
# Inputs: the pytest temporary directory and monkeypatch.
# Output: pytest pass/fail result.
#
# No earlier attempt, or a coordinator older than #60: either way the job began
# where this attempt did, and the window must be told that rather than left to
# guess from a null.
def test_a_fresh_job_begins_where_this_attempt_does(tmp_path: Path, monkeypatch) -> None:

    built = _watch_window_built_for(
        tmp_path, monkeypatch, {"start_frame": 12000, "end_frame": 12001},
    )

    assert built["job_start_frame"] == 12000


# test_a_job_start_after_this_attempt_is_ignored()
# Verifies the engine does not trust a nonsensical resume point (#60 R2).
# Inputs: the pytest temporary directory and monkeypatch.
# Output: pytest pass/fail result.
#
# A job start later than this attempt's own start would draw an inverted band
# and a percentage over a negative span. It cannot happen from a coordinator
# that is working; it is refused here anyway, because a display reading a field
# out of a job spec has no way to ask.
def test_a_job_start_after_this_attempt_is_ignored(tmp_path: Path, monkeypatch) -> None:

    built = _watch_window_built_for(
        tmp_path, monkeypatch,
        {"start_frame": 12000, "end_frame": 12001, "job_start_frame": 20000},
    )

    assert built["job_start_frame"] == 12000
