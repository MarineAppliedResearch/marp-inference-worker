# test_tile_sampler.py
# Created: 2027-01-01
# Author: Isaac Travers
#
# Tests for the tiles the worker cuts while a track is open (MarineAppliedResearch/MARP_API#443).
# The tile must come from the frame the counting rule picks, so these feed one track to
# both the sampler and observations.pick_observation_time() and compare frame numbers.
# No GPU, no video: frames are synthetic arrays.

# base64 decodes the tile; random makes tracks that wander.
import base64
import random

# OpenCV reads the tile back; numpy makes frames.
import cv2
import numpy as np

# The sampler under test, and the rule it must agree with.
from marp_inference_worker.tracking.observations import pick_observation_time
from marp_inference_worker.tracking.tile_sampler import MIDDLE_SAMPLES, TILE_SIZE, TileSampler


# A blank 1920 x 1080 frame, shared; the sampler only reads it.
FRAME = np.zeros((1080, 1920, 3), dtype=np.uint8)


# run_track()
# Feeds one track through a sampler frame by frame, as the engine does.
# Inputs: the dataset type and the track's boxes, one per frame from frame 100.
# Output: (the sampler's tile, the frame pick_observation_time chose).
def run_track(data_type, boxes):

    sampler = TileSampler(data_type)
    frames = []
    for offset, box in enumerate(boxes):
        index = 100 + offset
        sampler.observe(FRAME, index, [{"track_id": 7, "bbox_normalized": box}])
        frames.append({"frame": index, "bbox": box})
    chosen = pick_observation_time(frames, data_type)["frame"]
    return sampler.take(7, chosen), chosen


# A fish's tile is from the frame it first crosses into the bottom fifth.
def test_fish_tile_is_the_counted_frame():

    boxes = [(0.5, 0.3 + i * 0.01, 0.05, 0.05) for i in range(80)]
    tile, chosen = run_track("Fish", boxes)
    assert tile["framenum"] == chosen


# An invert's tile is from its lowest bottom edge inside the trapezoid, even when
# the track wanders in and out of it.
def test_invert_tile_is_the_counted_frame():

    rng = random.Random(4)
    boxes = [(0.5 + rng.uniform(-0.2, 0.2), 0.4 + i * 0.004, 0.06, 0.06) for i in range(150)]
    tile, chosen = run_track("Invert", boxes)
    assert tile["framenum"] == chosen


# With no counting rule, the tile is the spread sample nearest the middle frame, and
# its own frame number is what is sent.
def test_other_types_send_the_nearest_sample_with_its_own_frame():

    boxes = [(0.5, 0.5, 0.05, 0.05)] * 1000
    tile, chosen = run_track("Other", boxes)
    # Thinning keeps at most MIDDLE_SAMPLES, so samples sit under 1000 / 16 frames apart.
    assert abs(tile["framenum"] - chosen) <= 1000 // (MIDDLE_SAMPLES // 2) // 2


# The tile is a 320 x 320 JPEG and names the frame size it was cut from.
def test_tile_is_a_marp_sized_jpeg():

    tile, _ = run_track("Fish", [(0.99, 0.95, 0.3, 0.3)] * 3)
    image = cv2.imdecode(np.frombuffer(base64.b64decode(tile["jpeg_base64"]), np.uint8), cv2.IMREAD_COLOR)
    assert image.shape[:2] == (TILE_SIZE, TILE_SIZE)
    assert (tile["source_width"], tile["source_height"]) == (1920, 1080)


# A track dropped before it is written leaves nothing behind.
def test_keep_only_forgets_closed_tracks():

    sampler = TileSampler("Fish")
    sampler.observe(FRAME, 1, [{"track_id": 1, "bbox_normalized": (0.5, 0.9, 0.1, 0.1)}])
    sampler.keep_only(set())
    assert sampler.take(1, 1) is None
