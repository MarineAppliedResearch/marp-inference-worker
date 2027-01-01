# tile_sampler.py
# Created: 2026-12-31
# Author: Isaac Travers
#
# Mosaic tiles cut by the worker while a track is open (MarineAppliedResearch/MARP_API#443).
# MARP used to open the video again for every observation the worker reported, seek to
# its frame and cut the picture. The worker already has that frame decoded, so it keeps
# the tile itself and sends it with the observation.
#
# The observation's frame is only decided when the track ends, by then long decoded and
# gone. So tiles are kept as the track goes, at the moments the counting rules in
# observations.pick_observation_time() would choose, plus a thinned spread along the
# track for the middle-frame fallback. When the track ends, the tile nearest the chosen
# frame is sent, with that tile's own frame number, so MARP records where it came from.
#
# Only picture-keeping belongs here: the crop matches MARP's own thumbnail crop, and the
# counting rules stay in observations.py, which this mirrors frame by frame.

# base64 carries the JPEG inside the JSON live report.
import base64

# Any types the free-form track mappings.
from typing import Any

# OpenCV crops, resizes and encodes; numpy holds the pixels.
import cv2
import numpy as np


# MARP's tile: 320 x 320, JPEG quality 88 (MARP_API config/thumbnails.js).
TILE_SIZE = 320
TILE_QUALITY = 88

# MARP pads the box by a tenth of its size on each side before squaring it.
PAD_FRACTION = 0.10

# The most spread-out tiles kept per track for the middle-frame fallback. When the list
# fills, every other one is dropped and the spacing doubles, so memory stays flat.
MIDDLE_SAMPLES = 32


# cut_tile()
# Cuts one box out of a frame the way MARP cuts its Mosaic tiles.
# Inputs: the BGR frame and a normalized centre-form box (x, y, w, h).
# Output: a TILE_SIZE x TILE_SIZE BGR array.
# Padded, squared about its centre, kept inside the frame, then scaled to cover.
def cut_tile(image: np.ndarray, bbox: Any) -> np.ndarray:

    # Pixel geometry of the box, centre-origin.
    height, width = image.shape[:2]
    cx, cy = float(bbox[0]) * width, float(bbox[1]) * height
    side = max(float(bbox[2]) * width, float(bbox[3]) * height) * (1 + 2 * PAD_FRACTION)

    # The square, clamped to the frame and never less than one pixel.
    left = min(max(0, int(np.floor(cx - side / 2))), width - 1)
    top = min(max(0, int(np.floor(cy - side / 2))), height - 1)
    right = min(width, max(left + 1, int(np.ceil(cx + side / 2))))
    bottom = min(height, max(top + 1, int(np.ceil(cy + side / 2))))
    crop = image[top:bottom, left:right]

    # Cover: scale the short side to the tile, then trim the long side about the centre,
    # which is what sharp's fit 'cover' does for a crop the frame edge made oblong.
    ch, cw = crop.shape[:2]
    scale = TILE_SIZE / min(ch, cw)
    resized = cv2.resize(crop, (max(TILE_SIZE, round(cw * scale)), max(TILE_SIZE, round(ch * scale))),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    rh, rw = resized.shape[:2]
    y0, x0 = (rh - TILE_SIZE) // 2, (rw - TILE_SIZE) // 2
    return resized[y0:y0 + TILE_SIZE, x0:x0 + TILE_SIZE]


# encode_tile()
# Encodes a tile as the JPEG MARP stores.
# Inputs: a BGR tile.
# Output: the JPEG bytes.
def encode_tile(tile: np.ndarray) -> bytes:

    ok, buffer = cv2.imencode(".jpg", tile, [int(cv2.IMWRITE_JPEG_QUALITY), TILE_QUALITY])
    if not ok:
        raise ValueError("the tile could not be encoded as JPEG")
    return buffer.tobytes()


# TileSampler
# Keeps, per open track, the tiles its observation's picture will be chosen from.
# Use one per frame range: observe() every frame, take() when a track is written,
# keep_only() after tracks age out, so a track dropped as too short is forgotten.
class TileSampler:

    # __init__()
    # Inputs: the dataset type, which decides the counting rule (Fish, Invert, ...).
    def __init__(self, data_type: str) -> None:

        # The rule pick_observation_time() applies to this dataset.
        self._rule = ("fish" if data_type in ("Fish", "GULF_Fish")
                      else "invert" if data_type in ("Invert", "GULF_Inverts") else None)

        # Per track: the rule's tile so far, and the thinned spread.
        self._tracks: dict[int, dict[str, Any]] = {}

    # observe()
    # Keeps whatever tiles this frame offers for the tracks on it.
    # Inputs: the decoded frame, its absolute index, and the live tracks with their
    #   track_id and normalized bbox.
    # Output: none.
    def observe(self, image: np.ndarray, frame_index: int, tracks: list[dict[str, Any]]) -> None:

        size = (int(image.shape[1]), int(image.shape[0]))
        for track in tracks:
            state = self._tracks.setdefault(int(track["track_id"]), {
                "rule": None, "best_bottom": -1.0, "seen": 0, "stride": 1, "samples": []})
            bbox = track["bbox_normalized"]

            # The counting rule's moment, frame by frame as pick_observation_time() finds it.
            if self._rule_moment(state, bbox):
                # Kept raw: an invert's best can improve every frame, and encoding each
                # one would cost the worker time for a picture it will mostly replace.
                state["rule"] = (frame_index, cut_tile(image, bbox), size)

            # The spread for the middle-frame fallback, thinned as the track grows.
            if state["seen"] % state["stride"] == 0:
                state["samples"].append((frame_index, encode_tile(cut_tile(image, bbox)), size))
                if len(state["samples"]) > MIDDLE_SAMPLES:
                    state["samples"] = state["samples"][::2]
                    state["stride"] *= 2
            state["seen"] += 1

    # _rule_moment()
    # Whether this frame is where the counting rule would read the track, so far.
    # Inputs: the track's state and this frame's bbox. Output: True to keep its tile.
    # Mirrors pick_observation_time(): a fish's first crossing into the bottom fifth;
    # an invert's lowest bottom edge inside the bottom-centre trapezoid.
    def _rule_moment(self, state: dict[str, Any], bbox: Any) -> bool:

        x, y, h = float(bbox[0]), float(bbox[1]), float(bbox[3])
        if self._rule == "fish":
            return state["rule"] is None and y > 0.8
        if self._rule == "invert" and y >= 0.5:
            half_width = 0.5 * (1 - y)
            bottom = y + h / 2
            if 0.5 - half_width <= x <= 0.5 + half_width and state["best_bottom"] < bottom <= 1.0:
                state["best_bottom"] = bottom
                return True
        return False

    # take()
    # Gives up a finished track's tile: the one kept nearest its observation's frame.
    # Inputs: the track id and the observation's chosen frame.
    # Output: {jpeg_base64, framenum, source_width, source_height}, or None when none was kept.
    def take(self, track_id: int, chosen_frame: int) -> dict[str, Any] | None:

        state = self._tracks.pop(int(track_id), None)
        if state is None:
            return None

        # The rule's tile first, so an exact match on it wins over a spread one.
        kept = ([state["rule"]] if state["rule"] else []) + state["samples"]
        if not kept:
            return None
        frame, tile, size = min(kept, key=lambda entry: abs(entry[0] - int(chosen_frame)))
        jpeg = tile if isinstance(tile, bytes) else encode_tile(tile)
        return {
            "jpeg_base64": base64.b64encode(jpeg).decode("ascii"),
            "framenum": int(frame),
            "source_width": size[0],
            "source_height": size[1],
        }

    # keep_only()
    # Forgets tracks that are no longer open, such as one dropped as too short.
    # Inputs: the ids of the tracks still open. Output: none.
    def keep_only(self, open_ids: set[int]) -> None:

        for track_id in [t for t in self._tracks if t not in open_ids]:
            del self._tracks[track_id]
