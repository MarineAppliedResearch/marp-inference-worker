# test_habitat_live.py
# Created: 2026-12-17
# Author: Isaac Travers
#
# Tests for deciding habitat stretches while a run goes (MarineAppliedResearch/MARP_API#393).
# A stretch reported as settled is written to MARP at once, and the end of the piece writes
# only what was not, matched on substrate and start frame. So a settled stretch has to be
# exactly one the whole range makes: never one that later grows, merges or disappears.

# numpy builds the scores.
import numpy as np
import pytest

from marp_inference_worker.reduction.habitat_stretches import settled_stretches, stretches_for


SUBSTRATES = ["Rock", "Mud", "Sand", "Cobble", "Boulder"]


# rules()
# Decision rules as MARP sends them, the settled stretch rules unless overridden.
def rules(**override):

    base = {
        "substrates": SUBSTRATES,
        "cut_offs": {"Rock": 0.5, "Mud": 0.5, "Sand": 0.5, "Cobble": 0.5, "Boulder": 0.5},
        "samples_per_second": 3, "average_s": 1, "exclusive": [["Mud", "Sand"]],
        "min_stretch_s": 2, "bridge_s": 2,
    }
    return {**base, **override}


# seabed()
# Scores that drift the way a seabed does, so substrates come and go in runs of seconds,
# with a gap in the frames part-way, as a cut between files makes.
def seabed(seconds: int, seed: int):

    rng = np.random.default_rng(seed)
    n = seconds * 3
    times = [round(i / 3 * 1000) for i in range(n)]
    times = [t + (40000 if i >= n // 2 else 0) for i, t in enumerate(times)]
    frames = [round(t * 25 / 1000) for t in times]
    walk = np.cumsum(rng.normal(0, 0.12, size=(n, len(SUBSTRATES))), axis=0)
    scores = 1 / (1 + np.exp(-walk))
    return frames, times, scores


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("override", [{}, {"average_s": 3}, {"bridge_s": 5}, {"min_stretch_s": 6, "average_s": 2}])
# test_a_settled_stretch_is_one_the_whole_range_makes()
def test_a_settled_stretch_is_one_the_whole_range_makes(seed, override):

    frames, times, scores = seabed(240, seed)
    r = rules(**override)
    whole = stretches_for(frames, times, scores, r)
    assert whole, "the scores should make some stretches, or this proves nothing"

    reported = []
    for k in range(1, len(frames) + 1, 4):
        settled, growing, through = settled_stretches(frames[:k], times[:k], scores[:k], r)
        for s in settled:
            assert s in whole
        # Once settled, always settled: what was reported is never taken back.
        assert all(s in settled for s in reported)
        reported = settled
        # Everything before the first unsettled frame is decided.
        assert through is not None and through <= frames[k - 1] + 1
        assert all(s["end_frame"] < through for s in settled)
        assert not any(s in settled for s in growing)

    # By the end most of the range has been settled while it ran, not left for the end.
    assert len(reported) >= len(whole) // 2


# test_nothing_scored_settles_nothing()
def test_nothing_scored_settles_nothing():

    assert settled_stretches([], [], np.zeros((0, len(SUBSTRATES))), rules()) == ([], [], None)
