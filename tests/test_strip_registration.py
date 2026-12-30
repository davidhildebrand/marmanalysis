"""Tests for strip_registration (registering every mROI strip by itself: opt-in, not the default). Synthetic data
only. What is tested is the part that is ours: applying offsets strip by strip without wrapping, the per-frame
stitch, the strip edges, and the shift limit that makes a narrow strip lose frames. The estimating step calls
suite2p's registration on a recording and is checked outside the test suite against the offsets of the first run."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import strip_registration as sr  # noqa: E402

LY, LX = 20, 40


def offsets(c0, c1, xoff, yoff):
    """Offsets of one strip as estimate saves them: a rigid shift per frame and one nonrigid block that is zero."""
    n = len(xoff)
    return {'yoff': np.asarray(yoff, np.int32), 'xoff': np.asarray(xoff, np.int32),
            'yoff1': np.zeros((n, 1), np.float32), 'xoff1': np.zeros((n, 1), np.float32),
            'yblock': np.array([[0, LY]]), 'xblock': np.array([[0, c1 - c0]]), 'nblocks': np.array([1, 1]),
            'c0': np.array(c0), 'c1': np.array(c1)}


def shifted(img, yoff, xoff):
    """registered[y, x] = raw[y + dy, x + dx], zero where that falls outside the image: no wrap."""
    out = np.zeros_like(img)
    for t in range(img.shape[0]):
        for y in range(LY):
            for x in range(LX):
                yy, xx = y + yoff[t], x + xoff[t]
                if 0 <= yy < LY and 0 <= xx < LX:
                    out[t, y, x] = img[t, yy, xx]
    return out


def test_the_default_registration_is_the_plane_and_this_module_says_why():
    """DH, 2026-12-29: per-strip registration stays built in, is not the default, and the code says what it costs."""
    doc = sr.__doc__
    assert 'NOT THE DEFAULT' in doc and 'MORE FRAMES ARE LOST TO MOTION' in doc
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ('process_with_suite2p.py', 'reshape_mrois_to_planes.py'):
        assert 'strip_registration' not in open(os.path.join(repo, name)).read()      # nothing calls it by default


def test_a_narrow_strip_has_a_small_shift_limit():
    """suite2p searches rigid shifts up to maxregshift x the SMALLER image side: the numbers of
    Cadbury20221016d152643tUTC, where 22% of frames had a strip at its limit and the plane had none."""
    ops = {'maxregshift': 0.1}
    assert sr.shift_limit(ops, 730, 707) == 71            # the whole plane
    assert sr.shift_limit(ops, 730, 146) == 15            # one strip
    assert sr.shift_limit({'maxregshift': 0.25}, 730, 146) == 36
    assert sr.shift_limit({'maxregshift': 0.9}, 730, 146) == 73     # never more than half the smaller side


def test_the_same_offsets_for_every_strip_are_stitch_then_shift():
    rng = np.random.default_rng(0)
    img = rng.normal(100, 20, (3, LY, LX)).astype(np.float32)
    xoff, yoff = [3, -2, 0], [1, 0, -2]
    S = [offsets(0, 20, xoff, yoff), offsets(20, 40, xoff, yoff)]
    pieces = [img[:, :, 0:20], img[:, :, 20:40]]
    plane, collected = sr.stitch_block(pieces, S, slice(0, 3), [None, None], sr.canvas_margins(S, 3), LX)
    expected = shifted(img, yoff, xoff)
    assert np.allclose(plane, expected, atol=1e-3)
    assert np.all((collected > 0.99) == (expected != 0))  # a pixel is covered exactly where the shift stays inside


def test_strips_that_overlap_are_stitched_by_their_shares_which_are_fixed_before_the_shift():
    rng = np.random.default_rng(1)
    img = rng.normal(100, 20, (2, LY, LX)).astype(np.float32)
    share0 = np.clip((24 - np.arange(0, 24) - 0.5) / 8.0, 0, 1).astype(np.float32)     # 1, then down across 16 to 24
    share1 = np.ones(24, np.float32)
    share1[:8] = 1 - share0[16:]
    weights = [np.tile(share0, (LY, 1)), np.tile(share1, (LY, 1))]
    pieces = [img[:, :, 0:24] * weights[0], img[:, :, 16:40] * weights[1]]
    xoff, yoff = [2, -3], [0, 1]
    S = [offsets(0, 24, xoff, yoff), offsets(16, 40, xoff, yoff)]
    plane, collected = sr.stitch_block(pieces, S, slice(0, 2), weights, sr.canvas_margins(S, 2), LX)
    expected = shifted(img, yoff, xoff)
    inside = expected != 0
    assert np.allclose(plane[inside], expected[inside], atol=1e-2)
    assert np.allclose(collected[inside], 1, atol=1e-4)


def test_a_strip_moved_past_its_edge_is_kept_and_nothing_wraps():
    rng = np.random.default_rng(2)
    img = rng.normal(100, 20, (1, LY, LX)).astype(np.float32)
    S = [offsets(0, 20, [-2], [0]), offsets(20, 40, [0], [0])]      # the left strip alone moves two columns right
    pieces = [img[:, :, 0:20], img[:, :, 20:40]]
    plane, collected = sr.stitch_block(pieces, S, slice(0, 1), [None, None], sr.canvas_margins(S, 1), LX)
    assert np.allclose(plane[0, :, 2:20], img[0, :, 0:18], atol=1e-3)           # the left strip, moved
    assert np.allclose(plane[0, :, 22:], img[0, :, 22:], atol=1e-3)             # the right strip, where it was
    # two columns past the left strip's own edge both strips hold data: the mean of the two, nothing is lost
    assert np.allclose(plane[0, :, 20:22], 0.5 * (img[0, :, 18:20] + img[0, :, 20:22]), atol=1e-3)
    assert np.allclose(collected[0, :, 20:22], 2)
    # and the two columns the left strip left behind are EMPTY: its far edge is not rolled onto its near edge
    assert np.all(collected[0, :, 0:2] == 0) and np.all(plane[0, :, 0:2] == 0)


def test_strip_edges_from_the_stitch_record():
    touching = {'overlaps_um': [0.0, 0.0], 'pixel_um': 3.0, 'w_px': 438}
    assert sr.strip_edges(touching, 438.0) == [0, 146, 292, 438]
    gap = {'overlaps_um': [-6.0, -6.0], 'pixel_um': 3.0, 'w_px': 442}          # strips divided mid-gap
    assert sr.strip_edges(gap, 438.0) == [0, 147, 295, 442]
    with pytest.raises(ValueError, match='overlap'):
        sr.strip_edges({'overlaps_um': [7.0], 'pixel_um': 1.0, 'w_px': 285}, 146.0)


def test_masks_follow_suite2p():
    """A cell mask leaves out the pixels another ROI shares and is normalized; a neuropil mask is a plain mean."""
    stat = [{'ypix': np.array([0, 0, 1]), 'xpix': np.array([0, 1, 1]), 'lam': np.array([1.0, 2.0, 1.0]),
             'overlap': np.array([False, False, True]), 'neuropil_mask': np.array([10, 11, 12, 13])},
            {'ypix': np.array([1, 2]), 'xpix': np.array([1, 1]), 'lam': np.array([3.0, 1.0]),
             'overlap': np.array([True, False]), 'neuropil_mask': np.array([20, 21])}]
    Mc, Mn = sr.mask_matrices(stat, 5, 8, allow_overlap=False)
    cells, neuropil = Mc.toarray(), Mn.toarray()
    assert np.allclose(cells[0, [0, 1]], [1 / 3, 2 / 3]) and cells[0].sum() == pytest.approx(1) and cells[0, 9] == 0
    assert cells[1, 17] == pytest.approx(1) and cells[1, 9] == 0
    assert np.allclose(neuropil[0, 10:14], 0.25) and np.allclose(neuropil[1, 20:22], 0.5)
    assert sr.mask_matrices(stat, 5, 8, allow_overlap=True)[0].toarray()[0, 9] == pytest.approx(0.25)
