"""Tests for flat_field (the display flat-field of a registered mean image) on synthetic numbers. No real data."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import flat_field as ff


def test_edge_brightness_separates_the_ramp_from_the_fall_off_on_both_parities():
    """The ramp dims one line parity (left edge on even lines, right edge on odd lines), the fall-off dims the
    outermost raw pixels on both. The parity ratio sees only the ramp, so the fall-off is measured against the
    brighter parity just inside."""
    n, dark, level = 120, 5.0, 100.0
    ramp = np.ones((2, n))
    ramp[0, :14] = 0.6 + 0.4 * np.arange(14) / 14.0
    ramp[1, ::-1][:14] = 0.6 + 0.4 * np.arange(14) / 14.0
    fall = np.ones(n)
    fall[:3], fall[::-1][:3] = (0.3, 0.55, 0.87), (0.32, 0.5, 0.9)
    strips = np.empty((3, 40, n))
    strips[:, 0::2], strips[:, 1::2] = dark + level * ramp[0] * fall, dark + level * ramp[1] * fall
    gain_ramp, gain_full, common = ff.edge_brightness(strips, dark)
    assert np.allclose(common, fall, atol=1e-6)
    assert np.allclose(gain_ramp, ramp, atol=1e-6) and np.allclose(gain_full, ramp * fall, atol=1e-6)


def test_column_edge_distance_marks_the_columns_between_two_strips():
    distance, inner = ff.column_edge_distance(22, 3.0, 30.0, [-6.0])          # strips at 0 to 30 and 36 to 66 um
    assert np.isnan(distance[10:12]).all() and np.isfinite(distance[[9, 12]]).all()
    assert np.allclose(distance[[0, 9, 12, 21]], 1.5) and np.allclose(distance[4:6], [13.5, 13.5])
    assert list(inner[[0, 9, 12, 21]]) == [False, True, True, False]


def test_shift_distribution_counts_parity_flips_and_whole_pixel_shifts():
    sy = np.array([[0.0], [1.0], [0.5], [-3.0]])
    sx = np.array([[0.0], [0.0], [0.25], [2.0]])
    h = ff.shift_distribution(sy, sx, max_dx=4)
    assert h.shape == (1, 2, 10) and np.isclose(h.sum(), 1.0)
    assert np.isclose(h[0, 1].sum(), (0 + 1 + 0.5 + 1) / 4.0)                 # share of frames read from the other parity
    assert np.isclose((h.sum(axis=1)[0] * (np.arange(10) - 4)).sum(), (0 + 0 + 0.25 + 2) / 4.0)   # mean x shift


@pytest.mark.parametrize('row_shift', [0.0, 1.0])
def test_dividing_by_the_blended_map_gives_back_the_tissue(row_shift):
    """A mean image that is tissue times the scan's brightness, by line parity. With no motion the divisor is the map
    itself. If every frame was moved by one row, the two parities trade places."""
    rng = np.random.default_rng(0)
    ly, lx = 12, 40
    brightness = np.ones((2, lx))
    brightness[0, :6], brightness[1, -6:] = np.linspace(0.3, 0.9, 6), np.linspace(0.9, 0.3, 6)
    cover = np.ones((2, lx), bool)
    tissue = 50.0 + 20.0 * rng.random((ly, lx))
    seen = brightness[::-1] if row_shift else brightness                     # what each registered line holds
    image = tissue * seen[np.arange(ly) % 2]
    n_frames = 7
    sy, sx = np.full((n_frames, 1), row_shift), np.zeros((n_frames, 1))
    h = ff.shift_distribution(sy, sx, max_dx=2)
    light, share = ff.brightness_per_block(brightness, cover, h, 2, 1)
    assert np.allclose(share, 1.0)
    centres = (np.array([0.5 * ly]), np.array([0.5 * lx]))
    for kind in ('ramp', 'band'):
        by = ff.divisor(kind, light, share, np.ones(lx, bool), centres, (ly, lx), floor=0.15)
        assert np.allclose(image / by, tissue)
    inside = np.ones(lx, bool)
    inside[:3] = False                                                        # 'full' leaves columns outside the strips alone
    by = ff.divisor('full', light, share, inside, centres, (ly, lx), floor=0.15)
    assert np.allclose(by[:, :3], 1.0) and np.allclose((image / by)[:, 3:], tissue[:, 3:])
    with pytest.raises(ValueError):
        ff.divisor('everything', light, share, inside, centres, (ly, lx))


def test_the_boost_never_exceeds_one_over_the_floor():
    brightness = np.full((2, 8), 0.05)
    h = ff.shift_distribution(np.zeros((3, 1)), np.zeros((3, 1)), max_dx=2)
    light, share = ff.brightness_per_block(brightness, np.ones((2, 8), bool), h, 2, 1)
    by = ff.divisor('band', light, share, np.ones(8, bool), (np.array([2.0]), np.array([4.0])), (4, 8), floor=0.2)
    assert np.allclose(by, 0.2)
