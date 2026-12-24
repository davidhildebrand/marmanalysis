"""Tests for the opt-in per-ROI seam distance (mroi_geometry.roi_seam_distance, response_matrix.roi_seam_distance_um):
where every ROI sits relative to the seams between neighbouring strips, for planes stitched by cut and butt and for
--undistort planes. Synthetic ground truth, plus one real-session case that is skipped when the session is not on
this machine."""
import inspect
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import mroi_geometry as mg  # noqa: E402
import paths  # noqa: E402
import response_matrix as rm  # noqa: E402
import sessionio  # noqa: E402
from test_roi_positions import FILL, N_PX, WIDTH, fake_md, fake_ops  # noqa: E402


def roi(cols, rows=(10, 11)):
    xx, yy = np.meshgrid(np.asarray(cols), np.asarray(rows))
    return {'xpix': xx.ravel(), 'ypix': yy.ravel()}


def session_folder(tmp_path):
    session = str(tmp_path / 'Animal' / '20240101d' / '120000tUTC_SP_test')
    os.makedirs(session)
    return session


def test_seams_of_strips_laid_edge_to_edge(tmp_path):
    """Header layout, nothing cut: the seam is the line where two strips touch, between the last column of one and
    the first column of the next."""
    g = mg.plane_geometry(session_folder(tmp_path), fake_ops(3, N_PX, 0), md=fake_md(3))
    half = 0.5 * WIDTH / N_PX
    np.testing.assert_allclose(g['seams_um'], np.array([WIDTH, 2 * WIDTH]) - half)
    np.testing.assert_allclose(g['field_edges_um'], np.array([0.0, 3 * WIDTH]) - half)
    last, first = N_PX - 1, N_PX                                    # last column of strip 0, first column of strip 1
    for seam in g['seams_um'][:1]:
        assert g['x_um'][last] < seam < g['x_um'][first]
        assert abs((seam - g['x_um'][last]) - 0.5 * g['dx_um'][last]) < 0.05
    rois = [roi([last - 2, last - 1, last]), roi([first, first + 1, first + 2]), roi([last - 1, last, first, first + 1]),
            roi([N_PX + N_PX // 2 - 1, N_PX + N_PX // 2]), roi([0, 1, 2]), roi([2 * N_PX + 3, 2 * N_PX + 4])]
    d = mg.roi_seam_distance(rois, g)
    np.testing.assert_array_equal(d['seam_side'][[0, 1, 4, 5]], [-1, 1, -1, 1])
    np.testing.assert_array_equal(d['seam_index'][[0, 1, 2, 4, 5]], [0, 0, 0, 0, 1])
    np.testing.assert_array_equal(d['spans_seam'], [False, False, True, False, False, False])
    assert d['seam_um'][0] < 2.0 and d['seam_um'][1] < 2.0 and d['seam_um'][2] < 1.0
    assert abs(d['seam_um'][3] - 0.5 * WIDTH) < 1.5                  # the middle of a strip is half a strip from a seam
    for i, r in enumerate(rois):                                    # the centroid is the TRUE one: pixels at their columns
        cx = g['x_um'][r['xpix']].mean()
        assert abs(d['seam_um'][i] - np.abs(cx - g['seams_um']).min()) < 1e-9
    assert d['field_edge_um'][4] < 2.0 and abs(d['field_edge_um'][3] - 1.5 * WIDTH) < 1.5


def test_seam_of_strips_that_overlap_is_the_middle_of_the_overlap(tmp_path):
    """Strips that overlap, cut by exactly what they showed twice: the kept columns are contiguous, and the boundary
    between them is the middle of the shared tissue."""
    md = fake_md()
    md['mrois'].update(overlap=True, overlap_px=12)
    g = mg.plane_geometry(session_folder(tmp_path), fake_ops(5, N_PX, 12), md=md)
    first = np.flatnonzero(np.diff(g['strip'])) + 1                  # first kept column of strips 1..4
    boundary = 0.5 * (g['x_um'][first - 1] + 0.5 * g['dx_um'][first - 1] + g['x_um'][first] - 0.5 * g['dx_um'][first])
    np.testing.assert_allclose(g['seams_um'], boundary, atol=0.05)
    assert np.all(np.diff(g['seams_um']) > WIDTH - 8.0) and np.all(np.diff(g['seams_um']) < WIDTH - 6.0)
    d = mg.roi_seam_distance([roi([c - 2, c - 1]) for c in first] + [roi([c, c + 1]) for c in first], g)
    np.testing.assert_array_equal(d['seam_side'], [-1] * 4 + [1] * 4)
    np.testing.assert_array_equal(d['seam_index'], [0, 1, 2, 3] * 2)
    assert np.all(d['seam_um'] < 1.5) and not d['spans_seam'].any()
    assert mg.roi_seam_distance([roi([first[2] - 1, first[2]])], g)['spans_seam'][0]


def test_one_strip_has_no_seam(tmp_path):
    g = mg.plane_geometry(session_folder(tmp_path), fake_ops(1, N_PX, 0), md=fake_md(1))
    d = mg.roi_seam_distance([roi([5, 6]), roi([70, 71])], g)
    assert np.all(np.isinf(d['seam_um'])) and not d['seam_side'].any() and np.all(d['seam_index'] == -1)
    assert not d['spans_seam'].any() and d['field_edge_um'][0] < 7.0


def test_an_undistorted_movie_needs_its_stitch_record(tmp_path):
    """An --undistort plane has evenly spaced columns. Where its strips meet is only known from the overlaps the
    stitch used: from the stitch record next to the movie, or given. Without them there is no silent answer."""
    session = session_folder(tmp_path)
    overlaps = [5.0, 6.0, 5.5, 6.5]
    w_px = int(round(5 * WIDTH - sum(overlaps)))
    ops = {'Lx': w_px, 'h5py': '/x/rec_00001_preprocd_undist_crossfade.h5'}
    bare = mg.plane_geometry(session, ops, md=fake_md())
    assert 'seams_um' not in bare
    with pytest.raises(ValueError, match='stitch'):
        mg.roi_seam_distance([roi([3, 4])], bare)
    left = np.concatenate([[0.0], np.cumsum(WIDTH - np.array(overlaps))])
    seams = 0.5 * (left[:-1] + WIDTH + left[1:]) - 0.5             # column j is centred at (j + 0.5) um
    given = mg.plane_geometry(session, ops, md=fake_md(), overlaps_um=overlaps)
    np.testing.assert_allclose(given['seams_um'], seams)
    with open(os.path.join(session, 'rec_00001_preprocd_undist_crossfade_stitch.json'), 'w') as f:
        json.dump({'pixel_um': 1.0, 'overlaps_um': overlaps, 'w_px': w_px}, f)
    g = mg.plane_geometry(session, ops, md=fake_md())
    np.testing.assert_allclose(g['seams_um'], seams)
    np.testing.assert_allclose(g['field_edges_um'], [-0.5, left[-1] + WIDTH - 0.5])
    s = int(round(seams[1]))
    d = mg.roi_seam_distance([roi([s - 6, s - 5, s - 4]), roi([s + 4, s + 5, s + 6]), roi([s - 1, s, s + 1, s + 2]), roi([2, 3])], g)
    np.testing.assert_array_equal(d['seam_side'][:2], [-1, 1])
    np.testing.assert_array_equal(d['seam_index'][:3], [1, 1, 1])
    np.testing.assert_array_equal(d['spans_seam'], [False, False, True, False])
    np.testing.assert_allclose(d['seam_um'][:2], [seams[1] - (s - 5), (s + 5) - seams[1]])
    assert d['field_edge_um'][3] == pytest.approx(3.0)
    # a record next to the movie where the extraction read it is found too
    elsewhere = str(tmp_path / 'scratch')
    os.makedirs(elsewhere)
    with open(os.path.join(elsewhere, 'other_00001_preprocd_undist_crossfade_stitch.json'), 'w') as f:
        json.dump({'pixel_um': 1.0, 'overlaps_um': overlaps, 'w_px': w_px}, f)
    moved = mg.plane_geometry(session, {'Lx': w_px, 'h5py': os.path.join(elsewhere, 'other_00001_preprocd_undist_crossfade.h5')}, md=fake_md())
    np.testing.assert_allclose(moved['seams_um'], seams)
    # overlaps that cannot make a canvas of this width are not used
    assert 'seams_um' not in mg.plane_geometry(session, ops, md=fake_md(), overlaps_um=20.0)


def test_seam_distance_is_opt_in(tmp_path):
    assert inspect.signature(rm.build_response_matrix).parameters['seam_distance'].default is False
    session = session_folder(tmp_path)
    md = fake_md()
    s2p = {'ops': fake_ops(5, N_PX, 2), 'ROIs': [roi([3, 4, 5]), roi([N_PX - 3, N_PX - 2]), roi([400, 401])]}
    d = rm.roi_seam_distance_um(session, s2p, md)
    ref = mg.roi_seam_distance(s2p['ROIs'], mg.plane_geometry(session, s2p['ops'], md=md))
    assert set(d) == {'seam_um', 'seam_side', 'seam_index', 'spans_seam', 'field_edge_um'}
    for k in d:
        np.testing.assert_array_equal(d[k], ref[k])
    assert d['seam_um'][1] < 3.0 < d['seam_um'][0]
    data = {'response': np.zeros((3, 4)), 'roi_xy_um': np.zeros((3, 2)), 'reliability': np.zeros(3), 'roi_seam': d}
    sub = rm.apply_roi_mask(data, np.array([True, False, True]))
    assert all(len(v) == 2 for v in sub['roi_seam'].values())
    np.testing.assert_array_equal(sub['roi_seam']['seam_um'], d['seam_um'][[0, 2]])
    with pytest.raises(ValueError, match='no strip layout'):
        rm.roi_seam_distance_um(session, s2p, {**md, 'n_strips': None})


def test_real_session_seam_distance():
    """Cadbury20221016d152643tUTC, if it is on this machine: five strips of 146 um that overlap, so four seams about
    139 um apart, no ROI further than half of that from a seam unless it is in an end strip, and the 95 of 791 ROIs
    with pixels from two strips are the ones that span a seam."""
    try:
        session = paths.session('Cadbury20221016d152643tUTC')
        s2p = sessionio.load_suite2p(session)
    except Exception:                                                               # noqa: BLE001
        pytest.skip('session not on this machine')
    md = sessionio.load_metadata(session)
    g = mg.plane_geometry(session, s2p['ops'], md=md)
    assert len(g['seams_um']) == 4 and np.all(np.abs(np.diff(g['seams_um']) - 139.0) < 1.0)
    d = rm.roi_seam_distance_um(session, s2p, md)
    n = len(s2p['ROIs'])
    assert all(len(v) == n for v in d.values())
    assert d['spans_seam'].sum() == 95 and n == 791
    assert np.all(d['seam_um'][d['spans_seam']] < 12.0)
    inner = (d['field_edge_um'] > 146.0)
    assert d['seam_um'][inner].max() < 70.0 and d['seam_um'].min() >= 0.0
    assert set(np.unique(d['seam_side'])) == {-1, 1} and set(np.unique(d['seam_index'])) == {0, 1, 2, 3}
