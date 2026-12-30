"""Tests for the positions of ROIs in planes that were stitched by cutting and butting raw strips: where each plane
column really sits once the resonant-axis sinusoid is undone (mroi_geometry.plane_columns_um, plane_geometry), and the
opt-in 'corrected' ROI positions built on it (response_matrix), which are OFF by default.
Synthetic ground truth throughout, plus one real-session case that is skipped when the session is not on this machine."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import mroi_geometry as mg  # noqa: E402
import paths  # noqa: E402
import response_matrix as rm  # noqa: E402
import sessionio  # noqa: E402

N_PX, WIDTH, FILL = 146, 146.0, 0.722


def fake_md(n_strips=5, n_px=N_PX, width=WIDTH, fill=FILL, uniform=True, gap_um=0.0):
    """The metadata fields plane_geometry reads, for strips laid edge to edge (or ``gap_um`` apart)."""
    res = width / n_px
    centres_um = (np.arange(n_strips) - (n_strips - 1) / 2) * (width + gap_um)
    return {'n_strips': n_strips, 'strip': {'size_px': np.array([n_px, 600]), 'size_um': np.array([width, 600.0])},
            'fill_fraction_temporal': fill, 'uniform_sampling': uniform, 'objective_resolution': 73.0,
            'fov': {'resolution_umpx': np.array([res, 1.0])},
            'mrois': {'lrsort': [{'center_deg': [c / 73.0, 0.0]} for c in centres_um]}}


def fake_ops(n_strips, n_px, overlap_px, name='rec_00001_preprocd_olap%02dpx.h5'):
    return {'Lx': n_strips * n_px - (n_strips - 1) * overlap_px, 'h5py': '/somewhere/' + (name % overlap_px if '%' in name else name)}


@pytest.mark.parametrize('n_strips, overlap_px', [(1, 0), (3, 0), (5, 2), (5, 12), (4, 5), (7, 3)])
def test_columns_are_the_ones_the_reshape_step_keeps(n_strips, overlap_px):
    """Column bookkeeping against the stitching itself: cut and butt strips whose pixels carry their own address."""
    strips = [i * 1000 + np.tile(np.arange(N_PX), (4, 1)) for i in range(n_strips)]
    plane = mg.cut_and_butt(strips, overlap_px)[0] if n_strips > 1 else strips[0][0]
    strip, raw = mg.cut_and_butt_columns(n_strips, N_PX, overlap_px)
    assert len(strip) == n_strips * N_PX - (n_strips - 1) * overlap_px
    np.testing.assert_array_equal(strip * 1000 + raw, plane)


def test_evenly_spaced_pixels_give_back_the_nominal_positions():
    """With no sinusoid and nothing cut, the true position IS column x nominal pixel: the two share an origin."""
    x, dx = mg.plane_columns_um(4, N_PX, 0.0, WIDTH, overlap_px=0)
    np.testing.assert_allclose(x, np.arange(4 * N_PX) * WIDTH / N_PX, atol=1e-9)
    np.testing.assert_allclose(dx, WIDTH / N_PX)


def test_column_widths_fill_the_strip_and_follow_the_sinusoid():
    x, dx = mg.plane_columns_um(3, N_PX, FILL, WIDTH, overlap_px=0)
    for i in range(3):
        assert abs(dx[i * N_PX:(i + 1) * N_PX].sum() - WIDTH) < 1e-9
    one = dx[:N_PX]
    assert 1.2 < one[N_PX // 2] / (WIDTH / N_PX) < 1.3 and 0.5 < one[0] / (WIDTH / N_PX) < 0.6   # 1.25x centre, 0.54x edge
    assert np.all(np.diff(x) > 0)                                        # edge to edge, nothing cut: strictly increasing


@pytest.mark.parametrize('overlap_px', [0, 2, 12])
def test_known_points_are_put_back_where_they_were(overlap_px):
    """Ground truth: points at known positions in space are sampled by the scanner model into raw pixels and stitched
    by cut and butt. The corrected position of the column a point lands in must lie inside the same raw pixel as the
    point (so within one column width, in practice about half), while the nominal position is off by several um.
    A pixel's position is its centre in TIME, which is not exactly the midpoint of its edges in space."""
    n_strips = 5
    rng = np.random.default_rng(0)
    x_um, dx_um = mg.plane_columns_um(n_strips, N_PX, FILL, WIDTH, overlap_px)
    strip, raw = mg.cut_and_butt_columns(n_strips, N_PX, overlap_px)
    edges = mg.pixel_positions(N_PX, FILL, WIDTH, edges=True) + 0.5 * WIDTH          # raw pixel edges within a strip
    nominal = WIDTH / N_PX
    worst_corrected, worst_nominal = 0.0, 0.0
    for _ in range(2000):
        i = int(rng.integers(n_strips))
        k = int(rng.integers(overlap_px, N_PX - overlap_px))                         # a raw pixel that is never cut
        true_x = i * WIDTH + rng.uniform(edges[k], edges[k + 1])
        col = int(np.flatnonzero((strip == i) & (raw == k))[0])
        corrected = x_um[col] + 0.5 * nominal                                       # back from the shared origin
        assert i * WIDTH + edges[k] - 1e-9 <= corrected <= i * WIDTH + edges[k + 1] + 1e-9
        assert abs(corrected - true_x) <= dx_um[col] + 1e-9
        worst_corrected = max(worst_corrected, abs(corrected - true_x))
        worst_nominal = max(worst_nominal, abs((col + 0.5) * nominal - true_x))
    assert worst_corrected < 0.7 and worst_nominal > 5.0


def test_distances_between_points_in_different_strips_are_recovered():
    """Two points a known distance apart, in neighbouring strips: corrected positions give that distance. Nominal ones
    count 12 columns less between two strip centres than there is tissue, so they come out 12 um short of 146."""
    overlap_px = 12
    x_um, _ = mg.plane_columns_um(2, N_PX, FILL, WIDTH, overlap_px)
    strip, raw = mg.cut_and_butt_columns(2, N_PX, overlap_px)
    centres = mg.pixel_positions(N_PX, FILL, WIDTH) + 0.5 * WIDTH
    for k_a, k_b in ((73, 73), (100, 30), (20, 130)):
        a = int(np.flatnonzero((strip == 0) & (raw == k_a))[0])
        b = int(np.flatnonzero((strip == 1) & (raw == k_b))[0])
        true = (WIDTH + centres[k_b]) - centres[k_a]
        assert abs((x_um[b] - x_um[a]) - true) < 1e-9
    a, b = int(np.flatnonzero((strip == 0) & (raw == 73))[0]), int(np.flatnonzero((strip == 1) & (raw == 73))[0])
    assert abs((x_um[b] - x_um[a]) - WIDTH) < 1e-9 and abs((b - a) * WIDTH / N_PX - (WIDTH - 12)) < 1e-9


def test_roi_centroids_use_the_column_positions():
    rois = [{'xpix': np.array([0, 1, 2, 3]), 'ypix': np.array([10, 10, 11, 11])},
            {'xpix': np.array([140, 141]), 'ypix': np.array([5, 7])}]
    res = np.array([1.0, 2.0])
    nominal = rm.calculate_roi_centroids_um(rois, res)
    np.testing.assert_allclose(nominal, [[1.5, 21.0], [140.5, 12.0]])                # unchanged behavior without x_um
    x_um = np.arange(200) ** 1.1
    corrected = rm.calculate_roi_centroids_um(rois, res, x_um)
    np.testing.assert_allclose(corrected[:, 0], [x_um[:4].mean(), x_um[140:142].mean()])
    np.testing.assert_allclose(corrected[:, 1], nominal[:, 1])                      # the slow axis needs nothing


def test_plane_geometry_reads_the_cut_from_the_plane_width(tmp_path):
    session = str(tmp_path / 'Animal' / '20240101d' / '120000tUTC_SP_test')
    os.makedirs(session)
    md = fake_md()
    g = mg.plane_geometry(session, fake_ops(5, N_PX, 12), md=md)
    assert (g['kind'], g['overlap_px'], g['n_strips'], g['n_columns']) == ('cut_and_butt', 12, 5, 5 * N_PX - 48)
    assert g['layout'] == 'header' and g['fill_fraction_source'] == 'metadata' and g['uniform_sampling_source'] == 'metadata'
    x_ref, dx_ref = mg.plane_columns_um(5, N_PX, FILL, WIDTH, 12)
    np.testing.assert_allclose(g['x_um'], x_ref)
    np.testing.assert_allclose(g['dx_um'], dx_ref)
    np.testing.assert_allclose(g['nominal_um'], np.arange(g['n_columns']) * WIDTH / N_PX)
    with pytest.raises(ValueError, match='names 2 px'):                             # movie name and width disagree
        mg.plane_geometry(session, {**fake_ops(5, N_PX, 12), 'h5py': '/x/rec_00001_preprocd_olap02px.h5'}, md=md)
    with pytest.raises(ValueError, match='cannot come from'):                       # not a whole number of pixels per seam
        mg.plane_geometry(session, {'Lx': 5 * N_PX - 47, 'h5py': '/x/rec_00001_preprocd.h5'}, md=md)
    with pytest.raises(ValueError, match='no strip layout'):
        mg.plane_geometry(session, fake_ops(5, N_PX, 12), md={**md, 'n_strips': None})


def test_plane_geometry_strip_layout_and_what_it_fills_in(tmp_path):
    session = str(tmp_path / 'Animal' / '20240101d' / '120000tUTC_SP_test')
    os.makedirs(session)
    ops = fake_ops(3, N_PX, 2)
    header = mg.plane_geometry(session, ops, md=fake_md(3))
    given = mg.plane_geometry(session, ops, md=fake_md(3), overlaps_um=5.0)
    assert given['layout'] == 'given overlaps'
    first_of_strip = np.flatnonzero(np.diff(header['strip'])) + 1
    np.testing.assert_allclose(header['x_um'][first_of_strip] - given['x_um'][first_of_strip], [5.0, 10.0])
    apart = mg.plane_geometry(session, ops, md=fake_md(3, gap_um=4.0))              # a header that leaves gaps is followed
    np.testing.assert_allclose(apart['x_um'][first_of_strip] - header['x_um'][first_of_strip], [4.0, 8.0])
    with pytest.warns(UserWarning, match='no temporal fill fraction'):              # old metadata, no raw file
        assumed = mg.plane_geometry(session, ops, md={**fake_md(3), 'fill_fraction_temporal': None, 'uniform_sampling': None})
    assert assumed['fill_fraction_temporal'] == mg.FILL_FRACTION_ASSUMED and assumed['fill_fraction_source'] == 'assumed'
    assert assumed['uniform_sampling'] is True and assumed['uniform_sampling_source'] == 'assumed'
    even = mg.plane_geometry(session, ops, md=fake_md(3, uniform=False))            # sampled evenly in space: no sinusoid
    np.testing.assert_allclose(even['dx_um'], WIDTH / N_PX)


def test_fill_fraction_is_read_from_the_raw_file_first_and_backups_warn(tmp_path, monkeypatch):
    """DH 2026-12-29: the raw file's header whenever the file is here, the metadata's copy of it otherwise, and the
    two backups (pixel count of a line, assumed value) only with a warning."""
    import warnings
    session = str(tmp_path / 'Animal' / '20240101d' / '120000tUTC_SP_test')
    os.makedirs(session)
    md = fake_md(3)
    with warnings.catch_warnings():
        warnings.simplefilter('error')                                              # none of these may warn
        assert mg.resolve_fill_fraction(session, md) == (FILL, 'metadata')          # no raw file in the session folder
        monkeypatch.setattr(mg, 'raw_header_scan', lambda s: {'fillFractionTemporal': FILL})
        assert mg.resolve_fill_fraction(session, md) == (FILL, 'raw file header')
        assert mg.resolve_fill_fraction(session, {**md, 'fill_fraction_temporal': None}) == (FILL, 'raw file header')
        assert mg.plane_geometry(session, fake_ops(3, N_PX, 2), md=md)['fill_fraction_source'] == 'raw file header'
    monkeypatch.setattr(mg, 'raw_header_scan', lambda s: {'fillFractionTemporal': 0.70})
    with pytest.warns(UserWarning, match='using the header'):                       # header and metadata disagree
        assert mg.resolve_fill_fraction(session, md) == (0.70, 'raw file header')
    monkeypatch.setattr(mg, 'raw_header_scan', lambda s: None)
    old = {**md, 'fill_fraction_temporal': None, 'sample_rate': 4870870.0, 'resonant_scanner_frequency': 12027.4}
    with pytest.warns(UserWarning, match='pixels of a line'):                       # backup 1: the pixel count
        value, source = mg.resolve_fill_fraction(session, old)
    assert 0.7210 < value < 0.7260 and source.startswith('pixel count of a line')
    monkeypatch.setattr(mg, 'raw_header_scan', lambda s: {'fillFractionTemporal': None, 'sampleRate': 4870870.0,
                                                          'scannerFrequency': 12027.4, 'pixelBinFactor': 1.0})
    with pytest.warns(UserWarning, match='pixels of a line'):                       # the same from a header without it
        assert mg.resolve_fill_fraction(session, {**md, 'fill_fraction_temporal': None})[1].startswith('pixel count')
    monkeypatch.setattr(mg, 'raw_header_scan', lambda s: None)
    with pytest.warns(UserWarning, match='no temporal fill fraction'):              # backup 2: the assumed value
        assert mg.resolve_fill_fraction(session, {**md, 'fill_fraction_temporal': None}) == (mg.FILL_FRACTION_ASSUMED, 'assumed')


def test_strips_that_overlap_are_butted_where_the_cut_was(tmp_path):
    """Recordings whose metadata says the strips overlap (before the 2023-05-05 fix): the header's edge-to-edge layout
    is known not to hold, and the cut was chosen to remove what the strips showed twice. The kept columns are then
    contiguous in the tissue: no step across a seam, and the implied overlap is the tissue under the cut columns."""
    session = str(tmp_path / 'Animal' / '20221016d' / '120000tUTC_SP_test')
    os.makedirs(session)
    md = fake_md()
    md['mrois'].update(overlap=True, overlap_px=None)
    ops = fake_ops(5, N_PX, 12)
    with pytest.warns(UserWarning, match='not by how much'):      # the overlap of this recording was never measured
        mg.plane_geometry(session, ops, md=md)
    md['mrois']['overlap_px'] = 12
    g = mg.plane_geometry(session, ops, md=md)
    assert g['layout'] == 'butted'
    first = np.flatnonzero(np.diff(g['strip'])) + 1
    for c in first:                                               # edges of the two kept pixels at a seam touch
        assert abs((g['x_um'][c] - g['x_um'][c - 1]) - 0.5 * (g['dx_um'][c] + g['dx_um'][c - 1])) < 0.05
    assert np.all(np.diff(g['x_um']) > 0)
    edges = mg.pixel_positions(N_PX, FILL, WIDTH, edges=True) + 0.5 * WIDTH
    np.testing.assert_allclose(g['overlaps_um'], (edges[6] - edges[0]) + (edges[N_PX] - edges[N_PX - 6]))
    assert 6.5 < g['overlaps_um'][0] < 7.5                        # the 12 px cut by hand covered about 7 um
    header = mg.plane_geometry(session, ops, md=md, layout='header')
    assert header['layout'] == 'header'
    np.testing.assert_allclose(header['x_um'][first] - g['x_um'][first], g['overlaps_um'][0] * np.arange(1, 5))
    given = mg.plane_geometry(session, ops, md=md, overlaps_um=g['overlaps_um'][0])   # the same thing said in um
    np.testing.assert_allclose(given['x_um'], g['x_um'])
    # 12 px measured but only 2 cut (two sessions of 2022-10-14): the strips sit where the measurement puts them, so
    # the tissue between the two cuts is in the plane twice and its columns come back with positions that repeat
    less_cut = mg.plane_geometry(session, fake_ops(5, N_PX, 2), md=md)
    assert less_cut['layout'] == 'butted' and less_cut['butted_px'] == 12 and less_cut['overlap_px'] == 2
    np.testing.assert_allclose(less_cut['overlaps_um'], g['overlaps_um'])
    seam = np.flatnonzero(np.diff(less_cut['strip']))
    assert np.all(less_cut['x_um'][seam + 1] < less_cut['x_um'][seam])            # x steps BACK across a seam
    np.testing.assert_allclose(less_cut['x_um'][seam] - less_cut['x_um'][seam + 1],
                               g['overlaps_um'][0] - (edges[1] - edges[0]) - (edges[N_PX] - edges[N_PX - 1])
                               - 0.5 * (less_cut['dx_um'][seam] + less_cut['dx_um'][seam + 1]), atol=0.05)
    assert mg.plane_geometry(session, fake_ops(5, N_PX, 2), md=md, layout='butted')['butted_px'] == 2   # on request
    md['mrois']['overlap'] = False
    assert mg.plane_geometry(session, ops, md=md)['layout'] == 'header'
    with pytest.raises(ValueError, match='layout'):
        mg.plane_geometry(session, ops, md=md, layout='guess')


def test_an_undistorted_movie_needs_no_correction(tmp_path):
    session = str(tmp_path / 'Animal' / '20240101d' / '120000tUTC_SP_test')
    os.makedirs(session)
    g = mg.plane_geometry(session, {'Lx': 709, 'h5py': '/x/rec_00001_preprocd_undist_crossfade.h5'}, md=fake_md())
    assert g['kind'] == 'undistorted'
    np.testing.assert_allclose(g['x_um'], np.arange(709) * 1.0)                      # the slow-axis pixel size
    with pytest.raises(ValueError):
        mg.roi_shape_check([], g)


def round_cells(geometry, rng, n=400, radius_um=6.0, rows=600):
    """ROIs of round cells: the plane pixels whose TRUE position falls within ``radius_um`` of a random centre."""
    x_um, y_res = geometry['x_um'], geometry['y_um_per_px']
    rois = []
    while len(rois) < n:
        cx, cy = rng.uniform(x_um[0], x_um[-1]), rng.uniform(radius_um, rows * y_res - radius_um)
        cols = np.flatnonzero(np.abs(x_um - cx) <= radius_um)
        ys = np.arange(int((cy - radius_um) / y_res), int((cy + radius_um) / y_res) + 1)
        xx, yy = np.meshgrid(cols, ys)
        inside = (x_um[xx] - cx) ** 2 + (yy * y_res - cy) ** 2 <= radius_um ** 2
        if inside.sum() >= 6:
            rois.append({'xpix': xx[inside], 'ypix': yy[inside]})
    return rois


def test_round_cells_show_the_sinusoid_in_their_shapes(tmp_path):
    """Round cells drawn in true space are wider than tall at the strip edges and narrower at the centre, exactly as
    the pixel size predicts, and round again once their width is measured in true space."""
    session = str(tmp_path / 'Animal' / '20240101d' / '120000tUTC_SP_test')
    os.makedirs(session)
    g = mg.plane_geometry(session, fake_ops(5, N_PX, 2), md=fake_md())
    check = mg.roi_shape_check(round_cells(g, np.random.default_rng(1), n=1500), g)
    assert 0.85 < check['slope'] < 1.15 and check['r'] > 0.9
    assert abs(check['slope_corrected']) < 0.15
    inner = check['bins'][:-1]              # the outermost bin holds few cells, and only ones that end short of the seam
    assert inner[0]['ratio'] < 0.9 and inner[-1]['ratio'] > 1.25
    assert all(abs(b['ratio'] - b['predicted']) < 0.05 and abs(b['ratio_corrected'] - 1) < 0.05 for b in inner)


def test_corrected_positions_are_opt_in(tmp_path):
    session = str(tmp_path / 'Animal' / '20240101d' / '120000tUTC_SP_test')
    os.makedirs(session)
    md = fake_md()
    s2p = {'ops': fake_ops(5, N_PX, 12), 'ROIs': [{'xpix': np.array([3, 4, 5]), 'ypix': np.array([9, 9, 9])},
                                                  {'xpix': np.array([400, 401]), 'ypix': np.array([50, 51])}]}
    assert rm.ROI_POSITIONS_DEFAULT == 'nominal'
    default, info = rm.roi_positions_um(session, s2p, md)
    np.testing.assert_allclose(default, rm.calculate_roi_centroids_um(s2p['ROIs'], md['fov']['resolution_umpx']))
    assert info == {'mode': 'nominal'}
    corrected, info = rm.roi_positions_um(session, s2p, md, 'corrected')
    g = mg.plane_geometry(session, s2p['ops'], md=md)
    np.testing.assert_allclose(corrected[:, 0], [g['x_um'][3:6].mean(), g['x_um'][400:402].mean()])
    np.testing.assert_allclose(corrected[:, 1], default[:, 1])
    assert info['mode'] == 'corrected' and info['overlap_px'] == 12 and 'x_um' not in info
    with pytest.raises(ValueError, match='roi_positions'):
        rm.roi_positions_um(session, s2p, md, 'best')


def test_real_session_positions():
    """Cadbury20221016d152643tUTC, if it is on this machine: 12 px cut per seam, strips that overlap (so the kept
    columns are butted), positions move along x only. With the header layout instead, the step across a seam is the
    tissue that the cut columns covered."""
    try:
        session = paths.session('Cadbury20221016d152643tUTC')
        s2p = sessionio.load_suite2p(session)
    except Exception:                                                               # noqa: BLE001
        pytest.skip('session not on this machine')
    md = sessionio.load_metadata(session)
    nominal, _ = rm.roi_positions_um(session, s2p, md, 'nominal')
    corrected, info = rm.roi_positions_um(session, s2p, md, 'corrected')
    assert info['overlap_px'] == 12 and info['n_strips'] == 5 and abs(info['fill_fraction_temporal'] - 0.722) < 1e-6
    np.testing.assert_allclose(corrected[:, 1], nominal[:, 1])
    g = mg.plane_geometry(session, s2p['ops'], md=md)
    # The order along x is kept. Centroids of differently shaped ROIs in the same columns may swap by a hair, and an
    # ROI that straddles a seam (95 of 791 here) has 7 um of missing tissue inside it, which moves its centroid more.
    within = np.array([len(np.unique(g['strip'][np.asarray(r['xpix'], int)])) == 1 for r in s2p['ROIs']])
    order = np.argsort(nominal[within, 0])
    assert np.all(np.diff(corrected[within][order, 0]) > -0.5)
    assert np.all(np.diff(corrected[np.argsort(nominal[:, 0]), 0]) > -3.0)
    assert g['layout'] == 'butted' and info['layout'] == 'butted' and 6.5 < g['overlaps_um'][0] < 7.5
    assert np.all(np.diff(g['x_um']) > 0) and np.diff(g['x_um']).max() < 1.3
    header = mg.plane_geometry(session, s2p['ops'], md=md, layout='header')
    steps = np.diff(header['x_um'])[np.flatnonzero(np.diff(header['strip']))]
    assert np.all((steps > 6.0) & (steps < 9.0))
