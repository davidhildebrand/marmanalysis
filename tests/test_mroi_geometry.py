"""Tests for mroi_geometry on synthetic scenes with a known geometry: the uniform-time sinusoid pixel model, the
undistortion, the odd/even line offset, the model-free texture ruler, and the seam fit. No real data is needed."""
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import mroi_geometry as mg  # noqa: E402

N, F = 146, 0.72


def texture(rng, rows, width, corr=3.0, fine=4):
    """Isotropic random texture over true positions [0, width): rows x (width * fine) samples, unit row spacing."""
    t = ndimage.gaussian_filter(rng.standard_normal((rows, int(width * fine))), (corr, corr * fine))
    return t / t.std()


def sample(tex, x, fine=4):
    """Columns of ``tex`` at true positions ``x`` (linear interpolation)."""
    grid = (np.arange(tex.shape[1]) + 0.5) / fine
    return np.stack([np.interp(x, grid, row) for row in tex])


def test_pixel_model():
    sizes = mg.pixel_sizes(N, F, 146.0)
    assert np.isclose(sizes.sum(), 146.0)                        # the pixels tile the strip exactly
    assert np.argmax(sizes) in (N // 2 - 1, N // 2) and sizes[0] == sizes.min()
    a = 0.5 * np.pi * F
    assert np.isclose(sizes[N // 2] / (146.0 / N), a / np.sin(a), rtol=1e-3)           # centre pixel vs nominal
    pos = mg.pixel_positions(N, F, 146.0)
    assert np.all(np.diff(pos) > 0) and np.isclose(pos[0], -pos[-1])
    assert np.allclose(np.diff(mg.pixel_positions(N, 0.0, 146.0)), 1.0)                # no sinusoid: evenly spaced
    worst = np.max(np.abs(mg.pixel_positions(2001, 0.718) - mg.pixel_positions(2001, 0.0)))
    assert abs(worst - 0.0935) < 0.001                           # 9.4% of the half width at this fill fraction


def test_undistort_recovers_a_scene_sampled_on_the_sinusoid():
    def scene(x):
        return np.sin(7 * x) + 0.5 * np.cos(19 * x + 1)
    raw = np.repeat(scene(mg.pixel_positions(N, F))[None], 6, axis=0)
    even = scene(mg.pixel_positions(N, 0.0))
    assert np.max(np.abs(raw[0] - even)) > 0.5                   # the raw line is badly off
    out = mg.undistort(raw, F)
    assert out.shape == raw.shape and np.max(np.abs(out[:, 3:-3] - even[3:-3])) < 0.06
    R = mg.resampling_matrix(N, F, 200)
    assert R.shape == (200, N) and np.allclose(np.asarray(R.sum(1)).ravel(), 1.0)       # intensity preserved
    assert np.allclose(mg.undistort(np.ones((4, N)), F, 180), 1.0)


def test_line_offset_is_measured_and_removed():
    rng = np.random.default_rng(0)
    tex = texture(rng, 300, N + 8)
    x = np.arange(N) + 4.5
    img = sample(tex, x)
    img[1::2] = sample(tex[1::2], x - 0.4)                       # content of odd lines sits 0.4 px to the right
    off = mg.bidirectional_offset(img)
    assert abs(off - 0.4) < 0.08
    fixed = mg.undistort(img, 0.0, line_offset=off)             # fill fraction 0: only the line correction acts
    assert abs(mg.bidirectional_offset(fixed)) < 0.08


def test_texture_ruler_finds_the_sinusoid_and_undistorting_flattens_it():
    rng = np.random.default_rng(1)
    pos = mg.pixel_positions(N, F, float(N)) + N / 2.0
    strips = np.stack([np.stack([sample(texture(rng, 400, N), pos) for _ in range(3)]) for _ in range(6)])
    strips = strips.astype(np.float32) + 0.5 * rng.standard_normal(strips.shape).astype(np.float32)   # pixel noise
    kw = dict(sigma=12.0, lags=(4, 6, 8), dmax=20)
    profile, per_strip = mg.pixel_size_profile(strips, 1.0, **kw)
    assert per_strip.shape == (3, N)
    centres, values = mg.binned(profile)
    model = np.interp(centres, np.arange(N), mg.pixel_sizes(N, F, float(N)))
    assert np.nanmedian(np.abs(values / model - 1)) < 0.1        # the ruler reads the model's pixel size, in um
    best, _, _ = mg.fit_fill_fraction(profile, N)
    assert abs(best - F) < 0.08
    assert mg.flatness(profile) > 1.35
    flat, _ = mg.pixel_size_profile(mg.undistort(strips, F), 1.0, **kw)
    assert abs(mg.flatness(flat) - 1) < 0.1 and abs(np.nanmedian(mg.binned(flat)[1]) - 1) < 0.1


def test_seam_fit_recovers_a_known_overlap():
    rng = np.random.default_rng(2)
    width, overlap = float(N), 8.0
    tex = texture(rng, 600, 2 * N + 20)
    pos = mg.pixel_positions(N, F, width)
    left = sample(tex, pos + 10 + width / 2)
    right = sample(tex, pos + 10 + width / 2 + (width - overlap))
    right = np.roll(right, 2, axis=0)                           # and the right strip sits 2 rows lower
    hp = mg.highpass(np.stack([left, right]), 12.0)
    good = mg.seam_fit(hp[0], hp[1], F, width, margin=30)
    even = mg.seam_fit(hp[0], hp[1], 0.0, width, margin=30)
    assert abs(good['overlap'] - overlap) < 1.0 and abs(good['dy']) == 2
    assert good['misfit'] < even['misfit']                       # the sinusoid describes the seam better
    assert abs(even['overlap'] - overlap) > 2.0                  # evenly spaced pixels get the overlap wrong


# ------------------------------------------------------------------------------------------------ stitching ----
import pytest  # noqa: E402

OVERLAPS, ROW_OFFSETS = (8.0, 5.0), (1.5, -0.5)


def scene_and_strips(rng, rows=420, overlaps=OVERLAPS, row_offsets=ROW_OFFSETS):
    """A scene, and three raw strips of it: sinusoid-sampled, overlapping by ``overlaps``, each neighbour's content
    offset by ``row_offsets`` rows (left row r + offset shows what the right strip shows at row r)."""
    width = float(N)
    left = np.concatenate([[0.0], np.cumsum(width - np.array(overlaps))])
    down = np.concatenate([[0.0], np.cumsum(row_offsets)])
    tex = texture(rng, rows + 12, left[-1] + width + 20)
    pos = mg.pixel_positions(N, F, width)

    def view(x, row_shift):
        cols = sample(tex, x + 10.0)                                       # (rows + 12, len(x))
        r = np.arange(rows) + 6.0 + row_shift
        r0 = np.floor(r).astype(int)
        f = (r - r0)[:, None]
        return cols[r0] * (1 - f) + cols[r0 + 1] * f

    strips = np.stack([view(pos + left[i] + width / 2, down[i]) for i in range(3)])
    return strips, view, left, width


def test_overlap_weights_for_every_mode():
    width, left = 100.0, np.array([0.0, 90.0, 185.0])                     # overlaps of 10 and 5
    x = np.arange(0.5, 285, 1.0)
    w = {m: mg.overlap_weights(x, left, width, m) for m in mg.OVERLAP_MODES}
    for m, wm in w.items():
        assert np.allclose(wm.sum(0), 1.0), m                              # every column is fully accounted for
    outside = (x < 90) | ((x >= 100) & (x < 185)) | (x >= 200)
    for m in mg.OVERLAP_MODES:
        assert np.allclose(w[m][:, outside], w['split'][:, outside])       # modes differ only inside an overlap
    zone = (x >= 90) & (x < 100)
    assert np.allclose(w['crossfade'][0, zone], (100 - x[zone]) / 10)      # a linear fade
    assert np.allclose(w['average'][:2, zone], 0.5)
    assert np.allclose(w['left'][0, zone], 1) and np.allclose(w['right'][1, zone], 1)
    assert np.allclose(w['split'][0, zone], x[zone] < 95)
    gap = mg.overlap_weights(x, np.array([0.0, 104.0]), width, 'crossfade')   # a 4-wide gap: each side reaches its middle
    assert np.allclose(gap.sum(0)[x < 204], 1.0) and gap[0, x < 102].all() and gap[1, (x >= 102) & (x < 204)].all()
    with pytest.raises(ValueError):
        mg.overlap_weights(x, left, width, 'blend')


@pytest.mark.parametrize('mode', mg.OVERLAP_MODES)
def test_stitch_rebuilds_the_scene_in_every_mode(mode):
    strips, view, left, width = scene_and_strips(np.random.default_rng(3))
    plan = mg.stitch_plan(N, F, width, OVERLAPS, 1.0, mode, ROW_OFFSETS)
    out = mg.stitch(strips, plan)
    truth = view((np.arange(plan['n_canvas']) + 0.5) * 1.0, 0.0)
    assert out.shape == truth.shape == (420, int(round(left[-1] + width)))
    inner = (slice(8, -8), slice(4, -4))
    assert np.corrcoef(out[inner].ravel(), truth[inner].ravel())[0, 1] > 0.985
    # leaving the strips where the header puts them (edge to edge, no row offsets) doubles the tissue at the seams
    naive = mg.stitch(strips, mg.stitch_plan(N, F, width, (0.0, 0.0), 1.0, mode))
    seam = slice(int(left[1]) - 6, int(left[1]) + 14)
    good = np.corrcoef(out[8:-8, seam].ravel(), truth[8:-8, seam].ravel())[0, 1]
    assert good > 0.97
    cols = slice(int(width) - 6, int(width) + 14)
    wide = view((np.arange(naive.shape[1]) + 0.5) * 1.0, 0.0) if naive.shape[1] <= truth.shape[1] + 20 else None
    assert naive.shape[1] > out.shape[1] and (wide is None or np.corrcoef(naive[8:-8, cols].ravel(), wide[8:-8, cols].ravel())[0, 1] < good)


def test_seams_are_found_to_a_fraction_of_a_pixel_and_disagreement_is_caught():
    strips, view, left, width = scene_and_strips(np.random.default_rng(4))
    overlaps, rows, fits, trusted = mg.fit_seams(strips, F, width, 1.0)
    assert trusted.all()
    assert np.max(np.abs(overlaps - OVERLAPS)) < 1.0 and np.max(np.abs(rows - ROW_OFFSETS)) < 0.35
    plan = mg.stitch_plan(N, F, width, overlaps, 1.0, 'crossfade', rows)
    agree = mg.overlap_agreement(strips, plan)
    assert all(a['r'] > 0.85 for a in agree)
    assert all(abs(a['columns'] - o) <= 1 for a, o in zip(agree, overlaps))     # the overlap in whole canvas columns
    assert mg.check_overlap_agreement(agree, 'crossfade') == []
    wrong = mg.stitch_plan(N, F, width, np.array(OVERLAPS) + 9.0, 1.0, 'crossfade', rows)   # seams 9 um off
    bad = mg.overlap_agreement(strips, wrong)
    assert all(a['r'] < 0.6 for a in bad)
    with pytest.warns(UserWarning, match='disagree'):
        assert len(mg.check_overlap_agreement(bad, 'crossfade')) == 2
    with pytest.raises(ValueError, match='disagree'):
        mg.check_overlap_agreement(bad, 'average', on_disagreement='error')
    assert mg.check_overlap_agreement(bad, 'split', on_disagreement='error') == []        # nothing is blended there


def test_shift_rows():
    img = np.arange(40, dtype=float).reshape(8, 5)
    assert np.allclose(mg.shift_rows(img, 0.0), img)
    assert np.allclose(mg.shift_rows(img, 2.0)[2:], img[:-2])              # content moved down by two rows
    assert np.allclose(mg.shift_rows(img, 0.5)[1:], 0.5 * (img[:-1] + img[1:]))


def test_start_of_sweep_ramp_is_measured_and_removed():
    """Every line starts dim: even lines at the left strip edge, odd lines at the right one. The ramp is recovered from
    the ratio of the two parities, the seams are still found, and the stitched plane has no bright/dim line pattern."""
    strips, view, left, width = scene_and_strips(np.random.default_rng(5), row_offsets=(0.0, 0.0))
    dark, level = 30.0, 6.0
    ramp = np.ones((2, N))
    ramp[0, :12] = np.linspace(0.2, 0.95, 12)                              # even lines: first pixels of the sweep
    ramp[1, -12:] = np.linspace(0.95, 0.2, 12)                             # odd lines sweep the other way
    raw = np.empty_like(strips)
    for parity in (0, 1):
        raw[:, parity::2] = dark + (level + strips[:, parity::2]) * ramp[parity]
    gain = mg.edge_gain(raw, dark)
    assert gain.shape == (2, N) and np.max(np.abs(gain - ramp)) < 0.05
    overlaps, rows, fits, trusted = mg.fit_seams(raw, F, width, 1.0, gain=gain, dark=dark)
    assert trusted.all() and np.max(np.abs(overlaps - OVERLAPS)) < 1.0 and np.max(np.abs(rows)) < 0.35
    truth = None
    scores = {}
    for name, g in (('corrected', gain), ('uncorrected', None)):
        plan = mg.stitch_plan(N, F, width, OVERLAPS, 1.0, 'average', gain=g, dark=dark if g is not None else 0.0,
                              ramp='correct')
        out = mg.stitch(raw, plan)
        if truth is None:
            truth = dark + level + view((np.arange(plan['n_canvas']) + 0.5) * 1.0, 0.0)
        seam = slice(int(left[1]) - 8, int(left[1]) + 16)
        scores[name] = np.corrcoef(out[8:-8, seam].ravel(), truth[8:-8, seam].ravel())[0, 1]
        if g is not None:
            assert np.max(np.abs(out[8:-8, 20:-20] - truth[8:-8, 20:-20])) < 1.0     # right brightness, no line pattern
    assert scores['corrected'] > 0.97 and scores['corrected'] > scores['uncorrected'] + 0.02


def test_ramp_modes_select_takes_the_bright_copy_and_never_rescales():
    """'select' reaches full brightness wherever a strip overlaps its neighbour without dividing anything by a gain:
    its output is a fixed-weight average of raw values, so it is linear in the data and blind to the dark level.
    'correct' flat-fields everything and therefore depends on the dark level. 'none' leaves the line pattern in."""
    import pytest
    strips, view, left, width = scene_and_strips(np.random.default_rng(6), row_offsets=(0.0, 0.0))
    dark, level = 30.0, 6.0
    ramp = np.ones((2, N))
    ramp[0, :12] = np.linspace(0.2, 0.95, 12)
    ramp[1, -12:] = np.linspace(0.95, 0.2, 12)
    raw = np.empty_like(strips)
    for parity in (0, 1):
        raw[:, parity::2] = dark + (level + strips[:, parity::2]) * ramp[parity]
    gain = mg.edge_gain(raw, dark)
    plans = {m: mg.stitch_plan(N, F, width, OVERLAPS, 1.0, 'average', gain=gain, dark=dark, ramp=m) for m in mg.RAMP_MODES}
    out = {m: mg.stitch(raw, plans[m]) for m in plans}
    truth = dark + level + view((np.arange(plans['select']['n_canvas']) + 0.5) * 1.0, 0.0)
    rows = slice(8, -8)
    zone = slice(int(left[1]) + 1, int(left[1]) + 7)                       # inside the first overlap (8 wide)
    err = {m: float(np.max(np.abs(out[m][rows, zone] - truth[rows, zone]))) for m in out}
    assert err['select'] < 1.0 and err['correct'] < 1.0                    # both right in the overlap ...
    assert err['none'] > 2.0 * err['select']                               # ... the plain blend is not
    interior = slice(30, 100)                                              # no ramp here: the modes agree
    assert np.allclose(out['select'][rows, interior], out['correct'][rows, interior], atol=0.05)
    assert np.allclose(out['select'][rows, interior], out['none'][rows, interior], atol=1e-3)

    # the outer edge has one, ramped, copy: 'select' leaves it dim and says so, 'correct' restores it
    left_in = mg.ramp_left_in(plans['select'], raw.shape[-2])
    assert left_in.shape == out['select'].shape and left_in[:, zone].min() > 0.95 and left_in[:, :3].min() < 0.5
    assert np.allclose(mg.ramp_left_in(plans['correct'], raw.shape[-2]), 1.0)
    assert np.mean(truth[8:-8:2, :3] - out['select'][8:-8:2, :3]) > 2.0    # even lines start dim at the left edge
    assert np.max(np.abs(out['correct'][rows, 2:6] - truth[rows, 2:6])) < 1.5

    # 'select' and 'none' are fixed-weight averages of raw values: linear, and independent of the dark level
    for m in ('select', 'none'):
        assert np.allclose(mg.stitch(2.0 * raw + 7.0, plans[m]), 2.0 * out[m] + 7.0, atol=2e-2)
        off = mg.stitch_plan(N, F, width, OVERLAPS, 1.0, 'average', gain=gain, dark=dark + 10.0, ramp=m)
        assert np.allclose(mg.stitch(raw, off), out[m], atol=2e-2)
    # 'correct' is not: a dark level wrong by 10 counts moves the ramped edge by tens of counts
    off = mg.stitch_plan(N, F, width, OVERLAPS, 1.0, 'average', gain=gain, dark=dark + 10.0, ramp='correct')
    assert np.max(np.abs(mg.stitch(raw, off)[rows, :3] - out['correct'][rows, :3])) > 10.0

    assert mg.ramp_mode(True) == 'correct' and mg.ramp_mode(False) == 'none' and mg.ramp_mode('select') == 'select'
    with pytest.raises(ValueError):
        mg.ramp_mode('flat')


def ramped(strips, dark=30.0, level=6.0):
    """Raw strips with the start-of-sweep ramp: even lines start dim at the left strip edge, odd lines at the right."""
    ramp = np.ones((2, N))
    ramp[0, :12] = np.linspace(0.2, 0.95, 12)
    ramp[1, -12:] = np.linspace(0.95, 0.2, 12)
    raw = np.empty_like(strips)
    for parity in (0, 1):
        raw[:, parity::2] = dark + (level + strips[:, parity::2]) * ramp[parity]
    return raw, dark, level


def test_line_offset_is_taken_from_the_middle_of_the_strips_because_the_ramp_pulls_whole_strips_off():
    """The start of every sweep is dim on one line parity. Over a whole strip that edge pulls the measured odd/even
    line offset far from the offset of the tissue, the more so the brighter the strip is against its texture. The
    middle of the strip reads it right, so that is what the stitch takes (found on Cadbury20221016d152643tUTC,
    2026-12-30: -0.57 px over whole strips, -0.15 px inside, and the stitch had over-corrected by the difference)."""
    rng = np.random.default_rng(0)
    x = np.arange(N) + 4.5
    strips = []
    for _ in range(3):
        tex = texture(rng, 300, N + 8)
        img = sample(tex, x)
        img[1::2] = sample(tex[1::2], x - 0.15)                  # content of odd lines sits 0.15 px to the right
        strips.append(img)
    strips = np.stack(strips)
    raw, dark, level = ramped(strips, level=20.0)
    assert abs(mg.strip_line_offset(strips) - 0.15) < 0.08       # no ramp: fine either way
    assert abs(np.median([mg.bidirectional_offset(m) for m in strips]) - 0.15) < 0.08
    assert abs(np.median([mg.bidirectional_offset(m) for m in raw]) - 0.15) > 1.0     # ramp, whole strips: far off
    assert abs(mg.strip_line_offset(raw) - 0.15) < 0.08          # ramp, middle of the strips: right


def test_ramp_lines_and_drop_get_rid_of_the_dimmed_samples_where_strips_only_touch():
    """Strips that only touch have no second copy for 'select' to take, so the dim start of every sweep stays in the
    plane. 'lines' replaces each dimmed line by the full-brightness lines above and below it, without rescaling a
    value. 'drop' empties the columns instead."""
    strips, view, left, width = scene_and_strips(np.random.default_rng(7), overlaps=(0.0, 0.0), row_offsets=(0.0, 0.0))
    raw, dark, level = ramped(strips)
    gain = mg.edge_gain(raw, dark)
    plans = {m: mg.stitch_plan(N, F, width, (0.0, 0.0), 1.0, 'crossfade', gain=gain, dark=dark, ramp=m)
             for m in ('select', 'lines', 'drop')}
    out = {m: mg.stitch(raw.copy(), plans[m]) for m in plans}
    truth = dark + level + view((np.arange(plans['select']['n_canvas']) + 0.5) * 1.0, 0.0)
    rows, seam = slice(8, -8), slice(int(left[1]) - 6, int(left[1]) + 6)
    rms = {m: float(np.sqrt(np.nanmean((out[m][rows, seam] - truth[rows, seam]) ** 2))) for m in out}
    assert rms['select'] > 1.5 and rms['lines'] < 0.2                      # the dimming is gone, the tissue is right
    assert np.mean(out['select'][rows, seam] - truth[rows, seam]) < -1.0   # 'select' leaves the seam too dark
    assert abs(np.mean(out['lines'][rows, seam] - truth[rows, seam])) < 0.05
    # what is left of the ramp: 'select' says how much, 'lines' and 'drop' leave none
    n_rows = raw.shape[-2]
    assert mg.ramp_left_in(plans['select'], n_rows).min() < 0.5
    assert mg.ramp_left_in(plans['lines'], n_rows).min() > 0.9
    assert np.nanmin(mg.ramp_left_in(plans['drop'], n_rows)) > 0.9
    # only the dimmed columns are touched: everywhere else the three modes give the same plane
    dim = mg.dimmed_lines(plans['lines'], n_rows)
    assert 0 < dim['columns'].sum() < 0.15 * plans['lines']['n_canvas']
    clean = ~dim['columns']
    assert np.array_equal(out['lines'][:, clean], out['select'][:, clean])
    assert np.array_equal(out['drop'][:, clean], out['select'][:, clean])
    assert np.isnan(out['drop'][:, dim['columns']]).all() and not np.isnan(out['lines']).any()
    # a filled pixel is the mean of its two vertical neighbours (which were not dimmed)
    r, c = [int(v[0]) for v in np.nonzero(dim['up'][5:-5] & dim['down'][5:-5])]
    r += 5
    assert np.isclose(out['lines'][r, c], 0.5 * (out['lines'][r - 1, c] + out['lines'][r + 1, c]))
    # like 'select', 'lines' is a fixed-weight average of raw values: linear, and blind to the dark level
    assert np.allclose(mg.stitch(2.0 * raw + 7.0, plans['lines']), 2.0 * out['lines'] + 7.0, atol=2e-2)
    other = mg.stitch_plan(N, F, width, (0.0, 0.0), 1.0, 'crossfade', gain=gain, dark=dark + 10.0, ramp='lines')
    assert np.allclose(mg.stitch(raw.copy(), other), out['lines'], atol=2e-2)
    # the threshold decides what counts as dimmed: a lower one drops fewer samples
    few = mg.stitch_plan(N, F, width, (0.0, 0.0), 1.0, 'crossfade', gain=gain, dark=dark, ramp='lines', ramp_threshold=0.5)
    assert 0 < mg.dimmed_lines(few, n_rows)['dim'].sum() < dim['dim'].sum()
    assert set(mg.RAMP_MODES) == {'select', 'lines', 'drop', 'correct', 'none'}


def noisy_halves(rng, overlap, rows=600, corr=6.0, noise=0.2):
    """Two noisy pictures of three raw strips whose neighbours overlap by ``overlap`` (negative: a gap), with the
    start-of-sweep ramp: what fit_seams_falloff takes."""
    width = float(N)
    edges = np.arange(3) * (width - overlap)
    tex = ndimage.gaussian_filter(rng.standard_normal((rows, int((edges[-1] + width + 40) * 4))), (corr, corr * 4))
    tex /= tex.std()
    pos = mg.pixel_positions(N, F, width)
    clean = np.stack([sample(tex, pos + edges[i] + width / 2 + 20.0) for i in range(3)])
    raw, dark, _ = ramped(clean)
    return np.stack([raw + noise * rng.standard_normal(raw.shape) for _ in (0, 1)]), width, dark


@pytest.mark.parametrize('overlap,tolerance', [(7.0, 1.0), (0.0, 2.5), (-4.0, 3.0)])
def test_falloff_finds_the_seam_of_strips_that_overlap_touch_or_leave_a_gap(overlap, tolerance):
    """The column-matching fit needs shared columns. The fall-off estimate does not: it places strips that touch or
    leave a gap as well, from how similar columns on the two sides of the seam are. One value for all seams (pooled)
    is steadier than a single seam."""
    pooled = []
    for seed in range(3):
        halves, width, dark = noisy_halves(np.random.default_rng(40 + seed), overlap)
        gain = mg.edge_gain(halves.mean(0), dark)
        overlaps, rows, fits = mg.fit_seams_falloff(halves, F, width, 1.0, gain=gain, dark=dark)
        assert overlaps.shape == (2,) and len(fits) == 2 and np.all(rows == 0)
        pooled.append(mg.pooled_falloff(fits)[0])
        if overlap > 0:
            assert min(f['peak'] for f in fits) > 0.9                      # the strips do show the same tissue
    assert abs(np.mean(pooled) - overlap) < tolerance
    assert np.isnan(mg.pooled_falloff([{'overlap': np.nan, 'curve': None}])[0])
    if overlap <= 0:
        # Without shared tissue a search for the row offset finds nothing real (the true offset here is 0), which is
        # why the search is off by default.
        searched = mg.fit_seams_falloff(halves, F, width, 1.0, gain=gain, dark=dark, max_dy=2)[1]
        assert np.all(np.abs(searched) <= 2)


def test_refining_a_seam_by_agreement_is_biased_and_off_by_default():
    """Why plan_session no longer refines seams unless asked (2026-12-29): on strips with a known overlap the column
    matching is right and the refinement on top of it lands more than a pixel too low."""
    import inspect
    assert inspect.signature(mg.plan_session).parameters['refine'].default is False
    errors = {'matched': [], 'refined': []}
    for seed in range(4):
        halves, width, dark = noisy_halves(np.random.default_rng(60 + seed), 8.0)
        mean = halves.mean(0)
        gain = mg.edge_gain(mean, dark)
        overlaps, rows, _, trusted = mg.fit_seams(mean, F, width, 1.0, gain=gain, dark=dark)
        refined, _, _ = mg.refine_seams(mean, F, width, 1.0, overlaps, rows, 0.0, gain, dark)
        errors['matched'].extend((overlaps - 8.0)[trusted])
        errors['refined'].extend((refined - 8.0)[trusted])
    assert len(errors['matched']) >= 4
    assert abs(np.mean(errors['matched'])) < 0.6 and np.mean(errors['refined']) < -1.0


@pytest.mark.parametrize('overlap', [8.0, 5.0, 3.0])
def test_registration_places_overlapping_strips_without_the_bias_of_the_old_refinement(overlap):
    """register_seams (2026-12-29): the unbiased version of "move the seam to where the two copies agree". On strips
    with a known overlap it is right within a few tenths of a um where refine_seams lands 1.6 um too low, and it
    works down to 3 um of shared tissue, where column matching trusts nothing."""
    errors, scores = [], []
    for seed in range(4):
        halves, width, dark = noisy_halves(np.random.default_rng(80 + seed), overlap)
        gain = mg.edge_gain(halves.mean(0), dark)
        overlaps, found, fits = mg.register_seams(halves, F, width, 1.0, gain=gain, dark=dark)
        assert overlaps.shape == (2,) and found.dtype == bool and len(fits) == 2
        errors.extend((overlaps - overlap)[found])
        scores.extend(f['score'] for f in fits)
    assert len(errors) >= 7                                              # found at (nearly) every seam
    assert abs(np.mean(errors)) < 0.3 and np.max(np.abs(errors)) < 1.2
    assert 0.97 < np.mean(scores) < 1.03                                 # 1 = the two strips show the same tissue


@pytest.mark.parametrize('overlap', [0.0, -4.0])
def test_registration_finds_nothing_where_strips_touch_or_leave_a_gap(overlap):
    """No shared tissue: the score falls from the shallowest overlap on, so no seam is "found" and it comes back NaN,
    which is what sends plan_session(seam='auto') to the fall-off estimate."""
    halves, width, dark = noisy_halves(np.random.default_rng(90), overlap)
    gain = mg.edge_gain(halves.mean(0), dark)
    overlaps, found, fits = mg.register_seams(halves, F, width, 1.0, gain=gain, dark=dark)
    assert not found.any() and np.isnan(overlaps).all()
    assert all(f['score'] < 0.99 for f in fits)


@pytest.mark.parametrize('overlap, method', [(7.0, 'register'), (-4.0, 'falloff')])
def test_seam_auto_registers_shared_tissue_and_falls_back_on_the_fall_off(monkeypatch, overlap, method):
    """plan_session(seam='auto'): registration where the strips share tissue, the fall-off estimate where none do.
    'auto' is the default (DH, 2026-12-29), so one rule places the strips of every recording."""
    import inspect
    assert inspect.signature(mg.plan_session).parameters['seam'].default == 'auto'
    halves, width, dark = noisy_halves(np.random.default_rng(95), overlap)
    settings = {'strip_px': np.array([N, halves.shape[2]]), 'strip_um': np.array([width, float(halves.shape[2])]),
                'resolution_umpx': np.array([1.0, 1.0]), 'fill_fraction_temporal': F, 'fill_fraction_source': 'test'}
    monkeypatch.setattr(mg, 'scan_settings', lambda session: settings)
    monkeypatch.setattr(mg, 'read_strips', lambda session, n_frames=300, **kw: halves)   # two "frames": the two halves
    plan, info = mg.plan_session('nowhere', halves.mean(0), seam='auto', dark=dark, on_disagreement='ignore')
    assert info['seam_method'] == method
    assert np.all(np.abs(plan['overlaps'] - overlap) < (0.6 if method == 'register' else 3.0))
    if method == 'falloff':
        assert np.ptp(plan['overlaps']) == 0                             # one value for all seams
        with pytest.warns(UserWarning, match='no shared tissue at any seam'):
            plan, info = mg.plan_session('nowhere', halves.mean(0), seam='register', dark=dark, on_disagreement='ignore')
        assert info['seam_method'] == 'header' and np.all(plan['overlaps'] == 0)


def test_suite2p_line_shift_is_suite2ps_estimate_and_takes_frames_in_pieces():
    """suite2p_line_shift is a port of suite2p's own estimate of the odd/even line offset (checked against
    suite2p.registration.bidiphase.compute in tmp/check_line_shift_port.py): a whole-pixel value with suite2p's sign,
    the number of pixels suite2p would move the odd lines by, which undoes the offset."""
    rng = np.random.default_rng(3)
    base = ndimage.gaussian_filter(rng.standard_normal((30, 120, 280)), (0, 3, 3)) * 400 + 300
    for true in (-2, 0, 1, 3):
        frames = base + 20 * rng.standard_normal(base.shape)
        frames[:, 1::2] = np.roll(frames[:, 1::2], true, axis=2)          # content of odd lines `true` px to the right
        found = mg.suite2p_line_shift(frames.astype(np.int16))
        assert found['shift'] == -true and abs(found['subpixel'] + true) < 0.1 and found['n_frames'] == 30
    # frames handed over in pieces give the same curve as the whole array
    whole = mg.suite2p_line_shift(frames)
    pieces = mg.suite2p_line_shift(frames[i:i + 7] for i in range(0, 30, 7))
    assert np.allclose(whole['curve'], pieces['curve']) and pieces['n_frames'] == 30
    # the middle of every strip, and the same answer there when the offset is real
    assert mg.strip_interior_blocks(700, 7)[:2] == [(20, 80), (120, 180)] and len(mg.strip_interior_blocks(700, 7)) == 7
    assert mg.suite2p_line_shift(frames, column_blocks=mg.strip_interior_blocks(280, 2))['shift'] == -3
    with pytest.raises(ValueError):
        mg.suite2p_line_shift(frames, column_blocks=[(0, 8)])


@pytest.mark.parametrize('pixel', [1.0, 0.5])
def test_the_dim_sweep_start_alone_gives_suite2p_a_line_shift_that_is_not_there(pixel):
    """Strips with NO offset between their lines, touching, with the start of every sweep dim on one line parity. Kept
    in the plane (ramp 'select'), the dim samples make the bright part of a strip start later on one parity and end
    earlier on the other, and suite2p's estimate over whole lines comes out at a pixel or more: it would move the odd
    lines of every frame. Inside the strips the same estimate is 0, and so it is over whole lines once the dim samples
    are filled ('lines'). This is why process_with_suite2p.py --bidiphase auto goes by the estimate inside the strips
    (line_shift_plan), found on Curly20231103d162355tUTC, 2026-12-30."""
    strips, view, left, width = scene_and_strips(np.random.default_rng(1), overlaps=(0.0, 0.0), row_offsets=(0.0, 0.0))
    raw, dark, level = ramped(strips, level=20.0)
    gain = mg.edge_gain(raw, dark)
    found = {}
    for mode in ('select', 'lines'):
        plan = mg.stitch_plan(N, F, width, (0.0, 0.0), pixel, 'crossfade', gain=gain, dark=dark, ramp=mode)
        frames = mg.stitch(raw.copy(), plan)[None]
        inside = mg.strip_interior_blocks(frames.shape[2], 3)
        found[mode] = (mg.suite2p_line_shift(frames)['shift'], mg.suite2p_line_shift(frames, column_blocks=inside)['shift'])
    assert found['select'][0] != 0 and found['select'][1] == 0
    assert found['lines'] == (0, 0)


def test_line_shift_plan_goes_by_the_measurement_for_a_classic_and_a_stitched_movie():
    """--bidiphase auto turns suite2p's line shift on exactly when a whole-pixel offset shows inside the strips, the
    same for a classic movie and one whose lines the stitch aligned, and warns when it does (DH, 2026-12-30). 'on'
    and 'off' are checked against the same measurement. A movie that could not be measured goes by its kind."""
    def measured(shift, peak=None):
        return {'shift': shift, 'subpixel': float(shift if peak is None else peak), 'n_frames': 500}

    for aligned in (False, True):
        quiet = mg.line_shift_plan('auto', measured(0), measured(0), aligned)
        assert not quiet['do_bidiphase'] and quiet['applied'] == 0 and not quiet['warnings']
        needed = mg.line_shift_plan('auto', measured(1), measured(1), aligned)
        assert needed['do_bidiphase'] and needed['applied'] == 1
        assert any('turned ON' in w and 'by +1 px' in w for w in needed['warnings'])
        assert any('did not align' in w for w in needed['warnings']) == aligned
        edges = mg.line_shift_plan('auto', measured(1), measured(0), aligned)      # the strip edges alone
        assert not edges['do_bidiphase'] and not edges['warnings'] and any('OFF although' in n for n in edges['notes'])
    # suite2p applies ITS estimate over whole lines: said when that is not the offset found inside the strips
    assert any('will move nothing' in w for w in mg.line_shift_plan('auto', measured(0), measured(1))['warnings'])
    assert any('by +2 px, not +1 px' in w for w in mg.line_shift_plan('auto', measured(2), measured(1))['warnings'])
    # the two fixed modes, checked against the measurement
    forced = mg.line_shift_plan('on', measured(1), measured(0))
    assert forced['do_bidiphase'] and any('although no whole-pixel offset' in w for w in forced['warnings'])
    left_in = mg.line_shift_plan('off', measured(1), measured(1))
    assert not left_in['do_bidiphase'] and any('stays in the movie' in w for w in left_in['warnings'])
    # a fraction of a pixel that no whole-pixel shift removes: said for a classic movie, warned about for a stitched one
    classic = mg.line_shift_plan('auto', measured(0), measured(0), needed_px=-0.43)
    assert any('-0.43 px of line offset stays in the movie' in n for n in classic['notes']) and not classic['warnings']
    # the offset to a fraction of a pixel decides, not suite2p's estimate inside the strips, which reads small offsets low
    caught = mg.line_shift_plan('auto', measured(1), measured(0), needed_px=1.04)
    assert caught['do_bidiphase'] and any('turned ON' in w and 'by +1 px' in w for w in caught['warnings'])
    half = mg.line_shift_plan('auto', measured(0), measured(0), needed_px=0.57)       # suite2p itself finds nothing
    assert half['do_bidiphase'] and half['applied'] == 0 and any('will move nothing' in w for w in half['warnings'])
    assert any('+0.57 px of line offset stays' in n for n in half['notes'])
    blocked = mg.line_shift_plan('auto', measured(1), measured(1), needed_px=0.02)    # both suite2p estimates wrong
    assert not blocked['do_bidiphase'] and any('OFF although' in n for n in blocked['notes'])
    stitched = mg.line_shift_plan('auto', measured(0), measured(0), True, needed_px=-0.43)
    assert any('should have aligned' in w for w in stitched['warnings'])
    assert not any('stays' in n for n in mg.line_shift_plan('auto', measured(1), measured(1), needed_px=1.1)['notes'])
    assert not mg.line_shift_plan('auto', measured(0), measured(0), True, needed_px=0.02)['warnings']
    # not measured: by the kind of movie
    assert mg.line_shift_plan('auto')['do_bidiphase'] and mg.line_shift_plan('auto')['applied'] is None
    assert not mg.line_shift_plan('auto', lines_aligned_by_stitch=True)['do_bidiphase']
    assert mg.line_shift_plan('on', lines_aligned_by_stitch=True)['do_bidiphase']
    assert not mg.line_shift_plan('off')['do_bidiphase']
    with pytest.raises(ValueError):
        mg.line_shift_plan('maybe')


def test_measure_line_shift_reads_a_fraction_of_a_pixel_that_suite2ps_estimate_rounds_away():
    """One pass over the frames gives suite2p's two whole-pixel estimates (the same as two calls of
    suite2p_line_shift) and the offset inside the strips to a fraction of a pixel, in suite2p's sign. An offset of
    0.4 px is 0 to suite2p; the fraction is what tells how much stays in the movie. On a smooth image suite2p's
    estimate inside the strips also reads a true 1 px as 0, which is why line_shift_plan goes by the fraction."""
    rng = np.random.default_rng(5)
    base = ndimage.gaussian_filter(rng.standard_normal((120, 280)), 3) * 400 + 300
    inside = mg.strip_interior_blocks(280, 2)
    for true in (0.4, -1.0, -2.0):
        image = base.copy()
        image[1::2] = ndimage.shift(base[1::2], (0, true), order=3, mode='nearest')   # odd lines `true` px to the right
        frames = image[None] + 20 * rng.standard_normal((30,) + image.shape)
        found = mg.measure_line_shift((frames[i:i + 7] for i in range(0, 30, 7)), 2)
        assert abs(found['needed_px'] + true) < 0.1 and found['whole_lines']['n_frames'] == 30
        assert np.allclose(found['whole_lines']['curve'], mg.suite2p_line_shift(frames)['curve'])
        assert np.allclose(found['inside_strips']['curve'], mg.suite2p_line_shift(frames, column_blocks=inside)['curve'])
        if true == 0.4:
            assert found['whole_lines']['shift'] == 0 == found['inside_strips']['shift']
        if true == -1.0:
            assert found['inside_strips']['shift'] == 0 and int(np.round(found['needed_px'])) == 1
    assert mg.measure_line_shift(frames, 2)['needed_px'] == pytest.approx(found['needed_px'])   # an array, in pieces of 20
    with pytest.raises(ValueError):
        mg.measure_line_shift(iter([]), 2)


def test_frame_halves_and_fill_fraction_from_the_pixel_count():
    frames = np.arange(24, dtype=float).reshape(6, 2, 2)
    halves = mg.frame_halves(frames)
    assert halves.shape == (2, 2, 2) and np.allclose(halves[0], frames[0::2].mean(0)) and np.allclose(halves[1], frames[1::2].mean(0))
    # The number of pixels in a line pins the temporal fill fraction: the header values of two real recordings
    # (0.722 with 146 pixels, 0.718 with 145) both lie in the range their pixel count gives.
    low, high = mg.fill_fraction_from_pixel_count(146, 4870870.0, 12027.4)
    assert low <= 0.722 < high and high - low < 0.006
    low, high = mg.fill_fraction_from_pixel_count(145, 4870900.0, 12027.4)
    assert low <= 0.718 < high
    assert np.allclose(mg.fill_fraction_from_pixel_count(100, 400.0, 1.0, 2), (1.0, 1.01))   # 100 groups fit one line
