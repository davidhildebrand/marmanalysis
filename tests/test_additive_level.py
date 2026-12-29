"""Tests for the additive level of a recording (detector baseline plus stimulus-display light): measuring it from the
flyback rows (mroi_geometry) and the opt-in subtraction from fluorescence traces (sessionio), which is OFF by default.
Synthetic data throughout, plus one real-session case that is skipped when no flyback-level file exists."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import mroi_geometry as mg  # noqa: E402
import paths  # noqa: E402
import sessionio  # noqa: E402

STRIP_ROWS = [(0, 40), (60, 100), (120, 160)]          # three strips with 20 flyback rows between neighbours
BASELINE, READ_NOISE = -30.0, 10.0


def raw_frames(rng, n, light, baseline=BASELINE, width=64, photon=120.0):
    """Raw frames (n, H, W) as whole counts: read noise about a per-frame ``baseline``, plus photons of the display
    light in EVERY sample (``light`` counts per sample on average, per frame), plus fluorescence in the strips."""
    h = STRIP_ROWS[-1][1]
    baseline = np.broadcast_to(np.asarray(baseline, float), (n,))
    light = np.broadcast_to(np.asarray(light, float), (n,))
    frames = rng.normal(baseline[:, None, None], READ_NOISE, (n, h, width))
    frames += photon * rng.poisson(light[:, None, None] / photon, (n, h, width))
    for y0, y1 in STRIP_ROWS:
        frames[:, y0:y1] += 200.0
    return np.rint(frames).astype(np.int16)


def test_flyback_rows_are_found_between_strips_in_any_order():
    assert mg.gaps_between(STRIP_ROWS) == [(44, 56), (104, 116)]
    assert mg.gaps_between(STRIP_ROWS[::-1]) == [(44, 56), (104, 116)]
    assert mg.gaps_between([(0, 40), (44, 84)]) == []                    # too few rows between the strips


def test_mean_gives_the_level_and_the_histogram_peak_gives_the_baseline():
    """The display light raises the mean by its full amount. The histogram peak stays on the detector baseline, so
    level minus peak is the light. The median is neither: it creeps up with the light."""
    rng = np.random.default_rng(0)
    gaps = mg.gaps_between(STRIP_ROWS)
    dark = mg.flyback_level_of_frames(raw_frames(rng, 40, light=0.0), gaps)
    lit = mg.flyback_level_of_frames(raw_frames(rng, 40, light=30.0), gaps)
    assert abs(dark['mean'].mean() - BASELINE) < 0.5 and abs(dark['baseline'].mean() - BASELINE) < 1.0
    assert abs(lit['mean'].mean() - (BASELINE + 30.0)) < 1.5
    assert abs(lit['baseline'].mean() - BASELINE) < 1.5                  # photons do not move the peak
    assert 2.0 < lit['median'].mean() - BASELINE < 15.0                  # the median is biased by the light
    assert abs((lit['mean'] - lit['baseline']).mean() - 30.0) < 2.0


def test_a_wandering_baseline_is_followed_frame_by_frame_and_kept_apart_from_the_light():
    rng = np.random.default_rng(1)
    n = 60
    wander = BASELINE + 5.0 * np.sin(np.arange(n) / 6.0)
    level = mg.flyback_level_of_frames(raw_frames(rng, n, light=25.0, baseline=wander), mg.gaps_between(STRIP_ROWS))
    assert np.corrcoef(level['baseline'], wander)[0, 1] > 0.9
    assert np.corrcoef(level['mean'], wander)[0, 1] > 0.6               # the level carries the wander too
    light = level['mean'] - level['baseline']
    assert abs(light.mean() - 25.0) < 2.0
    assert abs(np.corrcoef(light, wander)[0, 1]) < 0.4                  # the light does not


SIGNED = {'suite2p_old': {'scale': 1.0, 'shift': 0.0, 'exact': True}}      # an extraction from a signed, unshifted movie


def session_with_level(tmp_path, mean, baseline, movies=None, extractions=SIGNED):
    session = tmp_path / 'Animal' / '20200101d' / '120000tUTC_SP_test'
    session.mkdir(parents=True, exist_ok=True)
    mg.save_flyback_level(str(session / 'acq_00001_flyback_level.npz'),
                          {'mean': mean, 'median': baseline + 4.0, 'baseline': baseline, 'gaps': [(44, 56)], 'n_samples': 768,
                           'movies': movies or {}, 'extractions': extractions or {}})
    return str(session)


def test_load_additive_level_modes_smoothing_and_refusals(tmp_path):
    rng = np.random.default_rng(2)
    n = 400
    baseline = BASELINE + 3.0 * np.sin(np.arange(n) / 40.0)
    light = np.where(np.arange(n) < 300, 30.0, 0.0)                       # the display switches off at frame 300
    mean = baseline + light + rng.normal(0, 1.5, n)
    session = session_with_level(tmp_path, mean, baseline)
    old = dict(variant='suite2p_old')

    full, info = sessionio.load_additive_level(session, n_frames=n, mode='full', **old)
    assert np.allclose(full, mean, atol=1e-4) and info['mode'] == 'full' and (info['scale'], info['shift']) == (1.0, 0.0)
    assert abs(info['mean_light'] - light.mean()) < 0.5 and abs(info['mean_baseline'] - baseline.mean()) < 1e-3
    only_light, _ = sessionio.load_additive_level(session, n_frames=n, mode='light', **old)
    assert np.allclose(only_light, mean - baseline, atol=1e-4)           # the baseline wander stays out of it
    only_baseline, info_b = sessionio.load_additive_level(session, n_frames=n, mode='baseline', **old)
    assert np.allclose(only_baseline, baseline, atol=1e-4) and info_b['mode'] == 'baseline'   # the light stays in
    assert np.allclose(only_light + only_baseline, full, atol=1e-4)       # the two parts make up the whole
    assert sessionio.ADDITIVE_LEVEL_MODES == ('none', 'light', 'baseline', 'full')

    smooth, _ = sessionio.load_additive_level(session, n_frames=n, mode='light', smooth_sec=5.0, framerate=6.0, **old)
    assert np.std(smooth[50:250] - 30.0) < 0.5 * np.std(only_light[50:250] - 30.0)          # less noise
    assert abs(smooth[280] - 30.0) < 1.5 and abs(smooth[320]) < 1.5                         # the step survives

    with pytest.raises(ValueError):
        sessionio.load_additive_level(session, n_frames=n + 1, **old)    # never cropped to fit
    with pytest.raises(ValueError):
        sessionio.load_additive_level(session, mode='none', **old)
    with pytest.raises(ValueError):
        sessionio.load_additive_level(session, smooth_sec=5.0, **old)    # smoothing needs the framerate
    empty = tmp_path / 'Animal' / '20200102d' / '120000tUTC_SP_none'
    empty.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        sessionio.load_additive_level(str(empty))


def test_the_level_is_put_into_the_units_of_the_extraction_and_refused_when_they_are_unknown(tmp_path):
    """F = scale * (raw + shift). The reshape step adds a constant to every saved value when a recording holds
    negative values, and suite2p halves the unsigned movie it then reads. Both must be undone per EXTRACTION, because
    a movie can be replaced under the same name after an extraction read the earlier version. Nothing is guessed."""
    n = 50
    baseline, mean = np.full(n, BASELINE), np.full(n, BASELINE + 30.0)   # level 0, light 30, in raw counts
    movies = {'acq_preprocd_olap02px.h5': {'shift': 80.0, 'dtype': 'uint16', 'written': 200.0},
              'acq_preprocd_olap12px.h5': {'shift': 0.0, 'dtype': 'int16', 'written': 100.0},
              'acq_preprocd_bad.h5': {'shift': float('nan'), 'dtype': 'uint16', 'written': 100.0}}
    extractions = {'suite2p_june': {'scale': 1.0, 'shift': 0.0, 'exact': False},
                   'suite2p_october': {'scale': 0.5, 'shift': 80.0, 'exact': True}}
    session = session_with_level(tmp_path, mean, baseline, movies, extractions)
    load = sessionio.load_additive_level

    # 1. the extraction's own record wins, whatever movie name it carries
    for mode, june, october in (('full', 0.0, 40.0), ('light', 30.0, 15.0)):
        a, _ = load(session, mode=mode, variant='suite2p_june', source='acq_preprocd_olap02px.h5')
        b, info = load(session, mode=mode, variant='/some/where/suite2p_october', source='acq_preprocd_olap02px.h5')
        assert np.allclose(a, june) and np.allclose(b, october)
    assert (info['scale'], info['shift'], info['calibration']) == (0.5, 80.0, 'measured from the extraction')

    # 2. otherwise the movie's record, but only for an extraction that ran after that movie was written
    later, info = load(session, mode='full', variant='suite2p_new', source='acq_preprocd_olap02px.h5', extraction_time=300.0)
    assert np.allclose(later, 40.0) and info['calibration'] == 'record of the movie it read'
    signed, _ = load(session, mode='full', source='/data/acq_preprocd_olap12px.h5')
    assert np.allclose(signed, 0.0)
    for unknown in (dict(variant='suite2p_new', source='acq_preprocd_olap02px.h5', extraction_time=150.0),   # movie is newer
                    dict(variant='suite2p_new', source='acq_preprocd_bad.h5'), dict(source='never_measured.h5'), dict()):
        for mode in ('full', 'light'):
            with pytest.raises(ValueError, match='scale and shift'):
                load(session, mode=mode, **unknown)

    # 3. given directly
    given, _ = load(session, mode='full', scale=0.5, shift=20.0)
    assert np.allclose(given, 10.0)
    # the shift belongs to the baseline part: baseline -30 + shift 80, halved; with the light (15) it is 'full' (40)
    base, _ = load(session, mode='baseline', variant='suite2p_october')
    assert np.allclose(base, 25.0)

    # writing the file again for another movie keeps what was recorded
    mg.save_flyback_level(os.path.join(session, 'acq_00001_flyback_level.npz'),
                          {'mean': mean, 'median': baseline, 'baseline': baseline, 'gaps': [(44, 56)], 'n_samples': 768,
                           'movies': {'acq_preprocd_undist_crossfade.h5': {'shift': 72.0, 'dtype': 'uint16', 'written': 400.0}}})
    again, _ = load(session, mode='full', variant='suite2p_october')
    new, _ = load(session, mode='full', source='acq_preprocd_undist_crossfade.h5')
    assert np.allclose(again, 40.0) and np.allclose(new, 36.0)


def test_extraction_identity_and_movie_scale():
    assert sessionio.extraction_source({'h5py': ['/data/x/acq_preprocd_olap02px.h5']}) == 'acq_preprocd_olap02px.h5'
    assert sessionio.extraction_source({'h5py': [], 'tiff_list': ['a.tif']}) == 'a.tif'
    assert sessionio.extraction_source({}) is None
    ident = sessionio.extraction_identity({'path': '/s/suite2p_cellpose3_d6px', 'ops': {'h5py': '/d/m.h5', 'date_proc': 5.0}})
    assert ident == {'variant': 'suite2p_cellpose3_d6px', 'source': 'm.h5', 'extraction_time': 5.0}
    assert mg.movie_scale('uint16') == 0.5 and mg.movie_scale('int16') == 1.0 and mg.movie_scale(np.dtype('int16')) == 1.0


def test_scale_and_shift_are_read_off_a_mean_image():
    """An extraction's mean image against the raw mean image gives its units: slope 1 or 0.5, shift to a count or so.
    A slope that is neither, or pictures that do not agree, give None."""
    rng = np.random.default_rng(4)
    raw = 300.0 + 400.0 * rng.random((120, 90))
    blur = lambda x: x + rng.normal(0, 8.0, x.shape)                       # registration and frame sampling differ
    scale, shift, r = mg.scale_and_shift(raw, blur(0.5 * (raw + 80.0)))
    assert scale == 0.5 and abs(shift - 80.0) < 1.5 and r > 0.95
    scale, shift, _ = mg.scale_and_shift(raw, blur(raw))
    assert scale == 1.0 and abs(shift) < 1.5
    assert mg.scale_and_shift(raw, blur(0.7 * raw))[0] is None
    assert mg.scale_and_shift(raw, rng.random(raw.shape))[0] is None


def test_subtracting_the_level_removes_a_shared_offset_and_is_off_by_default():
    """A level added to every ROI and neuropil trace is undone exactly by passing it in. Without it the function does
    what it always did: same numbers, and the documented identity ``Fraw is frois`` when nothing is corrected."""
    rng = np.random.default_rng(3)
    n_roi, n = 12, 1200
    f = 150.0 + 20.0 * rng.random((n_roi, 1)) + rng.normal(0, 5, (n_roi, n))
    fneu = 90.0 + rng.normal(0, 3, (n_roi, n))
    level = BASELINE + 30.0 + 4.0 * np.sin(np.arange(n) / 25.0) + np.where(np.arange(n) > 1000, -30.0, 0.0)

    clean = sessionio.compute_fluorescence_metrics(f, 6.0, fneu=fneu)
    undone = sessionio.compute_fluorescence_metrics(f + level, 6.0, fneu=fneu + level, additive_level=level)
    for key in ('FdFF', 'Fzsc', 'F0', 'Fraw'):
        assert np.allclose(undone[key], clean[key], atol=1e-8)
    left_in = sessionio.compute_fluorescence_metrics(f + level, 6.0, fneu=fneu + level)      # the default: nothing subtracted
    assert not np.allclose(left_in['Fraw'], clean['Fraw'], atol=1.0)
    assert not np.allclose(left_in['FdFF'], clean['FdFF'], atol=1e-3)

    plain = sessionio.compute_fluorescence_metrics(f, 6.0)
    assert plain['Fraw'] is f
    with pytest.raises(ValueError):
        sessionio.compute_fluorescence_metrics(f, 6.0, additive_level=level[:-1])


def test_reading_dff_without_the_full_level_warns_and_z_scores_do_not():
    """dF/F divides by F0, so whatever the additive level adds to F0 makes it wrong. Reading 'FdFF' from a table or
    from a session's traces that did not have the FULL level subtracted warns. z-scores never do, and neither does a
    table that does not say how it was built."""
    import warnings
    import xarray as xr
    import response_table as rt
    import images
    import noise_correlation
    rng = np.random.default_rng(5)
    n_roi, n_cond, n_rep, n_t = 4, 3, 5, 8
    values = rng.normal(size=(n_roi, n_cond, n_rep, n_t))
    ds = xr.Dataset({m: (('roi', 'condition', 'repeat', 'time'), values) for m in ('FdFF', 'Fzsc')},
                    coords={'excluded': (('condition', 'repeat'), np.zeros((n_cond, n_rep), bool)),
                            'epoch': ('time', np.array([rt.EPOCH_ISI_PRE] * 2 + [rt.EPOCH_STIM] * 4 + [rt.EPOCH_ISI_POST] * 2))})

    def raised(fn):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fn()
        return [w for w in caught if issubclass(w.category, rt.AdditiveLevelWarning)]

    for mode, expect in (('none', True), ('light', True), ('baseline', True), ('full', False), (None, False)):
        table = ds.copy()
        if mode is not None:
            table.attrs['additive_level'] = mode
        for use in (lambda: rt.stim_window_response(table, 'FdFF'), lambda: images.responsive_anova(table, 'FdFF'),
                    lambda: noise_correlation.window_residuals(table, 'FdFF')):
            assert bool(raised(use)) is expect, mode
        assert not raised(lambda: rt.stim_window_response(table, 'Fzsc'))          # z-scores: never
        traces = sessionio.Traces(FdFF=values, Fzsc=values, F0=values)
        traces.additive_level = mode
        assert bool(raised(lambda: traces['FdFF'])) is expect
        assert not raised(lambda: traces['Fzsc']) and not raised(lambda: dict(traces.items()))
    message = str(raised(lambda: rt.check_metric(ds.assign_attrs(additive_level='none'), 'FdFF'))[0].message)
    assert 'detector baseline' in message and 'display light' in message and "additive_level='full'" in message
    assert 'display light' not in str(raised(lambda: rt.check_metric(ds.assign_attrs(additive_level='light'), 'FdFF'))[0].message)


def test_response_table_builder_takes_the_option_and_defaults_to_none():
    """Real session, skipped without data or without a measured flyback level: the default records 'none' and equals
    the table built before the option existed; 'light' and 'full' change dF/F a little and z-scores hardly at all."""
    try:
        session = paths.session('Cadbury20221016d152643tUTC')
    except (KeyError, FileNotFoundError):
        pytest.skip('session not available')
    if not os.path.isdir(session) or sessionio.flyback_level_file(session) is None:
        pytest.skip('no session data or no flyback-level file')
    sel = np.arange(0, 200, 5)
    kw = dict(roi_select=sel, equalize_repeats=True)
    ds0, ctx0 = sessionio.build_session_response_table(session, **kw)
    assert ctx0['additive_level'] == {'mode': 'none'}
    assert ds0.attrs['additive_level'] == 'none' and ctx0['traces'].additive_level == 'none'
    import response_table as rt
    with pytest.warns(rt.AdditiveLevelWarning):
        rt.stim_window_response(ds0, 'FdFF')
    for mode in ('light', 'baseline', 'full'):
        ds, ctx = sessionio.build_session_response_table(session, additive_level=mode, **kw)
        assert ds.attrs['additive_level'] == mode and ctx['traces'].additive_level == mode
        assert ctx['additive_level']['mode'] == mode and 15.0 < ctx['additive_level']['mean_light'] < 40.0
        z0, z = ds0['Fzsc'].values.ravel(), ds['Fzsc'].values.ravel()
        ok = np.isfinite(z0) & np.isfinite(z)
        assert np.corrcoef(z0[ok], z[ok])[0, 1] > 0.98
        assert not np.allclose(ds0['FdFF'].values[np.isfinite(ds0['FdFF'].values)],
                               ds['FdFF'].values[np.isfinite(ds0['FdFF'].values)])
    with pytest.raises(ValueError):
        sessionio.build_session_response_table(session, additive_level='yes', **kw)
