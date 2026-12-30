"""Tests for the opt-in floor on F0 (DH 2026-12-30): OFF by default, touches dF/F only, and in a response table
empties (and records) whole trials ROI by ROI. Synthetic data throughout."""
import inspect
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import mroi_geometry as mg  # noqa: E402
import response_table as rt  # noqa: E402
import sessionio  # noqa: E402

FRAMERATE, FLOOR = 6.0, 10.0
N_ISI, N_STIM, SPACING, N_COND, N_REP = 3, 5, 60, 4, 6


def session_traces(seed=0, n_roi=6, dim=(1, 4)):
    """Raw traces (n_roi, n_frames) and a stimulus log. Most ROIs sit near 150 counts. The ROIs in ``dim`` sit at 30
    counts and sink to about 2 counts over the middle third of the trials (longer than the 60 s window of the
    baseline filter, so F0 follows), so their F0 crosses the floor there and only there. The conditions cycle, so
    every condition has trials inside and outside that stretch. Every ROI responds to condition 0."""
    rng = np.random.default_rng(seed)
    cond = np.tile(np.arange(N_COND), N_REP)
    onsets = 400 + SPACING * np.arange(cond.size)                   # trials start after the baseline filter settles
    n = int(onsets.max() + N_STIM + N_ISI + 400)
    f = 150.0 + 10.0 * rng.random((n_roi, 1)) + rng.normal(0, 2.0, (n_roi, n))
    sink = np.zeros(n)
    sink[onsets[8] - SPACING // 2: onsets[16] - SPACING // 2] = 28.0
    for r in dim:
        f[r] = 30.0 - sink + rng.normal(0, 1.0, n)
    for c, on in zip(cond, onsets):
        if c == 0:
            f[:, on:on + N_STIM] += 15.0
    stimlog = pd.DataFrame({'cond': cond, 'acqfr_stim_i': onsets})
    return f, stimlog


def table(f, stimlog, floor=None, action='blank'):
    traces = sessionio.compute_fluorescence_metrics(f, FRAMERATE, f0_floor=floor, f0_floor_action=action)
    blanked = rt.DFF_METRICS if (floor is not None and action == 'blank') else ()
    ds = rt.build_response_table(traces, stimlog, N_ISI, N_STIM, framerate=FRAMERATE, incomplete=blanked)
    info = None
    if floor is not None:
        ds, info = sessionio.apply_f0_floor_to_table(ds, traces['F0'], floor, action)
    return ds, traces, info


def test_the_floor_is_off_by_default_and_then_nothing_changes():
    for fn in (sessionio.compute_fluorescence_metrics, sessionio.build_session_response_table):
        p = inspect.signature(fn).parameters
        assert p['f0_floor'].default is None and p['f0_floor_action'].default == 'blank'
    f, _ = session_traces()
    plain = sessionio.compute_fluorescence_metrics(f, FRAMERATE)
    again = sessionio.compute_fluorescence_metrics(f, FRAMERATE, f0_floor=None, f0_floor_action='clip')
    for key in ('FdFF', 'Fzsc', 'F0', 'Fraw'):
        assert np.array_equal(plain[key], again[key])
    assert sessionio.resolve_f0_floor(None) == (None, {'floor': None})


def test_only_dff_is_touched_and_only_below_the_floor():
    f, _ = session_traces()
    plain = sessionio.compute_fluorescence_metrics(f, FRAMERATE)
    below = plain['F0'] < FLOOR
    assert below[[1, 4]].any() and not below[[0, 2, 3, 5]].any()         # the dim ROIs cross the floor, the others never
    assert 0.1 < below[1].mean() < 0.5                                   # and only for part of the recording
    for action in ('blank', 'clip'):
        floored = sessionio.compute_fluorescence_metrics(f, FRAMERATE, f0_floor=FLOOR, f0_floor_action=action)
        for key in ('Fzsc', 'F0', 'Fraw'):
            assert np.array_equal(floored[key], plain[key]), key        # z-score, baseline and trace: untouched
        assert np.array_equal(floored['FdFF'][~below], plain['FdFF'][~below])
        if action == 'blank':
            assert np.all(np.isnan(floored['FdFF'][below])) and np.all(np.isfinite(floored['FdFF'][~below]))
        else:
            fd = plain['Fraw'] - plain['F0']
            assert np.allclose(floored['FdFF'][below], fd[below] / FLOOR) and np.all(np.isfinite(floored['FdFF']))
    # the same split through the helper, and what it refuses
    fdff, mask = sessionio.dff_with_f0_floor(plain['Fraw'] - plain['F0'], plain['F0'], FLOOR)
    assert np.array_equal(mask, below) and np.all(np.isnan(fdff[below]))
    for bad in (0.0, -5.0, np.nan):
        with pytest.raises(ValueError):
            sessionio.compute_fluorescence_metrics(f, FRAMERATE, f0_floor=bad)
    with pytest.raises(ValueError):
        sessionio.compute_fluorescence_metrics(f, FRAMERATE, f0_floor=FLOOR, f0_floor_action='zero')


def test_a_floor_of_one_count_guards_the_division_but_not_the_value():
    """DH's question. A baseline of 3 counts passes a 1 count floor, and a 2 count error in it changes dF/F threefold."""
    f0 = np.array([[3.0, 3.0, 0.5, -2.0]])
    fd = np.array([[1.5, 1.5, 1.5, 1.5]])
    one, below = sessionio.dff_with_f0_floor(fd, f0, 1.0)
    assert list(below[0]) == [False, False, True, True] and one[0, 0] == 0.5        # 3 counts: kept as is
    assert (fd / (f0 - 2.0))[0, 0] == 3.0 * (fd / (f0 + 0.0))[0, 0]                # the same ROI with F0 off by 2 counts
    ten, below = sessionio.dff_with_f0_floor(fd, f0, FLOOR)
    assert below.all() and np.isnan(ten).all()


def test_a_trial_below_the_floor_is_emptied_whole_for_that_roi_only_and_recorded():
    f, stimlog = session_traces()
    plain, _, _ = table(f, stimlog)
    ds, traces, info = table(f, stimlog, FLOOR, 'blank')
    mask = ds[rt.F0_FLOOR_MASK]
    assert mask.dims == ('roi', 'condition', 'repeat') and mask.dtype == bool
    assert ds.attrs['f0_floor'] == FLOOR and ds.attrs['f0_floor_action'] == 'blank'
    m = mask.values
    assert m[[1, 4]].any() and not m[[1, 4]].all() and not m[[0, 2, 3, 5]].any()     # some trials of the dim ROIs only
    # the mask is "F0 below the floor at ANY frame of the trial window"
    assert np.array_equal(m, (plain['F0'].transpose('roi', 'condition', 'repeat', 'time').values < FLOOR).any(axis=3))
    dff = ds['FdFF'].transpose('roi', 'condition', 'repeat', 'time').values
    assert np.all(np.isnan(dff[m])) and np.all(np.isfinite(dff[~m]))                 # whole trials, nothing partial
    assert np.array_equal(dff[~m], plain['FdFF'].transpose('roi', 'condition', 'repeat', 'time').values[~m])
    for key in ('Fzsc', 'F0', 'Fraw'):                                               # nothing else is touched
        assert np.array_equal(ds[key].values, plain[key].values)
    rt.assert_complete(ds, incomplete=rt.DFF_METRICS)
    with pytest.raises(ValueError):
        rt.assert_complete(ds)                                                       # the NaN is not silently accepted
    # per-ROI share of the recording below the floor, and the counts
    frac = ds['f0_below_floor_fraction'].values
    assert np.allclose(frac, (traces['F0'] < FLOOR).mean(axis=1)) and frac[0] == 0 and 0.1 < frac[1] < 0.5
    assert info['n_rois'] == 6 and info['n_rois_below'] == 2 and info['n_rois_with_a_trial_below'] == 2
    assert info['n_roi_trials_below'] == int(m.sum()) and info['action'] == 'blank'

    # analyses: the ROI has fewer trials, nothing else changes
    tr = rt.trial_response(ds, 'FdFF').transpose('roi', 'condition', 'repeat').values
    tr0 = rt.trial_response(plain, 'FdFF').transpose('roi', 'condition', 'repeat').values
    assert np.array_equal(np.isnan(tr), m) and np.array_equal(tr[~m], tr0[~m])
    p, p0 = rt.anova_selective(ds, 'FdFF', exclude_blank=False), rt.anova_selective(plain, 'FdFF', exclude_blank=False)
    assert np.array_equal(p[[0, 2, 3, 5]], p0[[0, 2, 3, 5]])                         # ROIs above the floor: identical
    assert np.all(np.isfinite(p[[1, 4]])) and np.all(p[[1, 4]] < 0.01)               # the dim ROIs: tested on what is left
    resp = rt.stim_window_response(ds, 'FdFF').transpose('roi', 'condition').values
    assert np.all(np.isfinite(resp))                                                 # every condition keeps some trials
    assert np.all(np.isfinite(rt.split_half_reliability(ds, 'FdFF', n_splits=10)))
    assert np.array_equal(rt.anova_selective(ds, 'Fzsc', exclude_blank=False),
                          rt.anova_selective(plain, 'Fzsc', exclude_blank=False))    # z-score results: identical


def test_an_roi_below_the_floor_throughout_has_no_dff_and_keeps_its_z_score():
    f, stimlog = session_traces()
    f[2] = 3.0 + np.random.default_rng(9).normal(0, 0.5, f.shape[1])
    ds, _, info = table(f, stimlog, FLOOR, 'blank')
    assert ds[rt.F0_FLOOR_MASK].values[2].all() and ds['f0_below_floor_fraction'].values[2] == 1.0
    assert info['n_rois_always_below'] == 1
    assert np.isnan(rt.anova_selective(ds, 'FdFF', exclude_blank=False)[2])           # no trial left: no test
    assert np.isfinite(rt.anova_selective(ds, 'Fzsc', exclude_blank=False)[2])


def test_clip_empties_nothing_and_still_marks_the_trials():
    f, stimlog = session_traces()
    blank, _, _ = table(f, stimlog, FLOOR, 'blank')
    ds, _, info = table(f, stimlog, FLOOR, 'clip')
    rt.assert_complete(ds)                                                           # complete: no NaN anywhere
    assert np.array_equal(ds[rt.F0_FLOOR_MASK].values, blank[rt.F0_FLOOR_MASK].values)
    assert ds.attrs['f0_floor_action'] == 'clip' and info['action'] == 'clip'
    m = ds[rt.F0_FLOOR_MASK].values
    dff = ds['FdFF'].transpose('roi', 'condition', 'repeat', 'time').values
    assert np.array_equal(dff[~m], blank['FdFF'].transpose('roi', 'condition', 'repeat', 'time').values[~m])
    with pytest.raises(ValueError):
        rt.blank_trials_below_f0_floor(ds, FLOOR, action='zero')
    with pytest.raises(ValueError):
        rt.blank_trials_below_f0_floor(ds[['FdFF']], FLOOR)                          # no F0 in the table


def test_shuffling_the_stimulus_labels_moves_the_record_with_the_trials():
    f, stimlog = session_traces()
    ds, _, _ = table(f, stimlog, FLOOR, 'blank')
    shuffled = rt.shuffle_condition_labels(ds, seed=3)
    moved = shuffled[rt.F0_FLOOR_MASK].values
    empty = np.isnan(shuffled['FdFF'].transpose('roi', 'condition', 'repeat', 'time').values).all(axis=3)
    assert np.array_equal(moved, empty) and moved.sum() == ds[rt.F0_FLOOR_MASK].values.sum()
    assert not np.array_equal(moved, ds[rt.F0_FLOOR_MASK].values)


def test_the_automatic_floor_is_three_sd_of_the_level_in_the_units_of_the_extraction(tmp_path):
    rng = np.random.default_rng(4)
    n = 500
    baseline = -30.0 + 2.0 * np.sin(np.arange(n) / 30.0)
    mean = baseline + np.where(np.arange(n) < 400, 25.0, 0.0) + rng.normal(0, 1.0, n)
    session = tmp_path / 'Animal' / '20200101d' / '120000tUTC_SP_test'
    session.mkdir(parents=True)
    mg.save_flyback_level(str(session / 'acq_00001_flyback_level.npz'),
                          {'mean': mean, 'median': baseline, 'baseline': baseline, 'gaps': [(44, 56)], 'n_samples': 768,
                           'movies': {}, 'extractions': {'suite2p_signed': {'scale': 1.0, 'shift': 0.0, 'exact': True},
                                                         'suite2p_halved': {'scale': 0.5, 'shift': 80.0, 'exact': True}}})
    s2p = lambda name: {'path': '/x/' + name, 'ops': {}}
    floor, info = sessionio.resolve_f0_floor('auto', str(session), s2p('suite2p_signed'), n_frames=n)
    assert np.isclose(floor, 3.0 * np.std(mean)) and np.isclose(info['floor_raw_counts'], floor) and info['scale'] == 1.0
    assert sessionio.F0_FLOOR_AUTO_SD == 3.0 and 'auto' in info['source'] and np.isclose(info['level_sd'], np.std(mean))
    halved, info = sessionio.resolve_f0_floor('auto', str(session), s2p('suite2p_halved'), n_frames=n)
    assert np.isclose(halved, 0.5 * floor) and np.isclose(info['floor_raw_counts'], floor)   # same floor in raw counts
    # a number is taken as counts of the traces; raw counts are reported when the scale is known
    assert sessionio.resolve_f0_floor(8, scale=0.5) == (8.0, {'floor': 8.0, 'source': 'given', 'scale': 0.5,
                                                               'floor_raw_counts': 16.0})
    assert sessionio.resolve_f0_floor(8.0)[1]['floor_raw_counts'] is None
    for bad in ('3sd', 0, -1.0, float('nan')):
        with pytest.raises(ValueError):
            sessionio.resolve_f0_floor(bad, str(session), s2p('suite2p_signed'))
    with pytest.raises(ValueError, match='scale and shift'):
        sessionio.resolve_f0_floor('auto', str(session), s2p('suite2p_unknown'))     # units unknown: refused, not guessed
    empty = tmp_path / 'Animal' / '20200102d' / '120000tUTC_SP_none'
    empty.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        sessionio.resolve_f0_floor('auto', str(empty), s2p('suite2p_signed'))
