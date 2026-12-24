#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for noise_correlation: the trial-to-trial covariance of a pair of ROIs, split into the part that persists
across the frames of the response window and the part that is independent from frame to frame.

Everything here is synthetic, so the true answer is known: a signal shared by all ROIs and a private one (both
constant within a trial, so both persist), photon-like noise that is new in every frame, and optionally a
fluctuation that is new in every frame but COMMON to all ROIs (what a laser or detector artifact would be).
"""
import os
import sys

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import noise_correlation as nc
import response_table as rt


def _ds(arr, n_isi, n_stim, metric='Fzsc'):
    n_roi, n_cond, n_rep, T = arr.shape
    ep = np.array([rt.EPOCH_ISI_PRE] * n_isi + [rt.EPOCH_STIM] * n_stim + [rt.EPOCH_ISI_POST] * (T - n_isi - n_stim))
    return xr.Dataset({metric: (('roi', 'condition', 'repeat', 'time'), arr.astype(float))},
                      coords={'roi': np.arange(n_roi), 'condition': np.arange(n_cond), 'repeat': np.arange(n_rep),
                              'time': np.arange(T), 'epoch': ('time', ep),
                              'excluded': (('condition', 'repeat'), np.zeros((n_cond, n_rep), bool))})


def _session(noise_sd, rng, n_cond=20, n_rep=30, n_stim=5, n_isi=2, shared_sd=1.0, private_sd=1.0, shared_frame_sd=0.0):
    """(roi, condition, repeat, time): tuning + a shared and a private trial-to-trial signal + noise per frame."""
    noise_sd = np.asarray(noise_sd, float)
    n_roi, T = len(noise_sd), 2 * n_isi + n_stim
    arr = rng.normal(0, 2, (n_roi, n_cond, 1, 1)) + rng.normal(0, shared_sd, (1, n_cond, n_rep, 1)) \
        + rng.normal(0, private_sd, (n_roi, n_cond, n_rep, 1)) \
        + rng.normal(0, 1, (n_roi, n_cond, n_rep, T)) * noise_sd[:, None, None, None] \
        + rng.normal(0, shared_frame_sd, (1, n_cond, n_rep, T))
    return _ds(arr, n_isi, n_stim)


def _all_pairs(idx):
    idx = np.asarray(idx)
    a, b = np.triu_indices(len(idx), 1)
    return idx[a], idx[b]


def test_split_is_exact_and_matches_the_usual_noise_correlation():
    rng = np.random.default_rng(0)
    ds = _session(rng.uniform(0.5, 3.0, 8), rng, n_cond=6, n_rep=7, shared_frame_sd=0.7)
    resid, dof = nc.window_residuals(ds, 'Fzsc', dtype=np.float64)
    assert resid.shape == (8, 42, 5) and dof == 42 - 6
    i, j = _all_pairs(np.arange(8))
    P = nc.pair_split(resid, dof, i, j)
    n = 5
    np.testing.assert_allclose(P['cov'], P['cov_persistent'] + P['cov_frame'] / n, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(P['r'], P['r_persistent_part'] + P['r_frame_part'], rtol=1e-10, atol=1e-12)
    roi = P['roi']
    np.testing.assert_allclose(roi['var'], roi['var_persistent'] + roi['var_frame'] / n, rtol=1e-10)
    np.testing.assert_allclose(roi['noise_share'], roi['var_frame'] / n / roi['var'], rtol=1e-10)
    # against the usual computation: the trial responses of the table, condition means removed, then correlated
    tr = rt.trial_response(ds, 'Fzsc').transpose('roi', 'condition', 'repeat').values
    res = (tr - tr.mean(2, keepdims=True)).reshape(8, -1)
    np.testing.assert_allclose(roi['var'], (res ** 2).sum(1) / dof, rtol=1e-10)
    np.testing.assert_allclose(P['r'], np.corrcoef(res)[i, j], rtol=1e-10)
    # the frame part by its definition: the same-frame covariance minus what lags 1 and 2 say it should be
    k = 3
    a, b = resid[i[k]], resid[j[k]]

    def lagged(q):
        return (np.sum(a[:, :n - q] * b[:, q:]) + np.sum(a[:, q:] * b[:, :n - q])) / (2 * (n - q) * dof)

    assert np.isclose(P['cov_frame'][k], lagged(0) - (2 * lagged(1) - lagged(2)))
    assert np.isclose(roi['var_frame'][i[k]], np.sum(a * a) / (n * dof) - (2 * np.sum(a[:, :-1] * a[:, 1:]) / ((n - 1) * dof)
                                                                           - np.sum(a[:, :-2] * a[:, 2:]) / ((n - 2) * dof)))


def test_noise_corrected_measure_does_not_depend_on_the_noise_level():
    """The same shared and private signal in quiet and in noisy ROIs. As usually computed the noisy pairs look far
    less correlated; the covariance and the pooled correlation of the persistent parts are the same, and right."""
    rng = np.random.default_rng(1)
    ds = _session([0.5] * 20 + [6.0] * 20, rng)                # truth: shared variance 1 of 2 that persist -> 0.5
    P = nc.pair_split(*nc.window_residuals(ds), *_all_pairs(np.arange(40)))
    quiet = (P['i'] < 20) & (P['j'] < 20)
    noisy = (P['i'] >= 20) & (P['j'] >= 20)
    q, z = nc.pooled(P, quiet), nc.pooled(P, noisy, n_boot=50)
    assert q['n_pairs'] == z['n_pairs'] == 190
    assert q['r'] > 0.42 and z['r'] < 0.16                     # 1 / 2.05 against 1 / 9.2
    assert abs(q['r_persistent'] - 0.5) < 0.06 and abs(z['r_persistent'] - 0.5) < 0.06
    assert abs(q['cov'] - z['cov']) < 0.1 and abs(q['cov'] - 1.0) < 0.15
    assert q['noise_share'] < 0.05 and abs(z['noise_share'] - 7.2 / 9.2) < 0.05
    assert abs(q['r_frame']) < 0.01 and abs(z['r_frame']) < 0.01          # nothing is shared within a frame
    assert z['sensitivity'] > 2.5 > q['sensitivity'] and 0.0 < z['r_persistent_se'] < 0.05
    # one pair at a time: given for the quiet ROIs, withheld wherever the noise share of an ROI is over the limit
    share = P['roi']['noise_share']
    over = (share[P['i']] > 0.75) | (share[P['j']] > 0.75)
    assert np.isnan(P['r_persistent'][over]).all() and np.isfinite(P['r_persistent'][~over]).all()
    assert not over[quiet].any() and over[noisy].mean() > 0.5
    assert abs(np.mean(P['r_persistent'][quiet]) - 0.5) < 0.06
    loose = nc.pair_split(*nc.window_residuals(ds), P['i'], P['j'], max_noise_share=0.95)
    assert np.isfinite(loose['r_persistent'][noisy]).mean() > 0.9


def test_what_is_shared_within_single_frames_is_set_apart():
    """A fluctuation that is new in every frame but common to all ROIs raises r as usually computed. It lands in the
    frame part, and the persistent part is untouched."""
    rng = np.random.default_rng(2)
    clean = nc.pooled(nc.pair_split(*nc.window_residuals(_session([1.0] * 24, rng)), *_all_pairs(np.arange(24))))
    rng = np.random.default_rng(2)
    P = nc.pair_split(*nc.window_residuals(_session([1.0] * 24, rng, shared_frame_sd=2.0)), *_all_pairs(np.arange(24)))
    dirty = nc.pooled(P)
    assert dirty['r'] > clean['r'] + 0.1                       # (1 + 4/5) / (2 + 5/5) against 1 / (2 + 1/5)
    assert abs(dirty['r_frame'] - 0.8) < 0.03                  # 4 of the 5 units of frame variance are common
    assert abs(dirty['r_frame_part'] - 0.8 / 3.0) < 0.03 and abs(clean['r_frame_part']) < 0.01
    assert abs(dirty['r_persistent'] - 0.5) < 0.06 and abs(clean['r_persistent'] - 0.5) < 0.06
    assert abs(dirty['cov_persistent'] - clean['cov_persistent']) < 0.08


def test_a_signal_that_fades_within_the_window_is_not_mistaken_for_frame_noise():
    """A shared signal that loses 15% of itself from one frame to the next, and nothing shared within single frames.
    Only the step from lag 1 to lag 0 counts as frame-independent, so the signal stays in the persistent part: the
    frame parts of two ROIs are uncorrelated and the persistent parts are the same signal."""
    rng = np.random.default_rng(7)
    n_roi, n_cond, n_rep, n = 16, 20, 30, 6
    shared = np.empty((1, n_cond, n_rep, n))
    shared[..., 0] = rng.normal(0, 1, (1, n_cond, n_rep))
    for f in range(1, n):                                       # stationary, lag-k correlation 0.85 ** k
        shared[..., f] = 0.85 * shared[..., f - 1] + np.sqrt(1 - 0.85 ** 2) * rng.normal(0, 1, (1, n_cond, n_rep))
    arr = shared + rng.normal(0, 2, (n_roi, n_cond, n_rep, n))
    out = nc.pooled(nc.pair_split(*nc.window_residuals(_ds(arr, 0, n)), *_all_pairs(np.arange(n_roi))))
    assert 0.45 < out['r'] < 0.6                               # 0.75 shared of 0.75 + 4 / 6
    assert abs(out['r_frame']) < 0.02 and abs(out['r_frame_part']) < 0.01
    assert abs(out['r_persistent'] - 1.0) < 0.08
    assert abs(out['noise_share'] - (4.0 / 6) / (0.748 + 4.0 / 6)) < 0.04


def test_a_window_of_two_frames_uses_lag_one():
    rng = np.random.default_rng(8)
    ds = _session([1.0] * 12, rng, n_stim=2)
    out = nc.pooled(nc.pair_split(*nc.window_residuals(ds), *_all_pairs(np.arange(12))))
    assert abs(out['r_persistent'] - 0.5) < 0.08 and abs(out['r_frame']) < 0.02
    assert abs(out['noise_share'] - 0.5 / 2.5) < 0.04


def test_excluded_trials_and_conditions_with_one_trial():
    rng = np.random.default_rng(3)
    ds = _session([1.0] * 5, rng, n_cond=4, n_rep=6)
    excluded = np.zeros((4, 6), bool)
    excluded[0, :5] = True                                      # condition 0 keeps one trial: no residual, dropped
    excluded[1, 2] = True
    ds = ds.assign_coords(excluded=(('condition', 'repeat'), excluded))
    ds['Fzsc'].values[3, 2, 4, 3] = np.nan                      # one unusable frame takes its trial out for every ROI
    resid, dof = nc.window_residuals(ds, dtype=np.float64)
    assert resid.shape == (5, 5 + 5 + 6, 5) and dof == 16 - 3
    assert np.isfinite(resid).all()
    np.testing.assert_allclose(resid[:, :5].mean(1), 0.0, atol=1e-12)     # condition 1: its five trials about their mean
    kept = ds['Fzsc'].values[:, 1][:, [0, 1, 3, 4, 5]][:, :, 2:7]
    np.testing.assert_allclose(resid[:, :5], kept - kept.mean(1, keepdims=True))
    all_out = ds.assign_coords(excluded=(('condition', 'repeat'), np.ones((4, 6), bool)))
    with pytest.raises(ValueError, match='two usable trials'):
        nc.window_residuals(all_out)


def test_the_window_is_the_one_trial_response_uses_and_needs_two_frames():
    rng = np.random.default_rng(4)
    ds = _session([1.0] * 4, rng, n_cond=3, n_rep=5, n_stim=6, n_isi=3)
    kw = dict(framerate=2.0, offset_response_window_sec=1.0, response_window_sec=2.0)     # frames 5 to 8 of the trial
    np.testing.assert_array_equal(rt.response_window_index(ds, **kw), np.arange(5, 9))
    np.testing.assert_array_equal(rt.response_window_index(ds), np.arange(3, 9))
    resid, dof = nc.window_residuals(ds, dtype=np.float64, **kw)
    assert resid.shape == (4, 15, 4)
    tr = rt.trial_response(ds, 'Fzsc', **kw).transpose('roi', 'condition', 'repeat').values
    np.testing.assert_allclose(resid.mean(2), (tr - tr.mean(2, keepdims=True)).reshape(4, -1))
    one = nc.window_residuals(ds, framerate=2.0, response_window_sec=0.5)
    with pytest.raises(ValueError, match='one frame'):
        nc.variance_split(*one)
    with pytest.raises(ValueError, match='one frame'):
        nc.pair_split(*one, [0], [1])


def test_pairs_within_and_session_pairs():
    xy = np.array([[0.0, 0.0], [30.0, 0.0], [0.0, 40.0], [300.0, 300.0]])
    i, j, d = nc.pairs_within(xy, 45.0)
    assert sorted(zip(i.tolist(), j.tolist())) == [(0, 1), (0, 2)] and np.all(i < j)
    np.testing.assert_allclose(sorted(d), [30.0, 40.0])
    i, j, d = nc.pairs_within(xy, 60.0, min_um=35.0)
    assert sorted(zip(i.tolist(), j.tolist())) == [(0, 2), (1, 2)]                 # 40 and 50 um apart
    rng = np.random.default_rng(5)
    ds = _session([1.0] * 4, rng, n_cond=5, n_rep=8)
    data = {'ds': ds, 'roi_xy_um': xy, 'metric': 'Fzsc'}
    P = nc.session_pairs(data, max_um=60.0)
    assert len(P['r']) == 3 and P['metric'] == 'Fzsc' and set(np.round(P['distance_um'])) == {30.0, 40.0, 50.0}
    manual = nc.pair_split(*nc.window_residuals(ds), P['i'], P['j'])
    np.testing.assert_allclose(P['r'], manual['r'])
    # after apply_roi_mask the positions are a subset: the table is cut the same way
    mask = np.array([True, False, True, True])
    sub = nc.session_pairs({'ds': ds, 'roi_xy_um': xy[mask], 'metric': 'Fzsc', 'roi_mask': mask}, max_um=60.0)
    assert len(sub['r']) == 1 and np.isclose(sub['distance_um'][0], 40.0)
    full = P['r'][(P['i'] == 0) & (P['j'] == 2)]
    np.testing.assert_allclose(sub['r'], full)
    with pytest.raises(ValueError, match='ROIs'):
        nc.session_pairs({'ds': ds, 'roi_xy_um': xy[:3], 'metric': 'Fzsc'}, max_um=60.0)


def test_pooled_of_no_pairs():
    rng = np.random.default_rng(6)
    P = nc.pair_split(*nc.window_residuals(_session([1.0] * 4, rng, n_cond=3, n_rep=5)), [0, 1], [2, 3])
    out = nc.pooled(P, np.zeros(2, bool))
    assert out['n_pairs'] == 0 and np.isnan(out['r_persistent']) and np.isnan(out['r'])
    assert nc.pooled(P)['n_pairs'] == 2
