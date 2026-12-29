#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Trial-to-trial co-variation of pairs of ROIs ("noise correlation"), and how much of it is left once everything
that is independent from one frame to the next is taken out.

WHY. A noise correlation is shared variance over total variance. In these recordings most of the trial-to-trial
variance of one ROI is photon noise, which the two ROIs of a pair do not share. The same shared signal therefore
gives a larger correlation between two bright or large ROIs than between two dim ones, and nothing else needs to
differ. Measured (mROI_undistort_stitch_study.md, "What the same-side excess next to a seam is"): on
Curly20231103d162355tUTC interior pairs from the quietest third of the ROIs correlate at 0.10 and pairs from the
noisiest third at 0.02. A difference in r between two groups of pairs can be a difference in SNR and nothing more.

THE SPLIT. A trial response is the mean of n frames. Write e_i(f) for frame f of ROI i in one trial, minus the mean
time course of that trial's condition, m_i for the mean of e_i over the n frames (the residual of the trial
response), and C_k(i, j) for the covariance between frame f of ROI i and frame f + k of ROI j (both orders, averaged
over the frames of the window). Photon noise is new in every frame: it is in C_0 and in no other lag. A calcium
signal lasts many frames: it is in every lag and fades slowly with k. So

    frame_ij       =  C_0 - (2 C_1 - C_2)             what the two ROIs share only WITHIN the same frame
    persistent_ij  =  cov(m_i, m_j) - frame_ij / n    the covariance of the two trial responses without it

(2 C_1 - C_2) is the straight line through lags 1 and 2 read at lag 0: what C_0 would be if nothing in the two traces
were independent from frame to frame. (A window of two frames has no lag 2, and C_1 stands in.)

  frame_ii        for one ROI: its photon noise, plus whatever else in it is new in every frame.
  frame_ij        for two ROIs: zero, unless something that is independent from frame to frame is common to both:
                  pixels they share, a fluctuation of the laser or the detector, motion faster than a frame. None of
                  those is neural, since a calcium signal lasts many frames.
  persistent      everything else: calcium signals, slow drifts, a position that is held.

The split needs no noise model, no noise estimate from elsewhere in the recording and no Gaussian assumption. Its one
assumption is that what is worth keeping changes smoothly from one frame to the next. A signal that fades within the
window is kept whole (up to the curvature of its autocovariance over two frames), because only the step from lag 1
to lag 0 is tested, not the fall-off over the whole window.

WHAT TO REPORT.
  cov             covariance of the trial responses, in the units of the metric. Free of the dilution by private
                  noise. Use 'FdFF' when covariances of different ROIs are to be compared: a z-score divides by the
                  ROI's own noise.
  r               the noise correlation as usually computed.
  r_persistent    correlation of the persistent parts: persistent covariance over the persistent variances. This is
                  the noise-corrected measure: r with everything that is new in every frame taken out of both the
                  variances and the covariance. For ONE pair it is very noisy wherever noise is most of the variance
                  (and not given beyond ``max_noise_share``): use ``pooled`` for a group of pairs.
  r_frame         correlation of the frame-independent parts. Should be zero. Where it is not, the pairs share
                  something within single frames, and r as measured contains it (``r_frame_part``).

TWO THINGS TO KNOW ABOUT THE FRAME PART.
  * It is not zero in these recordings. On Curly20231103d162355tUTC everything that is scanned at the same moment
    shares an additive fluctuation (about 3 counts), which fades over about 40 ms of scan time and is there between
    stimuli as well. Two ROIs of one strip share it. Two ROIs of neighboring strips, scanned 43 ms apart, share a
    fifth of it. The neuropil correction removes most of it from an ROI inside a strip, and at a seam does the
    opposite: the neuropil mask reaches into the neighboring strip, so the correction subtracts that strip's value.
    ROIs on the same side of a seam then share more within a frame and ROIs on opposite sides share it with opposite
    signs (mROI_undistort_stitch_study.md, "Why pairs across a seam are less correlated").
  * "The same frame" means the same frame NUMBER. Two ROIs scanned at the two ends of a frame are closer in time
    across neighboring frames than within one, so for such a pair something shared at the same moment shows up at
    lag 1 and makes the frame part negative. It matters only for pairs scanned most of a frame apart.

Use:
    data = response_matrix.build_response_matrix(session)
    P = noise_correlation.session_pairs(data, max_um=60.0, min_um=30.0)
    print(noise_correlation.pooled(P))                       # all pairs
    print(noise_correlation.pooled(P, P['distance_um'] < 40))
"""
import numpy as np

import response_table as rt


def window_residuals(ds, metric='Fzsc', dtype=np.float32, **window):
    """The frames of every response window with the mean time course of their condition removed.

    ``ds`` is a response table (response_table.build_response_table). ``window`` goes to
    ``response_table.response_window_index`` (``epoch``, ``framerate``, ``offset_response_window_sec``,
    ``response_window_sec``), so the frames are the ones ``trial_response`` averages by default. Trials marked
    excluded are left out, as are conditions with fewer than two usable trials (they have no residual).

    Returns (resid, dof): resid is (n_roi, n_trials, n_frames), and dof is the number of trials minus the number of
    conditions, the divisor that makes every covariance below unbiased."""
    idx = rt.response_window_index(ds, **window)
    rt.check_metric(ds, metric)                    # dF/F without the additive level taken off: a warning
    x = ds[metric].transpose('roi', 'condition', 'repeat', 'time').values
    excluded = ds['excluded'].transpose('condition', 'repeat').values
    blocks, dof = [], 0
    for ci in range(x.shape[1]):
        w = x[:, ci][:, :, idx]                                       # (roi, repeat, frames of the window)
        ok = ~excluded[ci] & np.isfinite(w).all(axis=(0, 2))
        if ok.sum() < 2:
            continue
        w = w[:, ok].astype(np.float64)
        blocks.append((w - w.mean(1, keepdims=True)).astype(dtype))
        dof += int(ok.sum()) - 1
    if not blocks:
        raise ValueError('no condition has two usable trials: there is no trial-to-trial variation to measure')
    return np.concatenate(blocks, axis=1), dof


def _check(resid):
    resid = np.asarray(resid)
    if resid.ndim != 3:
        raise ValueError('resid must be (n_roi, n_trials, n_frames), got shape %s' % (resid.shape,))
    if resid.shape[2] < 2:
        raise ValueError('the response window has one frame: what persists across frames cannot be told from what '
                         'does not. Use a window of at least two frames.')
    return resid


def _lag_arrays(resid):
    """Trial means, all frames, and for every lag k used the frames 0 .. n-k-1 and k .. n-1, each as (n_roi, -1)."""
    n = resid.shape[2]

    def flat(x):
        return np.ascontiguousarray(x.reshape(x.shape[0], -1))

    lags = (1, 2) if n >= 3 else (1,)
    return np.ascontiguousarray(resid.mean(axis=2)), flat(resid), {k: (flat(resid[:, :, :n - k]), flat(resid[:, :, k:])) for k in lags}


def _dot(a, b):
    return np.einsum('pt,pt->p', a, b, dtype=np.float64)


def _parts(cov, c, n):
    """(persistent, frame) from the covariance of the trial means and the lagged covariances c[0], c[1], (c[2])."""
    frame = c[0] - ((2 * c[1] - c[2]) if 2 in c else c[1])
    return cov - frame / n, frame


def _roi_split(m, f0, lag, dof, n):
    var = _dot(m, m) / dof
    c = {0: _dot(f0, f0) / (n * dof)}
    for k, (a, b) in lag.items():
        c[k] = _dot(a, b) / ((n - k) * dof)
    persistent, frame = _parts(var, c, n)
    with np.errstate(divide='ignore', invalid='ignore'):
        share = frame / n / var
    return {'var': var, 'var_persistent': persistent, 'var_frame': frame, 'noise_share': share, 'n_frames': n,
            'dof': dof}


def variance_split(resid, dof):
    """Per ROI: the trial-to-trial variance of the response and its two parts (module note).

    Returns a dict of per-ROI arrays: 'var' (variance of the trial response), 'var_frame' (variance of the part of
    ONE frame that is independent of its neighbors), 'var_persistent' (var - var_frame / n) and 'noise_share'
    (var_frame / n / var: the share of the trial-to-trial variance that is new in every frame, which averaging more
    frames would remove). Plus 'n_frames' and 'dof'. 'var_persistent' is an estimate and can come out negative for an
    ROI whose variance is nearly all noise."""
    resid = _check(resid)
    m, f0, lag = _lag_arrays(resid)
    return _roi_split(m, f0, lag, dof, resid.shape[2])


def pair_split(resid, dof, i, j, max_noise_share=0.75, block=3000):
    """The covariance of the trial responses of every pair (i[k], j[k]) and its two parts (module note).

    Returns a dict. Per pair:
      'cov', 'cov_persistent', 'cov_frame'   cov = cov_persistent + cov_frame / n, in the units of the metric squared
      'r'                   the noise correlation as usually computed: cov over the two standard deviations
      'r_persistent_part'   the part of r that persists across frames, and
      'r_frame_part'        the part the pair shares only within single frames: r is their sum
      'r_persistent'        correlation of the persistent parts. NaN where the noise share of either ROI is above
                            ``max_noise_share`` (or its persistent variance is not positive): there the denominator
                            is mostly estimation error. Even below that limit one pair is noisy: see ``pooled``.
      'r_frame'             correlation of the frame-independent parts (zero unless something is shared within frames)
      'noise_share'         mean noise share of the two ROIs
    Also 'i', 'j', and 'roi': the per-ROI ``variance_split``."""
    resid = _check(resid)
    i, j = np.asarray(i, int), np.asarray(j, int)
    n = resid.shape[2]
    m, f0, lag = _lag_arrays(resid)
    roi = _roi_split(m, f0, lag, dof, n)
    cov = np.empty(len(i))
    c = {k: np.empty(len(i)) for k in (0,) + tuple(lag)}
    for a in range(0, len(i), block):
        ii, jj, sl = i[a:a + block], j[a:a + block], slice(a, a + block)
        cov[sl] = _dot(m[ii], m[jj]) / dof
        c[0][sl] = _dot(f0[ii], f0[jj]) / (n * dof)
        for k, (early, late) in lag.items():
            c[k][sl] = (_dot(early[ii], late[jj]) + _dot(late[ii], early[jj])) / (2 * (n - k) * dof)
    persistent, frame = _parts(cov, c, n)
    share = roi['noise_share']
    with np.errstate(divide='ignore', invalid='ignore'):
        norm = np.sqrt(roi['var'][i] * roi['var'][j])
        vp = roi['var_persistent'][i] * roi['var_persistent'][j]
        ok = (share[i] <= max_noise_share) & (share[j] <= max_noise_share) & (roi['var_persistent'][i] > 0) & \
             (roi['var_persistent'][j] > 0)
        r_persistent = np.where(ok, persistent / np.sqrt(np.where(ok, vp, 1.0)), np.nan)
        vf = roi['var_frame'][i] * roi['var_frame'][j]
        r_frame = np.where(vf > 0, frame / np.sqrt(np.where(vf > 0, vf, 1.0)), np.nan)
        out = {'i': i, 'j': j, 'cov': cov, 'cov_persistent': persistent, 'cov_frame': frame, 'r': cov / norm,
               'r_persistent_part': persistent / norm, 'r_frame_part': frame / n / norm, 'r_persistent': r_persistent,
               'r_frame': r_frame, 'noise_share': 0.5 * (share[i] + share[j]), 'roi': roi}
    return out


def pooled(pairs, mask=None, n_boot=0, seed=0):
    """A group of pairs summarized: ``pairs`` from ``pair_split``, ``mask`` a boolean over its pairs (all by default).

    Returns a dict:
      'n_pairs'
      'r', 'r_se'          mean noise correlation as usually computed, and its standard error over pairs. Pairs
                           that share an ROI are not independent, so the standard error is a lower bound.
      'r_persistent_part', 'r_frame_part'   the two parts of that mean (they sum to it)
      'noise_share'        mean share of the trial-to-trial variance of the ROIs involved that is new in every frame
      'r_persistent'       THE NOISE-CORRECTED MEASURE for a group: the persistent covariance of the pairs over the
                           persistent variance of their ROIs, every ROI first scaled to unit trial-to-trial variance.
                           That is r_persistent_part / (1 - noise_share). It needs no ROI to have a well-measured
                           noise share, only the group. It equals the mean correlation of the persistent parts when
                           the two ROIs of a pair have the same noise share, and is somewhat smaller otherwise.
      'sensitivity'        noise_share / (1 - noise_share): the percent by which 'r_persistent' changes when the noise
                           part is off by one percent. Above about 5 the measure is fragile: compare 'cov' instead.
      'r_frame'            mean correlation of the frame-independent parts: zero unless something is shared within
                           single frames
      'cov', 'cov_persistent'   mean covariances, in the units of the metric squared
      'r_persistent_se'    only with ``n_boot`` > 0: bootstrap over pairs (a lower bound, as above)"""
    sel = np.ones(len(pairs['r']), bool) if mask is None else np.asarray(mask, bool)
    k = int(sel.sum())
    nan = float('nan')
    if k == 0:
        return {'n_pairs': 0, 'r': nan, 'r_se': nan, 'r_persistent_part': nan, 'r_frame_part': nan, 'noise_share': nan,
                'r_persistent': nan, 'sensitivity': nan, 'r_frame': nan, 'cov': nan, 'cov_persistent': nan}
    r, part, keep = pairs['r'][sel], pairs['r_persistent_part'][sel], 1.0 - pairs['noise_share'][sel]

    def ratio(a, b):
        return float(a.sum() / b.sum()) if b.sum() > 0 else nan

    noise = float(1.0 - keep.mean())
    out = {'n_pairs': k, 'r': float(r.mean()), 'r_se': float(r.std() / np.sqrt(k)),
           'r_persistent_part': float(part.mean()), 'r_frame_part': float(pairs['r_frame_part'][sel].mean()),
           'noise_share': noise, 'r_persistent': ratio(part, keep),
           'sensitivity': noise / (1.0 - noise) if noise < 1.0 else float('inf'),
           'r_frame': float(np.nanmean(pairs['r_frame'][sel])), 'cov': float(pairs['cov'][sel].mean()),
           'cov_persistent': float(pairs['cov_persistent'][sel].mean())}
    if n_boot:
        rng = np.random.default_rng(seed)
        draws = [ratio(part[b], keep[b]) for b in (rng.integers(0, k, k) for _ in range(int(n_boot)))]
        out['r_persistent_se'] = float(np.nanstd(draws))
    return out


def pairs_within(xy_um, max_um, min_um=0.0):
    """Every pair of ROIs whose centroids are at least ``min_um`` and less than ``max_um`` apart: (i, j, distance),
    each pair once with i < j. ``xy_um`` is (n_roi, 2), e.g. ``roi_xy_um`` of a response matrix."""
    from scipy.spatial import cKDTree
    xy = np.asarray(xy_um, float)
    pr = cKDTree(xy).query_pairs(float(max_um), output_type='ndarray')
    i, j = pr[:, 0], pr[:, 1]
    d = np.hypot(xy[i, 0] - xy[j, 0], xy[i, 1] - xy[j, 1])
    keep = (d >= min_um) & (d < max_um)
    return i[keep], j[keep], d[keep]


def session_pairs(data, max_um, min_um=0.0, metric=None, max_noise_share=0.75, **window):
    """``pair_split`` for every pair of ROIs of one session between ``min_um`` and ``max_um`` apart.

    ``data`` is the result of ``response_matrix.build_response_matrix`` (also after ``apply_roi_mask``). ``metric``
    defaults to the one the matrix was built with, ``window`` goes to ``window_residuals``. The result of
    ``pair_split`` gets 'distance_um' per pair, and 'metric'."""
    metric = data['metric'] if metric is None else metric
    resid, dof = window_residuals(data['ds'], metric, **window)
    if 'roi_mask' in data:
        resid = resid[np.asarray(data['roi_mask'], bool)]
    xy = np.asarray(data['roi_xy_um'], float)
    if len(xy) != len(resid):
        raise ValueError('the response table has %d ROIs and roi_xy_um has %d' % (len(resid), len(xy)))
    i, j, d = pairs_within(xy, max_um, min_um)
    out = pair_split(resid, dof, i, j, max_noise_share=max_noise_share)
    out.update(distance_um=d, metric=metric)
    return out
