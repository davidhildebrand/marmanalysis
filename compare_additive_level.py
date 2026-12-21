#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Side by side: what does subtracting the additive level (stimulus-display light, with or without the detector
baseline) change in a session?

Builds the session's response table three times, differing ONLY in ``additive_level``:
  none    as always (the default everywhere)
  light   the stimulus-display light of every frame subtracted from F and Fneu
  full    the detector baseline subtracted as well, so that zero means no fluorescence
and reports
  1. the level itself: how large the baseline and the light are, how much they move, and whether either is locked to
     the stimulus (a stimulus-locked part is the one thing no sliding baseline removes)
  2. the traces: baseline F0, the scale of dF/F, and how closely single-trial and condition-mean responses agree with
     the uncorrected ones, ROI by ROI
  3. the responsiveness and selectivity gates, recomputed per variant
  4. the mean pairwise noise correlation (a shared additive term raises it)

Needs the session's flyback-level file: ``mroi_geometry.py --session <slug> --flyback-level`` (reads the raw recording).
Run:  .venv/bin/python marmanalysis/compare_additive_level.py --session Cadbury20221016d152643tUTC [--neuropil off]
"""
import argparse
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
import response_table as rt
import sessionio

MODES = ('none', 'light', 'full')


def evoked(ds, name):
    """Stimulus window minus the late half of the pre-stimulus window: (roi, condition, repeat)."""
    v = ds[name].transpose('roi', 'condition', 'repeat', ...).values
    epoch = ds['epoch'].values
    pre, stim = np.flatnonzero(epoch == 'isi_pre'), epoch == 'stim'
    return np.nanmean(v[..., stim], axis=-1) - np.nanmean(v[..., pre[pre.size // 2:]], axis=-1)


def locking(trace, ctx, framerate, rng):
    """Is a one-dimensional per-frame trace locked to the stimulus? Mean evoked change, the spread of the
    per-condition means against what trial scatter alone gives, and their split-half correlation."""
    ds = rt.build_response_table({'x': np.asarray(trace, float)[None]}, ctx['stimlog'], ctx['n_samp_isi'], ctx['n_samp_stim'],
                                 framerate=framerate, equalize_repeats=True)
    ev = evoked(ds, 'x')[0]                                                # condition, repeat
    per_cond = np.nanmean(ev, axis=1)
    chance = np.nanstd(ev, ddof=1) / np.sqrt(ev.shape[1])
    r = []
    for _ in range(200):
        perm = rng.permutation(ev.shape[1])
        a, b = np.nanmean(ev[:, perm[:len(perm) // 2]], 1), np.nanmean(ev[:, perm[len(perm) // 2:]], 1)
        r.append(np.corrcoef(a, b)[0, 1])
    return {'mean': float(np.nanmean(ev)), 'sd_cond': float(np.nanstd(per_cond, ddof=1)), 'chance': float(chance),
            'split_half': float(np.nanmean(r)), 'max_cond': float(np.nanmax(np.abs(per_cond)))}


def corr_rows(a, b):
    a = a - np.nanmean(a, 1, keepdims=True)
    b = b - np.nanmean(b, 1, keepdims=True)
    return np.nansum(a * b, 1) / np.sqrt(np.nansum(a * a, 1) * np.nansum(b * b, 1))


def noise_correlation(trials):
    """Mean pairwise correlation of trial-to-trial fluctuations about each condition's mean."""
    res = trials - np.nanmean(trials, axis=2, keepdims=True)
    res = np.nan_to_num(res.reshape(res.shape[0], -1))
    c = np.corrcoef(res)
    return float(np.nanmean(c[np.triu_indices_from(c, 1)]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--session', required=True, help='session slug (or a unique prefix of one), or a session folder')
    ap.add_argument('--variant', default=None, help='suite2p variant (regular expression on the folder name)')
    ap.add_argument('--neuropil', default='on', choices=['on', 'off'], help='neuropil correction at 0.7 (default on)')
    ap.add_argument('--smooth-sec', type=float, default=0.0, help='smooth the level over this many seconds first')
    a = ap.parse_args()
    session = a.session if os.path.isdir(a.session) else paths.session(a.session)
    slug = sessionio.session_slug(session)
    warnings.simplefilter('ignore')
    rng = np.random.default_rng(0)
    kw = dict(variant=a.variant, neuropil_subtract=a.neuropil == 'on', equalize_repeats=True,
              additive_level_smooth_sec=a.smooth_sec)
    tables = {mode: sessionio.build_session_response_table(session, additive_level=mode, **kw) for mode in MODES}
    ctx = tables['none'][1]
    rate = ctx['md']['framerate']
    n_roi, n_frames = ctx['traces']['Fraw'].shape
    print('%s | %s | %d ROIs, %d frames at %.3f Hz | neuropil correction %s | level smoothing %.1f s'
          % (slug, os.path.basename(ctx['s2p']['path']), n_roi, n_frames, rate, a.neuropil, a.smooth_sec))

    # ---- 1) the level itself -----------------------------------------------------------------------------------------
    info = tables['full'][1]['additive_level']
    raw_units = dict(scale=1.0, shift=0.0)                                 # section 1 is in raw counts
    full, _ = sessionio.load_additive_level(session, n_frames=n_frames, mode='full', **raw_units)
    light, _ = sessionio.load_additive_level(session, n_frames=n_frames, mode='light', **raw_units)
    last = int(ctx['stimlog']['acqfr_stim_i'].max()) + ctx['n_samp_stim'] + ctx['n_samp_isi']
    print('\n=== 1) the additive level (%s) ===' % os.path.basename(info['file']))
    print('stimulus program: frames 0 to %d of %d' % (last, n_frames))
    print('units of this extraction: F = %.1f x (raw %+.0f), %s. Section 1 is in raw counts; what is subtracted from F is '
          'scaled and shifted accordingly.' % (info['scale'], info['shift'], info['calibration']))
    print('%-34s %10s %10s %12s | %-52s' % ('', 'mean', 'SD', 'after the', 'locked to the stimulus? (stimulus minus pre-stimulus)'))
    print('%-34s %10s %10s %12s | %10s %12s %10s %12s' % ('during the program, counts', '', 'per frame', 'program', 'mean',
                                                         'SD of cond', 'chance', 'split-half r'))
    for label, tr in (('display light (level - baseline)', light), ('detector baseline', full - light), ('whole level', full)):
        lk = locking(tr, ctx, rate, rng)
        after = '%.1f' % tr[last + 20:].mean() if n_frames - last > 60 else 'none left'
        print('%-34s %10.1f %10.2f %12s | %+10.2f %12.2f %10.2f %12.2f'
              % (label, tr[:last].mean(), tr[:last].std(), after, lk['mean'], lk['sd_cond'], lk['chance'], lk['split_half']))

    # ---- 2) the traces -----------------------------------------------------------------------------------------------
    f0 = {m: np.median(tables[m][1]['traces']['F0'][:, :last], axis=1) for m in MODES}
    trials = {(m, metric): evoked(tables[m][0], metric) for m in MODES for metric in ('FdFF', 'Fzsc')}
    print('\n=== 2) the traces, ROI by ROI against the uncorrected ones (median over ROIs, 5th percentile in brackets) ===')
    print('%-7s %9s %-26s | %-22s %-22s | %-22s %-22s' % ('variant', 'F0', 'dF/F scale (5th to 95th)', 'single trials, Fzsc',
                                                           'condition means, Fzsc', 'single trials, dF/F', 'condition means, dF/F'))
    for m in MODES:
        scale = f0['none'] / f0[m]
        cells = ['%-7s %9.1f %-26s |' % (m, np.median(f0[m]), '%.3f (%.3f to %.3f)' % (np.median(scale), np.percentile(scale, 5),
                                                                                     np.percentile(scale, 95)))]
        for metric in ('Fzsc', 'FdFF'):
            t0, t1 = trials[('none', metric)], trials[(m, metric)]
            r_trial = corr_rows(t0.reshape(n_roi, -1), t1.reshape(n_roi, -1))
            r_cond = corr_rows(np.nanmean(t0, 2), np.nanmean(t1, 2))
            cells.append('%-22s %-22s' % ('r %.4f (%.4f)' % (np.nanmedian(r_trial), np.nanpercentile(r_trial, 5)),
                                          'r %.4f (%.4f)' % (np.nanmedian(r_cond), np.nanpercentile(r_cond, 5))))
            cells.append('|')
        print(' '.join(cells[:-1]))
    print('dF/F scale = how much larger an ROI\'s dF/F values become, from the change of its F0 alone. A value below 1 for')
    print('"full" means the uncorrected dF/F is too LARGE by that factor. "light" alone leaves the negative detector baseline')
    print('in F, so it moves F0 away from the true zero: use it to isolate the light, not to get dF/F magnitudes right.')

    # ---- 3) the gates ------------------------------------------------------------------------------------------------
    print('\n=== 3) responsiveness and selectivity (ANOVA gates on Fzsc, alpha 0.05), recomputed per variant ===')
    gates = {m: rt.classify_responses(tables[m][0], metric='Fzsc', framerate=rate, alpha=0.05) for m in MODES}
    print('%-7s %11s %10s | %-40s' % ('variant', 'responsive', 'selective', 'ROIs that change class against none'))
    for m in MODES:
        resp, sel = np.asarray(gates[m]['responsive'], bool), np.asarray(gates[m]['selective'], bool)
        r0, s0 = np.asarray(gates['none']['responsive'], bool), np.asarray(gates['none']['selective'], bool)
        print('%-7s %11d %10d | responsive %d, selective %d' % (m, resp.sum(), sel.sum(), (resp != r0).sum(), (sel != s0).sum()))

    # ---- 4) shared variability ---------------------------------------------------------------------------------------
    print('\n=== 4) mean pairwise noise correlation (single-trial Fzsc responses about the condition mean) ===')
    for m in MODES:
        print('%-7s %+.4f' % (m, noise_correlation(trials[(m, 'Fzsc')])))


if __name__ == '__main__':
    main()
