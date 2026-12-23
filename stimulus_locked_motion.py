#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Is brain motion locked to the stimulus?

Registration removes most brain motion, and what is left shows in only a small share of the trace variance. That
measure is blind to the case that matters most for tuning: motion that depends on WHAT is shown. If the animal moves
more for some images, whatever registration leaves (and motion in depth, which a single plane cannot correct) is
confounded with the stimulus even when it explains little variance overall. This script asks that directly, from the
shifts suite2p saved and the stimulus log, with the SAME trial table and the SAME ANOVAs that label ROIs as responsive
and selective. Nothing is re-extracted and no movie is read.

Motion signals, one value per frame:
  x, y           brain displacement along each axis (rigid shift plus the mean of the nonrigid block shifts), slow
                 drift removed (running median), in um
  displacement   distance from the drift-corrected position, um
  speed          frame-to-frame movement, um per frame
  match          how well the frame matches the registration reference (suite2p corrXY). It drops when the tissue
                 moves in depth or deforms, which shifts cannot fix. It can also change because the image itself
                 changes with the stimulus (activity, display light), so a locked 'match' is a flag, not a verdict.

  1. how much the brain moved
  2. is motion locked to stimulus ONSET: the trial-averaged time course against the same trials at shifted times,
     and the pipeline's responsiveness ANOVA applied to the motion signals
  3. does motion depend on the stimulus CONDITION: one-way ANOVA across conditions of the per-trial value in the
     response window (the pipeline's selectivity ANOVA), a permutation p-value, and the effect size eta squared
  4. could it matter for tuning (needs the ROI traces, skip with --no-rois): how much of each ROI's trial-to-trial
     response follows the motion of that trial, how much its tuning curve changes when that is regressed out, and
     whether tuning curves follow the condition-mean motion more than with the conditions' motion shuffled

Run:  python stimulus_locked_motion.py --session <session slug> [--variant <suite2p variant>] [--no-rois]
Writes a figure, stimulus_locked_motion_<slug>_<UTC>.png, to the output folder.
"""
import argparse
import os
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
from scipy import ndimage
from scipy.stats import f_oneway

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mroi_geometry as mg
import paths
import response_matrix as rm
import response_table as rt
import sessionio

STAMP = datetime.now(timezone.utc).strftime('%Y%m%dd%H%M%StUTC')   # project convention: every output file is UTC-stamped
SIGNALS = ('x', 'y', 'displacement', 'speed', 'match')
UNITS = {'x': 'um', 'y': 'um', 'displacement': 'um', 'speed': 'um per frame', 'match': 'corrXY'}


def pixel_sizes_um(session, ops, md):
    """Tissue covered by one pixel shift along x and y. On a classic mROI plane the columns are unevenly wide, so
    the x value is their mean: a shift in pixels is a different distance in different parts of a strip."""
    try:
        g = mg.plane_geometry(session, ops, md=md)
        dx = np.asarray(g['dx_um'], float)
        return float(np.mean(dx)), float(g['y_um_per_px']), 'mROI geometry (%s)' % g['kind']
    except Exception as e:                                         # noqa: BLE001  (not an mROI plane, or no header)
        return 1.0, 1.0, 'PIXELS, no geometry for this plane (%s)' % type(e).__name__


def motion_signals(ops, um_x, um_y, framerate, drift_sec=60.0):
    """(signals, info): per-frame motion signals from the registration that suite2p saved in ``ops``."""
    x = np.asarray(ops['xoff'], float)
    y = np.asarray(ops['yoff'], float)
    nonrigid = 'xoff1' in ops and np.size(ops['xoff1']) > 0 and np.ndim(ops['xoff1']) == 2
    if nonrigid:
        x = x + np.asarray(ops['xoff1'], float).mean(1)
        y = y + np.asarray(ops['yoff1'], float).mean(1)
    x, y = x * um_x, y * um_y
    size = int(round(drift_sec * framerate)) // 2 * 2 + 1
    xf = x - ndimage.median_filter(x, size=size, mode='nearest')
    yf = y - ndimage.median_filter(y, size=size, mode='nearest')
    out = {'x': xf, 'y': yf, 'displacement': np.hypot(xf, yf),
           'speed': np.concatenate([[0.0], np.hypot(np.diff(x), np.diff(y))])}
    if 'corrXY' in ops and np.size(ops['corrXY']) == len(x):
        out['match'] = np.asarray(ops['corrXY'], float)
    info = {'nonrigid': bool(nonrigid), 'x_total': x, 'y_total': y, 'drift_frames': size,
            'rigid_whole_px_zero': float(np.mean((np.asarray(ops['xoff']) == 0) & (np.asarray(ops['yoff']) == 0)))}
    return out, info


def session_trials(session, n_frames, md):
    """The stimulus log trimmed to the imaged trials and the trial timing, exactly as the response table gets them
    (sessionio.build_session_response_table)."""
    stimlog, _ = sessionio.load_stimlog(session)
    stimlog = sessionio.correct_acqfr_index(stimlog)
    n_isi, n_stim = sessionio.derive_trial_timing(stimlog, md.get('stim_locked_to_acqfr', True))
    return sessionio.trim_to_imaged_trials(stimlog, n_frames, n_isi, n_stim), n_isi, n_stim


def onset_locking(trace, onsets, n_isi, n_stim, framerate, n_perm, rng, baseline_sec=1.0):
    """Trial-averaged time course around stimulus onset, its largest departure from the late pre-stimulus baseline,
    and how often trials at circularly shifted times depart that far."""
    n = len(trace)
    win = np.arange(-n_isi, n_stim + n_isi)
    idx = onsets[:, None] + win[None, :]
    idx = idx[(idx.min(1) >= 0) & (idx.max(1) < n)]
    n_base = int(np.clip(min(round(baseline_sec * framerate), n_isi // 2), 1, n_isi))
    base = slice(n_isi - n_base, n_isi)

    def stat(ix):
        m = trace[ix].mean(0)
        return m, np.abs(m[n_isi:] - m[base].mean()).max()

    mean, observed = stat(idx)
    sem = trace[idx].std(0) / np.sqrt(len(idx))
    null = np.array([stat((idx + rng.integers(len(win), n - len(win))) % n)[1] for _ in range(n_perm)])
    return {'t': win / framerate, 'mean': mean, 'sem': sem, 'baseline': float(mean[base].mean()), 'stat': float(observed),
            'null95': float(np.percentile(null, 95)), 'p': float((1 + np.sum(null >= observed)) / (1 + n_perm)),
            'n_trials': int(len(idx))}


def condition_dependence(values, n_perm, rng):
    """One-way ANOVA of per-trial values (condition, repeat) across conditions: F, its p-value, a permutation p-value
    (trials shuffled across conditions), and eta squared (share of the trial-to-trial variance between conditions)."""
    groups = [v[np.isfinite(v)] for v in values]
    groups = [g for g in groups if g.size > 1]
    flat = np.concatenate(groups)
    sizes = np.cumsum([g.size for g in groups])[:-1]

    def f_of(v):
        parts = np.split(v, sizes)
        grand = v.mean()
        ssb = sum(p.size * (p.mean() - grand) ** 2 for p in parts)
        ssw = sum(((p - p.mean()) ** 2).sum() for p in parts)
        return (ssb / (len(parts) - 1)) / max(ssw / (v.size - len(parts)), 1e-300), ssb / max(ssb + ssw, 1e-300)

    f, eta2 = f_of(flat)
    null = np.array([f_of(rng.permutation(flat))[0] for _ in range(n_perm)])
    k, n = len(groups), flat.size
    return {'F': float(f), 'p': float(f_oneway(*groups).pvalue), 'p_perm': float((1 + np.sum(null >= f)) / (1 + n_perm)),
            'eta2': float(eta2), 'eta2_chance': float((k - 1) / (n - 1)), 'n_cond': k, 'n_trials': n}


def load_roi_trials(session, variant, condition_ids, equalize_repeats=False):
    """The ROI trial table of the session, as the analyses use it: per-trial responses (roi, condition, repeat), NaN
    where a trial is excluded, the responsive label, and which conditions are stimuli."""
    data = rm.build_response_matrix(session, variant=variant, denoise=False, reliability_splits=3, roi_positions='nominal',
                                    equalize_repeats=equalize_repeats)
    ds = data['ds']
    if not np.array_equal(ds['condition'].values, condition_ids):
        raise RuntimeError('the ROI table and the motion table do not have the same conditions')
    resp = rt.trial_response(ds, 'Fzsc').transpose('roi', 'condition', 'repeat').values
    cls = rt.classify_responses(ds, metric='Fzsc', framerate=data['framerate'], alpha=0.05)
    is_stim = ~np.asarray(ds['is_blank'].values, bool) if 'is_blank' in ds.coords else np.ones(resp.shape[1], bool)
    return {'resp': resp, 'responsive': np.asarray(cls['responsive'], bool), 'is_stim': is_stim,
            'variant': os.path.basename(str(data['ctx']['s2p']['path']))}


def tuning_consequences(roi, motion_trials, names, n_perm, rng):
    """Part 4 for one set of motion signals. roi: load_roi_trials. motion_trials: {signal: (condition,
    repeat)} per-trial motion in the response window. names: the signals to use."""
    resp, responsive, is_stim = roi['resp'], roi['responsive'], roi['is_stim']
    n_roi, n_cond, n_rep = resp.shape
    M = np.stack([motion_trials[s] for s in names], -1)                                           # cond, rep, k
    if M.shape[:2] != (n_cond, n_rep):
        raise RuntimeError('the ROI table and the motion table do not have the same trials')
    keep = np.isfinite(resp).all(0) & np.isfinite(M).all(-1)                                      # trials every ROI has

    # a. trial level: how much of each ROI's trial-to-trial response follows the motion of that trial. Condition
    #    means are removed from both first, so this is sensitivity to motion and not shared stimulus dependence.
    def within(a):                                                 # a: (..., cond, rep) with NaN outside ``keep``
        return a - np.nanmean(a, -1, keepdims=True)
    R = np.where(keep[None], resp, np.nan)
    Mk = np.where(keep[..., None], M, np.nan)
    Rw = within(R)[:, keep]                                        # roi, trials
    Mw = np.moveaxis(within(np.moveaxis(Mk, -1, 0)), 0, -1)[keep]  # trials, k
    X = np.column_stack([Mw, np.ones(len(Mw))])
    beta = np.linalg.lstsq(X, Rw.T, rcond=None)[0]
    res = Rw.T - X @ beta
    r2 = 1.0 - res.var(0) / np.maximum(Rw.var(1), 1e-12)
    null_r2 = []
    for _ in range(min(n_perm, 50)):
        Xp = np.column_stack([Mw[rng.permutation(len(Mw))], np.ones(len(Mw))])
        rp = Rw.T - Xp @ np.linalg.lstsq(Xp, Rw.T, rcond=None)[0]
        null_r2.append(1.0 - rp.var(0) / np.maximum(Rw.var(1), 1e-12))
    null_r2 = np.concatenate(null_r2)

    # b. tuning with the motion-following part removed (slopes from the within-condition fit, so real tuning is not
    #    fitted away), against the tuning as used
    tuning = np.nanmean(R, 2)
    cleaned = R - np.einsum('crk,kn->ncr', np.nan_to_num(Mk - np.nanmean(Mk, (0, 1), keepdims=True)), beta[:-1])
    tuning_clean = np.nanmean(cleaned, 2)

    def rowcorr(a, b):
        a = a - a.mean(1, keepdims=True)
        b = b - b.mean(1, keepdims=True)
        return (a * b).sum(1) / np.sqrt(np.maximum((a ** 2).sum(1) * (b ** 2).sum(1), 1e-300))
    used = is_stim & np.isfinite(tuning).all(0) & np.isfinite(tuning_clean).all(0)   # a condition may be fully excluded
    r_tuning = rowcorr(tuning[:, used], tuning_clean[:, used])

    # c. do tuning curves follow the condition-mean motion? R2 of the regression of each tuning curve on the
    #    condition means of the motion signals, against the same with the conditions' motion shuffled
    Mc = np.nanmean(Mk, 1)[used]                                   # cond, k
    T = tuning[:, used]
    T = T - T.mean(1, keepdims=True)

    def fit_r2(mc):
        Xc = np.column_stack([mc - mc.mean(0), np.ones(len(mc))])
        rr = T.T - Xc @ np.linalg.lstsq(Xc, T.T, rcond=None)[0]
        return 1.0 - (rr ** 2).sum(0) / np.maximum((T ** 2).sum(1), 1e-300)
    r2_tuning = fit_r2(Mc)
    null_t = np.array([fit_r2(Mc[rng.permutation(len(Mc))]) for _ in range(min(n_perm, 200))])   # perms, roi
    return {'n_roi': n_roi, 'n_responsive': int(responsive.sum()), 'responsive': responsive, 'signals': list(names),
            'n_trials': int(keep.sum()), 'n_cond': int(used.sum()), 'r2_trial': r2, 'slopes': beta[:-1],
            'r2_trial_null_median': float(np.median(null_r2)), 'r2_trial_null95': float(np.percentile(null_r2, 95)),
            'r_tuning': r_tuning, 'r2_tuning': r2_tuning,
            'r2_tuning_null_of_median': np.median(null_t, 1),
            'r2_tuning_null_of_median_responsive': np.median(null_t[:, responsive], 1) if responsive.any() else None}


def print_consequences(T):
    resp = T['responsive']
    every = np.ones(T['n_roi'], bool)
    print('   signals: %s | %d trials every ROI has, %d conditions' % (', '.join(T['signals']), T['n_trials'], T['n_cond']))
    print('   a. share of an ROI\'s trial-to-trial response (condition means removed) that follows the motion of the trial')
    for label, m in (('all ROIs', every), ('responsive', resp)):
        if m.any():
            print('      %s: median %.2f%% (trials shuffled: %.2f%%) | ROIs above the 95th percentile of shuffled trials: '
                  '%.1f%% (5%% expected)' % (label, 100 * np.median(T['r2_trial'][m]), 100 * T['r2_trial_null_median'],
                                             100 * np.mean(T['r2_trial'][m] > T['r2_trial_null95'])))
    print('      slope of the response on each signal is positive in: %s of ROIs (50%% = no common direction)'
          % ', '.join('%s %.0f%%' % (s, 100 * np.mean(T['slopes'][i] > 0)) for i, s in enumerate(T['signals'])))
    print('   b. tuning curve as used against the tuning curve with the motion-following part removed, r per ROI')
    for label, m in (('all ROIs', every), ('responsive', resp)):
        if m.any():
            v = T['r_tuning'][m]
            print('      %s: median %.4f, 1st percentile %.4f, lowest %.4f | below 0.99 in %.2f%%, below 0.95 in %.2f%%'
                  % (label, np.median(v), np.percentile(v, 1), v.min(), 100 * np.mean(v < 0.99), 100 * np.mean(v < 0.95)))
    print('   c. share of a tuning curve explained by the condition means of the motion signals')
    for label, m, null in (('all ROIs', every, T['r2_tuning_null_of_median']),
                           ('responsive', resp, T['r2_tuning_null_of_median_responsive'])):
        if m.any() and null is not None:
            obs = np.median(T['r2_tuning'][m])
            print('      %s: median %.2f%% | with the conditions\' motion shuffled: median %.2f%%, 95th percentile %.2f%% | '
                  'p %.3g' % (label, 100 * obs, 100 * np.median(null), 100 * np.percentile(null, 95),
                              (1 + np.sum(null >= obs)) / (1 + len(null))))


def figure(slug, locking, per_cond, n_isi, n_stim, framerate, out_png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = [s for s in SIGNALS if s in locking]
    fig, ax = plt.subplots(2, len(names), figsize=(3.6 * len(names), 6.4), squeeze=False)
    for j, s in enumerate(names):
        L = locking[s]
        a = ax[0, j]
        a.axvspan(0, n_stim / framerate, color='0.9', lw=0)
        a.fill_between(L['t'], L['mean'] - L['sem'], L['mean'] + L['sem'], color='C0', alpha=0.3, lw=0)
        a.plot(L['t'], L['mean'], color='C0', lw=1.5)
        a.axhline(L['baseline'], color='0.4', lw=0.8, ls=':')
        a.set_title('%s around stimulus onset\nlargest departure %.3g\nshifted trials: 95%% below %.3g, p %.3g'
                    % (s, L['stat'], L['null95'], L['p']), fontsize=8)
        a.set_xlabel('time from stimulus onset (s)')
        a.set_ylabel('%s (%s)' % (s, UNITS[s]))
        C = per_cond[s]
        b = ax[1, j]
        order = np.argsort(C['means'])
        b.errorbar(np.arange(len(order)), C['means'][order], C['sems'][order], fmt='o', ms=3, lw=0.8, color='C1')
        b.axhline(C['grand'], color='0.4', lw=0.8, ls=':')
        b.set_title('%s while the stimulus is on, by condition\neta squared %.3f (chance %.3f)\npermutation p %.3g'
                    % (s, C['eta2'], C['eta2_chance'], C['p_perm']), fontsize=8)
        b.set_xlabel('condition (sorted by its mean)')
        b.set_ylabel('%s (%s)' % (s, UNITS[s]))
    fig.suptitle('%s: is brain motion locked to the stimulus? Gray band: stimulus on. Bars: SEM over trials.' % slug, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=1.5)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--session', required=True, help='session slug (or a unique prefix of one), or a session folder')
    ap.add_argument('--variant', default=None, help='suite2p variant (default: the session default)')
    ap.add_argument('--drift-sec', type=float, default=60.0, help='running-median window that removes slow drift from x and y')
    ap.add_argument('--n-perm', type=int, default=2000, help='permutations for the onset and condition tests')
    ap.add_argument('--equalize-repeats', action='store_true', help='truncate every condition to the smallest repeat count')
    ap.add_argument('--no-rois', action='store_true', help='skip part 4 (no ROI traces are loaded)')
    ap.add_argument('--no-figure', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    session = a.session if os.path.isdir(a.session) else paths.session(a.session)
    slug = sessionio.session_slug(session)
    warnings.simplefilter('ignore', RuntimeWarning)
    rng = np.random.default_rng(a.seed)

    md = sessionio.load_metadata(session)
    s2p = sessionio.load_suite2p(session, variant=a.variant)
    ops, framerate = s2p['ops'], float(md['framerate'])
    um_x, um_y, how = pixel_sizes_um(session, ops, md)
    signals, info = motion_signals(ops, um_x, um_y, framerate, a.drift_sec)
    n_frames = len(signals['x'])
    names = [s for s in SIGNALS if s in signals]
    print('%s | extraction %s | %d frames at %.3f Hz | suite2p %s, nonrigid %s'
          % (slug, os.path.basename(str(s2p['path'])), n_frames, framerate, ops.get('suite2p_version'), info['nonrigid']))

    print('\n1. how much the brain moved')
    print('   one pixel shift = %.2f um along x, %.2f um along y: %s' % (um_x, um_y, how))
    for key, label in (('x_total', 'x'), ('y_total', 'y')):
        v = info[key]
        print('   %s: SD %.2f um over the recording, %.2f um with slow drift removed (running median of %.0f s) | '
              'largest distance from the median %.1f um'
              % (label, v.std(), signals[label].std(), a.drift_sec, np.abs(v - np.median(v)).max()))
    d = signals['displacement']
    print('   displacement from the drift-corrected position: median %.2f um, 95th percentile %.2f, largest %.1f | '
          'frames with no whole-pixel rigid shift: %.0f%%'
          % (np.median(d), np.percentile(d, 95), d.max(), 100 * info['rigid_whole_px_zero']))
    if 'match' not in signals:
        print('   (no corrXY in this ops file: the match-to-reference signal is left out)')

    stimlog, n_isi, n_stim = session_trials(session, n_frames, md)
    table = rt.build_response_table({'motion': np.stack([signals[s] for s in names])}, stimlog, n_isi, n_stim,
                                    framerate=framerate, equalize_repeats=a.equalize_repeats)
    table = sessionio.attach_blank_flags(table, stimlog)
    is_stim = ~np.asarray(table['is_blank'].values, bool)
    n_cond, n_rep = table.sizes['condition'], table.sizes['repeat']
    print('   trials: %d conditions (%d of them blank) x %d repeats | %d frames before, %d during, %d after each stimulus '
          '(%.2f s on)' % (n_cond, int((~is_stim).sum()), n_rep, n_isi, n_stim, n_isi, n_stim / framerate))

    print('\n2. is motion locked to stimulus onset? (stimulus trials only)')
    blank_ids = set(np.asarray(table['condition'].values)[~is_stim].tolist())
    onsets = stimlog.loc[~stimlog['cond'].isin(blank_ids), 'acqfr_stim_i'].to_numpy().astype(int)
    p_resp = rt.anova_responsive(table, 'motion', framerate=framerate)
    print('   signal | SD over frames | pre-stimulus level | largest departure of the trial average after onset | '
          '95% of shifted trials stay below | p (shifted trials) | p (the responsiveness ANOVA that labels ROIs)')
    locking = {}
    for i, s in enumerate(names):
        L = onset_locking(signals[s], onsets, n_isi, n_stim, framerate, a.n_perm, rng)
        locking[s] = L
        print('   %s (%s) | %.3g | %.3g | %.3g | %.3g | %.3g | %.3g'
              % (s, UNITS[s], signals[s].std(), L['baseline'], L['stat'], L['null95'], L['p'], p_resp[i]))

    print('\n3. does motion depend on the stimulus condition? (per-trial mean over the stimulus frames, blanks left out)')
    trials = rt.trial_response(table, 'motion').transpose('roi', 'condition', 'repeat').values
    p_sel = rt.anova_selective(table, 'motion', framerate=framerate)
    print('   signal | eta squared (share of trial-to-trial variance between conditions) | expected by chance | F | '
          'p (permutation) | p (the selectivity ANOVA that labels ROIs) | condition means: lowest | highest | SD over trials')
    per_cond, motion_trials = {}, {}
    for i, s in enumerate(names):
        v = trials[i]
        C = condition_dependence(v[is_stim], a.n_perm, rng)
        C.update({'means': np.nanmean(v[is_stim], 1), 'sems': np.nanstd(v[is_stim], 1) / np.sqrt(n_rep),
                  'grand': float(np.nanmean(v[is_stim]))})
        per_cond[s], motion_trials[s] = C, v
        print('   %s (%s) | %.4f | %.4f | %.2f | %.3g | %.3g | %.3g | %.3g | %.3g'
              % (s, UNITS[s], C['eta2'], C['eta2_chance'], C['F'], C['p_perm'], p_sel[i], C['means'].min(), C['means'].max(),
                 np.nanstd(v[is_stim])))

    if not a.no_figure:
        out_png = paths.output('stimulus_locked_motion_%s_%s.png' % (slug, STAMP))
        figure(slug, locking, per_cond, n_isi, n_stim, framerate, out_png)
        print('\nwrote %s' % out_png)

    if a.no_rois:
        return
    print('\n4. could it matter for tuning?')
    roi = load_roi_trials(session, a.variant, table['condition'].values, a.equalize_repeats)
    print('   extraction %s | %d ROIs, %d labeled responsive' % (roi['variant'], roi['resp'].shape[0], int(roi['responsive'].sum())))
    # Twice: the measured shifts alone, and with the match to the reference added. The second can pick up activity
    # itself (the image changes when cells respond), so the first is the cleaner statement about motion.
    # A registration error makes a trace follow WHERE the brain is (x, y, with a sign that differs from ROI to ROI).
    # Arousal or movement of the animal makes activity follow HOW MUCH it moves (displacement, speed, with the same
    # sign in most ROIs). The two are reported separately for that reason.
    sets = [('the shifts alone', [s for s in names if s != 'match']),
            ('where the brain is: x and y only', ['x', 'y']),
            ('how much it moves: displacement and speed only', ['displacement', 'speed'])]
    if 'match' in names:
        sets.append(('the shifts and the match to the reference', list(names)))
    for title, subset in sets:
        print('   -- %s' % title)
        print_consequences(tuning_consequences(roi, motion_trials, subset, a.n_perm, rng))


if __name__ == '__main__':
    main()
