#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Assemble a session's per-ROI (roi x condition) response matrix + positions + condition metadata.

General-purpose (any 2P imaging session, not only cortex or area PD): the SOM-vs-cortex topography comparison (SOM
plan, main-track step 2) is one consumer. Produces the things a tuning/topography analysis needs:

  1. the **(roi x condition) response matrix** -- each ROI's response profile over the conditions;
  2. **per-ROI position** (centroid in microns) -- the spatial axis of a topography analysis;
  3. the **condition -> image/stimulus map** -- ties each column to the stimulus, so a model side
     (e.g. ``dnn_som``) can be indexed consistently against the responses.

Plus the per-ROI **response reliability**, usable either as a soft weight or to justify a gate.

DEFAULTS encode decisions already made and measured (see analysis_roadmap.md items 2/6/12):
  * ``eye_gate_mode='landing_window'`` -- trials where the animal never looked at the stimulus add pure
    response variance; gating them lifts split-half tuning reliability 0.251 -> 0.319 on the responsive set,
    for the least data loss of the modes tested.
  * ``roi_mask=None`` (NO gate) is the default, and the gate is a caller-supplied boolean, so the same
    assembly can be re-run across gates for the gate-robustness curve rather than baking one choice in.
  * ``denoise=True`` runs PSN in the ORDER that was validated: fit on the COMPLETE (ungated) trial tensor,
    then apply the eye-gate exclusions only when averaging trials into the profile. Denoising an already
    gated table feeds PSN NaN trials (it assumes complete trials) and understates its benefit.
"""
import os

import numpy as np
import pandas as pd
import xarray as xr

import images
import paths
import response_table as rt
import sessionio


# ROI positions. 'nominal' is what every analysis used so far: column x nominal pixel size, as if the columns of the
# plane were evenly spaced. They are not: the 2pRAM strips are sampled evenly in TIME along the resonant axis, so x is
# off by up to 9.4% of the half strip width, periodically across every strip (mroi_geometry.py). 'corrected' puts each
# ROI pixel where its column really sits before averaging. The default is one line here, so that a comparison script
# can run a whole analysis both ways (set ROI_POSITIONS_DEFAULT) without every driver growing an argument.
ROI_POSITIONS = ('nominal', 'corrected')
ROI_POSITIONS_DEFAULT = 'nominal'


def calculate_roi_centroids_um(rois, resolution_umpx, x_um=None):
    """Per-ROI spatial centroid in MICRONS, ``(n_roi, 2)``. ``rois`` is the suite2p stat array (each entry has
    'xpix'/'ypix'); ``resolution_umpx`` is ``md['fov']['resolution_umpx']``. Matches ``images.roi_stats``.
    ``x_um`` (the true position of every plane column, from ``mroi_geometry.plane_geometry``) replaces the evenly
    spaced columns: every ROI pixel is placed where its column sits, then the pixels are averaged."""
    res = np.asarray(resolution_umpx, float)
    if x_um is None:
        return np.array([[r['xpix'].mean(), r['ypix'].mean()] for r in rois], float) * res
    x_um = np.asarray(x_um, float)
    return np.array([[x_um[np.asarray(r['xpix'], int)].mean(), r['ypix'].mean() * res[1]] for r in rois], float)


def roi_positions_um(session_path, s2p, md, roi_positions=None, overlaps_um=None, layout=None):
    """ROI centroids in microns for one loaded extraction, and how they were made.

    ``roi_positions``: 'nominal' (column x nominal pixel size), 'corrected' (the resonant-axis sinusoid undone, see
    the note above ROI_POSITIONS), or None for ROI_POSITIONS_DEFAULT. ``overlaps_um`` and ``layout`` are passed to
    ``mroi_geometry.plane_geometry``: where the strips sit relative to each other (default: as the header has them,
    or butted when the metadata says the strips overlap).
    Returns (xy_um, info); info has 'mode' and, when corrected, the plane geometry without its per-column arrays.
    'corrected' raises ValueError when the plane cannot be related to the strips: no silent fall back."""
    mode = ROI_POSITIONS_DEFAULT if roi_positions is None else roi_positions
    if mode not in ROI_POSITIONS:
        raise ValueError('roi_positions must be one of %s, got %r' % (ROI_POSITIONS, mode))
    res = md['fov']['resolution_umpx']
    # An --undistort movie is the exception to "nominal": its columns ARE evenly spaced, at the pixel size its stitch
    # wrote down (reshape_mrois_to_planes.py --canvas_pixel_um; by default the y pixel size), which need not be the
    # nominal pixel size of the metadata. Its positions are therefore always column x its own pixel size, in either
    # mode. This does not make 'corrected' the default for cut-and-butt planes: those are untouched.
    undistorted = '_preprocd_undist_' in (sessionio.extraction_source(s2p['ops']) or '')
    if mode == 'nominal' and not undistorted:
        return calculate_roi_centroids_um(s2p['ROIs'], res), {'mode': mode}
    import mroi_geometry
    geometry = mroi_geometry.plane_geometry(session_path, s2p['ops'], overlaps_um=overlaps_um, md=md, layout=layout)
    info = {k: v for k, v in geometry.items() if not (isinstance(v, np.ndarray) and v.size == geometry['n_columns'])}
    info['mode'] = mode
    return calculate_roi_centroids_um(s2p['ROIs'], res, geometry['x_um']), info


def roi_seam_distance_um(session_path, s2p, md, overlaps_um=None, layout=None):
    """Where every ROI of one loaded extraction sits relative to the seams between neighbouring strips: a dict of
    per-ROI arrays, 'seam_um' (distance of the true centroid from the nearest seam), 'seam_side' (-1 left, +1 right),
    'seam_index', 'spans_seam' and 'field_edge_um' (see ``mroi_geometry.roi_seam_distance``). ``overlaps_um`` and
    ``layout`` are passed to ``mroi_geometry.plane_geometry``, as in ``roi_positions_um``.

    Use: tuning is sound next to a seam, trial-to-trial co-variation is not. ROIs on the same side of a seam share a
    signal that follows the brain's position, and ROIs across it share it with the opposite sign
    (mROI_undistort_stitch_study.md, "Are ROIs next to a seam trustworthy?"). Measured reach: clear within 12 um,
    measurable to 20 um. Raises ValueError when the plane cannot be related to the strips: no silent fall back."""
    import mroi_geometry
    geometry = mroi_geometry.plane_geometry(session_path, s2p['ops'], overlaps_um=overlaps_um, md=md, layout=layout)
    return mroi_geometry.roi_seam_distance(s2p['ROIs'], geometry)


def build_response_matrix(session_path, metric='Fzsc', eye_gate_mode='landing_window', variant=None,
                          denoise=False, psn_mode='conservative', normalize=None, reliability_splits=100,
                          neuropil_subtract=True, neucoeff=0.7, roi_subsample=None, roi_subsample_seed=0,
                          equalize_repeats=False, roi_select=None, additive_level='none',
                          additive_level_smooth_sec=0.0, roi_positions=None, seam_distance=False,
                          f0_floor=None, f0_floor_action='blank'):
    """Assemble the (roi x condition) response matrix + positions + condition map for one session.

    ``roi_subsample`` / ``roi_select`` are passed through to ``sessionio.build_session_response_table`` (random
    subset vs explicit index array, e.g. one spatial tile of a large field). So are ``additive_level`` ('none' by
    default, 'light' or 'full': the opt-in display-light subtraction) and ``additive_level_smooth_sec``, and
    ``f0_floor`` / ``f0_floor_action`` (None by default: the opt-in floor on F0, which concerns dF/F only; with
    'blank' a trial in which an ROI's F0 is below the floor is left out of that ROI's response, and the result's
    ``f0_floor`` says how many ROIs and trials that met).
    ``roi_positions``: 'nominal' or 'corrected' (see ``roi_positions_um``); None takes ROI_POSITIONS_DEFAULT. The
    result names the mode used in ``roi_positions``.
    ``seam_distance``: False by default. True adds ``roi_seam``, where every ROI sits relative to the seams between
    strips (see ``roi_seam_distance_um``), so that a trial-to-trial analysis can leave out or treat apart the ROIs
    next to a seam. Nothing is excluded here.

    Returns a dict for ALL ROIs (no gate applied) so a caller can subset for several gates without
    rebuilding: ``response`` (n_roi, n_cond), ``roi_xy_um`` (n_roi, 2), ``reliability`` (n_roi,),
    ``conditions`` (DataFrame indexed by condition: imagename/cat/id/...), plus ``metric``,
    ``eye_gate_mode``, ``denoise``, ``n_trials_excluded``, ``framerate`` and ``session``.

    ``normalize='peak'`` divides each ROI's profile by its peak |response| (``response_table.normalize_response``)
    -- removes per-cell GAIN while preserving tuning shape. Pair it with a real gate or reliability weighting:
    normalising hands a weak noisy cell the same weight as a strongly driven one.
    """
    level_kw = dict(additive_level=additive_level, additive_level_smooth_sec=additive_level_smooth_sec,
                    f0_floor=f0_floor, f0_floor_action=f0_floor_action)
    if denoise and f0_floor is not None and f0_floor_action == 'blank' and metric in rt.DFF_METRICS:
        raise ValueError("denoise=True needs complete trials, and the F0 floor in 'blank' mode empties trials of dF/F. "
                         "Use f0_floor_action='clip', no floor, or a metric that is not dF/F.")
    ds, ctx = sessionio.build_session_response_table(session_path, variant=variant,
                                                     eye_gate_mode=eye_gate_mode,
                                                     neuropil_subtract=neuropil_subtract, neucoeff=neucoeff,
                                                     roi_subsample=roi_subsample, roi_subsample_seed=roi_subsample_seed,
                                                     equalize_repeats=equalize_repeats, roi_select=roi_select, **level_kw)
    excluded = ds['excluded'].transpose('condition', 'repeat').values

    if denoise:
        # PSN assumes COMPLETE trials -> fit on the ungated tensor, apply the gate only at averaging time.
        import denoising
        ds_full, _ = sessionio.build_session_response_table(session_path, variant=variant,
                                                            eye_gate_mode='none',
                                                            neuropil_subtract=neuropil_subtract, neucoeff=neucoeff,
                                                            roi_subsample=roi_subsample, roi_subsample_seed=roi_subsample_seed,
                                                            equalize_repeats=equalize_repeats, roi_select=roi_select,
                                                            **level_kw)
        ds_den, _ = denoising.denoise_psn(ds_full, metric=metric, mode=psn_mode, diagnostic=False)
        trials = rt.trial_response(ds_den, metric).transpose('roi', 'condition', 'repeat').values.copy()
        trials[:, excluded] = np.nan
    else:
        # exclusions are already NaN via the response table's mask
        trials = rt.trial_response(ds, metric).transpose('roi', 'condition', 'repeat').values

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)     # conditions fully excluded -> NaN
        response = np.nanmean(trials, axis=2)

    if normalize:
        da = xr.DataArray(response, dims=('roi', 'condition'),
                          coords={'roi': ds['roi'], 'condition': ds['condition']})
        response = rt.normalize_response(da, method=normalize).values

    roi_xy_um, position_info = roi_positions_um(session_path, ctx['s2p'], ctx['md'], roi_positions)
    seam = {'roi_seam': roi_seam_distance_um(session_path, ctx['s2p'], ctx['md'])} if seam_distance else {}
    return {
        **seam,
        'response': response,
        'roi_xy_um': roi_xy_um,
        'roi_positions': position_info['mode'], 'roi_position_info': position_info,
        # Reliability is ALWAYS measured on the RAW (non-denoised) table, even when denoise=True. In-sample
        # denoising collapses within-condition trial scatter -- the very quantity split-half reliability
        # measures -- so reliability computed on denoised trials is spuriously inflated (the same mechanism
        # that drove selective 62 -> 791). Raw reliability is the honest weight for BOTH variants.
        'reliability': rt.split_half_reliability(ds, metric, n_splits=reliability_splits),
        'conditions': images.build_condition_metadata(ctx['stimlog']),
        'condition_ids': ds['condition'].values,
        'metric': metric, 'eye_gate_mode': eye_gate_mode, 'denoise': bool(denoise),
        'neuropil_subtract': ctx['neuropil']['subtracted'], 'neucoeff': ctx['neuropil']['neucoeff'],
        'additive_level': ctx['additive_level']['mode'], 'f0_floor': ctx['f0_floor'],
        'normalize': normalize, 'n_trials_excluded': int(excluded.sum()),
        'framerate': ctx['md']['framerate'], 'session': os.path.basename(session_path.rstrip('/')),
        'session_path': session_path,
        'ds': ds, 'ctx': ctx,
    }


def apply_roi_mask(data, roi_mask):
    """Subset a ``build_cortical_dataset`` result to the ROIs in ``roi_mask`` (boolean, one per ROI).
    Returns a shallow copy with ``response`` / ``roi_xy_um`` / ``reliability`` subset and ``n_roi`` set."""
    m = np.asarray(roi_mask, bool)
    out = dict(data)
    out.update({'response': data['response'][m], 'roi_xy_um': data['roi_xy_um'][m],
                'reliability': data['reliability'][m], 'roi_mask': m, 'n_roi': int(m.sum())})
    if 'roi_seam' in data:
        out['roi_seam'] = {k: v[m] for k, v in data['roi_seam'].items()}
    return out


def _category_blocked_condition_order(data):
    """Condition order that groups conditions by category into contiguous blocks, plus the per-block extents
    for x-axis tick labelling. Returns (cond_order, blocks) where blocks is a list of (category, i0, i1)."""
    cats = data['conditions'].reindex(data['condition_ids'])['cat'].to_numpy()
    cats = np.array(['' if c is None else (c.decode(errors='ignore') if isinstance(c, bytes) else str(c))
                     for c in cats])
    order, blocks, pos = [], [], 0
    for cat in pd.unique(cats):                          # preserve stimulus-set category order (not alphabetical)
        idx = np.where(cats == cat)[0]
        order.extend(idx.tolist())
        blocks.append((cat, pos, pos + len(idx)))
        pos += len(idx)
    return np.array(order, int), blocks


def plot_response_heatmap(datasets, labels, outdir=paths.output(), tag=None, sort_metric='dprime_f',
                          vlim=1.0, cmap='bwr', threshold=0.2):
    """Side-by-side (roi x condition) response heatmaps in the ``analysis_for_images.py`` house style -- e.g.
    raw vs PSN-denoised.

    Rows are ROIs **sorted by ``sort_metric`` descending** (default ``dprime_f`` = face d', the original
    ordering), columns are conditions grouped into category blocks, colour is ``cmap`` (default ``bwr``) at
    fixed ``vmin/vmax = -/+vlim`` (default 1.0). A left side-bar shows the per-ROI sort statistic, and dotted
    lines mark the +/-``threshold`` boundaries on it. The ROI order + statistic are taken from the FIRST
    dataset and reused for every panel, so raw and denoised are comparable row-for-row.

    ``sort_metric`` is a key computed per ROI on the first dataset: 'dprime_f' (face d', via
    ``images.face_dprime``), 'reliability', or 'peak' (max response). d'-sorting is meaningful structure (unlike
    a peak-condition sort, whose diagonal appears even in noise), which is why it is the default here."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from datetime import datetime, timezone
    import images

    first = datasets[0]
    cond_order, blocks = _category_blocked_condition_order(first)

    # per-ROI sort statistic on the first dataset
    if sort_metric == 'dprime_f':
        ds0 = images.attach_condition_metadata(first['ds'], first['conditions'])
        stat = images.face_dprime(ds0, metric=first['metric']).transpose('roi').values
        stat_label, thr = "$d^\\prime_F$", threshold
    elif sort_metric == 'reliability':
        stat, stat_label, thr = first['reliability'], 'reliability', threshold
    else:
        with np.errstate(all='ignore'):
            stat, stat_label, thr = np.nanmax(first['response'], axis=1), 'peak', None
    roi_order = np.argsort(np.where(np.isfinite(stat), stat, -np.inf))[::-1]
    stat_sorted = stat[roi_order]

    n_panel = len(datasets)
    fig, axes = plt.subplots(1, 1 + n_panel, figsize=(1.2 + 4.6 * n_panel, 7.0),
                             gridspec_kw={'width_ratios': [0.6] + [4.6] * n_panel})
    ax_stat = axes[0]
    n_roi = len(roi_order)
    ax_stat.barh(range(n_roi), stat_sorted, height=1.0, color='0.5')
    ax_stat.axvline(0, color='0.0', linewidth=0.5)
    ax_stat.set_xlabel(stat_label)
    ax_stat.set_ylim(n_roi - 0.5, -0.5)
    ax_stat.set_yticks([])
    for s in ('right', 'left', 'top'):
        ax_stat.spines[s].set_visible(False)

    img_hm = None
    for ax, d, lab in zip(axes[1:], datasets, labels):
        M = d['response'][:, cond_order][roi_order]
        img_hm = ax.imshow(M, vmin=-vlim, vmax=vlim, aspect='auto', cmap=cmap, interpolation='none')
        ax.set_title('%s (%d ROIs x %d cond)' % (lab, M.shape[0], M.shape[1]), fontsize=10)
        ax.set_yticks([])
        ax.set_xticks([i0 - 0.5 for _, i0, _ in blocks])
        ax.set_xticks([(i0 + i1) / 2 - 0.5 for _, i0, i1 in blocks], minor=True)
        ax.set_xticklabels([b[0] for b in blocks], minor=True, rotation=90, fontsize=7)
        ax.set_xticklabels([])
        ax.tick_params(which='minor', length=0)
        if thr is not None:
            for edge, sign in ((np.where(stat_sorted > thr)[0], 1), (np.where(stat_sorted < -thr)[0], -1)):
                if edge.size:
                    y = edge.max() if sign > 0 else edge.min()
                    for a in (ax, ax_stat):
                        a.axhline(y, color='0.2', linestyle='dotted', linewidth=0.5)
    axes[1].set_ylabel('ROI (sorted by %s, descending)' % stat_label)
    fig.colorbar(img_hm, ax=list(axes[1:]), fraction=0.03, pad=0.02, label=first['metric'])
    fig.suptitle('response matrix — %s' % (tag or first['session'])[:60])
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, 'response_heatmap_%s_%s.png'
                     % (tag or 'session', datetime.now(timezone.utc).strftime('%Y%m%dd%H%M%StUTC')))
    fig.savefig(p, dpi=140, bbox_inches='tight')
    plt.close(fig)
    return p
