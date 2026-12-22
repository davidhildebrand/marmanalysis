#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Side by side: what does undoing the resonant-axis sinusoid do to the positions of a session's EXISTING ROIs, and to
the distance statistics built on them? Nothing is re-extracted and no raw file is needed.

The 2pRAM strips are sampled evenly in TIME along the resonant (x) axis, so the columns of every plane analysed so far
are not evenly spaced in space (mroi_geometry.py). ROI positions were taken as column x nominal pixel size
('nominal'). 'corrected' puts every ROI pixel where its column really sits (mroi_geometry.plane_geometry). This script
builds the session once and reports

  1. the geometry used: strips, fill fraction, pixels cut per seam, and where each of these came from
  2. whether the sinusoid shows in the ROIs themselves: a round cell covers more columns where the pixels are small,
     so ROI width over height should rise from the strip centre to its edges (mroi_geometry.roi_shape_check). A sign
     that the model applies to THIS extraction, not a measurement of it: masks are drawn by Cellpose at one diameter
     and are pulled towards round, so they vary less than the pixel size does. The measurement is the texture ruler
     on raw frames (mroi_geometry.py --session)
  3. how far the positions move and how much pairwise distances change
  4. the topography read-outs with both sets of positions: tuning similarity against distance, and for image sessions
     the face-axis statistic against random projections and the scan statistic (suite2p_sweep_readouts)

``--overlap-um`` repeats 3 and 4 with the strips overlapping by that much (e.g. a measured seam), ``--also-layout``
with the other strip layout: how much does the uncertain strip placement matter?

Run:  .venv/bin/python marmanalysis/compare_roi_positions.py --session Cadbury20221016d152643tUTC [--overlap-um 5.25]
"""
import argparse
import os
import sys
import warnings

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mroi_geometry as mg
import paths
import response_matrix as rm
import response_table as rt
import sessionio
import topography as tg

NEAR, FAR, MIND, MAXD = 75.0, 150.0, 15.0, 600.0            # as feature_topography_v2: near and far pairs, score range
BINS = ((0, 25), (25, 50), (50, 100), (100, 200), (200, 400), (400, np.inf))


def distance_changes(xy_a, xy_b):
    """How pairwise distances differ between two sets of positions of the same ROIs."""
    iu = np.triu_indices(len(xy_a), 1)
    da, db = tg.pairwise_distance(xy_a)[iu], tg.pairwise_distance(xy_b)[iu]
    rows = []
    for lo, hi in BINS:
        m = (da >= lo) & (da < hi) & (da > 0)
        if m.sum() < 10:
            continue
        ratio = db[m] / da[m]
        rows.append({'lo': lo, 'hi': hi, 'n': int(m.sum()), 'median': float(np.median(ratio)),
                     'p5': float(np.percentile(ratio, 5)), 'p95': float(np.percentile(ratio, 95)),
                     'moved_10pct': float(np.mean(np.abs(ratio - 1) > 0.10)),
                     'abs_um': float(np.median(np.abs(db[m] - da[m])))})
    near_a, far_a, near_b, far_b = da < NEAR, da > FAR, db < NEAR, db > FAR
    return rows, {'near': int(near_a.sum()), 'near_lost': int((near_a & ~near_b).sum()), 'near_gained': int((~near_a & near_b).sum()),
                  'far': int(far_a.sum()), 'far_lost': int((far_a & ~far_b).sum()), 'far_gained': int((~far_a & far_b).sum())}


def tuning_score(resp, xy):
    """Spearman correlation of tuning similarity with closeness over pairs MIND to MAXD apart, and mean similarity of
    near pairs minus far pairs."""
    iu = np.triu_indices(len(xy), 1)
    dd = tg.pairwise_distance(xy)[iu]
    sim = tg.pairwise_tuning_similarity(resp)[iu]
    ok = (dd >= MIND) & (dd <= MAXD) & np.isfinite(sim)
    fin = np.isfinite(sim)
    return {'score': float(spearmanr(sim[ok], -dd[ok]).statistic) if ok.sum() > 10 else np.nan,
            'near_minus_far': float(np.mean(sim[fin & (dd < NEAR)]) - np.mean(sim[fin & (dd > FAR)]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--session', required=True, help='session slug (or a unique prefix of one), or a session folder')
    ap.add_argument('--variant', default=None, help='suite2p variant (default: the session default)')
    ap.add_argument('--overlap-um', type=float, default=None,
                    help='also report with the strips overlapping by this much (um) at every seam')
    ap.add_argument('--also-layout', default=None, choices=['header', 'butted'],
                    help='also report with this strip layout (see mroi_geometry.plane_geometry) when it is not the '
                         'one the session gets by default')
    ap.add_argument('--n-rand', type=int, default=500, help='random projections for the face-axis null')
    ap.add_argument('--n-perm', type=int, default=300, help='random projections for the scan-statistic null')
    ap.add_argument('--no-topography', action='store_true', help='skip part 4 (the slow part)')
    a = ap.parse_args()
    session = a.session if os.path.isdir(a.session) else paths.session(a.session)
    slug = sessionio.session_slug(session)
    warnings.simplefilter('ignore', RuntimeWarning)

    data = rm.build_response_matrix(session, variant=a.variant, denoise=False, reliability_splits=3, roi_positions='nominal')
    s2p, md = data['ctx']['s2p'], data['ctx']['md']
    geometry = mg.plane_geometry(session, s2p['ops'], md=md)
    sets = {'nominal': data['roi_xy_um'], 'corrected': rm.roi_positions_um(session, s2p, md, 'corrected')[0]}
    if a.also_layout and geometry.get('layout') != a.also_layout:
        sets['corrected, layout %s' % a.also_layout] = rm.roi_positions_um(session, s2p, md, 'corrected', layout=a.also_layout)[0]
    if a.overlap_um is not None:
        sets['corrected, overlap %.2f um' % a.overlap_um] = rm.roi_positions_um(session, s2p, md, 'corrected', a.overlap_um)[0]
    n = len(sets['nominal'])

    print('%s | extraction %s | %d ROIs' % (slug, os.path.basename(str(s2p['path'])), n))
    print('\n1. geometry')
    if geometry['kind'] != 'cut_and_butt':
        print('   the extraction was made on an undistorted movie (%s): its columns are evenly spaced, nothing to correct'
              % geometry['source'])
        return
    g = geometry
    print('   %d strips of %d px, %.1f um wide | %d px cut per seam (plane %d columns) | movie %s'
          % (g['n_strips'], g['n_px'], g['width_um'], g['overlap_px'], g['n_columns'], g['source'] or 'unknown'))
    print('   temporal fill fraction %.3f (%s) | uniform sampling %s (%s)'
          % (g['fill_fraction_temporal'], g['fill_fraction_source'], g['uniform_sampling'], g['uniform_sampling_source']))
    print('   strip layout: %s%s' % (g['layout'], '' if 'overlaps_um' not in g else
                                     ' (the metadata says the strips overlap; the cut columns covered %.2f um per seam)'
                                     % g['overlaps_um'][0]))
    print('   column width: %.2f to %.2f um (nominal %.2f) | field width: nominal %.1f um, corrected %.1f um'
          % (g['dx_um'].min(), g['dx_um'].max(), g['nominal_um_per_px'], g['n_columns'] * g['nominal_um_per_px'],
             g['x_um'][-1] + 0.5 * g['dx_um'][-1] - g['x_um'][0] + 0.5 * g['dx_um'][0]))
    jumps = np.diff(g['x_um'])[np.flatnonzero(np.diff(g['strip']))]
    if len(jumps):
        print('   step in x from the last column of a strip to the first of the next: %s um'
              % ', '.join('%.2f' % j for j in jumps))
        straddle = sum(len(np.unique(g['strip'][np.asarray(r['xpix'], int)])) > 1 for r in s2p['ROIs'])
        print('   ROIs that straddle a seam (pixels from two strips): %d of %d (%.1f%%)' % (straddle, n, 100 * straddle / n))

    print('\n2. does the sinusoid show in the ROI shapes?')
    sc = mg.roi_shape_check(s2p['ROIs'], g)
    if not sc['bins']:
        print('   too few ROIs within one strip to tell (%d)' % sc['n'])
    else:
        print('   %d ROIs | log-log slope of width/height on the prediction: %.2f, r %.2f' % (sc['n'], sc['slope'], sc['r']))
        print('   (0 = shapes do not vary across the strip, 1 = they vary as much as the pixel size does. Cellpose masks are')
        print('   pulled towards round and brain motion mixes strip positions in the mean image, so expect less than 1)')
        print('   distance from strip centre      n   width/height   predicted   after correction')
        for b in sc['bins']:
            print('   %.3f to %.3f              %5d   %8.2f       %6.2f      %8.2f'
                  % (b['u_lo'], b['u_hi'], b['n'], b['ratio'], b['predicted'], b['ratio_corrected']))

    print('\n3. positions and pairwise distances, against nominal')
    for name, xy in sets.items():
        if name == 'nominal':
            continue
        # Two parts: a stretch of the whole field (the cut columns are the small ones at the strip edges, so the kept
        # columns are wider than nominal on average, and whatever the strip layout adds) and what is left once the
        # best-fitting straight line is taken out, which is the periodic error inside each strip.
        scale, offset = np.polyfit(sets['nominal'][:, 0], xy[:, 0], 1)
        resid = xy[:, 0] - (offset + scale * sets['nominal'][:, 0])
        print('   %s' % name)
        print('      whole-field stretch along x: %.4f (x distances were %.1f%% %s on average) | y unchanged: %s'
              % (scale, 100 * abs(scale - 1), 'too short' if scale > 1 else 'too long',
                 bool(np.allclose(xy[:, 1], sets['nominal'][:, 1]))))
        print('      left after that stretch, the error inside the strips: median %.2f um, 95th percentile %.2f, largest %.2f'
              % (np.median(np.abs(resid)), np.percentile(np.abs(resid), 95), np.abs(resid).max()))
        rows, sw = distance_changes(sets['nominal'], xy)
        print('      nominal distance      pairs   new/old median   5th to 95th pct   changed >10%   median |change|')
        for r in rows:
            print('      %4.0f to %-6s um  %8d      %.3f         %.3f to %.3f      %5.1f%%        %.2f um'
                  % (r['lo'], '%.0f' % r['hi'] if np.isfinite(r['hi']) else 'more', r['n'], r['median'], r['p5'], r['p95'],
                     100 * r['moved_10pct'], r['abs_um']))
        print('      near pairs (< %.0f um): %d, of which %d leave and %d join | far pairs (> %.0f um): %d, %d leave, %d join'
              % (NEAR, sw['near'], sw['near_lost'], sw['near_gained'], FAR, sw['far'], sw['far_lost'], sw['far_gained']))

    if a.no_topography:
        return
    print('\n4. topography read-outs')
    cls = rt.classify_responses(data['ds'], metric='Fzsc', framerate=data['framerate'], alpha=0.05)
    gates = {'all ROIs': np.ones(n, bool), 'responsive': np.asarray(cls['responsive'], bool)}
    ck = None
    try:
        import suite2p_sweep_readouts as sr
        ck = sr.category_keys(data)
        if 'face' not in set(ck.tolist()):
            ck = None
    except Exception as e:                                         # noqa: BLE001
        print('   (no face-axis read-outs: %s: %s)' % (type(e).__name__, e))
    for gname, mask in gates.items():
        print('   %s (%d)' % (gname, int(mask.sum())))
        if mask.sum() < 30:
            print('      too few ROIs')
            continue
        for name, xy in sets.items():
            t = tuning_score(data['response'][mask], xy[mask])
            line = '      %-28s tuning similarity vs closeness %+.4f, near minus far %+.4f' % (name, t['score'], t['near_minus_far'])
            if ck is not None:
                blk = sr.topography_block(data['response'][mask], xy[mask], ck, a.n_rand, a.n_perm)
                line += (' | face axis T %.3f (random 95th pct %.3f, p %.3f) | scan %.2f (p %.3f) at x %.0f y %.0f um, r %.0f um'
                         % (blk['T_face'], blk['T_rand_p95'], blk['p_face_vs_rand'], blk['scan_face'], blk['p_scan_vs_rand'],
                            blk['scan_face_x_um'], blk['scan_face_y_um'], blk['scan_face_r_um']))
            print(line)


if __name__ == '__main__':
    main()
