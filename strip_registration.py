#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Registering every mROI strip BY ITSELF and stitching the registered strips (DH's scheme, 2026-12-24).

OPT-IN. NOT THE DEFAULT, and nothing else in the library calls it. The default is what process_with_suite2p.py does:
the stitched plane is registered as ONE image (rigid, then nonrigid blocks). DH, 2026-12-29: keep this built in, do
not use it by default.

THE CAVEAT: MORE FRAMES ARE LOST TO MOTION (the reason it is not the default)
  suite2p's rigid step searches shifts up to ``maxregshift`` (0.1) times the SMALLER side of the image it is given.
  A plane of 707 columns may move 71 pixels. A strip of 146 columns may move 15. A frame in which the brain sits
  farther from the reference image than that gets a WRONG offset for that strip, and suite2p marks every frame
  within 5% of the limit as a bad frame, which leaves it out of the detection and of the crop.
  Cadbury20221016d152643tUTC (1 um pixels, the brain up to 30 pixels from the reference): with the default limit
  3,719 of 17,000 frames (22%) had a strip at the limit. The plane registration had NONE (largest shift 30 pixels
  against a limit of 71). Raising the limit to 0.25 (36 pixels, ``--maxregshift 0.25``) gave those frames back, with
  600 control frames unchanged. A strip then searches a quarter of its own width, from a fifth of the image, and the
  mean image next to the seams came out 1.6% less sharp (most at the first seam, where the outermost strip has the
  least tissue left to register with when the brain is far out). Curly20231103d162355tUTC (3 um pixels, shifts of
  2 pixels) never came near the limit. ``estimate`` counts the frames at the limit in every strip and warns when
  there are any: look at that count before using the result.

WHAT IT BUYS (both sessions; mROI_undistort_stitch_study.md, "Per-strip registration BUILT and RUN")
  The step that is left between the two sides of a seam is a third smaller (0.32 to 0.24 um along x on Curly, 0.27
  to 0.17 um on Cadbury) and the part of it that follows the brain's velocity is gone. NO functional measure
  changed: traces of the same ROI in the two movies correlate at 0.997 to 0.9994, and position-following, pair
  correlations next to seams and the number of selective ROIs are the same. So the plane registration is
  sufficient for those recordings, and this stays an option for a recording whose strips move against each other
  by more than a fraction of a pixel.

HOW
  estimate   (the extraction environment: it calls the registration code of suite2p 0.14.) Every strip of the
             UNREGISTERED movie is registered by itself, with the settings of an existing plane registration,
             against its own part of the reference image that registration used. So the two registrations share
             coordinates and the ROI masks of the plane extraction fit the per-strip movie. Only OFFSETS are kept.
  apply      The offsets are applied as suite2p applies them (registered[y, x] = raw[y + dy + yup, x + dx + xup],
             bilinear), with two differences that a strip needs. Nothing wraps: suite2p rolls the image, which is
             harmless at the border of a plane and would carry the far edge of a strip onto its near edge at a
             seam, so a strip is written onto a canvas wider than itself. And the stitch is per frame: every pixel
             is the weighted mean of the strips that hold data there in that frame, each strip's weight being its
             SHARE of what the stitch plan collects at that pixel, fixed before the shift. With the same offsets
             for all strips that is exactly "stitch, then shift".
  extract    F and Fneu of the plane extraction's ROIs, read from the per-strip movie with suite2p's mask rules.
  NOT BUILT: detection on the per-strip movie (process_with_suite2p.py always registers the plane itself), and a
  reference image made from each strip alone.

WHERE THE STRIPS COME FROM
  --movie M (with --edges, or with --session and --record to work the edges out)
        strips that only touch or leave a gap: the columns of the stitched, unregistered movie between the strip
        edges. Works for every ramp mode, because the movie holds what the stitch made of it.
  --session S --record R (no --movie)
        strips that overlap and were blended: rebuilt from the raw recording with the plan in the movie's
        *_stitch.json (overlaps, row shifts, line offset and dark as recorded, nothing refitted). Ramp 'select' and
        'none' only.

Run (every path is an argument; <plane0> is the folder of the plane-registered extraction that holds ops.npy):
  python strip_registration.py estimate --plane <plane0> --out <offsets.npz> --session <slug> --record <stitch.json>
                                        [--maxregshift 0.25] [--frames N]
  python strip_registration.py apply    --plane <plane0> --offsets <offsets.npz> --out <new plane0>
                                        --session <slug> --record <stitch.json>
  python strip_registration.py extract  --plane <plane0> --movie-plane <new plane0>
Self-checks: ``estimate --whole-plane`` registers the plane as one region and must give back the offsets stored in
ops.npy. ``apply --check <those offsets>`` applies them here and must give back suite2p's registered movie (needs
the plane extraction's data.bin).
"""
import argparse
import json
import os
import shutil
import sys
import time
from warnings import warn

import numpy as np
from scipy import sparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mroi_geometry as mg
import paths

KEYS = ('yoff', 'xoff', 'corr', 'yoff1', 'xoff1', 'corr1')
OFFSET_KEYS = ('yoff', 'xoff', 'yoff1', 'xoff1', 'yblock', 'xblock', 'nblocks', 'c0', 'c1')
RAW_RAMPS = ('select', 'none')        # the ramp modes whose stitch is a fixed weighted mean of the strips


# ------------------------------------------------------------------------- the strips of a stitched movie ----
def mean_strips_of(session, reader, n_frames):
    """The mean of the raw strips reshape_mrois_to_planes.py plans from: every (n_frames // 300)-th frame."""
    rows = mg.scan_settings(session)['rows']
    step = max(1, n_frames // 300)
    picked = range(0, n_frames, step)
    total = None
    for f in picked:
        fr = reader.data(beg=f, end=f + 1)[0]
        strips = np.stack([fr[y0:y1] for y0, y1 in rows]).astype(np.float64)
        total = strips if total is None else total + strips
    return (total / len(picked)).astype(np.float32)


def read_record(record):
    if isinstance(record, dict):
        return record
    with open(record) as f:
        return json.load(f)


def strip_edges(record, width):
    """For strips that only touch or leave a gap: the canvas column where every strip starts, then the last column
    + 1. Neighbours are divided in the middle of the gap between them (where the stitch divides them). ``record``:
    the movie's *_stitch.json. ``width``: strip width in um. Raises ValueError when the strips overlap."""
    rec = read_record(record)
    overlaps = np.asarray(rec['overlaps_um'], float)
    if np.any(overlaps > 1e-6):
        raise ValueError('the strips of this movie overlap (%s um): they cannot be cut out of the blended movie. '
                         'Rebuild them from the raw recording (--session and --record without --movie).'
                         % ', '.join('%.2f' % v for v in overlaps))
    pixel = float(rec['pixel_um'])
    left = np.concatenate([[0.0], np.cumsum(width - overlaps)])
    seams = 0.5 * (left[:-1] + width + left[1:])
    return [0] + [int(round(v / pixel)) for v in seams] + [int(rec['w_px'])]


def load_pieces(session, record, reader):
    """The stitch plan of an existing --undistort movie, rebuilt from its *_stitch.json, and what is needed to make
    each strip's piece of it. The library stitches a frame as  sum_i C_i / sum_i W_i + dark  (mroi_geometry.stitch):
      C_i  strip i's contribution on the canvas: undistorted, line-corrected, row-shifted, dark-subtracted, times
           its blending weight and, with ramp 'select', its preference for the line parity scanned at full brightness
      W_i  the weight it carries, a fixed image (rows x canvas columns)
    The plan is NOT refitted: overlaps, row shifts, line offset and dark come from the record. Only the edge gain is
    measured again, from the frames reshape_mrois_to_planes.py averages.
    Returns (plan, info): info holds each strip's rows in the raw frame (``rows``), its canvas columns (``cols``:
    (c0, c1)), its weight image W_i (``W``: rows x (c1 - c0)), ``dark`` and ``n_frames``."""
    rec = read_record(record)
    s = mg.scan_settings(session)
    w, width = int(s['strip_px'][0]), float(s['strip_um'][0])
    n_frames = reader.shape()[0]
    gain = mg.edge_gain(mean_strips_of(session, reader, n_frames), float(rec['dark']))
    plan = mg.stitch_plan(w, float(rec['fill_fraction_temporal']), width, np.asarray(rec['overlaps_um'], float),
                          float(rec['pixel_um']), rec['overlap_mode'], np.diff(np.asarray(rec['row_shift_px'], float)),
                          float(rec['line_offset_px']), gain, float(rec['dark']), rec['ramp'],
                          float(rec.get('ramp_threshold', mg.RAMP_THRESHOLD)))
    if plan['n_canvas'] != int(rec['w_px']):
        raise ValueError('the rebuilt canvas is %d columns wide, the movie %d' % (plan['n_canvas'], rec['w_px']))
    if plan['ramp'] not in RAW_RAMPS:
        # 'lines' and 'drop' change the STITCHED plane where it kept a dimmed sample, in a pattern fixed to the
        # scan. Once strips move by different amounts in a frame that pattern is no longer one image, and
        # 'correct' divides by a gain. None of the three is a fixed weighted mean of the strips.
        raise ValueError("strips rebuilt from the raw recording handle ramp %s only, this movie was stitched with "
                         "ramp '%s'" % (' and '.join("'%s'" % r for r in RAW_RAMPS), plan['ramp']))
    rows = [tuple(int(v) for v in r) for r in s['rows']]
    h = rows[0][1] - rows[0][0]
    W, cols = [], []
    for i in range(len(rows)):
        own = np.empty((h, plan['n_canvas']), np.float32)
        if plan['ramp'] in mg.SELECTING:
            own[0::2], own[1::2] = (plan['cover'][i][0] * plan['prefer'][i][0], plan['cover'][i][1] * plan['prefer'][i][1])
        else:
            own[0::2], own[1::2] = plan['cover'][i]
        own = np.asarray(mg.shift_rows(own, plan['row_shift'][i]), np.float32)
        used = np.flatnonzero(own.max(0) > 0)
        c0, c1 = int(used[0]), int(used[-1]) + 1
        cols.append((c0, c1))
        W.append(np.ascontiguousarray(own[:, c0:c1]))
    return plan, {'rows': rows, 'cols': cols, 'W': W, 'dark': float(rec['dark']), 'n_frames': n_frames, 'record': rec}


def raw_strip(frames, info, i):
    y0, y1 = info['rows'][i]
    return np.asarray(frames[:, y0:y1], np.float32)


def contribution(frames, plan, info, i):
    """C_i for a block of raw frames: (n, rows, c1 - c0), dark-subtracted and weighted."""
    c0, c1 = info['cols'][i]
    return np.ascontiguousarray(mg.strip_on_canvas(raw_strip(frames, info, i), plan, i, weighted=True)[..., c0:c1])


def strip_alone(frames, plan, info, i):
    """Strip i by itself on the canvas, brightness-corrected (the library's measurement aid): what the registration
    of that strip is ESTIMATED from. Never enters the stitched movie."""
    c0, c1 = info['cols'][i]
    return np.ascontiguousarray(mg.strip_on_canvas(raw_strip(frames, info, i), plan, i, weighted=False)[..., c0:c1])


# ------------------------------------------------------------------------------------------ estimating ----
def shift_limit(ops, n_rows, n_cols):
    """The largest rigid shift suite2p searches in an image of this size, in pixels: ``maxregshift`` times the
    SMALLER side (suite2p.registration.rigid.phasecorr). This is what makes a narrow strip lose frames."""
    smaller = min(int(n_rows), int(n_cols))
    return int(min(np.round(float(ops['maxregshift']) * smaller), smaller // 2))


class Region:
    """One region (a strip, or the whole plane) registered with suite2p's own code against its part of the
    reference image. Collects the offsets of the frames it is given."""
    def __init__(self, ref, ops, c0, c1):
        from suite2p.registration import register
        self.register = register
        self.ops = dict(ops)
        if self.ops.get('norm_frames', False):
            ref, self.rmin, self.rmax = register.normalize_reference_image(ref.copy())
        else:
            self.rmin, self.rmax = -np.inf, np.inf
        self.masks = register.compute_reference_masks(ref, self.ops)
        self.c0, self.c1 = c0, c1
        self.limit = shift_limit(self.ops, ref.shape[0], ref.shape[1])
        self.out = {k: [] for k in KEYS}

    def add(self, frames):
        res = self.register.register_frames(self.masks, frames, rmin=self.rmin, rmax=self.rmax, bidiphase=0, ops=self.ops)
        for name, v in zip(KEYS, res[1:7]):
            self.out[name].append(np.asarray(v))

    def result(self):
        blocks = self.masks[-1]
        res = {k: np.concatenate(v) for k, v in self.out.items()}
        at_limit = (np.abs(res['xoff']) >= self.limit) | (np.abs(res['yoff']) >= self.limit)
        res.update(yblock=np.asarray(blocks[0]), xblock=np.asarray(blocks[1]), nblocks=np.asarray(blocks[2]),
                   c0=np.array(self.c0), c1=np.array(self.c1), rmin=np.array(self.rmin, float),
                   rmax=np.array(self.rmax, float), limit=np.array(self.limit), at_limit=at_limit)
        return res


def estimate(plane, out, movie=None, key='data', edges=None, session=None, record=None, frames=0, batch=500,
             whole_plane=False, maxregshift=None, only=None, say=print):
    """The offsets of every strip, saved to ``out`` (.npz: s<i>_yoff, s<i>_xoff, the nonrigid s<i>_yoff1 and
    s<i>_xoff1 with their blocks, the strip's canvas columns s<i>_c0 and s<i>_c1, and s<i>_at_limit, the frames whose
    rigid shift sits at the search limit). ``plane``: folder of the plane-registered extraction (ops.npy with its
    reference image and settings). Strips from ``movie`` (with ``edges``, or with ``session`` and ``record``), or
    rebuilt from the raw recording of ``session`` with ``record``. ``maxregshift`` overrides the plane's setting
    (see the caveat at the top). ``only``: frame numbers to estimate (raw path), e.g. the frames at the limit.
    ``whole_plane``: register the plane as one region (the self-check against ops.npy). Returns the saved dict."""
    ops = np.load(os.path.join(plane, 'ops.npy'), allow_pickle=True).item()
    if maxregshift is not None:
        ops['maxregshift'] = float(maxregshift)
    ref = np.asarray(ops['refImg'])
    t0 = time.time()
    save = {}

    def report(i, res):
        say('strip %d (columns %d to %d): %d frames, %s blocks, rigid x %d to %d, y %d to %d | at the search limit '
            'of %d px: %d frames (%.1f%%), %.0f s'
            % (i, res['c0'], res['c1'], len(res['xoff']), tuple(int(v) for v in res['nblocks']), res['xoff'].min(),
               res['xoff'].max(), res['yoff'].min(), res['yoff'].max(), int(res['limit']), int(res['at_limit'].sum()),
               100 * res['at_limit'].mean(), time.time() - t0))

    if movie is None:
        if not (session and record):
            raise ValueError('give a stitched movie, or a session and the stitch record of its movie')
        from ScanImageTiffReader import ScanImageTiffReader
        with ScanImageTiffReader(mg.raw_file(session)) as reader:
            plan, info = load_pieces(session, record, reader)
            n = info['n_frames'] if frames <= 0 else min(frames, info['n_frames'])
            regions = [Region(ref[:, c0:c1], ops, c0, c1) for c0, c1 in info['cols']]
            if only is not None:
                wanted = np.asarray(only, int)
                save['frames'] = wanted
                for k in range(0, len(wanted), batch):
                    block = np.concatenate([reader.data(beg=int(f), end=int(f) + 1) for f in wanted[k:k + batch]])
                    for i, region in enumerate(regions):
                        region.add(np.rint(strip_alone(block, plan, info, i)).astype(np.int16))
                    say('   %d of %d frames, %.0f s' % (min(k + batch, len(wanted)), len(wanted), time.time() - t0))
            else:
                for k in range(0, n, batch):
                    block = reader.data(beg=k, end=min(k + batch, n))
                    for i, region in enumerate(regions):
                        region.add(np.rint(strip_alone(block, plan, info, i)).astype(np.int16))
                    say('   %d of %d frames, %.0f s' % (min(k + batch, n), n, time.time() - t0))
        results = [region.result() for region in regions]
    else:
        import h5py
        with h5py.File(movie, 'r') as f:
            dset = f[key]
            n = dset.shape[0] if frames <= 0 else min(frames, dset.shape[0])
            if whole_plane:
                pairs = [(0, dset.shape[2])]
            else:
                if edges is None:
                    if not (session and record):
                        raise ValueError('strips from a movie need --edges, or a session and the stitch record')
                    edges = strip_edges(record, float(mg.scan_settings(session)['strip_um'][0]))
                pairs = list(zip(edges[:-1], edges[1:]))
            results = []
            for c0, c1 in pairs:
                region = Region(ref[:, c0:c1], ops, c0, c1)
                for k in range(0, n, batch):
                    region.add(np.ascontiguousarray(dset[k:min(k + batch, n), :, c0:c1]))
                results.append(region.result())
        if whole_plane:
            res = results[0]
            for name in ('yoff', 'xoff', 'yoff1', 'xoff1'):
                d = np.abs(res[name].astype(float) - np.asarray(ops[name])[:n].astype(float))
                say('%s against ops.npy: largest difference %.3g, frames or blocks that differ %d of %d'
                    % (name, d.max(), int((d > 1e-4).sum()), d.size))
            save.update({'plane_' + k: v for k, v in res.items()})
            np.savez(out, **save)
            say('wrote %s in %.0f s' % (out, time.time() - t0))
            return save
        save['edges'] = np.array(edges)
    for i, res in enumerate(results):
        save.update({'s%d_%s' % (i, k): v for k, v in res.items()})
        report(i, res)
    save['n_strips'] = np.array(len(results))
    save['maxregshift'] = np.array(float(ops['maxregshift']))
    any_strip = np.any([res['at_limit'] for res in results], axis=0)
    if any_strip.any():
        warn('%d of %d frames (%.1f%%) have a strip whose rigid shift sits at the search limit (maxregshift %.2f, %s '
             'px): their offsets are not to be trusted. Estimate them again with a larger --maxregshift (0.25 was '
             'enough on Cadbury20221016d152643tUTC), or use the plane registration.'
             % (int(any_strip.sum()), any_strip.size, 100 * any_strip.mean(), float(ops['maxregshift']),
                ' to '.join(str(v) for v in sorted({int(res['limit']) for res in results}))))
    else:
        say('no frame at the search limit in any strip (maxregshift %.2f)' % float(ops['maxregshift']))
    np.savez(out, **save)
    say('wrote %s in %.0f s' % (out, time.time() - t0))
    return save


# -------------------------------------------------------------------------------------------- applying ----
def block_centers(yblock, xblock, nblocks):
    nbx = int(nblocks[1])
    return np.asarray(yblock[::nbx]).mean(axis=1), np.asarray(xblock[:nbx]).mean(axis=1)


def interp_axis(G, pos, axis):
    """G interpolated linearly along one axis at fractional indices, clamped at the ends (suite2p map_coordinates)."""
    n = G.shape[axis]
    i0 = np.clip(pos.astype(np.int32), 0, n - 1)
    i1 = np.minimum(i0 + 1, n - 1)
    f = (pos - pos.astype(np.int32)).astype(np.float32)
    shape = [1] * G.ndim
    shape[axis] = len(pos)
    f = f.reshape(shape)
    return np.take(G, i0, axis=axis) * (1 - f) + np.take(G, i1, axis=axis) * f


def shift_fields(yoff1, xoff1, nblocks, yb, xb, rows, cols):
    """Nonrigid shift of every pixel, (frames, rows, cols): suite2p's upsample_block_shifts. Columns outside the
    strip get the value at its edge."""
    nby, nbx = int(nblocks[0]), int(nblocks[1])
    iy = np.interp(rows, yb, np.arange(nby)).astype(np.float32)
    ix = np.interp(cols, xb, np.arange(nbx)).astype(np.float32)
    out = []
    for G in (yoff1, xoff1):
        G = np.asarray(G, np.float32).reshape(len(G), nby, nbx)
        out.append(interp_axis(interp_axis(G, iy, 1), ix, 2))
    return out


def warp(img, yoff, xoff, yup, xup, rows, cols, clamp=False, weight=None):
    """img (frames, Ly, W) sampled at (row + yup + yoff, col + xup + xoff), bilinear, in suite2p's order of
    operations. Returns (values, coverage). Outside the image a sample counts zero, or with ``clamp`` the edge value
    (as suite2p does it, coverage then 1). ``weight`` (Ly, W): a fixed image sampled at the same places, returned as
    the coverage in place of a plain count."""
    n, Ly, W = img.shape
    Yb = rows[None, :, None].astype(np.float32) + yup
    Xb = cols[None, None, :].astype(np.float32) + xup
    y0, x0 = np.floor(Yb).astype(np.int32), np.floor(Xb).astype(np.int32)
    fy, fx = (Yb - y0).astype(np.float32), (Xb - x0).astype(np.float32)
    del Yb, Xb
    y0 += np.asarray(yoff, np.int32)[:, None, None]
    x0 += np.asarray(xoff, np.int32)[:, None, None]
    t = np.arange(n)[:, None, None]
    val = np.zeros(y0.shape, np.float32)
    cov = np.zeros(y0.shape, np.float32)
    for dy, wy in ((0, 1 - fy), (1, fy)):
        yy = y0 + dy
        oky = (yy >= 0) & (yy < Ly)
        yc = np.clip(yy, 0, Ly - 1)
        for dx, wx in ((0, 1 - fx), (1, fx)):
            xx = x0 + dx
            xc = np.clip(xx, 0, W - 1)
            v = img[t, yc, xc].astype(np.float32) * wy * wx
            if clamp:
                val += v
            else:
                ok = oky & (xx >= 0) & (xx < W)
                val += v * ok
                cov += (wy * wx * ok) if weight is None else (weight[yc, xc] * wy * wx * ok)
    return val, (np.ones_like(val) if clamp else cov)


def to_int16(x):
    return np.minimum(x, 2 ** 15 - 2).astype(np.int16)            # suite2p BinaryFile: truncation, not rounding


def strip_offsets(Z, i):
    return {k: Z['s%d_%s' % (i, k)] for k in OFFSET_KEYS}


def n_strips_of(Z):
    return int(Z['n_strips']) if 'n_strips' in Z else len(Z['edges']) - 1


def canvas_margins(offsets, n_frames):
    """Columns to add on either side of each strip so that nothing a registration moves past its edge is lost."""
    return [int(np.abs(s['xoff'][:n_frames]).max() + np.ceil(np.abs(s['xoff1'][:n_frames]).max()) + 2) for s in offsets]


def stitch_block(pieces, offsets, fr, weights, margins, Lx, dark=0.0):
    """One block of frames, registered strip by strip and stitched. ``pieces``: per strip (n, Ly, c1 - c0), its
    contribution to the plane. ``offsets``: per strip, strip_offsets. ``fr``: the slice of frames the block holds.
    ``weights``: per strip (Ly, c1 - c0), or None for 1. ``margins``: canvas_margins.
    Returns (plane, collected): the stitched frames (n, Ly, Lx) before ``dark`` is added back to the covered
    pixels, float32, and the weight every pixel collected (1 = what the stitch plan collects with no registration
    where the weights are shares; 0 = no strip reached the pixel in that frame)."""
    n, Ly = pieces[0].shape[:2]
    rows = np.arange(Ly, dtype=np.float32)
    num = np.zeros((n, Ly, Lx), np.float32)
    den = np.zeros((n, Ly, Lx), np.float32)
    for piece, s, margin, weight in zip(pieces, offsets, margins, weights):
        c0, c1 = int(s['c0']), int(s['c1'])
        a0, a1 = max(0, c0 - margin), min(Lx, c1 + margin)
        cols = np.arange(a0 - c0, a1 - c0, dtype=np.float32)
        yb, xb = block_centers(s['yblock'], s['xblock'], s['nblocks'])
        yup, xup = shift_fields(s['yoff1'][fr], s['xoff1'][fr], s['nblocks'], yb, xb, rows, cols)
        val, cov = warp(piece, s['yoff'][fr], s['xoff'][fr], yup, xup, rows, cols, weight=weight)
        num[:, :, a0:a1] += val
        den[:, :, a0:a1] += cov
    plane = np.where(np.abs(den - 1) < 1e-4, num, num / np.maximum(den, 1e-6)) + dark
    return plane, den


class MovieStrips:
    """Strips that only touch: the columns of the stitched, unregistered movie between the strip edges."""
    def __init__(self, path, cols, Ly, Lx, key='data'):
        import h5py
        self.f, self.key = h5py.File(path, 'r'), key
        self.cols, self.weights, self.dark = cols, [None] * len(cols), 0.0
        self.nominal = np.ones((Ly, Lx), np.float32)

    def block(self, fr):
        frames = self.f[self.key][fr]
        return [frames[:, :, c0:c1] for c0, c1 in self.cols]


class RawStrips:
    """Strips that overlap: contributions and weights from the raw recording with the stitched movie's plan."""
    def __init__(self, session, record, Ly, Lx):
        from ScanImageTiffReader import ScanImageTiffReader
        self.reader = ScanImageTiffReader(mg.raw_file(session))
        self.plan, self.info = load_pieces(session, record, self.reader)
        self.cols, self.dark = self.info['cols'], self.info['dark']
        total = np.zeros((Ly, Lx), np.float32)
        for (c0, c1), w in zip(self.cols, self.info['W']):
            total[:, c0:c1] += w
        # Every strip's weight as its SHARE of what the plan collects at that pixel, so the shares sum to 1 before
        # any registration. With the same offsets for all strips the stitch is then exactly "stitch, then shift".
        # (Dividing after the shift instead would let a dim, ramped line count for less than the full-brightness line
        # next to it within one strip, which changes the interpolation between lines in every overlap: 5 to 13
        # counts on Cadbury20221016d152643tUTC, caught by feeding the plane's own offsets through this path.)
        self.inv = [(1.0 / np.where(total[:, c0:c1] > 1e-9, total[:, c0:c1], 1.0)).astype(np.float32) for c0, c1 in self.cols]
        self.weights = [w * inv for w, inv in zip(self.info['W'], self.inv)]
        self.nominal = (total > 1e-9).astype(np.float32)

    def block(self, fr):
        frames = self.reader.data(beg=fr.start, end=fr.stop)
        return [contribution(frames, self.plan, self.info, i) * self.inv[i][None] for i in range(len(self.cols))]


def apply(plane, offsets, out_plane, movie=None, key='data', session=None, record=None, frames=0, batch=50,
          frame_range=None, say=print):
    """Apply the per-strip offsets of ``offsets`` (.npz of estimate) and write the stitched, per-strip registered
    movie as ``out_plane``/data.bin (int16, the size of the plane extraction's), with a copy of that extraction's
    ROIs (stat.npy, iscell.npy) and an ops.npy that points at the new movie. Strips come from ``movie`` (strips that
    only touch) or from the raw recording of ``session`` with ``record`` (strips that overlap). ``frame_range``
    (a, b): only these frames (several runs may fill one file). Returns a dict of what the stitch covered."""
    ops = np.load(os.path.join(plane, 'ops.npy'), allow_pickle=True).item()
    Ly, Lx, T = int(ops['Ly']), int(ops['Lx']), int(ops['nframes'])
    Z = np.load(offsets)
    S = [strip_offsets(Z, i) for i in range(n_strips_of(Z))]
    T = min(T, len(S[0]['xoff']))
    if frames > 0:
        T = min(T, frames)
    cols_of = [(int(s['c0']), int(s['c1'])) for s in S]
    src = RawStrips(session, record, Ly, Lx) if movie is None else MovieStrips(movie, cols_of, Ly, Lx, key)
    if [tuple(c) for c in src.cols] != cols_of:
        raise ValueError('the offsets were estimated for other strip columns than this movie has')
    y0, y1 = (int(v) for v in ops['yrange'])
    x0, x1 = (int(v) for v in ops['xrange'])
    os.makedirs(out_plane, exist_ok=True)
    path = os.path.join(out_plane, 'data.bin')
    f_a, f_b = frame_range if frame_range else (0, T)
    # several runs with a frame range may fill one file: it is created once, at full size, by whichever comes first
    mode = 'r+' if os.path.isfile(path) and os.path.getsize(path) == 2 * T * Ly * Lx else 'w+'
    out = np.memmap(path, dtype=np.int16, mode=mode, shape=(T, Ly, Lx))
    margins = canvas_margins(S, T)
    seams = [(cols_of[i][1] + cols_of[i + 1][0]) // 2 for i in range(len(S) - 1)]
    nominal = np.maximum(src.nominal, 1e-6)
    say('stitching frames %d to %d of %d, %d strips | canvas margin per strip, columns: %s | seams at columns %s'
        % (f_a, f_b, T, len(S), margins, seams))
    holes, thin, t0, cover_seam = 0, 0, time.time(), []
    for k in range(f_a, f_b, batch):
        fr = slice(k, min(k + batch, f_b))
        res, den = stitch_block(src.block(fr), S, fr, src.weights, margins, Lx, src.dark)
        cover = den / nominal                                    # 1 = what the plan collects with no registration
        res[cover < 0.02] = 0
        inner = cover[:, y0 + 8:y1 - 8, x0 + 8:x1 - 8]
        holes += int((inner < 0.02).sum())
        thin += int(((inner >= 0.02) & (inner < 0.5)).sum())
        if seams:
            cover_seam.append(np.stack([cover[:, y0 + 8:y1 - 8, e - 3:e + 3].mean(axis=(0, 1)) for e in seams]))
        out[fr] = to_int16(res)
        if ((k - f_a) // batch) % 20 == 0:
            say('   frame %d (to %d), %.0f s' % (fr.stop, f_b, time.time() - t0))
    out.flush()
    del out
    n_inner = max(1, (f_b - f_a) * (y1 - y0 - 16) * (x1 - x0 - 16))
    say('stitched frames %d to %d in %.0f s | inside the plane: pixels with no strip %d (%.2g), with under half of the '
        'planned weight %d (%.2g), of %d' % (f_a, f_b, time.time() - t0, holes, holes / n_inner, thin, thin / n_inner, n_inner))
    seam_cover = np.mean(cover_seam, 0) if cover_seam else np.array([])
    if cover_seam:
        say('   weight collected in the 6 columns around each seam, relative to the plan (1 = as planned): %s'
            % np.round(seam_cover, 3).tolist())
    for name in ('stat.npy', 'iscell.npy'):
        if os.path.isfile(os.path.join(plane, name)):
            shutil.copy2(os.path.join(plane, name), os.path.join(out_plane, name))
    ops_out = dict(ops)
    ops_out['per_strip_registration'] = os.path.abspath(offsets)
    ops_out['reg_file'] = path
    np.save(os.path.join(out_plane, 'ops.npy'), ops_out, allow_pickle=True)
    return {'holes': holes, 'thin': thin, 'pixels': n_inner, 'seam_cover': seam_cover, 'movie': path}


def check_apply(plane, whole_plane_offsets, movie, key='data', n_frames=200, pad=12, say=print):
    """Self-check of the applying code: the PLANE's own offsets (ops.npy, with the blocks of ``estimate
    --whole-plane``) applied here to the unregistered movie, as if the plane were one strip, must give back suite2p's
    registered movie (the plane extraction's data.bin) away from the plane border. Returns (largest difference in
    counts, share of pixels that differ)."""
    import h5py
    ops = np.load(os.path.join(plane, 'ops.npy'), allow_pickle=True).item()
    Ly, Lx = int(ops['Ly']), int(ops['Lx'])
    reg = np.memmap(os.path.join(plane, 'data.bin'), dtype=np.int16, mode='r').reshape(-1, Ly, Lx)
    Z = np.load(whole_plane_offsets)
    yb, xb = block_centers(Z['plane_yblock'], Z['plane_xblock'], Z['plane_nblocks'])
    rows, cols = np.arange(Ly, dtype=np.float32), np.arange(Lx, dtype=np.float32)
    y0, y1 = (int(v) for v in ops['yrange'])
    x0, x1 = (int(v) for v in ops['xrange'])
    worst, differ, total = 0, 0, 0
    with h5py.File(movie, 'r') as f:
        for k in range(0, min(int(ops['nframes']), n_frames), 25):
            fr = slice(k, k + 25)
            yup, xup = shift_fields(ops['yoff1'][fr], ops['xoff1'][fr], Z['plane_nblocks'], yb, xb, rows, cols)
            val, _ = warp(f[key][fr], ops['yoff'][fr], ops['xoff'][fr], yup, xup, rows, cols, clamp=True)
            d = (to_int16(val)[:, y0 + pad:y1 - pad, x0 + pad:x1 - pad].astype(np.int32)
                 - reg[fr, y0 + pad:y1 - pad, x0 + pad:x1 - pad])
            worst, differ, total = max(worst, int(np.abs(d).max())), differ + int((d != 0).sum()), total + d.size
    say("CHECK apply: plane offsets applied here against suite2p's registered movie, %d frames, %d pixels in from "
        'the border: largest difference %d counts, pixels that differ %d of %d (%.2g)'
        % (n_frames, pad, worst, differ, total, differ / max(total, 1)))
    return worst, differ / max(total, 1)


# ------------------------------------------------------------------------------------------ extracting ----
def mask_matrices(stat, Ly, Lx, allow_overlap):
    """suite2p's cell masks (lam over the pixels no other ROI shares, normalized) and neuropil masks (a plain mean),
    as two sparse matrices ROIs x pixels."""
    rc, cc, vc, rn, cn, vn = [], [], [], [], [], []
    for n, s in enumerate(stat):
        keep = np.ones(len(s['ypix']), bool) if allow_overlap else ~np.asarray(s['overlap'], bool)
        pix = np.ravel_multi_index((s['ypix'], s['xpix']), (Ly, Lx))[keep]
        lam = np.asarray(s['lam'], np.float32)[keep]
        if lam.size:
            lam = lam / lam.sum()
        rc.append(np.full(pix.size, n)); cc.append(pix); vc.append(lam)
        npx = np.asarray(s['neuropil_mask']).ravel()
        rn.append(np.full(npx.size, n)); cn.append(npx); vn.append(np.full(npx.size, 1.0 / max(npx.size, 1), np.float32))
    shape = (len(stat), Ly * Lx)
    cat = np.concatenate
    return (sparse.csr_matrix((cat(vc), (cat(rc), cat(cc))), shape=shape, dtype=np.float32),
            sparse.csr_matrix((cat(vn), (cat(rn), cat(cn))), shape=shape, dtype=np.float32))


def extract(plane, movie_plane, batch=250, say=print):
    """F and Fneu of the ROIs of the extraction in ``plane`` (stat.npy), read from ``movie_plane``/data.bin with
    suite2p's mask rules, and saved there as F.npy and Fneu.npy. With ``movie_plane`` = ``plane`` (and its data.bin
    kept) this gives back suite2p's own F.npy and Fneu.npy, which is the check of the reader. Returns (F, Fneu)."""
    ops = np.load(os.path.join(plane, 'ops.npy'), allow_pickle=True).item()
    Ly, Lx = int(ops['Ly']), int(ops['Lx'])
    stat = np.load(os.path.join(plane, 'stat.npy'), allow_pickle=True)
    Mc, Mn = mask_matrices(stat, Ly, Lx, bool(ops.get('allow_overlap', False)))
    movie = np.memmap(os.path.join(movie_plane, 'data.bin'), dtype=np.int16, mode='r').reshape(-1, Ly, Lx)
    T = movie.shape[0]
    F = np.zeros((Mc.shape[0], T), np.float32)
    Fneu = np.zeros((Mc.shape[0], T), np.float32)
    t0 = time.time()
    for k in range(0, T, batch):
        X = np.asarray(movie[k:k + batch], np.float32).reshape(-1, Mc.shape[1]).T
        F[:, k:k + batch] = Mc @ X
        Fneu[:, k:k + batch] = Mn @ X
        if (k // batch) % 10 == 0:
            say('   extracted %d of %d frames, %.0f s' % (min(k + batch, T), T, time.time() - t0))
    if os.path.abspath(movie_plane) != os.path.abspath(plane):
        np.save(os.path.join(movie_plane, 'F.npy'), F)
        np.save(os.path.join(movie_plane, 'Fneu.npy'), Fneu)
        say('wrote F.npy and Fneu.npy (%d ROIs x %d frames) in %s' % (*F.shape, movie_plane))
    else:
        for name, mine in (('F', F), ('Fneu', Fneu)):
            stored = np.load(os.path.join(plane, name + '.npy'), mmap_mode='r')[:, :T]
            d = np.abs(mine - stored)
            say("CHECK extract: %s read here against suite2p's %s.npy, %d ROIs x %d frames: largest difference %.3g "
                'counts, median %.3g' % (name, name, *mine.shape, d.max(), np.median(d)))
    return F, Fneu


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='step', required=True)

    def source(p):
        p.add_argument('--plane', required=True, help='folder of the plane-registered extraction (holds ops.npy)')
        p.add_argument('--movie', default=None, help='the stitched, UNREGISTERED movie (.h5): strips that only touch')
        p.add_argument('--key', default='data', help='dataset of the movie [default: data]')
        p.add_argument('--session', default=None, help='session slug (or a unique prefix), or a session folder')
        p.add_argument('--record', default=None, help="the movie's *_stitch.json")
        p.add_argument('--frames', type=int, default=0, help='only the first N frames [default: all]')

    e = sub.add_parser('estimate', help='the offsets of every strip (needs suite2p 0.14)')
    source(e)
    e.add_argument('--out', required=True, help='the offsets file to write (.npz)')
    e.add_argument('--edges', type=int, nargs='+', default=None,
                   help='with --movie: first column of every strip, then the last + 1 [default: from --record]')
    e.add_argument('--batch', type=int, default=500)
    e.add_argument('--maxregshift', type=float, default=None,
                   help="largest rigid shift searched, as a fraction of the SMALLER image side [default: the plane "
                        "registration's, suite2p 0.1, which is 15 columns for a strip of 146 and 71 for a plane of "
                        "707: see the caveat at the top]")
    e.add_argument('--only', default=None, help='without --movie: .npy of frame numbers, estimate these frames only')
    e.add_argument('--whole-plane', action='store_true',
                   help='with --movie: register the plane as one region, which must give back the offsets in ops.npy')

    a = sub.add_parser('apply', help='apply the offsets, stitch, and write the per-strip registered movie')
    source(a)
    a.add_argument('--offsets', default=None, help='the offsets file of estimate')
    a.add_argument('--out', default=None, help='folder to write (data.bin, ops.npy and a copy of the ROIs)')
    a.add_argument('--batch', type=int, default=50)
    a.add_argument('--range', type=int, nargs=2, default=None, help='only frames a to b (several runs fill one file)')
    a.add_argument('--check', default=None,
                   help="offsets of estimate --whole-plane: apply the plane's own offsets and compare with suite2p's "
                        "registered movie (needs --movie and the plane extraction's data.bin)")

    x = sub.add_parser('extract', help="read F and Fneu of the plane extraction's ROIs from a registered movie")
    x.add_argument('--plane', required=True, help='folder of the plane-registered extraction (ROIs and ops)')
    x.add_argument('--movie-plane', required=True, help='folder whose data.bin is read (the output of apply)')
    x.add_argument('--batch', type=int, default=250)

    o = ap.parse_args()
    if o.step == 'extract':
        extract(o.plane, o.movie_plane, o.batch)
        return
    session = None
    if o.session:
        session = o.session if os.path.isdir(o.session) else paths.session(o.session)
    if o.step == 'estimate':
        only = np.load(o.only).astype(int) if o.only else None
        estimate(o.plane, o.out, o.movie, o.key, o.edges, session, o.record, o.frames, o.batch, o.whole_plane,
                 o.maxregshift, only)
    else:
        if o.check:
            check_apply(o.plane, o.check, o.movie, o.key)
        if o.offsets:
            if not o.out:
                ap.error('apply --offsets needs --out')
            apply(o.plane, o.offsets, o.out, o.movie, o.key, session, o.record, o.frames, o.batch, o.range)


if __name__ == '__main__':
    main()
