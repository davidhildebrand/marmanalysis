#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Flat-field of the MEAN IMAGE of a registered --undistort movie, for pictures of the field of view.

FOR PICTURES ONLY. Nothing here reads or changes a movie, a mask, or a trace, and no extraction uses it.

WHY A PICTURE NEEDS IT. The edge of every 2pRAM scan strip is dim in three ways:
  the RAMP      the start of every sweep is dim on ONE line parity, over about 14 raw pixels (30 um), down to about
                0.64 of full brightness. mroi_geometry.edge_gain measures it as the ratio of the two line parities.
  the FALL-OFF  the outermost raw pixels are dim on BOTH parities, which that ratio cannot see
                (Curly20231103d162355tUTC: three raw pixels, 5 um, at about 0.3, 0.55, and 0.87 of full brightness).
                Measured here against the level of the brighter parity just inside (edge_brightness).
  the BAND      where neighboring strips leave a gap, the canvas columns between them are not empty: they hold copies
                of the outermost raw pixel of the nearer strip, at about a third of full brightness.
With ramp mode 'select' all three stay in the movie wherever strips do not overlap, on purpose: no value of the
functional data is rescaled. In a picture they show as stripes of alternate lines along every strip edge and as a dark
band at every seam.

WHAT IS DIVIDED OUT. Not the scan's brightness map itself. That map is fixed in the scan, and registration moves
every frame before the mean is taken, so in the mean image of the registered movie it is a blend of the map over all
the shifts registration applied (suite2p 0.14.4: rigid.shift_frame rolls by (-dy, -dx), nonrigid.map_coordinates
samples at the pixel plus the upsampled block shift, bilinearly). Per registration block this module takes the
distribution of the total shift over all frames, averages the map over it, and blends the blocks to pixels the way
suite2p upsamples its block shifts. Three kinds:
  'ramp'  only the ramp
  'full'  the ramp and the fall-off, inside the strips. The band stays.
  'band'  (default) 'full', and the columns between the strips as well: the picture has no dark band.
The result is CHECKED on the image itself (the ``checks`` of flat_field_mean_image): the striping of alternate lines at
the ramp columns before and after, against its value in the strip interior, and the level of the band.

WHAT THE PICTURE THEN SHOWS, AND WHAT TO SAY IN ITS LEGEND.
  - It is the recorded mean image divided by the measured brightness of the scan. Say so ("display only").
  - With 'band' the columns between two strips look like tissue. They are NOT: they are the outermost raw pixel of
    the nearer strip, stretched over the gap. The picture is continuous across tissue that was never imaged. Mark
    the seams, or say that strips leave a gap of that size. The gap is not a setting: it is MEASURED for each
    recording when the movie is stitched (reshape --seam auto) and read here from the movie's *_stitch.json
    (``seam_overlaps_um`` in the result, printed by the command line; about 5 um per seam in
    Curly20231103d162355tUTC). For strips that leave a gap that measurement is ONE value for all seams of the
    recording, good to a micron or two (mroi_geometry.pooled_falloff), so quote it as "about".
  - The outermost 5 um of every strip are multiplied by up to 1 / ``floor`` (about 3 where the scan kept a third of
    its brightness), and their noise with them: the edge of a strip is grainier than its interior.
  - It applies to the mean image of the registered movie this extraction made. Another image (a single frame, a
    maximum projection, the mean of another registration) needs its own divisor.

WHY IT IS NOT USED FOR DETECTION (tested on Curly20231103d162355tUTC, 3 um pixels, 2026-12-30;
mROI_undistort_stitch_study.md, "Test with traces"). Not because it was shown to do harm: because it was shown to
gain nothing. Cellpose on the 'band' image finds 862 more ROIs (14,379 against 13,517), and they carry no measurable
signal: tuned ROIs 99 against 98, and of the 846 ROIs gained within 33 um of a strip edge 1 is tuned where 8 are
expected at the rate of their neighbors. What it changes besides: masks next to a seam grow into the band (378
against 306 um2 within 8 um of a seam center), so their outline and area cover tissue no strip imaged, while their
traces are a little dimmer (8%) and a little LESS noisy (12%) and no less reliable; about 5% of the ROIs are
exchanged for others far from any strip edge, where the image is unchanged, because the detection normalizes over
the whole image, so ROI identities do not carry over from an as-recorded extraction. ROIs that both detections hold
give the same trace (r 0.99). A detection option would also need the driver to stop between registration and
detection. Dividing a MOVIE by this map is a different thing and is not offered: it would weight the dimmest,
noisiest pixels of every ROI at a strip edge up.

LIMITS. Built for recordings whose strips do not overlap and sit on the same rows (strips that touch or leave a gap),
stitched with ramp 'select' or 'none'. Where strips overlap, 'select' has already taken the full-brightness copy, and
there is no band. Other recordings raise NotImplementedError.

Usage (session = slug or folder of the raw recording; plane = the extraction's plane0 folder):
    python flat_field.py --session Curly20231103d162355tUTC --plane <extraction>/plane0 [--kind band]
Writes <output>/flat_field/<slug>_<extraction>_flat-<kind>_<UTC>.npz (both images, the divisor, the checks) and two
PNGs on one gray scale, as recorded and flat-fielded.
"""
import argparse
import os
from datetime import datetime, timezone

import numpy as np

import mroi_geometry as mg
import paths
import sessionio

STAMP = datetime.now(timezone.utc).strftime('%Y%m%dd%H%M%StUTC')
KINDS = ('ramp', 'full', 'band')
RAW_FRAMES = 1200   # raw frames, sampled over the recording, for the two brightness profiles
RAMP_PIXELS = 18    # the ramp is taken from the parity ratio over this many raw pixels from each edge (38 um at 3 um
#                     pixels). Further in the ratio is 1 within its noise, and min(1, ratio) would turn that noise into stripes.
FALLOFF_PIXELS = 3  # outermost raw pixels that are dim on both parities
PLATEAU = (3, 9)    # raw pixels from the edge whose brighter parity sets the level for the fall-off
FLOOR = 0.15        # smallest brightness an image is divided by ('full' and 'band'): the boost never exceeds 1 / FLOOR


def edge_brightness(mean_strips, dark, ramp_pixels=RAMP_PIXELS, falloff_pixels=FALLOFF_PIXELS, plateau=PLATEAU):
    """Brightness of each raw pixel of a strip by line parity, relative to full, from the mean of raw strips
    (n_strips, rows, n_px): (ramp only (2, n_px), ramp and fall-off (2, n_px), the fall-off alone (n_px,))."""
    gain = np.array(mg.edge_gain(mean_strips, dark), float)
    n = gain.shape[1]
    gain[:, ramp_pixels:n - ramp_pixels] = 1.0
    light = np.asarray(mean_strips, float) - dark
    top = np.maximum(light[:, 0::2].mean((0, 1)), light[:, 1::2].mean((0, 1)))
    common = np.ones(n)
    k = np.arange(falloff_pixels)
    common[k] = np.minimum(1.0, top[k] / top[plateau[0]:plateau[1]].mean())
    common[n - 1 - k] = np.minimum(1.0, top[n - 1 - k] / top[n - plateau[1]:n - plateau[0]].mean())
    return gain, gain * common[None, :], common


def scan_brightness_on_canvas(stitch, n_px, width, gain):
    """A raw brightness profile (2, n_px) on the canvas of the movie that ``stitch`` (its *_stitch.json) describes, by
    line parity: (2, n_canvas), and where a strip imaged the column at all, (2, n_canvas) bool. For strips that do
    not overlap, so that every canvas pixel has one strip."""
    plan = mg.stitch_plan(n_px, float(stitch['fill_fraction_temporal']), width, np.asarray(stitch['overlaps_um'], float),
                          float(stitch['pixel_um']), stitch.get('overlap_mode', 'crossfade'), None,
                          float(stitch['line_offset_px']), gain, float(stitch['dark']), 'none')
    left = np.asarray(mg.ramp_left_in(plan, 2), float)
    cover = np.stack([sum(c[q] for c in plan['cover']) for q in (0, 1)]) > 1e-9
    return left, cover


def column_edge_distance(n_columns, pixel, width, overlaps):
    """Per canvas column: the distance (um) of its center from the nearer edge of the strip it lies in (NaN between
    two strips), and whether that edge is an inner one (a seam) and not an edge of the field of view."""
    left = np.concatenate([[0.0], np.cumsum(width - np.asarray(overlaps, float))])
    x = (np.arange(n_columns) + 0.5) * pixel
    distance, inner = np.full(x.size, np.nan), np.zeros(x.size, bool)
    for i in range(len(left)):
        to_left, to_right = x - left[i], left[i] + width - x
        nearer = np.minimum(to_left, to_right)
        take = (to_left >= 0) & (to_right >= 0) & (~np.isfinite(distance) | (nearer > distance))
        distance[take] = nearer[take]
        inner[take] = np.where(to_left < to_right, i > 0, i < len(left) - 1)[take]
    return distance, inner


def registration_shifts(ops):
    """Total shift of every frame in every registration block, (frames, blocks) along y and along x, and the block
    centers along y and x. One block for a rigid registration. The block layout is suite2p 0.14.4's
    (nonrigid.make_blocks; ops.npy does not keep it): block size capped at the image, 1.5 L / block size blocks,
    starts evenly spaced and cut to whole pixels."""
    yoff, xoff = np.asarray(ops['yoff'], float)[:, None], np.asarray(ops['xoff'], float)[:, None]
    ly, lx = int(ops['Ly']), int(ops['Lx'])
    if not ops.get('nonrigid', True) or np.ndim(ops.get('yoff1')) != 2:
        return yoff, xoff, (np.array([0.5 * ly]), np.array([0.5 * lx]))
    centres = []
    for length, size in zip((ly, lx), ops['block_size']):
        size, n = (length, 1) if size >= length else (int(size), int(np.ceil(1.5 * length / size)))
        centres.append(np.linspace(0, length - size, n).astype(int) + 0.5 * size)
    sy, sx = yoff + np.asarray(ops['yoff1'], float), xoff + np.asarray(ops['xoff1'], float)
    if len(centres[0]) * len(centres[1]) != sy.shape[1]:
        raise ValueError('expected %d registration blocks, the offsets have %d: not the block layout of suite2p 0.14.4'
                         % (len(centres[0]) * len(centres[1]), sy.shape[1]))
    return sy, sx, tuple(centres)


def shift_distribution(sy, sx, max_dx):
    """Per registration block, the share of frames (bilinear weights included) by (line parity flipped or not,
    whole-pixel x shift): (blocks, 2, 2 * max_dx + 2). Index k of the last axis is the x shift k - max_dx."""
    ky, kx = np.floor(sy).astype(int), np.floor(sx).astype(int)
    fy, fx = sy - ky, sx - kx
    block = np.broadcast_to(np.arange(sy.shape[1]), sy.shape)
    h = np.zeros((sy.shape[1], 2, 2 * max_dx + 2))
    for parity, wy in ((ky % 2, 1.0 - fy), ((ky + 1) % 2, fy)):
        for dx, wx in ((kx, 1.0 - fx), (kx + 1, fx)):
            np.add.at(h, (block, parity, np.clip(dx + max_dx, 0, 2 * max_dx + 1)), wy * wx)
    return h / sy.shape[0]


def brightness_per_block(brightness, cover, h, max_dx, sign):
    """The canvas brightness (2, columns) averaged over each block's shifts, (blocks, 2, columns), as (light
    collected, share of frames read from a column a strip imaged). ``sign``: +1 if a registered pixel reads the raw
    column c + dx."""
    n = brightness.shape[1]
    cover = cover.astype(float)
    light = brightness * cover
    num, den = np.zeros((h.shape[0], 2, n)), np.zeros((h.shape[0], 2, n))
    cols = np.arange(n)
    for k in range(h.shape[2]):
        src = cols + sign * (k - max_dx)
        ok = (src >= 0) & (src < n)
        ls, cs = np.zeros((2, n)), np.zeros((2, n))
        ls[:, ok], cs[:, ok] = light[:, src[ok]], cover[:, src[ok]]
        for flip in (0, 1):
            w = h[:, flip, k][:, None, None]
            num += w * (ls[::-1] if flip else ls)[None]
            den += w * (cs[::-1] if flip else cs)[None]
    return num, den


def blocks_to_pixels(per_block, centres, shape):
    """(blocks, 2, Lx) -> (Ly, Lx), blended between block centers as suite2p upsamples its block shifts."""
    yb, xb = centres
    ny, nx = len(yb), len(xb)
    ly, lx = shape
    iy = np.interp(np.arange(ly), yb, np.arange(ny))
    ix = np.interp(np.arange(lx), xb, np.arange(nx))
    e = per_block.reshape(ny, nx, 2, lx)
    cols = np.arange(lx)
    j0 = np.clip(np.floor(ix).astype(int), 0, max(nx - 2, 0))
    j1 = np.minimum(j0 + 1, nx - 1)
    fx = (ix - j0)[:, None, None]
    a = (e[:, j0, :, cols] * (1 - fx) + e[:, j1, :, cols] * fx).transpose(1, 2, 0)        # (ny, 2, lx)
    i0 = np.clip(np.floor(iy).astype(int), 0, max(ny - 2, 0))
    i1 = np.minimum(i0 + 1, ny - 1)
    fy = (iy - i0)[:, None]
    parity = np.arange(ly) % 2
    return a[i0, parity] * (1 - fy) + a[i1, parity] * fy


def divisor(kind, light, share, inside, centres, shape, floor=FLOOR):
    """What the registered mean image is divided by, (Ly, Lx), from brightness_per_block's two results. 'ramp': the
    brightness of the light collected (frames read from a column no strip imaged are left out). 'full': for a column
    inside a strip, the light collected as a share of ALL frames, never below ``floor``; other columns are not
    touched. 'band': the same for every column, the ones between two strips included."""
    if kind == 'ramp':
        per_block = np.where(share > 0.5, light / np.maximum(share, 1e-9), 1.0)
    elif kind == 'band':
        per_block = np.maximum(light, floor)
    elif kind == 'full':
        per_block = np.where(inside[None, None, :], np.maximum(light, floor), 1.0)
    else:
        raise ValueError('kind must be one of %s, not %r' % (', '.join(KINDS), kind))
    return blocks_to_pixels(per_block, centres, shape)


# AN IMAGE OUTPUT ONLY, NOT A DETECTION OPTION (DH's decision, 2026-12-31). The image returned below is for figures.
# It is deliberately not offered to suite2p / Cellpose as the image to detect ROIs on, and process_with_suite2p.py has
# no option for it. Why, from the test on Curly20231103d162355tUTC (3 um pixels, 2026-12-30, traces extracted from
# one registered movie for a detection on the recorded image and one on the 'band' image):
#   - It gains nothing measurable. Cellpose finds 862 more ROIs on the flat-fielded image (14,379 against 13,517),
#     nearly all at the strip edges, and they carry no signal: tuned ROIs 99 against 98 (selectivity ANOVA at
#     p < 0.001), and 1 of the 846 ROIs gained within 33 um of a strip edge is tuned where 8 would be at the rate of
#     their neighbors. As recorded, TUNED ROIs per mm2 are not lower near the seams. Only untuned ROIs are.
#   - It was NOT shown to harm a trace: masks next to a seam come out a little dimmer (8%), a little less noisy
#     (12%), and no less reliable. So this is "no gain", not "damage".
#   - It does change things nobody asked for: masks next to a seam grow into the band between the strips, tissue
#     that no strip imaged (378 against 306 um2 within 8 um of a seam center), and about 5% of the ROIs far from any
#     strip edge are exchanged for others, because the detection normalizes over the whole image. ROI identities
#     would not carry over from an as-recorded extraction.
#   - It would cost a driver that stops between registration and detection, since the divisor needs the
#     registration shifts.
# One session, one pixel size, weak tuning: if a recording with dim strip edges and strong tuning there turns up,
# the test is worth repeating (scratch chain: tmp/run_band_traces_test.py) before changing this.
def flat_field_mean_image(session, plane, kind='band', raw_frames=RAW_FRAMES, floor=FLOOR, mean_strips=None):
    """The mean image of a registered --undistort movie with the dimming of the strip edges divided out, FOR A
    PICTURE (see the module docstring for what it shows and why no data goes through it).

    ``session``: folder of the raw recording (the brightness profiles are measured on raw strips). ``plane``: the
    extraction's plane0 folder (ops.npy: the mean image and the registration shifts); the movie's *_stitch.json is
    looked for in the folder that holds the extraction. ``kind``: 'ramp', 'full', or 'band'. ``mean_strips``: the
    mean of raw strips (n_strips, rows, n_px) if the caller has it, else ``raw_frames`` frames are read.

    Returns a dict: ``image`` (float32, Ly by Lx), ``recorded`` (the mean image as suite2p saved it), ``divisor``,
    ``kind``, ``dark``, ``x_shift_sign`` (how the registration's x shift was read, +1 or -1: both are tried and the
    one that leaves less striping is kept, so that the result does not rest on a sign convention), and ``checks``:
      striping_before, striping_after   RMS of log(dim lines / other lines) over the columns the ramp dims
      striping_interior                 the same over columns more than 60 um from a strip edge (what "none" looks like)
      band_before, band_after           mean light of the columns between two strips relative to 15 to 30 um inside
                                        a strip (NaN if the strips leave no column between them)
      changed_share, largest_boost      share of pixels changed by more than 0.5%, and the largest factor
      falloff_left, falloff_right       the fall-off measured on the outermost raw pixels, edge pixel first"""
    if kind not in KINDS:
        raise ValueError('kind must be one of %s, not %r' % (', '.join(KINDS), kind))
    plane = os.path.abspath(plane)
    ops = np.load(os.path.join(plane, 'ops.npy'), allow_pickle=True).item()
    stitch = mg.stitch_record(os.path.dirname(os.path.dirname(plane)), ops)
    if stitch is None:
        raise ValueError('no *_stitch.json for the movie of %s: the flat-field is built for --undistort movies' % plane)
    overlaps = np.asarray(stitch['overlaps_um'], float)
    row_shift = np.asarray(stitch.get('row_shift_px', [0.0]), float)
    if (overlaps > 1e-9).any() or np.abs(row_shift).max() > 1e-6:
        raise NotImplementedError('built for strips that do not overlap and sit on the same rows; this movie has '
                                  'overlaps of %s um and row shifts of %s px' % (np.round(overlaps, 2), np.round(row_shift, 2)))
    if stitch.get('ramp', 'select') not in ('select', 'none'):
        raise NotImplementedError("built for movies stitched with ramp 'select' or 'none', which keep the dim samples; "
                                  'this one was stitched with %r' % stitch.get('ramp'))
    s = mg.scan_settings(session)
    n_px, width = int(s['strip_px'][0]), float(s['strip_um'][0])
    dark = float(stitch['dark'])
    if mean_strips is None:
        mean_strips = mg.read_strips(session, raw_frames).mean(0)
    ly, lx = int(ops['Ly']), int(ops['Lx'])
    gain_ramp, gain_full, common = edge_brightness(mean_strips, dark)
    maps = {'ramp': scan_brightness_on_canvas(stitch, n_px, width, gain_ramp),
            'full': scan_brightness_on_canvas(stitch, n_px, width, gain_full)}
    if maps['ramp'][0].shape[1] != lx or mean_strips.shape[-2] != ly:
        raise ValueError('the stitch record gives a plane of %d columns by %d rows, the extraction has %d by %d'
                         % (maps['ramp'][0].shape[1], mean_strips.shape[-2], lx, ly))
    # suite2p's own line shift: with do_bidiphase it moved the ODD lines of every frame by ops['bidiphase'] pixels
    # before registering (registration/bidiphase.py shift), and the scan's brightness moved along.
    b = int(ops.get('bidiphase', 0) or 0)
    if b:
        for name in maps:
            for arr in maps[name]:
                if b > 0:
                    arr[1, b:] = arr[1, :-b].copy()
                else:
                    arr[1, :b] = arr[1, -b:].copy()
    cover = maps['ramp'][1]
    d_edge, inner = column_edge_distance(lx, float(stitch['pixel_um']), width, overlaps)
    inside = np.isfinite(d_edge) & cover.all(axis=0)
    sy, sx, centres = registration_shifts(ops)
    max_dx = int(np.ceil(np.abs(sx).max())) + 2
    h = shift_distribution(sy, sx, max_dx)

    recorded = np.asarray(ops['meanImg'], float)
    rows = np.arange(int(ops['yrange'][0]), int(ops['yrange'][1]))
    ramp2 = maps['ramp'][0]
    dim_even = ramp2[0] <= ramp2[1]                                    # which parity the ramp dims, per column
    ramp_cols = inside & (ramp2.min(axis=0) < 0.98)
    far = inside & (d_edge > 60.0)
    between = ~np.isfinite(d_edge)
    between[:int(ops['xrange'][0]) + 2] = False
    between[int(ops['xrange'][1]) - 2:] = False
    reference = inside & inner & (d_edge >= 15.0) & (d_edge < 30.0)

    def by_parity(image):
        light = np.asarray(image, float)[rows] - dark
        return light[rows % 2 == 0].mean(axis=0), light[rows % 2 == 1].mean(axis=0)

    def striping(image, columns):
        even, odd = by_parity(image)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(dim_even, even / odd, odd / even)
            return float(np.sqrt(np.nanmean(np.log(ratio[columns]) ** 2))) if columns.any() else float('nan')

    def band_level(image):
        if not between.any() or not reference.any():
            return float('nan')
        even, odd = by_parity(image)
        light = 0.5 * (even + odd)
        return float(np.median(light[between]) / np.median(light[reference]))

    def corrected(which, sign):
        name = 'ramp' if which == 'ramp' else 'full'
        light, share = brightness_per_block(maps[name][0], cover, h, max_dx, sign)
        by = divisor(which, light, share, inside, centres, (ly, lx), floor)
        return dark + (recorded - dark) / by, by

    scores = {sign: striping(corrected('full', sign)[0], ramp_cols) for sign in (1, -1)}
    sign = 1 if not scores[-1] < scores[1] else -1
    image, by = corrected(kind, sign)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = (image - dark) / np.where(np.abs(recorded - dark) > 1e-6, recorded - dark, 1.0)
    k = np.arange(FALLOFF_PIXELS)
    checks = {'striping_before': striping(recorded, ramp_cols), 'striping_after': striping(image, ramp_cols),
              'striping_interior': striping(recorded, far), 'band_before': band_level(recorded),
              'band_after': band_level(image), 'changed_share': float((np.abs(ratio - 1.0) > 0.005).mean()),
              'largest_boost': float(np.nanmax(ratio)), 'falloff_left': common[k].copy(),
              'falloff_right': common[len(common) - 1 - k].copy(), 'n_ramp_columns': int(ramp_cols.sum()),
              'n_band_columns': int(between.sum()), 'striping_by_sign': scores}
    return {'image': image.astype(np.float32), 'recorded': recorded.astype(np.float32), 'divisor': by.astype(np.float32),
            'kind': kind, 'dark': dark, 'x_shift_sign': sign, 'checks': checks, 'seam_overlaps_um': overlaps,
            'seam_method': stitch.get('seam_method', stitch.get('seam'))}


def print_checks(result):
    c = result['checks']
    print("flat-field '%s' of the mean image (x shift of the registration read as %+d)" % (result['kind'], result['x_shift_sign']))
    gaps = -np.asarray(result['seam_overlaps_um'], float)
    print('   space between neighboring strips as measured when the movie was stitched (seam method %s), um per seam: %s'
          % (result['seam_method'], ' '.join('%.2f' % g for g in gaps)))
    print('   fall-off measured on the outermost raw pixels, edge pixel first (share of full brightness): left edge %s, '
          'right edge %s' % (np.round(c['falloff_left'], 3), np.round(c['falloff_right'], 3)))
    print('   striping of alternate lines at the %d columns the ramp dims (RMS of log(dim lines / other lines)): %.4f as '
          'recorded, %.4f flat-fielded | the same more than 60 um from a strip edge: %.4f'
          % (c['n_ramp_columns'], c['striping_before'], c['striping_after'], c['striping_interior']))
    print('   mean light of the %d columns between two strips, relative to 15 to 30 um inside a strip: %.2f as recorded, '
          '%.2f flat-fielded' % (c['n_band_columns'], c['band_before'], c['band_after']))
    print('   pixels changed by more than 0.5%%: %.1f%% of the image | largest boost: %.2fx'
          % (100.0 * c['changed_share'], c['largest_boost']))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--session', required=True, help='session slug (or a unique prefix of one), or the session folder '
                                                     'that holds the raw recording')
    ap.add_argument('--plane', required=True, help="the extraction's plane0 folder (holds ops.npy)")
    ap.add_argument('--kind', default='band', choices=KINDS,
                    help="'ramp' = the start-of-sweep ramp only; 'full' = and the fall-off at the strip edges; 'band' = "
                         "and the dark band between strips [default: band]")
    ap.add_argument('--frames', type=int, default=RAW_FRAMES, help='raw frames read for the brightness profiles')
    a = ap.parse_args()
    session = a.session if os.path.isdir(a.session) else paths.session(a.session)
    result = flat_field_mean_image(session, a.plane, a.kind, a.frames)
    print_checks(result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    extraction = os.path.basename(os.path.dirname(os.path.abspath(a.plane)))
    base = paths.output('flat_field', '%s_%s_flat-%s_%s' % (sessionio.session_slug(session), extraction, a.kind, STAMP))
    os.makedirs(os.path.dirname(base), exist_ok=True)
    np.savez_compressed(base + '.npz', image=result['image'], recorded=result['recorded'], divisor=result['divisor'],
                        kind=result['kind'], dark=result['dark'], x_shift_sign=result['x_shift_sign'],
                        seam_overlaps_um=result['seam_overlaps_um'], seam_method=str(result['seam_method']),
                        **{'check_' + key: value for key, value in result['checks'].items() if key != 'striping_by_sign'})
    low, high = np.percentile(result['image'], [1.0, 99.7])              # ONE gray scale for both pictures
    for name, image in (('recorded', result['recorded']), ('flat', result['image'])):
        plt.imsave('%s_%s.png' % (base, name), image, cmap='gray', vmin=low, vmax=high)
    print('wrote %s.npz, %s_recorded.png, and %s_flat.png (one gray scale, %.0f to %.0f counts)' % (base, base, base, low, high))


if __name__ == '__main__':
    main()
