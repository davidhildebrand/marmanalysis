#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Geometry of ScanImage mROI strips from a resonant scanner: where does each raw pixel sit in space?
(Roadmap cross-cutting backlog item 4; DH 2026-11-17, starting from his res_scanner_sine_playground.m.)

The 2pRAM strips are saved with ``hScan2D.uniformSampling = True``: along the resonant (fast, x) axis the pixels are
evenly spaced in TIME. The mirror moves sinusoidally, so the pixels are NOT evenly spaced in space. With N pixels over
the temporal fill fraction f of a half period, pixel k (centre) sits at mirror phase

    phi_k = (pi/2) * f * u_k,    u_k = (2k + 1 - N) / N   in (-1, 1)

and at position  x_k = (w/2) * sin(phi_k) / sin(a),  a = (pi/2) * f,  w = strip width  (sin(a) is the spatial fill
fraction ScanImage reports). The local pixel size is  (w/N) * (a / sin a) * cos(phi_k): largest at the strip centre,
where the mirror is fastest, smallest at the edges. For f = 0.718 that is 1.25x the nominal pixel at the centre and
0.54x at the edges, a 2.3-fold change across every strip, and positions deviate from the evenly-spaced assumption by up
to 9.4% of the half width (20 um in a 438 um strip).

This module (1) states that model, (2) MEASURES the local pixel size from the data with no model, using the tissue's
own texture along the slow axis as a ruler, (3) undistorts strips by resampling each line onto an evenly spaced grid
(the fast-scan centre is upsampled by interpolation, the slow-scan edges are averaged), and (4) measures how adjacent
strips really sit relative to each other (overlap and vertical offset) from the columns they share.

(5) STITCHES the strips: each raw strip goes onto one evenly spaced canvas in a single interpolation (sinusoid undone,
odd/even lines aligned, seam position and row offset applied to a fraction of a pixel), and where two strips overlap
the two copies are combined as chosen: 'crossfade', 'split', 'average', 'left' or 'right'. The blending modes warn (or
raise) when the two copies do not agree, which means the seam position is wrong.

(6) MEASURES THE ADDITIVE LEVEL of every frame from the beam-blanked flyback rows between the strips: the detector
offset plus the light of the stimulus display (measure_flyback_level, --flyback-level). Nothing here subtracts it; the
opt-in subtraction lives in sessionio (load_additive_level, ``additive_level='light'`` or ``'full'``).

Run:  .venv/bin/python marmanalysis/mroi_geometry.py --session Curly20231103d162355tUTC [--frames 300]
      .venv/bin/python marmanalysis/mroi_geometry.py --session Cadbury20221016d --stitch --overlap-mode crossfade
      .venv/bin/python marmanalysis/mroi_geometry.py --session Cadbury20221016d --flyback-level
Writes output/mroi_geometry_<slug>_<UTC>.png or output/mroi_stitch_<slug>_mode-<mode>_seam-<seam>_<UTC>.png and prints
the measurements.
"""
import argparse
import functools
import glob
import os
import re
import sys
import warnings
from datetime import datetime, timezone
from warnings import warn

import numpy as np
from scipy import ndimage, sparse
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
import sessionio

STAMP = datetime.now(timezone.utc).strftime('%Y%m%dd%H%M%StUTC')


# ----------------------------------------------------------------------------------------------------- the model ----
def pixel_phase(n_px, fill_fraction_temporal, edges=False):
    """Mirror phase (rad) at each pixel centre, or at the n_px + 1 pixel edges, for uniform sampling in time."""
    u = (2.0 * np.arange(n_px + 1) - n_px) / n_px if edges else (2.0 * np.arange(n_px) + 1 - n_px) / n_px
    return 0.5 * np.pi * fill_fraction_temporal * u


def pixel_positions(n_px, fill_fraction_temporal, width=2.0, edges=False):
    """Position of each pixel centre (or edge) across a strip of ``width``, origin at the strip centre.
    ``fill_fraction_temporal = 0`` gives evenly spaced pixels (no sinusoid)."""
    if fill_fraction_temporal <= 0:
        phase = pixel_phase(n_px, 1.0, edges)
        return 0.5 * width * phase / (0.5 * np.pi)
    a = 0.5 * np.pi * fill_fraction_temporal
    return 0.5 * width * np.sin(pixel_phase(n_px, fill_fraction_temporal, edges)) / np.sin(a)


def pixel_sizes(n_px, fill_fraction_temporal, width=2.0):
    """Extent in space of each pixel: the distance between its two edges."""
    return np.diff(pixel_positions(n_px, fill_fraction_temporal, width, edges=True))


def fill_fraction_from_pixel_count(n_px, sample_rate, scanner_frequency, pixel_bin_factor=1):
    """The temporal fill fraction that a line of ``n_px`` pixels implies, with no header value for it: (low, high).

    With uniform sampling ScanImage takes one pixel per ``pixel_bin_factor`` samples for as long as the fill fraction
    of a sweep lasts, and a sweep (one line) lasts half a period of the resonant mirror. So the number of pixels in a
    line is the whole number of sample groups that fit: n_px = floor(fill fraction x line time x sample rate / bin),
    and the fill fraction lies between n_px and n_px + 1 over the number of sample groups in one line time.
    Checked 2026-12-29 against the header value of two recordings: 0.7210 to 0.7260 for the 146 pixels of
    Cadbury20221016d152643tUTC (header 0.722) and 0.7161 to 0.7210 for the 145 pixels of Curly20231103d162355tUTC
    (header 0.718), both at 4.8709 MHz and 12,027.4 Hz, which is 202.49 samples per line.
    A check of the header at ANY pixel size (the texture ruler, measure_fill_fraction, fails at 3 um pixels), and a
    way to get the fill fraction where a metadata file does not hold it."""
    per_line = float(sample_rate) / (2.0 * float(scanner_frequency)) / float(pixel_bin_factor)
    return n_px / per_line, (n_px + 1) / per_line


def resampling_matrix(n_px, fill_fraction_temporal, n_out=None, oversample=8, shift=0.0):
    """Sparse (n_out, n_px) matrix R that undistorts a line: ``line_out = R @ line_raw``. The raw line is linearly
    interpolated at ``oversample`` evenly spaced points per output pixel and those are averaged, so the fast-scan
    centre is upsampled smoothly and the finely sampled edges are averaged rather than thrown away. Rows sum to 1
    (intensity is preserved). ``n_out`` defaults to n_px: same pixel count, now evenly spaced.
    ``shift`` (raw pixels) reads the line that far to the right: the odd/even line correction, which is a constant
    shift in raw (time) pixels and therefore has to be applied here, before the positions are mapped to space."""
    n_out = n_px if n_out is None else int(n_out)
    centres = pixel_positions(n_px, fill_fraction_temporal)                      # in [-1, 1], increasing
    fine = (np.arange(n_out * oversample) + 0.5) / (n_out * oversample) * 2.0 - 1.0
    k = np.interp(fine, centres, np.arange(n_px)) + shift                        # fractional raw pixel index
    k0 = np.clip(np.floor(k).astype(int), 0, n_px - 2)
    w1 = np.clip(k - k0, 0.0, 1.0)
    rows = np.repeat(np.arange(n_out), oversample)
    R = sparse.coo_matrix((np.concatenate([1 - w1, w1]) / oversample,
                           (np.concatenate([rows, rows]), np.concatenate([k0, k0 + 1]))), shape=(n_out, n_px))
    return R.tocsr()


def undistort(strips, fill_fraction_temporal, n_out=None, line_offset=0.0):
    """Resample the last (x) axis of ``strips`` (..., rows, columns) onto evenly spaced pixels.
    ``line_offset`` (raw pixels, from bidirectional_offset) is how far the content of odd lines sits to the right of
    the even lines; each parity is read half that far towards the other, so the two meet in the middle."""
    strips = np.asarray(strips, np.float32)
    out = np.empty(strips.shape[:-1] + (strips.shape[-1] if n_out is None else int(n_out),), np.float32)
    for parity, shift in ((0, -0.5 * line_offset), (1, 0.5 * line_offset)):
        R = resampling_matrix(strips.shape[-1], fill_fraction_temporal, n_out, shift=shift)
        part = strips[..., parity::2, :]
        out[..., parity::2, :] = np.asarray((R @ part.reshape(-1, part.shape[-1]).T).T).reshape(part.shape[:-1] + (R.shape[0],))
    return out


# ---------------------------------------------------------------------------------------------------- the data ----
def header_fields(tif, names=('uniformSampling', 'bidirectional', 'linePhase', 'sampleRate', 'pixelBinFactor')):
    """A few ``SI.hScan2D`` values straight from the raw file's header text. Much faster on a long recording than
    metadata.get_metadata, which also walks every frame."""
    from ScanImageTiffReader import ScanImageTiffReader
    with ScanImageTiffReader(tif) as reader:
        text = reader.metadata()
    out = {}
    for name in names:
        m = re.search(r'^SI\.hScan2D\.%s\s*=\s*(.+?)\s*$' % name, text, re.M)
        value = m.group(1) if m else None
        if value in ('true', 'false'):
            value = value == 'true'
        elif value is not None:
            try:
                value = float(value)
            except ValueError:
                pass
        out[name] = value
    return out


FILL_FRACTION_ASSUMED = 0.718       # every recording from 2023-05 to 2024-11 whose metadata holds a value has this one


@functools.lru_cache(maxsize=64)
def raw_header_scan(session):
    """What the raw file's own header says about the line scan, or None when the session folder holds no raw file
    (or it cannot be read here): fillFractionTemporal, sampleRate, scannerFrequency, pixelBinFactor,
    uniformSampling. Read once per session and process."""
    try:
        return header_fields(raw_file(session), names=('fillFractionTemporal', 'sampleRate', 'scannerFrequency',
                                                       'pixelBinFactor', 'uniformSampling'))
    except (FileNotFoundError, ImportError):
        return None


def resolve_fill_fraction(session, md=None, n_px=None):
    """The temporal fill fraction of a recording and where the number came from: (value, source).

    DH, 2026-12-29: read it from the raw file whenever possible, keep the other approaches as backups, and warn when
    a backup is used. In this order, first hit wins:
      1. 'raw file header'   the recording's own header, when the raw file is in the session folder. If the session
                             metadata holds a different value, that is warned about and the header wins.
      2. 'metadata'          the session metadata, which is a copy of the header's value made when the metadata was
                             written (metadata.py), for sessions whose raw file is not here. No warning: same number.
      3. 'pixel count ...'   BACKUP, with a warning. No value anywhere, but the number of pixels in a line pins it to
                             within one pixel (fill_fraction_from_pixel_count): the middle of that range. Needs the
                             sample rate and the scanner frequency (metadata or header).
      4. 'assumed'           BACKUP, with a warning. FILL_FRACTION_ASSUMED, the value of every recording from 2023-05
                             to 2024-11 that has one.
    A fifth approach needs raw frames and is not automatic: measure_fill_fraction reads the fill fraction off the
    tissue's texture (``--fill_fraction measure`` on the reshape script). It is a check of the header at fine pixels
    and reads low at 3 um pixels, and wherever raw frames exist the header exists too.
    ``n_px``: pixels per line, for the pixel count (default: the strip width in the metadata)."""
    md = sessionio.load_metadata(session) if md is None else md
    slug = sessionio.session_slug(session)
    header = raw_header_scan(session) or {}
    in_md, in_header = md.get('fill_fraction_temporal'), header.get('fillFractionTemporal')
    if isinstance(in_header, float):
        if in_md is not None and abs(float(in_md) - in_header) > 1e-6:
            warn('%s: the raw file header says a temporal fill fraction of %.4f, the session metadata %.4f: using the '
                 'header' % (slug, in_header, float(in_md)))
        return float(in_header), 'raw file header'
    if in_md is not None:
        return float(in_md), 'metadata'
    rate = md.get('sample_rate') or header.get('sampleRate')
    freq = md.get('resonant_scanner_frequency') or header.get('scannerFrequency')
    bin_factor = md.get('pixel_bin_factor') or header.get('pixelBinFactor') or 1
    if n_px is None and md.get('strip') is not None:
        n_px = int(np.asarray(md['strip']['size_px'])[0])
    if n_px and rate and freq:
        low, high = fill_fraction_from_pixel_count(n_px, rate, freq, bin_factor)
        warn('%s: no temporal fill fraction in the raw file header or the session metadata: using %.4f, the middle of '
             'the range that the %d pixels of a line imply (%.4f to %.4f)' % (slug, 0.5 * (low + high), n_px, low, high))
        return 0.5 * (low + high), 'pixel count of a line (%.4f to %.4f)' % (low, high)
    warn('%s: no temporal fill fraction in the raw file header or the session metadata, and no sample rate to work it '
         'out from the pixel count: using %.3f, the value of every recording from 2023-05 to 2024-11 that has one'
         % (slug, FILL_FRACTION_ASSUMED))
    return FILL_FRACTION_ASSUMED, 'assumed'


@functools.lru_cache(maxsize=8)
def scan_settings(session):
    """The scan parameters that fix the strip geometry. The temporal fill fraction comes from resolve_fill_fraction
    (the raw file's header first, see there; ``fill_fraction_source`` says which). Scanner frequency and strip layout
    come from the session metadata (metadata.extract_useful_metadata); fields that older metadata files do not hold
    are read from the raw file header. Cached per session."""
    md = sessionio.load_metadata(session)
    f_t, f_source = resolve_fill_fraction(session, md)
    f_s = md.get('fill_fraction_spatial')
    out = {'fill_fraction_temporal': float(f_t), 'fill_fraction_source': f_source,
           'fill_fraction_spatial': float(np.sin(0.5 * np.pi * f_t)) if f_s is None else float(f_s),
           'resonant_scanner_frequency': float(md['resonant_scanner_frequency']),
           'objective_resolution': float(md['objective_resolution']), 'n_strips': int(md['n_strips']),
           'strip_px': np.asarray(md['strip']['size_px'], int), 'strip_um': np.asarray(md['strip']['size_um'], float),
           'resolution_umpx': np.asarray(md['fov']['resolution_umpx'], float),
           'centres_deg': np.array([r['center_deg'][0] for r in md['mrois']['lrsort']], float),
           'size_deg': np.asarray(md['mrois']['lrsort'][0]['size_deg'], float),
           'rows': [tuple(int(v) for v in r['acqstrip_ys_px']) for r in md['mrois']['lrsort']]}
    extra = ('uniform_sampling', 'bidirectional', 'line_phase', 'sample_rate', 'pixel_bin_factor')
    if all(k in md for k in extra):
        out.update({k: md[k] for k in extra})
    else:
        h = header_fields(raw_file(session))
        out.update(uniform_sampling=h['uniformSampling'], bidirectional=h['bidirectional'], line_phase=h['linePhase'],
                   sample_rate=h['sampleRate'], pixel_bin_factor=h['pixelBinFactor'])
    return out


def raw_file(session):
    hits = sorted(f for f in glob.glob(os.path.join(session, '*_00001.tif')) if '_preprocd' not in f)
    if not hits:
        raise FileNotFoundError('no raw ScanImage file (*_00001.tif) in %s' % session)
    return hits[0]


def read_strips(session, n_frames=300, chunk=4, seed=0):
    """A random sample of RAW frames split into strips: float32 (n, n_strips, h, w), strips ordered left to right.
    Frames are read in short runs spread over the whole recording. Nothing is registered or filtered."""
    from ScanImageTiffReader import ScanImageTiffReader
    rows = scan_settings(session)['rows']
    with ScanImageTiffReader(raw_file(session)) as reader:
        total = reader.shape()[0]
        n_runs = min(max(1, n_frames // chunk), max(1, total - chunk))        # a short recording has fewer to offer
        starts = np.sort(np.random.default_rng(seed).choice(total - chunk, n_runs, replace=False))
        frames = np.concatenate([reader.data(beg=int(s), end=int(s) + chunk) for s in starts]).astype(np.float32)
    return np.stack([frames[:, y0:y1] for y0, y1 in rows], axis=1)


# ---------------------------------------------------------------------------- measuring the pixel size, no model ----
def highpass(strips, sigma=10.0):
    """Remove structure coarser than ``sigma`` pixels from every frame (cell-scale texture is kept). ``strips`` is
    (..., n_strips, rows, columns). The strips are laid side by side before filtering, so that a strip edge is not a
    filter boundary: the neighbouring strip continues the tissue there (give or take the few-um seam overlap)."""
    s, h, w = strips.shape[-3:]
    out = np.empty(strips.shape, np.float32)
    for idx in np.ndindex(strips.shape[:-3]):
        wide = np.concatenate(list(strips[idx]), axis=1)                        # (rows, n_strips * columns)
        wide = wide - ndimage.gaussian_filter(wide, sigma)
        out[idx] = np.stack(np.split(wide, s, axis=1))
    return out


def texture_pixel_size(z, yres, lags=(4, 5, 6, 8), dmax=24):
    """Local pixel size along x from texture, with no geometric model.

    ``z`` (n, h, w): high-passed frames of ONE strip. Tissue texture is isotropic on average and the slow (y) axis has
    a known, constant pixel size ``yres``. For each column c and lag L, the covariance between columns c and c + L is
    compared with the same columns' covariance along y: the y-lag d* that gives the same value says how far apart in
    space the two columns are, so the local x pixel size is ``yres * d* / L`` (assigned to c + L/2).
    Only covariances at non-zero lags are used, so uncorrelated pixel noise does not enter, and only EVEN y-lags, so a
    bidirectional scan-phase offset between odd and even lines does not enter either.
    Returns (len(lags), w), NaN where the comparison is not defined."""
    n, h, w = z.shape
    ds = np.arange(2, dmax + 1, 2)
    cy = np.stack([np.einsum('fhc,fhc->c', z[:, :-d], z[:, d:]) / (n * (h - d)) for d in ds])       # (n_d, w)
    cy0 = np.where(cy[0] > 0, cy[0], np.nan)
    ry = cy / cy0                                                    # relative to the lag-2 covariance
    est = np.full((len(lags), w), np.nan)
    for i, lag in enumerate(lags):
        cx = np.einsum('fhc,fhc->c', z[:, :, :-lag], z[:, :, lag:]) / (n * h)
        rx = cx / np.sqrt(cy0[:-lag] * cy0[lag:])
        ref = 0.5 * (ry[:, :-lag] + ry[:, lag:])
        for c in range(w - lag):
            f = ref[:, c]
            if not np.all(np.isfinite(f)) or not np.isfinite(rx[c]):
                continue
            rising = np.nonzero(np.diff(f) >= 0)[0]
            stop = rising[0] + 1 if rising.size else len(f)
            if stop < 3 or not (f[stop - 1] < rx[c] <= f[0]):
                continue                                             # outside the monotone range of the reference
            d_star = float(PchipInterpolator(f[:stop][::-1], ds[:stop][::-1])(rx[c]))
            est[i, int(round(c + lag / 2.0))] = yres * d_star / lag
    return est


def pixel_size_profile(strips, yres, sigma=10.0, lags=(4, 5, 6, 8), dmax=24):
    """Median local x pixel size at each within-strip column, pooled over lags and strips: (w,), plus per-strip (s, w)."""
    z = highpass(strips, sigma)
    per_strip = np.array([np.nanmedian(texture_pixel_size(z[:, s], yres, lags, dmax), axis=0)
                          for s in range(strips.shape[1])])
    return np.nanmedian(per_strip, axis=0), per_strip


def binned(profile, n_bins=15, margin=0.06):
    """Median of a per-column profile in ``n_bins`` bins over the strip interior (``margin`` of the width is left out
    at each edge, where the beam is still being unblanked and the estimate is unreliable). Returns (centres, values)."""
    w = len(profile)
    edges = np.linspace(margin * w, (1 - margin) * w, n_bins + 1)
    k = np.arange(w)
    centres = 0.5 * (edges[:-1] + edges[1:])
    values = np.array([np.nanmedian(profile[(k >= lo) & (k < hi)]) for lo, hi in zip(edges[:-1], edges[1:])])
    return centres, values


def flatness(profile, margin=0.06):
    """How uneven a pixel-size profile is: the centre third relative to the two outer sixths, leaving out ``margin``
    of the width at each edge (1 = flat)."""
    w = len(profile)
    k = np.arange(w)
    centre = np.nanmedian(profile[np.abs(k - (w - 1) / 2) < w / 6])
    edge = np.nanmedian(profile[(np.abs(k - (w - 1) / 2) > w / 3) & (k >= margin * w) & (k < (1 - margin) * w)])
    return float(centre / edge)


def fit_fill_fraction(profile, n_px, grid=None):
    """The fill fraction whose sinusoid profile shape best matches a measured pixel-size profile (free overall scale,
    because blur and texture anisotropy bias the ruler's absolute value). Returns (best, grid, residuals)."""
    grid = np.linspace(0.0, 0.95, 96) if grid is None else np.asarray(grid)
    centres, values = binned(profile)                                 # robust: interior, binned medians
    ok = np.isfinite(values)
    res = []
    for f in grid:
        model = np.interp(centres, np.arange(n_px), pixel_sizes(n_px, f))[ok]
        scale = np.sum(values[ok] * model) / np.sum(model ** 2)
        res.append(np.sqrt(np.mean((values[ok] - scale * model) ** 2)) / np.mean(values[ok]))
    res = np.array(res)
    return float(grid[np.argmin(res)]), grid, res


# ------------------------------------------------------------------------------------------- odd / even lines ----
def bidirectional_offset(image, max_shift=4):
    """Shift along x (pixels) between odd and even lines of one strip image, by cross-correlation with a parabolic
    sub-pixel peak. Uniform sampling makes a scan-phase error a CONSTANT pixel shift across the line."""
    img = image - ndimage.gaussian_filter(image, 10)
    n = (img.shape[0] // 2) * 2
    even, odd = img[0:n:2], img[1:n:2]
    ref = 0.5 * (even[:-1] + even[1:])                                # even lines interpolated to the odd rows
    odd = odd[:-1]
    shifts = np.arange(-max_shift, max_shift + 1)
    cc = []
    for s in shifts:
        a = ref[:, max_shift:-max_shift]
        b = odd[:, max_shift + s:odd.shape[1] - max_shift + s]
        cc.append(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))
    cc = np.array(cc)
    i = int(np.argmax(cc))
    if 0 < i < len(cc) - 1:
        denom = cc[i - 1] - 2 * cc[i] + cc[i + 1]
        return float(shifts[i] + (0.5 * (cc[i - 1] - cc[i + 1]) / denom if denom else 0.0))
    return float(shifts[i])


def strip_line_offset(mean_strips, margin=0.2):
    """The odd/even line offset of a recording in raw pixels, from the mean of its raw strips (n_strips, rows, n_px):
    the median over the strips of bidirectional_offset on the MIDDLE of each strip, without ``margin`` of its width
    at either edge. This is the offset the stitch removes.

    Why not whole strips (what plan_session did until 2026-12-30): the edges of a strip can read several pixels,
    because the start of every sweep is dim on one line parity and the outermost pixels are dim on both, and that
    pulls the whole-strip value away from the offset of the tissue. Cadbury20221016d152643tUTC: -0.15 px in each of
    the middle three fifths of every strip, -2 to -4 px in the outer fifths, -0.57 over whole strips. Undistorting
    with -0.57 left -0.56 px between odd and even lines inside the strips, worse than no correction (+0.17), and
    undistorting with -0.15 left -0.02. Curly20231103d162355tUTC reads 0.43 in every fifth, so nothing changes
    there."""
    mean_strips = np.asarray(mean_strips)
    n_px = mean_strips.shape[-1]
    a, b = int(round(margin * n_px)), int(round((1.0 - margin) * n_px))
    return float(np.median([bidirectional_offset(m[:, a:b]) for m in mean_strips]))


# --------------------------------------------------------------------------------------------------- the seams ----
def suite2p_line_shift(frames, column_blocks=None, reach=10, chunk=20):
    """The whole-pixel shift between odd and even lines that suite2p would estimate from ``frames`` (n, rows,
    columns), measured the way suite2p does (registration/bidiphase.py compute, 0.14.4, ported line for line): the
    phase correlation along x between every odd line and the even line above it, averaged over the lines and the
    frames, and the lag of its largest value within ``reach`` pixels. With ``ops['do_bidiphase']`` suite2p moves the
    ODD lines of every frame by this many pixels before it registers them.

    ``column_blocks``: None measures over whole lines, as suite2p does. A list of (first, last + 1) column ranges
    measures inside each range on its own and averages the correlation curves: with the middle of every scan strip
    (strip_interior_blocks) the estimate no longer sees the strip edges, where the start of every sweep is dim on
    one line parity and so shifts the bright part of a strip between odd and even lines without any offset in the
    tissue (found 2026-12-30: suite2p estimated 1 px for the Curly20231103d162355tUTC `select` movie at 1.5 um,
    whose lines the stitch had aligned to 0.02 px).

    ``frames`` may also be an iterable of arrays (m, rows, columns), read one after another, so that a caller never
    holds more than one of them (the correlation is an average over frames, so the pieces add up exactly). An array
    is itself taken ``chunk`` frames at a time.

    Returns a dict: ``shift`` (int, suite2p's value), ``curve`` (the correlation at the lags -reach..reach in the
    order suite2p searches them, so that shift = -(argmax - reach)), ``subpixel`` (the same peak refined with a
    parabola: how close the whole-pixel decision was), and ``n_frames``."""
    if hasattr(frames, 'shape'):
        pieces = (frames[s:s + chunk] for s in range(0, len(frames), chunk))
    else:
        pieces = iter(frames)
    total, weight, n_frames = np.zeros(2 * reach + 1), 0.0, 0
    for piece in pieces:
        piece = np.asarray(piece)
        blocks = [(0, piece.shape[2])] if column_blocks is None else [(int(a), int(b)) for a, b in column_blocks]
        for a, b in blocks:
            part = np.asarray(piece[:, :, a:b], np.float32)
            lx = part.shape[2]
            if lx < 2 * reach + 2:
                continue
            d1 = np.fft.fft(part[:, 1::2, :], axis=2)
            d1 /= np.abs(d1) + 1e-5
            d2 = np.conj(np.fft.fft(part[:, ::2, :], axis=2))
            d2 /= np.abs(d2) + 1e-5
            d2 = d2[:, :d1.shape[1], :]
            cc = np.fft.fftshift(np.real(np.fft.ifft(d1 * d2, axis=2)).mean(axis=1).mean(axis=0))
            total += cc[-reach + lx // 2:reach + 1 + lx // 2] * len(part)
            weight += len(part)
        n_frames += len(piece)
    if not weight:
        raise ValueError('no frames, or no column block wide enough for a search of %d pixels' % reach)
    curve = total / weight
    shift, subpixel = _line_shift_peak(curve, reach)
    return {'shift': shift, 'curve': curve, 'subpixel': subpixel, 'n_frames': n_frames}


def _line_shift_peak(curve, reach):
    """suite2p's whole-pixel shift from its correlation curve, and the same peak refined with a parabola."""
    k = int(np.argmax(curve))
    fine = float(k)
    if 0 < k < len(curve) - 1:
        denom = curve[k - 1] - 2 * curve[k] + curve[k + 1]
        fine += 0.5 * (curve[k - 1] - curve[k + 1]) / denom if denom else 0.0
    return -(k - reach), -(fine - reach)


def measure_line_shift(frames, n_strips, reach=10, margin=0.2):
    """Everything line_shift_plan goes by, in ONE pass over ``frames`` (an array (n, rows, columns) or an iterable of
    such arrays, read one after another): a dict with
      whole_lines    suite2p_line_shift over whole lines: what suite2p itself will estimate
      inside_strips  suite2p_line_shift in the middle of each of the ``n_strips`` strips (strip_interior_blocks)
      needed_px      the line offset inside the strips to a FRACTION of a pixel, in suite2p's sign (how far the odd
                     lines would have to move): minus the median over the strips of bidirectional_offset on the mean
                     of the frames, the estimator the stitch aligns the lines with. NaN if no strip is wide enough.
    Why the third number: the ``subpixel`` peak of suite2p's phase correlation says how close the whole-pixel
    decision was, but it UNDER-READS a fraction (measured 2026-12-30 on the classic movies: -0.29 px where the stitch
    measures 0.43 on Curly20231103d162355tUTC, +0.11 px where it measures 0.57 on Cadbury20221016d152643tUTC), so it
    cannot say how much offset a whole-pixel shift leaves in the movie."""
    pieces = (frames[s:s + 20] for s in range(0, len(frames), 20)) if hasattr(frames, 'shape') else iter(frames)
    whole, inside, image, interior, n = 0.0, 0.0, None, None, 0
    for piece in pieces:
        piece = np.asarray(piece)
        if interior is None:
            interior = strip_interior_blocks(piece.shape[2], n_strips, margin)
        whole = whole + suite2p_line_shift(piece, reach=reach)['curve'] * len(piece)
        inside = inside + suite2p_line_shift(piece, column_blocks=interior, reach=reach)['curve'] * len(piece)
        total = piece.sum(axis=0, dtype=np.float64)
        image = total if image is None else image + total
        n += len(piece)
    if not n:
        raise ValueError('no frames')
    out = {}
    for key, curve in (('whole_lines', whole / n), ('inside_strips', inside / n)):
        shift, subpixel = _line_shift_peak(curve, reach)
        out[key] = {'shift': shift, 'curve': curve, 'subpixel': subpixel, 'n_frames': n}
    offsets = [bidirectional_offset(image[:, a:b] / n) for a, b in interior if b - a >= 24]
    out['needed_px'] = -float(np.median(offsets)) if offsets else float('nan')
    return out


def strip_interior_blocks(n_columns, n_strips, margin=0.2):
    """Column ranges (first, last + 1) of the middle of every scan strip in a plane of ``n_columns`` columns made
    of ``n_strips`` strips side by side: each strip without ``margin`` of its width at either edge. The strips are
    taken as equally wide (cut columns and gaps of a few um are small against the margin)."""
    pitch = n_columns / float(n_strips)
    return [(int(round((i + margin) * pitch)), int(round((i + 1 - margin) * pitch))) for i in range(n_strips)]


def line_shift_plan(mode, whole_lines=None, inside_strips=None, lines_aligned_by_stitch=False, needed_px=None):
    """Whether suite2p is to apply its own line shift (``ops['do_bidiphase']``), and what to say about it: the
    decision behind ``process_with_suite2p.py --bidiphase``, kept here so that it can be tested without a movie.

    ``mode``: 'on' = suite2p estimates and applies its shift, as in every extraction made before 2026-12-30. 'off' =
    never. 'auto' = decided by the MEASUREMENT, the same way for a classic and an --undistort movie: ON exactly
    when a whole-pixel offset shows inside the strips (DH, 2026-12-30: a classic movie that needs the correction
    and a stitched one whose lines the stitch failed to align must both be caught, and the user told).

    ``whole_lines`` and ``inside_strips``: the two results of suite2p_line_shift on the frames suite2p would take,
    over whole lines (what suite2p itself will estimate) and in the middle of every strip (strip_interior_blocks).
    ``needed_px``: the offset inside the strips to a fraction of a pixel (all three from measure_line_shift).
    The middle of the strips decides because a scan-phase error moves the odd lines by the same number of pixels
    everywhere along the line, so a real offset shows there too, while the dim start of every sweep at the strip
    edges gives suite2p an offset that is not in the tissue (1 px found on Curly20231103d162355tUTC, 1 to 4 px on
    synthetic strips). WHICH number inside the strips decides: ``needed_px`` rounded to the nearest whole pixel,
    and suite2p's own estimate there only when ``needed_px`` is missing. suite2p's estimate reads a small offset LOW
    in narrow blocks (the ends of a block are the same on odd and even lines and correlate at 0 px): on a smooth
    synthetic image it gave 0 for a true 1 px and 1 for a true 2 px, and on the classic movie of
    Cadbury20221016d152643tUTC its peak sits at +0.11 px where the stitch measures 0.57. Deciding by it would let a
    classic movie that needs the shift go uncorrected, which is the case this option is here to catch.
    All None = the movie could not be measured: 'auto' then falls back to the kind of movie, off if the stitch
    aligned its lines (``lines_aligned_by_stitch``) and on otherwise.

    suite2p moves whole pixels only, and by ITS estimate over whole lines: turning it on cannot impose the value
    found inside the strips. Where the two differ, the warning says which one suite2p will apply. A quarter of a
    pixel or more that stays in the movie after suite2p's shift is said too: for a classic movie that is the normal
    case (nothing but the --undistort reshape removes a fraction), for a stitched movie it is warned about, because
    the stitch should have removed it.

    Returns a dict: ``do_bidiphase`` (bool), ``applied`` (px suite2p is expected to move the odd lines by, None if
    not measured), ``notes`` (lines to print), and ``warnings`` (lines to warn with)."""
    if mode not in ('auto', 'on', 'off'):
        raise ValueError("mode must be 'auto', 'on', or 'off', not %r" % (mode,))
    notes, warnings_ = [], []
    if whole_lines is None or inside_strips is None:
        on = (not lines_aligned_by_stitch) if mode == 'auto' else (mode == 'on')
        if mode == 'auto':
            notes.append('The line shift of this movie was not measured, so --bidiphase auto goes by the kind of movie: '
                         '{}.'.format('OFF, the stitch aligned its lines' if lines_aligned_by_stitch else
                                      'ON, nothing else corrects the line offset of a classic movie'))
        return {'do_bidiphase': on, 'applied': None, 'notes': notes, 'warnings': warnings_}

    whole, inside = int(whole_lines['shift']), int(inside_strips['shift'])
    fraction = float(needed_px) if needed_px is not None and np.isfinite(needed_px) else None
    need = inside if fraction is None else int(np.round(fraction))   # whole pixels the odd lines should move by
    shown = '{:+d} px'.format(inside) if fraction is None else '{:+.2f} px'.format(fraction)
    on = (need != 0) if mode == 'auto' else (mode == 'on')
    applied = whole if on else 0
    notes.append('Line shift measured as suite2p does, on {} frames: {:+d} px over whole lines (peak at {:+.2f} px), '
                 '{:+d} px inside the strips (peak at {:+.2f} px).'.format(
                     whole_lines['n_frames'], whole, whole_lines['subpixel'], inside, inside_strips['subpixel'])
                 .replace('+0 px', '0 px'))
    if fraction is not None:
        notes.append('Line offset inside the strips to a fraction of a pixel, from the mean of the same frames: the odd '
                     'lines would have to move by {:+.2f} px (nearest whole pixel: {}). This is the number --bidiphase '
                     'auto goes by.'.format(fraction, '{:+d}'.format(need) if need else '0'))
    if need != 0:
        if lines_aligned_by_stitch:
            warnings_.append('a line offset of {} shows INSIDE the strips of this --undistort movie: the stitch did not '
                             'align its lines. Check the movie before trusting this extraction.'.format(shown))
        if not on:
            warnings_.append('a line offset of {} shows inside the strips and stays in the movie (--bidiphase '
                             'off).'.format(shown))
        else:
            start = ("a line offset of {} shows inside the strips: suite2p's own line shift is turned ON "
                     "(--bidiphase auto). ".format(shown) if mode == 'auto' else
                     'a line offset of {} shows inside the strips. '.format(shown))
            if whole == need:
                warnings_.append(start + 'suite2p will move the odd lines of every frame by {:+d} px.'.format(whole))
            elif whole == 0:
                warnings_.append(start + 'But suite2p estimates over whole lines, finds 0 px there, and will move '
                                 'nothing: the offset stays in the movie.')
            else:
                warnings_.append(start + 'But suite2p estimates over whole lines and will move the odd lines of every '
                                 'frame by {:+d} px, not {:+d} px. Check the movie.'.format(whole, need))
    elif whole != 0:
        if on:
            warnings_.append('suite2p will move the odd lines of every frame by {:+d} px although no whole-pixel offset '
                             'shows inside the strips (--bidiphase on). The estimate comes from the strip edges, or from '
                             'an offset near half a pixel.'.format(whole))
        else:
            notes.append("suite2p's own line shift is OFF although suite2p alone would have moved the odd lines of every "
                         'frame by {:+d} px: no whole-pixel offset shows inside the strips, so that estimate comes from '
                         'the strip edges, or from an offset near half a pixel. --bidiphase on lets suite2p apply it, as '
                         'before 2026-12-30.'.format(whole))
    if fraction is not None and abs(fraction - applied) >= 0.25:
        if lines_aligned_by_stitch:
            warnings_.append('about {:+.2f} px of line offset stays in this --undistort movie, whose lines the stitch '
                             'should have aligned. Check the movie.'.format(fraction - applied))
        else:
            notes.append('About {:+.2f} px of line offset stays in the movie: suite2p moves whole pixels only. '
                         'reshape_mrois_to_planes.py --undistort aligns the lines to a fraction of a pixel.'
                         .format(fraction - applied))
    return {'do_bidiphase': on, 'applied': applied, 'notes': notes, 'warnings': warnings_}


def seam_fit(left, right, fill_fraction_temporal, width, margin=28, max_dy=4, min_corr=0.3, n_parts=4):
    """Where does the right strip sit relative to the left one? ``left`` and ``right`` are high-passed mean images of
    two adjacent RAW strips.

    Every left-edge column is correlated (along y) with every right-edge column. A pair of columns that image the same
    tissue are each other's best match, and both columns' positions are known from the pixel model, so every such
    MUTUAL best match gives one estimate of the spacing between the two strip centres. The answer is their median.
    One-sided best matches are not used: a column beyond the overlap has no partner and simply picks the other strip's
    edge column, which would bias the estimate. Returns overlap (= width - spacing, same units as ``width``), the
    scatter of the matches in nominal pixels (``misfit``; lower = the pixel model describes the seam better), how many
    matches there were, the overlap from ``n_parts`` row blocks, and the vertical offset (whole and sub-pixel)."""
    n_px = left.shape[1]
    pos = pixel_positions(n_px, fill_fraction_temporal, width)
    xl, xr = pos[n_px - margin:], pos[:margin]

    def matrix(rows, dy):
        a = left[rows, n_px - margin:]
        b = right[rows, :margin]
        a = a[max_dy + dy:a.shape[0] - max_dy + dy]
        b = b[max_dy:b.shape[0] - max_dy]
        za, zb = (a - a.mean(0)) / a.std(0), (b - b.mean(0)) / b.std(0)
        return za.T @ zb / za.shape[0]

    def fit(m):
        best_b, best_a = m.argmax(1), m.argmax(0)
        floor = max(min_corr, 0.6 * m.max())
        est = []
        for a in range(margin):
            b = int(best_b[a])
            if best_a[b] != a or m[a, b] < floor:
                continue
            frac = 0.0
            if 0 < b < margin - 1:
                denom = m[a, b - 1] - 2 * m[a, b] + m[a, b + 1]
                frac = float(np.clip(0.5 * (m[a, b - 1] - m[a, b + 1]) / denom, -0.5, 0.5)) if denom else 0.0
            est.append(xl[a] - np.interp(b + frac, np.arange(margin), xr))
        if len(est) < 2:
            return np.nan, np.nan, len(est)
        est = np.array(est)
        spacing = float(np.median(est))
        return spacing, float(1.4826 * np.median(np.abs(est - spacing))), len(est)

    everything = slice(None)
    dys = np.arange(-max_dy, max_dy + 1)
    peaks = np.array([matrix(everything, int(dy)).max() for dy in dys])
    j = int(np.argmax(peaks))
    dy = int(dys[j])
    dy_sub = float(dy)
    if 0 < j < len(dys) - 1:                                          # parabola through the peak and its neighbours
        denom = peaks[j - 1] - 2 * peaks[j] + peaks[j + 1]
        dy_sub = float(dy + (0.5 * (peaks[j - 1] - peaks[j + 1]) / denom if denom else 0.0))
    m = matrix(everything, dy)
    spacing, scatter, n_pairs = fit(m)
    h = left.shape[0]
    parts = [fit(matrix(slice(i * h // n_parts, (i + 1) * h // n_parts), dy))[0] for i in range(n_parts)]
    return {'overlap': float(width - spacing), 'overlap_parts': [float(width - s) for s in parts], 'dy': dy,
            'dy_subpixel': dy_sub, 'misfit': float(scatter / (width / n_px)), 'n_pairs': int(n_pairs),
            'peak': float(m.max()), 'matrix': m, 'spacing': float(spacing)}


# ------------------------------------------------------------------------------------- start-of-sweep ramp ----
def edge_gain(mean_strips, dark=0.0, floor=0.05):
    """Relative brightness of each raw pixel for even and odd lines: (2, n_px), 1 = full brightness.

    Every sweep of the resonant mirror STARTS with the beam still turning on, so the first ten or so pixels of a line
    are dim. Even lines start at one strip edge and odd lines at the other, so each edge has one dim parity and one
    good one. The two parities see the same tissue column, so their ratio isolates the ramp exactly: the dimmer parity
    gets ratio < 1 and the brighter one gets 1. Pooled over strips and rows; ``dark`` is the detector offset."""
    m = np.asarray(mean_strips, float) - dark
    even, odd = m[:, 0::2].mean((0, 1)), m[:, 1::2].mean((0, 1))
    with np.errstate(divide='ignore', invalid='ignore'):
        g = np.stack([np.minimum(1.0, even / odd), np.minimum(1.0, odd / even)])
    return np.clip(np.nan_to_num(g, nan=1.0), floor, 1.0)


def gaps_between(rows, margin=4):
    """Row ranges of the flyback lines between strips, where the beam is blanked: [(first, last + 1), ...].
    ``rows`` are the strips' (first, last + 1) rows in the raw frame, in any order; ``margin`` rows next to each
    strip are left out."""
    rows = sorted((int(a), int(b)) for a, b in rows)
    return [(rows[i][1] + margin, rows[i + 1][0] - margin) for i in range(len(rows) - 1)
            if rows[i + 1][0] - rows[i][1] > 2 * margin + 2]


def flyback_gaps(session, margin=4):
    """Row ranges of the flyback lines between a session's strips (see gaps_between)."""
    return gaps_between(scan_settings(session)['rows'], margin)


def additive_level(frames, gaps, statistic='mean'):
    """The level a pixel reads with no fluorescence, per frame: ``statistic`` of the flyback rows of raw frames
    (n, H, W). Use the MEAN. It is the detector baseline plus any light that does not come from the beam (ambient
    light, the stimulus monitor). That light arrives as photon events on the high side of the distribution, so it
    lifts the mean of the flyback rows and of every tissue pixel alike. The median moves much less and is neither the
    level nor the baseline: in Cadbury20221016d152643tUTC the mean sits about 25 counts above the median for as long
    as the stimulus program runs, and the median itself about 5 counts above the baseline (see histogram_peak)."""
    if not gaps:
        return np.zeros(len(frames))
    fly = np.concatenate([frames[:, g0:g1].reshape(len(frames), -1) for g0, g1 in gaps], axis=1)
    return np.median(fly, axis=1) if statistic == 'median' else fly.mean(axis=1)


def dark_level(session, n_frames=300, seed=0, statistic='mean', chunk=4):
    """The additive level under the tissue, averaged over frames spread through the recording (the same frames
    read_strips samples by default): the mean of the flyback rows. See additive_level for why not the median."""
    from ScanImageTiffReader import ScanImageTiffReader
    gaps = flyback_gaps(session)
    if not gaps:
        return 0.0
    with ScanImageTiffReader(raw_file(session)) as reader:
        total = reader.shape()[0]
        n_runs = min(max(1, n_frames // chunk), max(1, total - chunk))
        starts = np.sort(np.random.default_rng(seed).choice(total - chunk, n_runs, replace=False))
        levels = [additive_level(reader.data(beg=int(b_), end=int(b_) + chunk).astype(np.float32), gaps, statistic)
                  for b_ in starts]
    return float(np.mean(np.concatenate(levels)))


def histogram_peak(samples, half_width=8, smooth=5):
    """Where the histogram of whole-number ``samples`` peaks, to a fraction of a count: the value a detector sample
    takes when NO photon arrives (the baseline of the detector and digitizer). Photons only add a tail on the high
    side, so the peak stays put while the mean rises and the median creeps up with it: in
    Cadbury20221016d152643tUTC the flyback rows read mean 0, median -25, peak -30 with the stimulus display on and
    mean -30, median -31, peak -32 after it switched off. A parabola is fitted to the log counts around the highest
    (lightly smoothed) bin."""
    v = np.rint(np.asarray(samples).ravel()).astype(np.int64)
    v0 = int(v.min())
    h = np.bincount(v - v0)
    k = int(np.argmax(np.convolve(h, np.ones(smooth) / smooth, 'same')))
    a, b = max(k - half_width, 0), min(k + half_width + 1, h.size)
    if b - a < 3:
        return float(k + v0)
    x = np.arange(a, b, dtype=float)
    p = np.polyfit(x - k, np.log(np.maximum(h[a:b], 0.5)), 2)
    if p[0] >= 0 or abs(p[1] / (2 * p[0])) > half_width:               # no clear maximum: keep the highest bin
        return float(k + v0)
    return float(k + v0 - p[1] / (2 * p[0]))


def flyback_level_of_frames(frames, gaps, chunk=500):
    """The additive level of EVERY frame of ``frames`` (n, H, W; any array or view, read in runs of ``chunk`` frames),
    from its flyback rows: a dict of three float32 arrays (n,).
      mean      the level to subtract: everything a pixel reads that is not fluorescence
      baseline  the histogram peak (histogram_peak): the detector and digitizer baseline, which wanders by a few counts
      median    kept for reference. It is NOT the baseline: it rides up with the light
    ``mean - baseline`` is the light that does not come from the beam, i.e. the stimulus display."""
    n = len(frames)
    out = {k: np.zeros(n, np.float32) for k in ('mean', 'median', 'baseline')}
    if not gaps:
        return out
    for f0 in range(0, n, chunk):
        block = frames[f0:f0 + chunk]
        fly = np.concatenate([block[:, g0:g1].reshape(len(block), -1) for g0, g1 in gaps], axis=1)   # copies these rows only
        out['mean'][f0:f0 + chunk] = fly.mean(axis=1)
        out['median'][f0:f0 + chunk] = np.median(fly, axis=1)
        out['baseline'][f0:f0 + chunk] = [histogram_peak(row) for row in fly]
    return out


def measure_flyback_level(session, chunk=500, progress=None):
    """The additive level of every frame of a session's RAW recording (single plane): a dict with ``mean``,
    ``baseline`` and ``median`` (n_frames, 1; see flyback_level_of_frames), the flyback ``gaps``, the number of
    flyback samples per frame and the source file. Reads the raw file in runs of ``chunk`` frames."""
    from ScanImageTiffReader import ScanImageTiffReader
    gaps, raw = flyback_gaps(session), raw_file(session)
    if not gaps:
        raise RuntimeError('no flyback rows between the strips of %s: nothing to measure the additive level from' % session)
    parts = []
    with ScanImageTiffReader(raw) as reader:
        total = reader.shape()[0]
        for f0 in range(0, total, chunk):
            parts.append(flyback_level_of_frames(reader.data(beg=f0, end=min(f0 + chunk, total)), gaps, chunk))
            if progress:
                progress(min(f0 + chunk, total), total)
    width = int(scan_settings(session)['strip_px'][0])
    level = {k: np.concatenate([p[k] for p in parts])[:, None] for k in ('mean', 'median', 'baseline')}
    movies = preprocessing_shifts(session)
    level.update(gaps=np.asarray(gaps, int), n_samples=int(sum(g1 - g0 for g0, g1 in gaps) * width),
                 source=os.path.basename(raw), movies=movies, extractions=extraction_calibrations(session, movies))
    return level


def movie_scale(dtype):
    """What suite2p multiplies a preprocessed movie by when it reads it: unsigned 16-bit input is HALVED to fit its
    signed binary (suite2p/io/h5.py ``im = im / 2``, suite2p/io/tiff.py ``im // 2``), signed input is taken as it is."""
    return 0.5 if str(dtype) == 'uint16' else 1.0


def preprocessing_shifts(session, n_frames=3):
    """How each PREPROCESSED movie in the session folder relates to the raw recording:
    {file name: {'shift': counts added to every pixel, 'dtype': its data type, 'written': its modification time}}.

    From 2024-08 to 2026-12 reshape_mrois_to_planes.py saved unsigned values: when a recording held any negative
    value it added the absolute value of the recording's minimum to EVERY pixel, and suite2p then halves the unsigned
    movie (movie_scale). So F from such a movie is ``0.5 * (raw + shift)``, while the flyback level is measured in raw
    counts. Movies saved before and after that period are signed and unshifted. Each ``*_preprocd_olap<N>px.h5`` is
    compared with a cut-and-butt of the first raw frames: one value everywhere is the shift, anything else is
    recorded as NaN (unknown). Undistorted movies cannot be compared this way and are left out."""
    import h5py
    from ScanImageTiffReader import ScanImageTiffReader
    rows = scan_settings(session)['rows']
    with ScanImageTiffReader(raw_file(session)) as reader:
        raw = reader.data(beg=0, end=n_frames).astype(np.int64)
    out = {}
    for path in sorted(glob.glob(os.path.join(session, '*_preprocd_olap*px.h5'))):
        m = re.search(r'_preprocd_olap(\d+)px\.h5$', path)
        entry = {'shift': float('nan'), 'dtype': '', 'written': float(os.path.getmtime(path))}
        try:
            with h5py.File(path, 'r') as f:
                entry['dtype'] = str(f['data'].dtype)
                pre = np.asarray(f['data'][:n_frames]).astype(np.int64)
            plane = np.stack([cut_and_butt([fr[y0:y1] for y0, y1 in rows], int(m.group(1))) for fr in raw])
            diff = np.unique(pre - plane) if pre.shape == plane.shape else np.array([])
            if diff.size == 1:
                entry['shift'] = float(diff[0])
        except (OSError, KeyError, ValueError) as e:
            warn('could not compare %s with the raw recording (%s: %s)' % (os.path.basename(path), type(e).__name__, e))
        out[os.path.basename(path)] = entry
    return out


def scale_and_shift(raw_mean, image, min_r=0.9):
    """``image = scale * (raw_mean + shift)`` for two pictures of the same plane: (scale, shift, r). The scale is
    snapped to the two values that can occur, 1 (signed movie) or 0.5 (unsigned movie, halved by suite2p), and the
    shift follows from the mean difference at that scale. (None, nan, r) when the slope is neither or the pictures
    do not agree (r below ``min_r``): unknown, not guessed."""
    a, b = np.asarray(raw_mean, float).ravel(), np.asarray(image, float).ravel()
    r = float(np.corrcoef(a, b)[0, 1])
    slope = np.polyfit(a, b, 1)[0]
    scale = 1.0 if abs(slope - 1.0) < 0.05 else 0.5 if abs(slope - 0.5) < 0.05 else None
    if scale is None or not r >= min_r:
        return None, float('nan'), r
    # The mean difference at the snapped scale, NOT the fitted intercept: one picture is always a little more blurred
    # than the other (suite2p interpolates when it registers), which tilts the slope and moves the intercept by about
    # 3 counts, while blur leaves the mean alone (checked on two sessions with a known shift of 0: -0.07 against +3).
    return scale, float(np.mean(b - scale * a)) / scale, r


def extraction_calibrations(session, movies=None, n_frames=1000):
    """How the values of each suite2p EXTRACTION in the session folder relate to raw counts:
    {extraction folder: {'scale': 1.0 or 0.5, 'shift': raw counts, 'exact': bool, 'r': fit quality}}, meaning
    ``F = scale * (raw + shift)``.

    Measured from what the extraction itself kept, its mean image, against the mean of ``n_frames`` raw frames spread
    over the recording, cut and butted at the same overlap and moved by the extraction's own rigid offsets (without
    that a session that moves by tens of pixels gives a blurred, displaced raw mean that cannot be compared). That is
    independent of file names, which matters because a preprocessed movie can be written again under the same name
    after an extraction read the earlier version (Louwho20240616d172850tUTC: the June 2024 extraction read a signed,
    unshifted ``olap02px.h5``; the October one read the unsigned, +80 version that replaced it). The scale is snapped
    to 1 or 0.5 (scale_and_shift). The shift is good to about 2 counts, so when the movie the extraction names
    (``movies``, from preprocessing_shifts) has the same scale and a shift within 5 counts, that movie's exact shift is
    used; otherwise the measured shift is rounded to a whole count and marked not exact. Extractions whose plane is
    not a cut-and-butt of the strips, or whose mean image does not match, are left out: unknown, not guessed."""
    from ScanImageTiffReader import ScanImageTiffReader
    s = scan_settings(session)
    rows, n, w = s['rows'], int(s['n_strips']), int(s['strip_px'][0])
    todo = {}
    for ops_file in sorted(glob.glob(os.path.join(session, 'suite2p*', 'plane0', 'ops.npy'))):
        variant = os.path.basename(os.path.dirname(os.path.dirname(ops_file)))
        try:
            ops = np.load(ops_file, allow_pickle=True).item()
            img = np.asarray(ops['meanImg'], float)
        except (OSError, KeyError, ValueError) as e:
            warn('could not read %s (%s: %s)' % (variant, type(e).__name__, e))
            continue
        olap = (n * w - img.shape[1]) / (n - 1) if n > 1 else 0
        if olap < 0 or olap != int(olap) or img.shape[0] != rows[0][1] - rows[0][0]:
            continue
        todo[variant] = {'ops': ops, 'img': img, 'olap': int(olap), 'sum': np.zeros(img.shape)}
    if not todo:
        return {}
    with ScanImageTiffReader(raw_file(session)) as reader:
        total = reader.shape()[0]
        pick = np.unique(np.linspace(0, total - 1, min(n_frames, total)).astype(int))
        for i in pick:
            frame = reader.data(beg=int(i), end=int(i) + 1)[0]
            strips = [frame[y0:y1] for y0, y1 in rows]
            for t in todo.values():
                # registered frame = raw frame moved by (-yoff, -xoff): the same convention the ROI masks follow
                yoff, xoff = t['ops'].get('yoff', ()), t['ops'].get('xoff', ())
                plane = cut_and_butt(strips, t['olap']).astype(float)
                t['sum'] += (np.roll(plane, (-int(yoff[i]), -int(xoff[i])), axis=(0, 1))
                             if len(yoff) == total and len(xoff) == total else plane)
    out = {}
    for variant, t in todo.items():
        ops, img = t['ops'], t['img']
        (y0, y1), (x0, x1) = ops.get('yrange', (0, img.shape[0])), ops.get('xrange', (0, img.shape[1]))
        scale, shift, r = scale_and_shift(t['sum'][y0:y1, x0:x1] / len(pick), img[y0:y1, x0:x1])
        if scale is None:
            continue
        exact = False
        for key in ('h5py', 'tiff_list', 'filelist'):                      # the movie this extraction names, if recorded
            value = ops.get(key)
            value = value[0] if isinstance(value, (list, tuple, np.ndarray)) and len(value) else value
            entry = (movies or {}).get(os.path.basename(str(value))) if isinstance(value, str) or value is not None else None
            if entry and np.isfinite(entry['shift']) and movie_scale(entry['dtype']) == scale and abs(entry['shift'] - shift) < 5.0:
                shift, exact = float(entry['shift']), True
                break
        out[variant] = {'scale': scale, 'shift': shift if exact else float(np.rint(shift)), 'exact': exact, 'r': r}
    return out


def save_flyback_level(path, level):
    """Write a flyback-level file (see sessionio.load_additive_level): ``mean``, ``baseline`` and ``median``
    (n_frames, n_planes) float32, ``gaps``, ``n_samples``, ``source``; per preprocessed movie its shift, data type and
    write time (``movie_*``, from ``level['movies']``, see preprocessing_shifts); per extraction its scale and shift
    (``extraction_*``, from ``level['extractions']``, see extraction_calibrations). Entries already recorded in an
    existing file at ``path`` are kept unless the same movie or extraction is named again."""
    arrays = {k: np.asarray(level[k], np.float32) for k in ('mean', 'median', 'baseline')}
    arrays = {k: (v[:, None] if v.ndim == 1 else v) for k, v in arrays.items()}
    movies, extractions = {}, {}
    if os.path.isfile(path):
        with np.load(path, allow_pickle=False) as old:
            if 'movie_files' in old.files:
                for i, name in enumerate(old['movie_files']):
                    movies[str(name)] = {'shift': float(old['movie_shift'][i]), 'dtype': str(old['movie_dtype'][i]),
                                         'written': float(old['movie_written'][i])}
            if 'extraction_names' in old.files:
                for i, name in enumerate(old['extraction_names']):
                    extractions[str(name)] = {'scale': float(old['extraction_scale'][i]), 'shift': float(old['extraction_shift'][i]),
                                              'exact': bool(old['extraction_exact'][i])}
    movies.update(level.get('movies') or {})
    extractions.update(level.get('extractions') or {})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, gaps=np.asarray(level['gaps'], int), n_samples=int(level['n_samples']), source=str(level.get('source', '')),
             movie_files=np.array(list(movies), dtype=str),
             movie_shift=np.array([m['shift'] for m in movies.values()], dtype=float),
             movie_dtype=np.array([m['dtype'] for m in movies.values()], dtype=str),
             movie_written=np.array([m['written'] for m in movies.values()], dtype=float),
             extraction_names=np.array(list(extractions), dtype=str),
             extraction_scale=np.array([e['scale'] for e in extractions.values()], dtype=float),
             extraction_shift=np.array([e['shift'] for e in extractions.values()], dtype=float),
             extraction_exact=np.array([e['exact'] for e in extractions.values()], dtype=bool), **arrays)
    return path


RAMP_MODES = ('select', 'lines', 'drop', 'correct', 'none')
SELECT_POWER = 8          # 'select': a copy counts in proportion to its brightness to this power (0.5 -> 0.4%)
SELECTING = ('select', 'lines', 'drop')   # the modes that combine the two copies of an overlap the way 'select' does
RAMP_THRESHOLD = 0.9      # 'lines' and 'drop': a stitched line is "dimmed" where it kept less than this share of full brightness


def ramp_mode(ramp):
    """Normalize the ``ramp`` argument (True and False are the older spellings of 'correct' and 'none')."""
    ramp = {True: 'correct', False: 'none'}.get(ramp, ramp) if isinstance(ramp, bool) else ramp
    if ramp not in RAMP_MODES:
        raise ValueError('ramp must be one of %s, got %r' % (RAMP_MODES, ramp))
    return ramp


def read_strip_blocks(session, n_blocks=6, frames_per_block=120):
    """Contiguous runs of RAW frames evenly spread from the start to the end of the recording. Returns a dict:
    strips float32 (n_blocks, frames, n_strips, h, w), starts (first frame of each block), and the additive level of
    every frame from the flyback rows, ``level`` (mean) and ``level_median``, both (n_blocks, frames)."""
    from ScanImageTiffReader import ScanImageTiffReader
    rows, gaps = scan_settings(session)['rows'], flyback_gaps(session)
    strips, level, level_median = [], [], []
    with ScanImageTiffReader(raw_file(session)) as reader:
        total = reader.shape()[0]
        frames_per_block = min(frames_per_block, total // n_blocks)
        starts = np.linspace(0, total - frames_per_block, n_blocks).astype(int)
        for b_ in starts:
            blk = reader.data(beg=int(b_), end=int(b_) + frames_per_block).astype(np.float32)
            strips.append(np.stack([blk[:, y0:y1] for y0, y1 in rows], axis=1))
            level.append(additive_level(blk, gaps))
            level_median.append(additive_level(blk, gaps, 'median'))
    return {'strips': np.stack(strips), 'starts': starts, 'level': np.stack(level), 'level_median': np.stack(level_median)}


def ramp_checks(session, n_blocks=8, frames_per_block=120):
    """Is the start-of-sweep ramp what ramp='correct' assumes: a FIXED, purely MULTIPLICATIVE gain about a KNOWN
    additive level? Flat-fielding computes (value - level) / gain + level for every frame, so it needs all three.
    Measured on runs of raw frames spread over the recording:

      additive level   the mean of the beam-blanked flyback rows, block by block. If it moves during the recording
                       (ambient or stimulus-monitor light does), a flat-field with one fixed level is wrong by the
                       change divided by the gain: ``level_error_at_dimmest`` is that error at the dimmest ramp pixel,
                       as a fraction of the median tissue signal.
      fixed gain       the gain profile of every block, each computed about its own additive level. ``drift`` is the
                       range across blocks over the ramp pixels (gain < 0.9), as a fraction of the gain; ``noise`` is
                       the same between the two interleaved halves of one block (what "no change" looks like).
                       ``drift_fixed_level`` repeats it with one level for the whole recording, i.e. what a fixed
                       flat-field would actually face.
      purely a gain    the gain measured separately on the dimmest and the brightest third of the tissue (sorted by
                       the neighbouring rows, so that the sort is independent of the pixels compared). A pure gain
                       gives the same number in both. ``level_implied`` is the additive level that would make them
                       equal: an estimate from the tissue itself, independent of the flyback rows.
    Returns a dict; print_ramp_checks formats it."""
    blk = read_strip_blocks(session, n_blocks, frames_per_block)
    strips, level = blk['strips'], blk['level'].mean(1)                          # per block
    level_all = float(level.mean())
    means = strips.mean(1)                                                       # (blocks, strips, rows, px)
    overall = edge_gain(np.mean([m - lv for m, lv in zip(means, level)], axis=0))
    zone = overall < 0.9
    per_block = np.stack([edge_gain(m, lv) for m, lv in zip(means, level)])
    per_block_fixed = np.stack([edge_gain(m, level_all) for m in means])
    halves = np.stack([np.stack([edge_gain(b_[h::2].mean(0), lv) for h in (0, 1)]) for b_, lv in zip(strips, level)])

    def spread(g):
        r = (g.max(0) - g.min(0))[zone] / overall[zone]
        return (float(np.median(r)), float(r.max())) if r.size else (np.nan, np.nan)
    noise = np.abs(halves[:, 0] - halves[:, 1])[:, zone] / overall[zone]
    m = np.mean([mm - lv for mm, lv in zip(means, level)], axis=0)               # level-subtracted, (strips, rows, px)
    even, odd = m[:, 0::2], m[:, 1::2]
    n_pair = min(even.shape[1], odd.shape[1])
    even, odd = even[:, :n_pair], odd[:, :n_pair]
    low, high, implied = [], [], []
    for parity, (dim, bright) in enumerate(((even, odd), (odd, even))):
        for k in np.flatnonzero(zone[parity]):
            d, b_ = dim[:, 1:-1, k].ravel(), bright[:, 1:-1, k].ravel()
            proxy = (bright[:, :-2, k] + bright[:, 2:, k]).ravel()               # the rows above and below
            order = np.argsort(proxy)
            third = max(1, order.size // 3)
            dl, bl, dh, bh = d[order[:third]].mean(), b_[order[:third]].mean(), d[order[-third:]].mean(), b_[order[-third:]].mean()
            low.append(dl / bl)
            high.append(dh / bh)
            denom = dl + bh - dh - bl
            implied.append((dl * bh - dh * bl) / denom if abs(denom) > 1e-9 else np.nan)
    low, high = np.array(low), np.array(high)
    signal = float(np.median(m))
    g_min = float(overall[zone].min()) if zone.any() else 1.0
    level_range = float(level.max() - level.min())
    return {'slug': sessionio.session_slug(session), 'gain': overall, 'n_ramp_px': int(zone.sum()), 'gain_min': g_min,
            'block_starts': blk['starts'], 'frames_per_block': int(strips.shape[1]),
            'level': level, 'level_median': blk['level_median'].mean(1), 'level_range': level_range,
            'level_frame_sd': float(np.median(blk['level'].std(1))),
            'signal_median': signal, 'level_error_at_dimmest': level_range / g_min / max(signal, 1e-9),
            'drift_median': spread(per_block)[0], 'drift_max': spread(per_block)[1],
            'drift_fixed_level_median': spread(per_block_fixed)[0], 'drift_fixed_level_max': spread(per_block_fixed)[1],
            'noise_median': float(np.median(noise)) if noise.size else np.nan,
            'noise_p95': float(np.percentile(noise, 95)) if noise.size else np.nan,
            'gain_dim_tissue': low, 'gain_bright_tissue': high,
            'brightness_dependence': float(np.median(np.abs(high - low) / (0.5 * (high + low)))) if low.size else np.nan,
            'level_implied': level_all + float(np.nanmedian(implied)) if implied else np.nan, 'level_all': level_all,
            'per_block': per_block}


def print_ramp_checks(c):
    print('%s | start-of-sweep ramp checks | %d blocks of %d frames, first frames %s'
          % (c['slug'], len(c['block_starts']), c['frames_per_block'], ', '.join(str(int(b_)) for b_ in c['block_starts'])))
    print('   ramp: %d pixels with gain < 0.9, smallest gain %.2f | median tissue signal above the additive level: %.1f counts'
          % (c['n_ramp_px'], c['gain_min'], c['signal_median']))
    print('   additive level (mean of the beam-blanked flyback rows) per block: %s'
          % ' '.join('%.1f' % v for v in c['level']))
    print('      the median of the same rows: %s' % ' '.join('%.1f' % v for v in c['level_median']))
    print('      range across blocks %.1f counts = %.0f%% of the median signal; frame-to-frame SD within a block %.1f counts'
          % (c['level_range'], 100 * c['level_range'] / max(c['signal_median'], 1e-9), c['level_frame_sd']))
    print('      a flat-field with ONE fixed level would be wrong at the dimmest ramp pixel by up to %.0f%% of the median signal'
          % (100 * c['level_error_at_dimmest']))
    print('   fixed gain?     range of the gain across blocks: median %.1f%%, largest %.1f%% of the gain (each block about its own '
          'level) | with one fixed level: median %.1f%%, largest %.1f%% | measurement noise: median %.1f%%, 95th percentile %.1f%%'
          % (100 * c['drift_median'], 100 * c['drift_max'], 100 * c['drift_fixed_level_median'], 100 * c['drift_fixed_level_max'],
             100 * c['noise_median'], 100 * c['noise_p95']))
    print('   purely a gain?  gain on the dimmest third of the tissue vs the brightest third differs by %.1f%% (median over ramp '
          'pixels) | additive level implied by the tissue %.1f vs %.1f from the flyback rows'
          % (100 * c['brightness_dependence'], c['level_implied'], c['level_all']))


# ---------------------------------------------------------------------------------------------------- stitching ----
OVERLAP_MODES = ('crossfade', 'split', 'average', 'left', 'right')


def overlap_weights(x, left_edges, width, mode):
    """Weight of every strip at canvas positions ``x``: (n_strips, len(x)), summing to 1 wherever a strip covers.

    Where two strips overlap, ``mode`` decides how the two copies of the tissue are combined:
      'crossfade'  the left strip fades out linearly across the overlap while the right one fades in
      'split'      a hard cut in the middle of the overlap: each strip keeps its own half
      'average'    both strips count equally across the whole overlap
      'left'       the left strip is used for the whole overlap
      'right'      the right strip is used for the whole overlap
    Where there is a gap instead (negative overlap), each side is extended to the middle of the gap."""
    if mode not in OVERLAP_MODES:
        raise ValueError('overlap mode must be one of %s, got %r' % (OVERLAP_MODES, mode))
    n = len(left_edges)
    w = np.zeros((n, len(x)))
    for i in range(n):
        lo, hi = left_edges[i], left_edges[i] + width
        if i > 0:
            lo = min(lo, 0.5 * (left_edges[i - 1] + width + left_edges[i]))      # a gap on the left: reach its middle
        if i < n - 1:
            hi = max(hi, 0.5 * (left_edges[i] + width + left_edges[i + 1]))      # a gap on the right
        w[i] = (x >= lo) & (x < hi) if i < n - 1 else (x >= lo) & (x <= hi)
    for i in range(n - 1):
        a, b = left_edges[i + 1], left_edges[i] + width                          # the overlap is [a, b]
        zone = (x >= a) & (x < b)
        if b <= a or not zone.any():
            continue
        if mode == 'crossfade':
            left = (b - x[zone]) / (b - a)
        elif mode == 'split':
            left = (x[zone] < 0.5 * (a + b)).astype(float)
        elif mode == 'average':
            left = np.full(zone.sum(), 0.5)
        else:
            left = np.full(zone.sum(), 1.0 if mode == 'left' else 0.0)
        w[i, zone], w[i + 1, zone] = left, 1.0 - left
    total = w.sum(0)
    return w / np.where(total > 0, total, 1.0)


def strip_to_canvas_matrix(n_px, fill_fraction_temporal, width, left_edge, n_canvas, pixel, weights=None, shift=0.0,
                           oversample=8):
    """Sparse (n_canvas, n_px) matrix that puts one RAW strip line onto the evenly spaced canvas in ONE interpolation:
    it undoes the sinusoid, applies the odd/even line ``shift`` (raw pixels), places the strip at ``left_edge`` to a
    fraction of a pixel, and scales each canvas column by its blending weight (default: 1 inside the strip)."""
    centres = pixel_positions(n_px, fill_fraction_temporal, width)               # raw pixel centres, strip-centred
    fine = (np.arange(n_canvas * oversample) + 0.5) / oversample * pixel - left_edge - 0.5 * width
    inside = (fine >= -0.5 * width) & (fine <= 0.5 * width)
    k = np.interp(fine, centres, np.arange(n_px)) + shift                        # clamps to the edge pixel outside
    k0 = np.clip(np.floor(k).astype(int), 0, n_px - 2)
    w1 = np.clip(k - k0, 0.0, 1.0)
    rows = np.repeat(np.arange(n_canvas), oversample)
    if weights is None:
        scale = inside.astype(float)
    else:
        scale = np.repeat(np.asarray(weights, float), oversample)                # a strip may be extended into a gap
    cover = np.bincount(rows, weights=(scale > 0).astype(float), minlength=n_canvas)
    norm = scale / np.where(cover[rows] > 0, cover[rows], 1.0)                   # average over the fine samples used
    R = sparse.coo_matrix((np.concatenate([(1 - w1) * norm, w1 * norm]),
                           (np.concatenate([rows, rows]), np.concatenate([k0, k0 + 1]))), shape=(n_canvas, n_px))
    return R.tocsr()


def stitch_plan(n_px, fill_fraction_temporal, width, overlaps, pixel, mode='crossfade', row_offsets=None,
                line_offset=0.0, gain=None, dark=0.0, ramp='select', ramp_threshold=RAMP_THRESHOLD):
    """Everything needed to turn raw strips into one evenly sampled plane.

    ``overlaps``: overlap between each pair of neighbours, in the units of ``width`` (negative = a gap), e.g. from
    seam_fit. ``pixel``: output pixel size along x. ``row_offsets``: per seam, how many rows (may be fractional) the
    right strip's content sits BELOW where the left strip shows the same tissue... as returned by seam_fit ('dy' or
    'dy_subpixel': left row r + dy matches right row r). ``line_offset``: odd/even line offset in raw pixels.
    ``gain`` (2, n_px), from edge_gain, and ``dark``: the start-of-sweep ramp. ``ramp`` says what to do about it:
      'select'   (default) NO pixel value is rescaled. Where two strips overlap, each line takes the copy that was
                 acquired at full brightness (a copy counts in proportion to its gain to the power SELECT_POWER), which
                 is possible because the two strips ramp on opposite line parities. Where only a ramped copy exists
                 (the outer edges of the field of view, or strips that do not overlap) the dimming stays in the data.
                 The output is a weighted average of raw values with fixed weights, and does not depend on ``dark``.
      'lines'    'select', and then the dimmed samples that are LEFT are dropped and replaced (DH, 2026-12-29). A
                 sweep starts dim on one line parity only, so wherever a line is dimmed the line above and the line
                 below it were scanned at full brightness over the same columns. A stitched pixel that kept less than
                 ``ramp_threshold`` of full brightness takes the mean of those two neighbours (of one, at the top and
                 bottom row). No value is rescaled and no tissue is lost; the price is that the dimmed columns have
                 half the resolution along y, and a filled pixel shares its noise with its neighbours. This is the
                 mode for strips that only touch, where 'select' finds no second copy to take (every session from
                 2023-05 on), and it also repairs the outer edges of the field.
      'drop'     'select', and then every canvas COLUMN that still holds a dimmed line is emptied (NaN: the caller
                 fills it). The strictest reading of "do not use the dimmed samples": nothing is interpolated, but
                 the tissue under those columns is gone from the movie (about 20 um on each side of a seam between
                 strips that only touch). For tests of what the ramp does, not for routine use.
      'correct'  flat-field every frame: the light summed across strips is divided by the gain collected, so a single
                 strip is divided by its gain and, in an overlap, the dim copy counts for less (with mode 'average'
                 the photon-optimal combination). Brightness is right everywhere, at the price of dividing functional
                 data by a measured gain: see ramp_checks for what that assumes.
      'none'     the gain is ignored: copies are blended by geometry alone and the ramp stays wherever it was.
    Without a gain all of them are the same.
    Returns a dict with the canvas size, each strip's left edge, weights, row shift, and its two sampling matrices
    (even and odd lines)."""
    overlaps = np.atleast_1d(np.asarray(overlaps, float))
    n = len(overlaps) + 1
    left_edges = np.concatenate([[0.0], np.cumsum(width - overlaps)])
    n_canvas = int(round((left_edges[-1] + width) / pixel))
    x = (np.arange(n_canvas) + 0.5) * pixel
    weights = overlap_weights(x, left_edges, width, mode)
    row_offsets = np.zeros(n - 1) if row_offsets is None else np.atleast_1d(np.asarray(row_offsets, float))
    row_shift = np.concatenate([[0.0], np.cumsum(row_offsets)])
    mats = [tuple(strip_to_canvas_matrix(n_px, fill_fraction_temporal, width, left_edges[i], n_canvas, pixel, weights[i], s)
                  for s in (-0.5 * line_offset, 0.5 * line_offset)) for i in range(n)]
    ramp = ramp_mode(ramp)
    gain = np.ones((2, n_px)) if gain is None else np.asarray(gain, float)
    cover = [tuple(np.asarray(R @ np.ones(n_px)) for R in pair) for pair in mats]        # blending weight on the canvas
    prefer = [tuple(np.where(c > 1e-9, np.asarray(R @ gain[q]) / np.where(c > 1e-9, c, 1.0), 0.0) ** SELECT_POWER
                    for q, (R, c) in enumerate(zip(pair, cov))) for pair, cov in zip(mats, cover)]
    return {'n_canvas': n_canvas, 'pixel': float(pixel), 'width': float(width), 'left_edges': left_edges, 'overlaps': overlaps,
            'weights': weights, 'row_shift': row_shift, 'matrices': mats, 'mode': mode,
            'fill_fraction_temporal': fill_fraction_temporal, 'n_px': n_px, 'line_offset': float(line_offset),
            'gain': gain, 'dark': float(dark), 'ramp': ramp, 'ramp_threshold': float(ramp_threshold), 'cover': cover,
            'prefer': prefer}


def shift_rows(image, offset):
    """Content moved down by ``offset`` rows (fractional, linear interpolation, edges held): out[r] = in[r - offset]."""
    if abs(offset) < 1e-3:
        return image
    h = image.shape[-2]
    src = np.clip(np.arange(h) - offset, 0, h - 1)
    r0 = np.clip(np.floor(src).astype(int), 0, h - 2)
    f = (src - r0)[:, None]
    return image[..., r0, :] * (1 - f) + image[..., r0 + 1, :] * f


def strip_on_canvas(strip, plan, i, weighted=True):
    """One raw strip (..., rows, n_px) placed on the canvas (..., rows, n_canvas): undistorted, line-corrected, at its
    sub-pixel position, row-shifted. With ``weighted=True`` this is the strip's CONTRIBUTION to the stitched plane
    (dark-subtracted light times its blending weight, and with ramp 'select' times its brightness preference; stitch()
    sums these and divides by what gain_collected returns). With ``weighted=False`` it is the strip on its own,
    ALWAYS brightness-corrected whatever the plan's ramp mode: that is a measurement aid, for comparing the two copies
    of an overlap, and never reaches the stitched movie."""
    strip = np.asarray(strip, np.float32) - plan['dark']
    out = np.empty(strip.shape[:-1] + (plan['n_canvas'],), np.float32)
    for parity in (0, 1):
        R = plan['matrices'][i][parity]
        if not weighted:
            R = strip_to_canvas_matrix(plan['n_px'], plan['fill_fraction_temporal'], plan['width'], plan['left_edges'][i],
                                       plan['n_canvas'], plan['pixel'],
                                       shift=(-0.5, 0.5)[parity] * plan['line_offset'])
        part = strip[..., parity::2, :]
        res = np.asarray((R @ part.reshape(-1, part.shape[-1]).T).T).reshape(part.shape[:-1] + (R.shape[0],))
        if not weighted:
            own = R @ plan['gain'][parity]
            res = res / np.where(own > 1e-6, own, 1.0) + plan['dark']
        elif plan['ramp'] in SELECTING:
            res = res * plan['prefer'][i][parity]
        out[..., parity::2, :] = res
    return shift_rows(out, plan['row_shift'][i])


def gain_collected(plan, rows):
    """What the summed contributions have to be divided by at every canvas pixel, (rows, n_canvas), moved by each
    strip's row shift exactly as its light is. Ramp 'correct': the gain collected (each strip's weight times its even-
    or odd-line brightness), so the result is brightness-corrected. Ramp 'select' (and 'lines' and 'drop', which
    stitch the same way first) and 'none': the weight collected, so the result is a plain weighted average of raw
    values. Cached in the plan."""
    key = ('gain_collected', rows)
    if key not in plan:
        total = np.zeros((rows, plan['n_canvas']), np.float32)
        for i, (r_even, r_odd) in enumerate(plan['matrices']):
            own = np.empty((rows, plan['n_canvas']), np.float32)
            if plan['ramp'] == 'correct':
                own[0::2], own[1::2] = r_even @ plan['gain'][0], r_odd @ plan['gain'][1]
            elif plan['ramp'] in SELECTING:
                own[0::2], own[1::2] = (plan['cover'][i][0] * plan['prefer'][i][0],
                                        plan['cover'][i][1] * plan['prefer'][i][1])
            else:
                own[0::2], own[1::2] = plan['cover'][i]
            total += shift_rows(own, plan['row_shift'][i])
        plan[key] = np.where(total > 1e-6, total, 1.0)
    return plan[key]


def dimmed_lines(plan, rows):
    """Where the stitched plane still holds dimmed start-of-sweep samples, for ramp 'lines' and 'drop'. A dict:
      dim      (rows, n_canvas) bool: the pixel kept less than ``plan['ramp_threshold']`` of full brightness
      up, down (rows, n_canvas) bool: it is dimmed AND the line above / below it at the same column is not, so that
               neighbour can stand in for it
      columns  (n_canvas,) bool: the column holds a dimmed pixel on some line
    The pattern depends on the line parity and on each strip's row shift only, so it is the same for every frame.
    Cached in the plan."""
    key = ('dimmed_lines', rows)
    if key not in plan:
        dim = ramp_left_in(plan, rows, after_fill=False) < plan['ramp_threshold']
        up, down = np.zeros_like(dim), np.zeros_like(dim)
        up[1:] = dim[1:] & ~dim[:-1]
        down[:-1] = dim[:-1] & ~dim[1:]
        plan[key] = {'dim': dim, 'up': up, 'down': down, 'columns': dim.any(0)}
    return plan[key]


def drop_dimmed(plane, plan):
    """Ramp 'lines' and 'drop', applied to a stitched plane (..., rows, n_canvas), which is changed in place and
    returned. 'lines': every dimmed pixel takes the mean of the full-brightness pixels directly above and below it
    (one of them where only one exists; a dimmed pixel with no such neighbour is left as it is). 'drop': every column
    that holds a dimmed pixel becomes NaN. Only the dimmed columns are touched, so the cost is small."""
    d = dimmed_lines(plan, plane.shape[-2])
    cols = np.flatnonzero(d['columns'])
    if not len(cols):
        return plane
    if plan['ramp'] == 'drop':
        plane[..., cols] = np.nan
        return plane
    sub = plane[..., cols]                                                # a copy of the dimmed columns only
    up, down = d['up'][:, cols].astype(np.float32), d['down'][:, cols].astype(np.float32)
    above = np.concatenate([sub[..., :1, :], sub[..., :-1, :]], axis=-2)  # the line above, at every row
    below = np.concatenate([sub[..., 1:, :], sub[..., -1:, :]], axis=-2)
    n = up + down
    plane[..., cols] = np.where(n > 0, (above * up + below * down) / np.maximum(n, 1.0), sub)
    return plane


def stitch(strips, plan):
    """Raw strips (..., n_strips, rows, n_px) -> one plane (..., rows, n_canvas), following ``plan``."""
    out = None
    for i in range(strips.shape[-3]):
        part = strip_on_canvas(strips[..., i, :, :], plan, i)
        out = part if out is None else out + part
    out = out / gain_collected(plan, strips.shape[-2]) + plan['dark']
    if plan['ramp'] in ('lines', 'drop'):
        out = drop_dimmed(out, plan)
    return out


def overlap_agreement(mean_strips, plan, sigma=10.0):
    """Do the two copies of the tissue in each overlap agree? For each seam: the correlation between the left and the
    right strip's (high-passed) mean image over the overlap columns, after both were put on the canvas, and how many
    canvas columns the overlap spans. NaN where the overlap is narrower than one column."""
    out = []
    for i in range(len(plan['overlaps'])):
        a, b = plan['left_edges'][i + 1], plan['left_edges'][i] + plan['width']
        cols = np.nonzero(((np.arange(plan['n_canvas']) + 0.5) * plan['pixel'] >= a)
                          & ((np.arange(plan['n_canvas']) + 0.5) * plan['pixel'] < b))[0]
        if len(cols) < 1:
            out.append({'seam': i, 'columns': 0, 'r': np.nan})
            continue
        pad = int(3 * sigma)
        sl = slice(max(cols[0] - pad, 0), min(cols[-1] + pad + 1, plan['n_canvas']))
        pair = []
        for j in (i, i + 1):
            img = strip_on_canvas(mean_strips[j], plan, j, weighted=False)[:, sl]
            img = img - ndimage.gaussian_filter(img, sigma)
            pair.append(img[:, cols[0] - sl.start:cols[-1] - sl.start + 1])
        m = 2 * (int(np.ceil(abs(plan['row_shift']).max())) + 1)
        by_parity = [float(np.corrcoef(pair[0][m + q:-m:2].ravel(), pair[1][m + q:-m:2].ravel())[0, 1]) for q in (0, 1)]
        out.append({'seam': i, 'columns': int(len(cols)), 'r': float(np.mean(by_parity)), 'r_even': by_parity[0],
                    'r_odd': by_parity[1]})
    return out


def check_overlap_agreement(agreement, mode, min_agreement=0.7, on_disagreement='warn'):
    """Blending two copies that do not show the same thing blurs or doubles structure. For the blending modes, warn
    (or raise, ``on_disagreement='error'``) when an overlap's two copies correlate below ``min_agreement``."""
    if mode not in ('crossfade', 'average') or on_disagreement == 'ignore':
        return []
    bad = [a for a in agreement if np.isfinite(a['r']) and a['r'] < min_agreement]
    if bad:
        msg = ('overlap mode %r blends the two strips, but they disagree at seam(s) %s (correlation %s, wanted >= %.2f). '
               'The seam position is probably wrong: check the seam fit, or use mode "split".'
               % (mode, ', '.join('%d|%d' % (a['seam'], a['seam'] + 1) for a in bad),
                  ', '.join('%.2f' % a['r'] for a in bad), min_agreement))
        if on_disagreement == 'error':
            raise ValueError(msg)
        warn(msg)
    return bad


def fit_seams(mean_strips, fill_fraction_temporal, width, yres, max_misfit=1.5, min_pairs=3, gain=None, dark=0.0):
    """Per-seam overlap and vertical offset from the mean of raw strips. Even and odd lines are fitted SEPARATELY, each
    after its start-of-sweep ramp is divided out (``gain`` from edge_gain), and the two answers are averaged: with the
    parities mixed, the bright/dim alternation of lines at every strip edge dominates and pulls the fit one row off.
    A seam is trusted only when both parities found at least ``min_pairs`` matching column pairs that agree to within
    ``max_misfit`` nominal pixels. Strips that merely touch have no shared columns and cannot be fitted this way: an
    untrusted seam gets the median of the trusted ones, or the nominal 0 if there is none.
    Returns (overlaps, row_offsets, fits, trusted); each fit carries both parities' results."""
    cell_px = max(4, int(round(12.0 / yres)))
    margin = int(min(mean_strips.shape[-1] // 4, max(20, 3 * cell_px)))
    gain = np.ones((2, mean_strips.shape[-1])) if gain is None else gain
    per_parity = []
    for parity in (0, 1):
        img = (np.asarray(mean_strips, np.float32)[:, parity::2] - dark) / gain[parity]
        hp = highpass(img, max(8.0, 2.5 * cell_px))
        per_parity.append([seam_fit(hp[i], hp[i + 1], fill_fraction_temporal, width, margin) for i in range(len(hp) - 1)])
    fits = [{'overlap': float(np.mean([e['overlap'], o['overlap']])),
             'dy_subpixel': float(np.mean([e['dy_subpixel'], o['dy_subpixel']]) * 2.0),      # fitted on every other row
             'misfit': float(np.nanmax([e['misfit'], o['misfit']])) if np.isfinite([e['misfit'], o['misfit']]).all() else np.nan,
             'n_pairs': int(min(e['n_pairs'], o['n_pairs'])), 'peak': float(min(e['peak'], o['peak'])),
             'even': e, 'odd': o, 'matrix': e['matrix'], 'spacing': float(np.mean([e['spacing'], o['spacing']]))}
            for e, o in zip(*per_parity)]
    trusted = np.array([np.isfinite(f['overlap']) and f['n_pairs'] >= min_pairs and f['misfit'] <= max_misfit for f in fits])
    overlaps = np.array([f['overlap'] for f in fits])
    rows = np.array([f['dy_subpixel'] for f in fits])
    if not trusted.all():
        fill_o = float(np.median(overlaps[trusted])) if trusted.any() else 0.0
        fill_r = float(np.median(rows[trusted])) if trusted.any() else 0.0
        warn('seam fit not trusted at seam(s) %s (fewer than %d matching column pairs, or they disagree by more than '
             '%.1f px): using overlap %.1f and row offset %.2f there'
             % (', '.join('%d|%d' % (i, i + 1) for i in np.nonzero(~trusted)[0]), min_pairs, max_misfit, fill_o, fill_r))
        overlaps = np.where(trusted, overlaps, fill_o)
        rows = np.where(trusted, rows, fill_r)
    return overlaps, rows, fits, trusted


def refine_seams(mean_strips, fill_fraction_temporal, width, pixel, overlaps, row_offsets, line_offset=0.0, gain=None,
                 dark=0.0, span=2.5, step=0.25, row_span=0.0, row_step=0.25):
    """Sub-pixel refinement of every seam: around the fitted overlap (+-``span`` output pixels in steps of ``step``),
    keep the value at which the two copies of the overlap agree best once both are undistorted and
    brightness-corrected. A seam with less than one column of overlap is left as it is.

    The ROW offset is NOT refined by default (``row_span=0``): the fitted value stands. Agreement cannot place rows.
    A fractional row shift interpolates between neighbouring lines, which smooths the noisier copy and RAISES the
    correlation, so the search lands on a half row whatever the truth is. Measured on Cadbury20221016d152643tUTC
    (tmp/seam_row_offset_landscape.py, 2026-11-18): agreement is flat within 0.02 from -0.75 to +0.75 rows, dips at
    whole rows, and peaks at -0.5 and +0.5 alike. ``row_span`` > 0 turns the search back on.
    Returns (overlaps, row_offsets, agreement at the chosen values)."""
    n_px = mean_strips.shape[-1]
    overlaps, row_offsets = np.array(overlaps, float), np.array(row_offsets, float)
    best_r = np.full(len(overlaps), np.nan)
    for i in range(len(overlaps)):
        if not np.isfinite(overlaps[i]) or overlaps[i] < pixel:
            continue
        pair = mean_strips[i:i + 2]
        best = (-np.inf, overlaps[i], row_offsets[i])
        for ov in overlaps[i] + np.arange(-span, span + 1e-9, step) * pixel:
            if ov < pixel:
                continue
            for dy in row_offsets[i] + np.arange(-row_span, row_span + 1e-9, row_step):
                plan = stitch_plan(n_px, fill_fraction_temporal, width, [ov], pixel, 'average', [dy], line_offset, gain, dark)
                r = overlap_agreement(pair, plan)[0]['r']
                if np.isfinite(r) and r > best[0]:
                    best = (r, ov, dy)
        best_r[i], overlaps[i], row_offsets[i] = best
    return overlaps, row_offsets, best_r


def frame_halves(frames):
    """The mean of the even-numbered and of the odd-numbered frames of ``frames`` (n, ...): two pictures of the same
    tissue whose noise is independent, (2, ...). What fit_seams_falloff needs."""
    frames = np.asarray(frames)
    return np.stack([frames[0::2].mean(0, dtype=np.float64), frames[1::2].mean(0, dtype=np.float64)])


def measure_fill_fraction(session, n_frames=400, seed=0, strips=None):
    """The temporal fill fraction MEASURED from the data, with no header value: the one whose sinusoid has the shape
    of the pixel-size profile that the tissue's own texture shows across the strips (pixel_size_profile, a ruler
    that needs no model; fit_fill_fraction). ``strips``: raw frames split into strips (read_strips), read here when
    not given. Returns a dict: ``fill_fraction``, the header's value (``header``), and the misfit at both.

    How far to trust it (mROI_undistort_stitch_study.md, "Is the model right?"). At 1 um pixels it recovers the
    header's value on its own (0.72 measured, 0.722 in the header of Cadbury20221016d152643tUTC). At 3 um pixels a
    cell is only four pixels wide and the ruler is at its limit: it reads shallow (0.65 against 0.718 on
    Curly20231103d162355tUTC). So this is a CHECK of the header at fine pixels, and no substitute for it at coarse
    ones. The raw file's header holds the value in every recording checked so far."""
    s = scan_settings(session)
    w, h = int(s['strip_px'][0]), int(s['strip_px'][1])
    yres = float(s['resolution_umpx'][1])
    strips = read_strips(session, n_frames, seed=seed) if strips is None else strips
    cell_px = max(4, int(round(12.0 / yres)))                         # a cell body is about 12 um
    lags = tuple(sorted({max(2, int(round(cell_px * q))) for q in (0.5, 0.75, 1.0, 1.5)}))
    profile, _ = pixel_size_profile(strips, yres, sigma=max(8.0, 2.5 * cell_px), lags=lags,
                                    dmax=int(min(h // 4, max(16, 4 * cell_px))))
    coarse, grid, res = fit_fill_fraction(profile, w)
    fine_grid = np.clip(np.arange(coarse - 0.02, coarse + 0.0201, 0.002), 0.0, 0.98)
    best, _, fine_res = fit_fill_fraction(profile, w, fine_grid)
    header = float(s['fill_fraction_temporal'])
    return {'fill_fraction': float(best), 'header': header, 'misfit': float(fine_res.min()),
            'misfit_at_header': float(fit_fill_fraction(profile, w, np.array([header]))[2][0]),
            'n_frames': int(strips.shape[0]), 'grid': grid, 'residual': res}


def fit_seams_falloff(halves, fill_fraction_temporal, width, yres, gain=None, dark=0.0, reach=30.0, span=15.0,
                      step=0.05, max_dy=0, min_reliability=0.3, n_parts=4):
    """Where neighbouring strips sit relative to each other, for strips that ONLY TOUCH (or leave a gap), from how
    fast the tissue's texture loses its similarity with distance (built 2026-12-29).

    Why another method. seam_fit looks for columns of the two strips that image the SAME tissue. Strips that touch
    share no column, so it has nothing to match, and every session from 2023-05 on (strips edge to edge in the
    header) was stitched with the header's value, an overlap of 0, unchecked. This method needs no shared column:
      1. Two columns of ONE strip look alike (their profiles along y correlate) by an amount that falls with the
         distance between them. That fall-off is measured from pairs of columns inside each strip, next to the seam,
         whose distance is known from the pixel model: the calibration curve.
      2. A column on the left of the seam and a column on the right of it are compared the same way. Their
         similarity, read off the curve, says how far apart they are.
      3. The seam position is the one overlap (negative: a gap) that makes all those cross-seam pairs fit the curve.
    Noise would make every pair look farther apart than it is, and the columns of a sweep's dim start are noisier
    than the rest. So every correlation is taken BETWEEN the two halves of ``halves`` (frame_halves: means of
    different frames, independent noise) and divided by the columns' own agreement between the halves. That gives
    the similarity of the tissue itself, whatever the noise of a column.

    ``halves``: (2, n_strips, rows, n_px), means of two disjoint sets of RAW frames. ``gain`` (edge_gain) and
    ``dark``: the start-of-sweep ramp is divided out line by line, as in fit_seams. ``reach``: how far from the seam
    columns are used. ``span`` and ``step``: the overlaps tried, from -span to +span. All lengths in the units of
    ``width``. ``max_dy``: the vertical offsets tried, in rows. 0 by default, which means NO search and no vertical
    offset: strips that share no tissue give no handle on it. On synthetic strips that touch or leave a gap, with a
    true offset of 0, a search over -2 to 2 rows came back with -2 to 2 at random (tests/test_mroi_geometry.py), and
    on Curly20231103d162355tUTC it gave -3 to 8 rows from seam to seam. Where strips do overlap, fit_seams measures
    the row offset from the shared columns.
    Returns (overlaps, row_offsets, fits). Each fit holds the overlap, its scatter across ``n_parts`` blocks of rows
    (``overlap_sd``), the row offset, the largest cross-seam similarity (``peak``; near 1 means the strips do share
    tissue), the misfit curve, and the calibration curve."""
    halves = np.asarray(halves, np.float64)
    n_strips, rows, n_px = halves.shape[1:]
    gain = np.ones((2, n_px)) if gain is None else np.asarray(gain, float)
    img = halves - dark
    img[:, :, 0::2] /= gain[0]
    img[:, :, 1::2] /= gain[1]
    cell_px = max(4, int(round(12.0 / yres)))
    # High-pass ALONG Y ONLY: columns are compared by their profiles along y, and a filter across columns would mix a
    # column with its neighbours, which is the very thing being measured.
    img = img - ndimage.gaussian_filter1d(img, max(8.0, 2.5 * cell_px), axis=2, mode='nearest')
    pos = pixel_positions(n_px, fill_fraction_temporal, width)                   # column centres, strip-centred
    from_edge = 0.5 * width - np.abs(pos)
    zone_r = np.flatnonzero((pos > 0) & (from_edge <= reach))                    # next to a strip's right edge
    zone_l = np.flatnonzero((pos < 0) & (from_edge <= reach))                    # next to a strip's left edge
    m = int(max_dy)

    def columns(strip, cols, part, dy):
        """z-scored column profiles of both halves, rows moved by dy: [(rows, len(cols)), (rows, len(cols))]"""
        out = []
        for half in (0, 1):
            x = img[half, strip, part][m + dy:(part.stop - part.start) - m + dy][:, cols]
            x = x - x.mean(0)
            sd = x.std(0)
            out.append(x / np.where(sd > 0, sd, 1.0))
        return out

    def similarity(a, b):
        """similarity of the tissue under every column of a and every column of b, noise taken out (NaN where a
        column does not agree with itself between the halves)"""
        n = a[0].shape[0]
        cross = 0.5 * (a[0].T @ b[1] + a[1].T @ b[0]) / n
        rel_a, rel_b = np.sum(a[0] * a[1], 0) / n, np.sum(b[0] * b[1], 0) / n
        ok = (rel_a[:, None] > min_reliability) & (rel_b[None, :] > min_reliability)
        return np.where(ok, cross / np.sqrt(np.clip(rel_a[:, None] * rel_b[None, :], 1e-12, None)), np.nan)

    def fit(i, part, dy):
        # 1. the calibration curve: pairs inside the left strip's right zone and inside the right strip's left zone
        d_cal, r_cal = [0.0], [1.0]
        for strip, cols in ((i, zone_r), (i + 1, zone_l)):
            c = columns(strip, cols, part, 0)
            sim = similarity(c, c)
            iu = np.triu_indices(len(cols), 1)
            d_cal.extend(np.abs(pos[cols][:, None] - pos[cols][None, :])[iu])
            r_cal.extend(sim[iu])
        d_cal, r_cal = np.array(d_cal), np.array(r_cal)
        keep = np.isfinite(r_cal)
        d_cal, r_cal = d_cal[keep], r_cal[keep]
        bin_w = float(np.median(np.abs(np.diff(pos[zone_r]))))                   # one edge pixel wide
        edges = np.arange(0.5 * bin_w, d_cal.max() + bin_w, bin_w)
        which = np.digitize(d_cal, edges)
        centres, values = [0.0], [1.0]
        for k in range(1, len(edges)):
            sel = which == k
            if sel.sum() >= 3:
                centres.append(float(d_cal[sel].mean()))
                values.append(float(np.median(r_cal[sel])))
        centres, values = np.array(centres), np.array(values)
        last = int(np.argmin(values))                                            # where the similarity bottoms out
        centres, values = centres[:last + 1], np.minimum.accumulate(values[:last + 1])
        if len(centres) < 4:
            return np.nan, np.nan, None, (centres, values)
        # 2. the cross-seam pairs, and 3. the overlap that puts them on the curve
        sim = similarity(columns(i, zone_r, part, dy), columns(i + 1, zone_l, part, 0))
        gap0 = pos[zone_l][None, :] - pos[zone_r][:, None]                       # add the strip spacing for the distance
        tried = np.arange(-span, span + 0.5 * step, step)
        ok = np.isfinite(sim)
        if ok.sum() < 10:
            return np.nan, np.nan, None, (centres, values)
        loss = np.array([np.mean((sim[ok] - np.interp(np.abs(width - ov + gap0[ok]), centres, values)) ** 2)
                         for ov in tried])
        j = int(np.argmin(loss))
        best = float(tried[j])
        if 0 < j < len(tried) - 1:
            denom = loss[j - 1] - 2 * loss[j] + loss[j + 1]
            best += float(step * 0.5 * (loss[j - 1] - loss[j + 1]) / denom) if denom > 0 else 0.0
        return best, float(np.nanmax(sim)), (tried, loss), (centres, values)

    whole = slice(0, rows)
    overlaps, row_offsets, fits = [], [], []
    for i in range(n_strips - 1):
        # the row offset first: the one at which the columns nearest the seam look most alike
        near_r, near_l = zone_r[-max(3, len(zone_r) // 3):], zone_l[:max(3, len(zone_l) // 3)]
        score = [np.nanmean(similarity(columns(i, near_r, whole, dy), columns(i + 1, near_l, whole, 0)))
                 for dy in range(-m, m + 1)]
        dy = int(np.nanargmax(score)) - m if np.isfinite(score).any() else 0
        best, peak, curve, calibration = fit(i, whole, dy)
        parts = [fit(i, slice(k * rows // n_parts, (k + 1) * rows // n_parts), dy)[0] for k in range(n_parts)]
        overlaps.append(best)
        row_offsets.append(float(dy))
        fits.append({'overlap': best, 'overlap_parts': parts, 'overlap_sd': float(np.nanstd(parts)), 'dy': dy,
                     'peak': peak, 'curve': curve, 'calibration': calibration,
                     'n_columns': (int(len(zone_r)), int(len(zone_l)))})
    return np.array(overlaps), np.array(row_offsets), fits


def pooled_falloff(fits):
    """ONE overlap for all seams of a recording from the fits of fit_seams_falloff: the MEDIAN of the seams that
    could be measured. Every seam of a recording is made by the same sweep of the resonant mirror and the same step
    of the galvo, so the seams should be equal, and a single seam is not measured well when the strips leave a gap
    (synthetic strips, tmp/seam_estimators_synthetic.py: one seam scatters by 2.5 to 4 um around a gap of 3 to 6 um,
    and by 0.5 um around an overlap of 7 to 8 um). A seam whose best value sits at either end of the range tried was
    not measured (its misfit has no minimum inside the range) and is left out. The median, not the sum of the misfit
    curves: on Curly20231103d162355tUTC two of six seams have no minimum, and added in they pull the answer from
    -5.0 to -6.7 um.
    Returns (overlap, per-seam overlaps), NaN when no seam could be measured."""
    per_seam = np.array([f['overlap'] for f in fits], float)
    measured = []
    for f in fits:
        if f.get('curve') is None or not np.isfinite(f['overlap']):
            continue
        tried = f['curve'][0]
        step = float(tried[1] - tried[0])
        if tried[0] + step < f['overlap'] < tried[-1] - step:
            measured.append(f['overlap'])
    return (float(np.median(measured)) if measured else float('nan')), per_seam


def register_seams(halves, fill_fraction_temporal, width, yres, gain=None, dark=0.0, row_offsets=None,
                   min_columns=5, max_overlap=None, min_score=0.9):
    """Where neighbouring strips sit relative to each other, for strips that OVERLAP, by registering the tissue both
    show to a fraction of a pixel (built 2026-12-29; DH: "it would be good to optimize the seam overlap calculation
    rather than simply turning it off").

    Why another method. refine_seams did this before and was biased by -1.6 um, seam_fit (column matching) is right
    within 0.2 to 0.5 um but needs about 7 um of shared tissue and scatters when it is given few frames, and
    fit_seams_falloff is steady per seam but disagrees from seam to seam by more than a um. Four things are done
    differently here, each of which removes a bias that was measured (tmp/seam_register_dev.py, _dev2.py):
      1. NO FILTER ACROSS COLUMNS. A column is compared by its profile along y only, high-passed along y, with each
         line parity demeaned on its own. refine_seams high-passed each strip in 2-D on a canvas where the strip ends
         in the dark level, which left an edge transient exactly in the overlap: the cause of its -1.6 um.
      2. NO CANVAS. One strip's columns are read at the other strip's raw column positions (the pixel model): a
         single interpolation between columns half a pixel apart, done in both directions and averaged.
      3. NOISE CANNOT RAISE THE SCORE. Every correlation is taken between the two ``halves`` (means of different
         frames) and divided by the columns' own agreement between the halves, pooled over columns before the
         ratio. A score of 1 means the two strips show the same tissue. Lines are weighted by the inverse of the
         noise variance that the start-of-sweep ramp implies: the two strips of a seam are dim on OPPOSITE line
         parities, so for a matched pair of columns one parity is usually clean.
      4. EVERY CANDIDATE OVERLAP IS JUDGED ON THE SAME COLUMNS: the band of each strip next to the seam, read
         against the other strip. Comparing "whatever the candidate makes both strips show" rests small candidates
         on few columns, whose noisier scores win too often: a bias toward small overlaps that grows with noise
         (-0.4 to -0.7 um at noise SD 0.5 in the first draft). A band only allows overlaps at least as deep as
         itself, so there are two stages: a shallow band (``min_columns`` columns) over the whole range, then the
         deepest band the first answer allows, tried within three edge pixels of it.

    What it measured (2026-12-29). Synthetic strips, known overlap of 3 to 8 um: error 0.00 +- 0.12 to 0.34 um at
    low noise and within 0.3 um at noise SD 0.5, against +0.17 to +0.87 um for column matching (which trusted few
    seams below 7 um) and -1.6 um for the old refinement. Cadbury20221016d152643tUTC, four independent samples of
    1,600 frames: 7.03, 6.93, 6.90, 6.88 um at the four seams, repeating within 0.02 to 0.14 um, and the same
    within 0.2 um in the first, middle and last third of the recording. Column matching gave 7.13, 7.15, 6.99, 6.76
    on those samples and 7.56, 7.35, 7.24, 6.70 on the 300 frames a reshape used.

    What it cannot do. Strips that only touch or leave a gap share no tissue: the score then falls from the
    shallowest overlap on, nothing is "found", and the seam comes back NaN (Curly20231103d162355tUTC: no seam found,
    scores of 0.1). fit_seams_falloff is the estimate for those. Overlaps under about three edge pixels (2 um at
    1 um pixels) are at its limit.

    ``halves``: (2, n_strips, rows, n_px), frame_halves of RAW frames. ``gain`` (edge_gain) and ``dark``: the
    start-of-sweep ramp, divided out as in fit_seams. ``row_offsets``: per seam, how many rows the left strip's
    content sits below the right strip's (fit_seams' value; default none). ``max_overlap``: the largest overlap
    tried (default a quarter of the strip). ``min_score``: below this the strips are taken not to share tissue.
    Returns (overlaps, found, fits): overlaps in the units of ``width`` with NaN where nothing was found, ``found``
    bool per seam, and per seam a dict with the score, the band and the score curves."""
    halves = np.asarray(halves, np.float64)
    n_strips, rows, n_px = halves.shape[1:]
    gain = np.ones((2, n_px)) if gain is None else np.asarray(gain, float)
    img = halves - dark
    img[:, :, 0::2] /= gain[0]
    img[:, :, 1::2] /= gain[1]
    cell_px = max(4, int(round(12.0 / yres)))
    img = img - ndimage.gaussian_filter1d(img, max(8.0, 2.5 * cell_px), axis=2, mode='nearest')
    for parity in (0, 1):                                     # the bright/dim alternation of lines is a parity mean
        img[:, :, parity::2] -= img[:, :, parity::2].mean(2, keepdims=True)
    pos = pixel_positions(n_px, fill_fraction_temporal, width)
    from_edge = 0.5 * width - np.abs(pos)
    edge_px = float(pixel_sizes(n_px, fill_fraction_temporal, width)[0])
    step, local = edge_px / 10.0, 3.0 * edge_px
    max_overlap = 0.25 * width if max_overlap is None else float(max_overlap)
    inv_var = 1.0 / np.clip(gain, 0.05, None) ** 2            # noise variance of a line once the ramp is divided out
    k = np.arange(n_px, dtype=float)

    def at(values, x):
        """columns of ``values`` (..., n_px) read at strip-centred positions x (held at the outermost column)"""
        idx = np.interp(x, pos, k)
        i0 = np.clip(np.floor(idx).astype(int), 0, n_px - 2)
        f = idx - i0
        return values[..., i0] * (1.0 - f) + values[..., i0 + 1] * f

    def score(a, va, b, vb):
        """weighted, noise-corrected similarity of matching columns: a, b (2, rows, n); va, vb (2 parities, n)"""
        cross = rel_a = rel_b = 0.0
        for p in (0, 1):
            w = 1.0 / (va[p] + vb[p])
            a0, a1, b0, b1 = a[0, p::2], a[1, p::2], b[0, p::2], b[1, p::2]
            cross += 0.5 * np.sum(w * (a0 * b1 + a1 * b0))
            rel_a += np.sum(w * a0 * a1)
            rel_b += np.sum(w * b0 * b1)
        return float(cross / np.sqrt(rel_a * rel_b)) if rel_a > 0 and rel_b > 0 else np.nan

    def peak(tried, values):
        if not np.isfinite(values).any():
            return np.nan, np.nan, False
        j = int(np.nanargmax(values))
        best, inside = float(tried[j]), 0 < j < len(tried) - 1
        if inside:
            denom = values[j - 1] - 2 * values[j] + values[j + 1]
            best += float(step * 0.5 * (values[j - 1] - values[j + 1]) / denom) if denom < 0 else 0.0
        return best, float(values[j]), inside

    band1 = float(np.sort(from_edge[pos > 0])[min(min_columns, n_px // 4) - 1]) + 1e-9
    row_offsets = np.zeros(n_strips - 1) if row_offsets is None else np.asarray(row_offsets, float)
    overlaps, found, fits = [], [], []
    for i in range(n_strips - 1):
        dy = float(row_offsets[i]) if np.isfinite(row_offsets[i]) else 0.0
        left = shift_rows(img[:, i], -dy)                     # left row r + dy matches right row r
        m = int(6 + np.ceil(abs(dy)))
        m += m % 2                                            # keep the line parity of row 0
        left, right = left[:, m:rows - m], img[:, i + 1][:, m:rows - m]
        # Moved by an odd number of rows, the left strip's even lines sit on odd rows.
        inv_left = inv_var[::-1] if int(round(dy)) % 2 else inv_var

        def curve(band, lo, hi):
            A = np.flatnonzero((pos > 0) & (from_edge <= band))   # the left strip's band at its right edge
            B = np.flatnonzero((pos < 0) & (from_edge <= band))   # the right strip's band at its left edge
            tried = np.arange(lo, hi + 0.5 * step, step)
            values = np.empty(len(tried))
            for j, ov in enumerate(tried):
                spacing = width - ov
                xa, xb = pos[A] - spacing, pos[B] + spacing       # where the band columns sit in the other strip
                s1 = score(left[..., A], inv_left[:, A], at(right, xa), at(inv_var, xa))
                s2 = score(at(left, xb), at(inv_left, xb), right[..., B], inv_var[:, B])
                values[j] = 0.5 * (s1 + s2)
            return tried, values, len(A)

        tried, values, n_cols = curve(band1, band1, max_overlap)
        best, value, inside = peak(tried, values)
        fit = {'overlap': best, 'score': value, 'found': bool(inside and value >= min_score), 'band': band1,
               'columns': n_cols, 'curve': (tried, values), 'stage': 1, 'dy': dy}
        if fit['found']:
            band2 = max(band1, best - local)
            if band2 > band1 + 1e-6:
                tried2, values2, n2 = curve(band2, band2, min(max_overlap, best + local))
                best2, value2, inside2 = peak(tried2, values2)
                if inside2 and value2 >= min_score:
                    fit.update(overlap=best2, score=value2, band=band2, columns=n2, curve2=(tried2, values2), stage=2)
        overlaps.append(fit['overlap'] if fit['found'] else np.nan)
        found.append(fit['found'])
        fits.append(fit)
    return np.array(overlaps), np.array(found, bool), fits


SEAM_FRAMES = 1600        # raw frames read for the seam estimates that take two halves ('falloff', 'register', 'auto')


def plan_session(session, mean_strips=None, mode='crossfade', seam='auto', pixel=None, min_agreement=0.7,
                 on_disagreement='warn', n_frames=300, subpixel=True, ramp='select', dark=None,
                 fill_fraction='header', ramp_threshold=RAMP_THRESHOLD, refine=False):
    """The stitch plan for a session. Every ``seam`` method but 'nominal' and a number MEASURES the seams from this
    recording's own frames; none uses the overlap that was set by hand (DH, 2026-12-29: that one "was estimated by
    eye but not very carefully set"). All of them work on MEAN images of raw frames sampled over the whole recording,
    never on single frames: 'fit' on the mean of ``n_frames`` (300) frames, the others on the two means of the even
    and of the odd frames of SEAM_FRAMES (1,600) frames (frame_halves), whose noise is independent.
      'auto'      (default since 2026-12-29, DH's decision) ONE RULE FOR EVERY RECORDING: the seams are registered
                  ('register'), and a recording in which no seam shows shared tissue (registration score under 0.9 at
                  every seam: strips that only touch or leave a gap) gets the one spacing of 'falloff'.
                  ``info['seam_method']`` and the movie's *_stitch.json say which of the two a recording got.
                  For a methods section: "The offset between neighboring strips was measured in each recording from
                  two independent mean images (even and odd frames of 1,600 raw frames sampled across the recording).
                  Where neighboring strips imaged the same tissue, their overlap was the offset that maximized the
                  noise-corrected correlation between the columns of the two strips next to the seam. In recordings
                  whose strips shared no tissue (peak correlation below 0.9 at every seam), one spacing for all seams
                  was taken from how the similarity of columns declines with their distance within a strip: the
                  spacing at which columns on opposite sides of a seam are as similar as that decline predicts."
      'register'  every seam by registering the shared tissue to a fraction of a pixel (register_seams, built
                  2026-12-29): unbiased on synthetic strips for overlaps of 3 um and more, and the four seams of
                  Cadbury20221016d152643tUTC come out at 6.9 to 7.0 um, repeating within 0.14 um. A seam where no
                  shared tissue is found takes the median of the others, with a warning. Reads SEAM_FRAMES raw frames.
      'falloff'   ONE overlap for all seams from the fall-off of texture similarity with distance, which also works
                  for strips that only touch or leave a gap (fit_seams_falloff and pooled_falloff). Reads raw frames.
      'fit'       (the default until 2026-12-29) every seam by matching the columns the two strips share (seam_fit).
                  Needs about 7 um of shared tissue; reads high by 0.2 to 0.5 um and scatters by as much on the 300
                  frames used here.
      'nominal'   the header's layout (no overlap).
      a number    an overlap in um used for every seam (negative: a gap).
    ``subpixel=False`` rounds the measured positions to whole output pixels and rows.
    ``refine``: OFF by default since 2026-12-29. True moves each seam found by 'fit' to where its two copies agree
    best (refine_seams). That step was the default until then and is BIASED: on synthetic strips with a known overlap
    of 7 to 8 um it lands 1.6 um too low (tmp/seam_estimators_synthetic.py), and on Cadbury20221016d152643tUTC it
    moved the seams from about 7 um, which column matching, the fall-off method and the registration all measure,
    down to 5.0 to 5.7 um. register_seams is the unbiased version of the same idea.
    ``pixel``: the canvas pixel size along x (default:
    the pixel size along y, so that pixels are square). ``ramp``: what the stitched movie does about the
    start-of-sweep brightness ramp, 'select' (default: never rescale, take the full-brightness copy where there is
    one), 'lines' or 'drop' (drop the dimmed samples that are left, see stitch_plan; ``ramp_threshold`` says what
    counts as dimmed), 'correct' (flat-field every frame), or 'none'. The ramp is MEASURED in every mode, because the
    seams cannot be found without it. That measurement only touches the mean image used to place the strips.
    ``fill_fraction``: the temporal fill fraction of the sinusoid model. 'header' (default) is the recording's own
    value, read from the raw file's header whenever the file is here, with the backups and their warnings of
    resolve_fill_fraction; 'measure' takes it from the texture of raw frames (measure_fill_fraction: a check at fine
    pixels, not reliable at 3 um pixels), a number is used as given.
    Returns (plan, info)."""
    s = scan_settings(session)
    w = int(s['strip_px'][0])
    width, yres, f_header = float(s['strip_um'][0]), float(s['resolution_umpx'][1]), float(s['fill_fraction_temporal'])
    if fill_fraction is None or fill_fraction == 'header':
        f_t, f_source = f_header, s['fill_fraction_source']       # 'raw file header' whenever the raw file is here
    elif fill_fraction == 'measure':
        f_t, f_source = measure_fill_fraction(session, max(n_frames, 400))['fill_fraction'], 'measured from the texture'
    else:
        f_t, f_source = float(fill_fraction), 'given'
    pixel = yres if pixel is None else float(pixel)
    if mean_strips is None:
        mean_strips = read_strips(session, n_frames).mean(0)
    line_offset = strip_line_offset(mean_strips)                # the middle of the strips, NOT whole strips
    n = mean_strips.shape[0]
    ramp = ramp_mode(ramp)
    dark = dark_level(session) if dark is None else float(dark)
    gain = edge_gain(mean_strips, dark)
    fits, trusted = None, None
    seam_method = seam if isinstance(seam, str) else 'given'
    if seam == 'fit':
        overlaps, rows, fits, trusted = fit_seams(mean_strips, f_t, width, yres, gain=gain, dark=dark)
    elif seam in ('falloff', 'register', 'auto'):
        halves = frame_halves(read_strips(session, max(n_frames, SEAM_FRAMES)))
        found = np.zeros(n - 1, bool)
        if seam in ('register', 'auto'):
            # Registration of the shared tissue (register_seams). The row offset comes from the column matching,
            # which measures it wherever the strips share columns; its warning about seams it cannot fit is not
            # this method's to give.
            mean_halves = halves.mean(0)
            seam_gain = edge_gain(mean_halves, dark)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                _, rows_fit, _, rows_ok = fit_seams(mean_halves, f_t, width, yres, gain=seam_gain, dark=dark)
            rows = np.where(rows_ok, rows_fit, 0.0)
            per_seam, found, fits = register_seams(halves, f_t, width, yres, gain=seam_gain, dark=dark, row_offsets=rows)
            trusted = found
            if found.all():
                overlaps = per_seam
            elif found.any():
                fill = float(np.median(per_seam[found]))
                warn('registration found no shared tissue at seam(s) %s (score %s): using the median of the other '
                     'seams, %.2f, there' % (', '.join('%d|%d' % (i, i + 1) for i in np.flatnonzero(~found)),
                                             ', '.join('%.2f' % fits[i]['score'] for i in np.flatnonzero(~found)), fill))
                overlaps = np.where(found, per_seam, fill)
            elif seam == 'register':
                warn('registration found no shared tissue at any seam (scores %s): the strips touch or leave a gap. '
                     "Using the header layout (an overlap of 0). seam='auto' or 'falloff' measures such seams."
                     % ', '.join('%.2f' % f['score'] for f in fits))
                overlaps = np.zeros(n - 1)
        if seam == 'falloff' or (seam == 'auto' and not found.any()):
            # No tissue shared (or 'falloff' asked for): ONE overlap for all seams from the fall-off of similarity.
            per_seam, rows, fits = fit_seams_falloff(halves, f_t, width, yres, gain=gain, dark=dark)
            pooled, _ = pooled_falloff(fits)
            trusted = np.isfinite(per_seam)
            if not np.isfinite(pooled):
                warn('the fall-off seam estimate failed at every seam: using the header layout (an overlap of 0)')
                pooled = 0.0
            overlaps = np.full(n - 1, pooled)
            # A row offset is believed only where the two strips show the same tissue (similarity near 1 across the
            # seam). Where they leave a gap the best row offset is a weak maximum and came out inconsistent from
            # seam to seam on Curly20231103d162355tUTC, so the header's value (none) stands.
            rows = np.array([r if f['peak'] is not None and f['peak'] >= 0.8 else 0.0 for r, f in zip(rows, fits)])
        if seam == 'falloff' or (seam == 'auto' and not found.any()):
            seam_method = 'falloff'
        else:
            seam_method = 'register' if found.any() else 'header'
    else:
        overlaps = np.full(n - 1, 0.0 if seam == 'nominal' else float(seam))
        rows = np.zeros(n - 1)
    if refine and subpixel and seam == 'fit':
        overlaps, rows, _ = refine_seams(mean_strips, f_t, width, pixel, overlaps, rows, line_offset, gain, dark)
    if not subpixel:
        overlaps, rows = np.round(overlaps / pixel) * pixel, np.round(rows)
    plan = stitch_plan(w, f_t, width, overlaps, pixel, mode, rows, line_offset, gain, dark, ramp, ramp_threshold)
    agreement = overlap_agreement(mean_strips, plan)
    bad = check_overlap_agreement(agreement, mode, min_agreement, on_disagreement)
    return plan, {'settings': s, 'mean_strips': mean_strips, 'fits': fits, 'trusted': trusted, 'agreement': agreement,
                  'seam_method': seam_method,
                  'disagree': bad, 'line_offset': line_offset, 'gain': gain, 'dark': dark, 'ramp': ramp,
                  'fill_fraction_temporal': float(f_t), 'fill_fraction_source': f_source,
                  'fill_fraction_header': f_header,
                  'ramp_left': ramp_left_in(plan, mean_strips.shape[-2]),
                  'ramp_left_before': ramp_left_in(plan, mean_strips.shape[-2], after_fill=False)}


def ramp_left_in(plan, rows, after_fill=True):
    """How much of the start-of-sweep dimming is still in the stitched plane, (rows, n_canvas): the brightness of each
    canvas pixel relative to full brightness, 1 = none left. 1 everywhere with ramp 'correct'. For ramp 'lines' and
    'drop' this is the plane AFTER the dimmed samples were dropped (a filled pixel has its neighbours' brightness, an
    emptied column is NaN); ``after_fill=False`` gives the plane before that step, which is what decides which
    samples are dropped."""
    if plan['ramp'] == 'correct':
        return np.ones((rows, plan['n_canvas']), np.float32)
    light = np.zeros((rows, plan['n_canvas']), np.float32)
    for i, (r_even, r_odd) in enumerate(plan['matrices']):
        own = np.empty((rows, plan['n_canvas']), np.float32)
        own[0::2], own[1::2] = r_even @ plan['gain'][0], r_odd @ plan['gain'][1]
        if plan['ramp'] in SELECTING:
            own[0::2] *= plan['prefer'][i][0]
            own[1::2] *= plan['prefer'][i][1]
        light += shift_rows(own, plan['row_shift'][i])
    left = light / gain_collected(plan, rows)
    if after_fill and plan['ramp'] in ('lines', 'drop'):
        left = drop_dimmed(left.astype(np.float32), plan)
    return left


# ------------------------------------------------------------------------------------------------------- report ----
def analyse(session, n_frames=300, seed=0):
    s = scan_settings(session)
    w, h = int(s['strip_px'][0]), int(s['strip_px'][1])
    width, yres = float(s['strip_um'][0]), float(s['resolution_umpx'][1])
    f_t = s['fill_fraction_temporal']
    strips = read_strips(session, n_frames, seed=seed)
    cell_px = max(4, int(round(12.0 / yres)))                         # a cell body is about 12 um
    lags = tuple(sorted({max(2, int(round(cell_px * q))) for q in (0.5, 0.75, 1.0, 1.5)}))
    dmax = int(min(h // 4, max(16, 4 * cell_px)))
    sigma = max(8.0, 2.5 * cell_px)
    kw = dict(sigma=sigma, lags=lags, dmax=dmax)
    raw_profile, raw_by_strip = pixel_size_profile(strips, yres, **kw)
    best, grid, res = fit_fill_fraction(raw_profile, w)
    n_iso = int(round(width / yres))                                  # evenly spaced, square pixels
    mean_raw = strips.mean(0)
    bidi = [bidirectional_offset(m[:, int(round(0.2 * w)):int(round(0.8 * w))]) for m in mean_raw]   # strip_line_offset
    und = undistort(strips, f_t, n_iso, line_offset=float(np.median(bidi)))
    und_profile, und_by_strip = pixel_size_profile(und, yres, **kw)
    mean_und = und.mean(0)
    seams_model, seams_even = [], []
    margin = int(min(w // 4, max(20, 3 * cell_px)))
    hp = highpass(mean_raw, sigma)
    for i in range(strips.shape[1] - 1):
        seams_model.append(seam_fit(hp[i], hp[i + 1], f_t, width, margin))
        seams_even.append(seam_fit(hp[i], hp[i + 1], 0.0, width, margin))
    return {'settings': s, 'strips_shape': strips.shape, 'lags': lags, 'dmax': dmax, 'sigma': sigma,
            'raw_profile': raw_profile, 'raw_by_strip': raw_by_strip, 'und_profile': und_profile,
            'und_by_strip': und_by_strip, 'best_fill_fraction': best, 'ff_grid': grid, 'ff_residual': res,
            'n_iso': n_iso, 'mean_raw': mean_raw, 'mean_und': mean_und, 'bidi': bidi,
            'seams_model': seams_model, 'seams_even': seams_even, 'margin': margin}


def report(session, out_png=None, n_frames=300):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    slug = sessionio.session_slug(session)
    r = analyse(session, n_frames)
    s = r['settings']
    w = int(s['strip_px'][0])
    width, yres, f_t = float(s['strip_um'][0]), float(s['resolution_umpx'][1]), s['fill_fraction_temporal']
    nominal = width / w
    model = pixel_sizes(w, f_t, width)
    print('%s | %d strips of %d x %d px, %.1f um wide, nominal pixel %.3f x %.3f um' % (slug, s['n_strips'], w, s['strip_px'][1], width, nominal, yres))
    print('scan settings: uniform sampling %s | fill fraction temporal %.4f, spatial %.5f (sin(pi/2 * temporal) = %.5f) | '
          'bidirectional %s | line phase %.3g s | sample rate %.0f Hz | resonant %.1f Hz'
          % (s['uniform_sampling'], f_t, s['fill_fraction_spatial'], np.sin(0.5 * np.pi * f_t), s['bidirectional'],
             s['line_phase'], s['sample_rate'], s['resonant_scanner_frequency']))
    print('model: pixel size %.2f um at the strip centre, %.2f um at the edges (ratio %.2f); largest position error if '
          'pixels are taken as evenly spaced: %.1f um'
          % (model.max(), model.min(), model.max() / model.min(),
             np.max(np.abs(pixel_positions(w, f_t, width) - pixel_positions(w, 0.0, width)))))
    print('raw frames used: %s (frames, strips, rows, columns), unregistered | ruler lags %s px, reference y-lags to %d px'
          % (r['strips_shape'], r['lags'], r['dmax']))
    print('\nMEASURED local x pixel size from texture (um), median over strips, by position within the strip (interior):')
    print('      u      raw frames   model     after undistorting (target %.2f)' % (width / r['n_iso']))
    c_raw, v_raw = binned(r['raw_profile'], 13)
    c_und, v_und = binned(r['und_profile'], 13)
    ratios = []
    for c, v, v2 in zip(c_raw, v_raw, v_und):
        mod = float(np.interp(c, np.arange(w), model))
        ratios.append(v / mod)
        print('   %+.2f      %.2f        %.2f      %.2f' % ((c - w / 2) / (w / 2), v, mod, v2))
    print('measured / model over the interior: median %.2f (range %.2f to %.2f) | after undistorting: median %.2f um, '
          'range %.2f to %.2f' % (np.median(ratios), np.min(ratios), np.max(ratios), np.nanmedian(v_und), np.nanmin(v_und), np.nanmax(v_und)))
    print('centre-to-edge ratio of the measured pixel size: raw %.2f, model %.2f, after undistorting %.2f (1 = evenly spaced)'
          % (flatness(r['raw_profile']), flatness(model), flatness(r['und_profile'])))
    print('per strip, raw:          %s' % ' '.join('%.2f' % flatness(p) for p in r['raw_by_strip']))
    print('per strip, undistorted:  %s' % ' '.join('%.2f' % flatness(p) for p in r['und_by_strip']))
    print('fill fraction whose sinusoid best matches the measured profile shape: %.2f (file header: %.3f)' % (r['best_fill_fraction'], f_t))
    print('\nodd/even line offset per strip (raw px): %s | median %+.2f' % (' '.join('%+.2f' % b for b in r['bidi']), np.median(r['bidi'])))
    print('\nseams: where each strip sits relative to its left neighbour (overlap in um; nominal is 0):')
    for i, (sm, se) in enumerate(zip(r['seams_model'], r['seams_even'])):
        print('   strips %d|%d: peak r %.2f, %d matched column pairs | sinusoid model: overlap %5.1f um (row blocks %s), scatter %.2f px | '
              'evenly spaced pixels: overlap %5.1f um, scatter %.2f px'
              % (i, i + 1, sm['peak'], sm['n_pairs'], sm['overlap'], ' '.join('%.1f' % o for o in sm['overlap_parts']), sm['misfit'],
                 se['overlap'], se['misfit']))
    ov = np.array([sm['overlap'] for sm in r['seams_model']])
    print('   sinusoid model: median overlap %.1f um = %.1f%% of the strip width (seam-to-seam range %.1f to %.1f um) | '
          'median scatter of the matches %.2f px vs %.2f px for evenly spaced pixels'
          % (np.nanmedian(ov), 100 * np.nanmedian(ov) / width, np.nanmin(ov), np.nanmax(ov),
             np.nanmedian([s_['misfit'] for s_ in r['seams_model']]), np.nanmedian([s_['misfit'] for s_ in r['seams_even']])))

    fig, ax = plt.subplots(2, 3, figsize=(17, 10))
    k = np.arange(w)
    ax[0, 0].plot(k, model, 'k-', lw=2, label='model: uniform sampling in time, fill fraction %.3f' % f_t)
    ax[0, 0].axhline(nominal, color='0.5', ls='--', label='assumed so far: evenly spaced (%.2f um)' % nominal)
    for p in r['raw_by_strip']:
        ax[0, 0].plot(k, p, '.', ms=2, color='tab:blue', alpha=0.35)
    ax[0, 0].plot(k, ndimage.uniform_filter1d(np.nan_to_num(r['raw_profile'], nan=np.nanmedian(r['raw_profile'])), 7), '-',
                  color='tab:blue', lw=2, label='measured from texture, raw frames (all strips)')
    ax[0, 0].set_xlabel('pixel within the strip (resonant axis)'); ax[0, 0].set_ylabel('local pixel size along x (um)')
    ax[0, 0].set_title('pixel size across a strip: centre %.2f um, edges %.2f um in the model' % (model.max(), model.min()), fontsize=10)
    ax[0, 0].legend(fontsize=8); ax[0, 0].set_ylim(0, None)
    ku = np.arange(r['n_iso'])
    for p in r['und_by_strip']:
        ax[0, 1].plot(ku, p, '.', ms=2, color='tab:green', alpha=0.35)
    ax[0, 1].plot(ku, ndimage.uniform_filter1d(np.nan_to_num(r['und_profile'], nan=np.nanmedian(r['und_profile'])), 7), '-',
                  color='tab:green', lw=2, label='measured after undistorting with the header fill fraction')
    ax[0, 1].axhline(width / r['n_iso'], color='k', ls='--', label='target: %.2f um everywhere' % (width / r['n_iso']))
    ax[0, 1].set_xlabel('pixel within the undistorted strip'); ax[0, 1].set_ylabel('local pixel size along x (um)')
    ax[0, 1].set_title('after undistorting: centre-to-edge ratio %.2f (was %.2f)' % (flatness(r['und_profile']), flatness(r['raw_profile'])), fontsize=10)
    ax[0, 1].legend(fontsize=8); ax[0, 1].set_ylim(0, ax[0, 0].get_ylim()[1])
    ax[0, 2].plot(r['ff_grid'], r['ff_residual'], 'k-')
    ax[0, 2].axvline(f_t, color='tab:red', ls='--', label='file header: %.3f' % f_t)
    ax[0, 2].axvline(r['best_fill_fraction'], color='tab:blue', ls=':', label='best match to the data: %.2f' % r['best_fill_fraction'])
    ax[0, 2].set_xlabel('assumed temporal fill fraction (0 = evenly spaced pixels)')
    ax[0, 2].set_ylabel('misfit of the sinusoid profile shape to the measured one')
    ax[0, 2].set_title('which sinusoid do the data ask for?', fontsize=10); ax[0, 2].legend(fontsize=8)
    mid = r['mean_raw'].shape[0] // 2
    hh = r['mean_raw'].shape[1]
    rows = slice(hh // 2 - min(hh // 2, 2 * w), hh // 2 + min(hh // 2, 2 * w))
    for a_, img, title in ((ax[1, 0], r['mean_raw'][mid], 'raw strip %d (mean of raw frames): pixels evenly spaced in TIME' % mid),
                           (ax[1, 1], r['mean_und'][mid], 'same strip undistorted: pixels evenly spaced in SPACE')):
        v = np.percentile(img[rows], [1, 99.7])
        a_.imshow(img[rows], cmap='gray', vmin=v[0], vmax=v[1], aspect=(width / img.shape[1]) / yres, interpolation='nearest')
        a_.set_title(title, fontsize=10); a_.set_xlabel('x (pixels)'); a_.set_ylabel('y (pixels)')
    sm = max(r['seams_model'], key=lambda d: d['peak'])
    i = r['seams_model'].index(sm)
    im = ax[1, 2].imshow(sm['matrix'], cmap='magma', origin='lower', vmin=0, vmax=max(0.3, sm['matrix'].max()),
                         extent=[-0.5, r['margin'] - 0.5, w - r['margin'] - 0.5, w - 0.5], aspect='auto')
    b = np.arange(r['margin'])
    for f_, sp, col, lab in ((f_t, sm['spacing'], 'w', 'same tissue, sinusoid model'),
                             (0.0, r['seams_even'][i]['spacing'], 'lime', 'same tissue, evenly spaced pixels')):
        pp = pixel_positions(w, f_, width)
        ax[1, 2].plot(b, np.interp(pp[b] + sp, pp, np.arange(w), left=np.nan, right=np.nan), '-', color=col, lw=1.4, label=lab)
    ax[1, 2].set_ylim(w - r['margin'] - 0.5, w - 0.5)
    ax[1, 2].legend(fontsize=7, loc='lower right')
    ax[1, 2].set_xlabel('column of strip %d (its left edge)' % (i + 1)); ax[1, 2].set_ylabel('column of strip %d (its right edge)' % i)
    ax[1, 2].set_title('seam %d|%d: which columns image the same tissue (overlap %.1f um)' % (i, i + 1, sm['overlap']), fontsize=10)
    fig.colorbar(im, ax=ax[1, 2], fraction=0.046, label='correlation along y')
    fig.suptitle('%s: geometry of the mROI strips along the resonant axis (%d raw frames)' % (slug, r['strips_shape'][0]), fontsize=12)
    fig.tight_layout()
    out_png = out_png or paths.output('mroi_geometry_%s_%s.png' % (slug, STAMP))
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=110); plt.close(fig)
    print('\nsaved %s' % out_png)
    return r


def stitch_movie(strips_by_frame, plan, chunk=200):
    """Stitch a whole movie: ``strips_by_frame`` is a sequence of n_strips arrays (frames, rows, n_px), e.g. views into
    the raw recording. Returns float32 (frames, rows, n_canvas). Works through the frames in chunks."""
    n_frames, rows = strips_by_frame[0].shape[:2]
    out = np.empty((n_frames, rows, plan['n_canvas']), np.float32)
    for f0 in range(0, n_frames, chunk):
        block = np.stack([np.asarray(s[f0:f0 + chunk], np.float32) for s in strips_by_frame], axis=1)
        out[f0:f0 + chunk] = stitch(block, plan)
    return out


def cut_and_butt(mean_strips, overlap_px):
    """The stitching used so far (reshape_mrois_to_planes.py --overlap N): drop N RAW pixels per seam, half from each
    strip, and butt the rest together. No undistortion, no row offset, the same N everywhere."""
    n, w = len(mean_strips), mean_strips[0].shape[1]
    lo, hi = int(np.ceil(overlap_px / 2)), int(np.floor(overlap_px / 2))
    parts = []
    for i, s in enumerate(mean_strips):
        if i == 0:
            parts.append(s[:, :w - hi])
        elif i < n - 1:
            parts.append(s[:, lo:lo + w - overlap_px])
        else:
            parts.append(s[:, lo:])
    return np.concatenate(parts, axis=1)


# ------------------------------------------------------------- where the columns of an EXISTING plane really sit ----
# Every extraction made so far ran on a cut-and-butt plane: raw strip columns side by side, evenly spaced in TIME. ROI
# positions were then taken as column x nominal pixel size, which is wrong by up to 9.4% of the half strip width and
# periodic with the strip. The functions below give the true x of every plane column, so that positions of EXISTING
# ROIs can be corrected without touching the movie or the extraction. The slow (y) axis needs nothing.
def cut_and_butt_columns(n_strips, n_px, overlap_px):
    """For every column of a plane made by ``reshape_mrois_to_planes.py --overlap N`` (N raw pixels cut per seam, half
    from each strip, the rest butted together): the strip it came from and its RAW pixel index within that strip.
    Returns (strip, raw_px), int arrays of length n_strips * n_px - (n_strips - 1) * N."""
    overlap_px = int(overlap_px)
    lo, hi = int(np.ceil(overlap_px / 2)), int(np.floor(overlap_px / 2))
    strip, raw = [], []
    for i in range(n_strips):
        first = 0 if i == 0 else lo
        last = n_px if (i == n_strips - 1 and i > 0) else n_px - hi
        raw.append(np.arange(first, last))
        strip.append(np.full(last - first, i))
    return np.concatenate(strip), np.concatenate(raw)


def plane_columns_um(n_strips, n_px, fill_fraction_temporal, width, overlap_px=0, left_edges=None):
    """True position along x of every column of a cut-and-butt plane, with the sinusoid undone.

    ``width``: strip width in space. ``left_edges``: where each strip starts (default: edge to edge, the header layout
    of every session so far). ``fill_fraction_temporal = 0`` means the pixels are evenly spaced in space already.
    Returns (x, dx): centre and extent in space of each column, in the units of ``width``. The origin is set so that
    evenly spaced pixels with nothing cut would give exactly ``column * width / n_px``, the nominal position used so
    far, which makes the two directly comparable."""
    strip, raw = cut_and_butt_columns(n_strips, n_px, overlap_px)
    left_edges = np.arange(n_strips) * float(width) if left_edges is None else np.asarray(left_edges, float)
    if len(left_edges) != n_strips:
        raise ValueError('%d left edges for %d strips' % (len(left_edges), n_strips))
    centres = pixel_positions(n_px, fill_fraction_temporal, width)                # strip-centred
    sizes = pixel_sizes(n_px, fill_fraction_temporal, width)
    x = left_edges[strip] + 0.5 * width + centres[raw] - 0.5 * width / n_px
    return x, sizes[raw]


def butted_left_edges(n_strips, n_px, fill_fraction_temporal, width, overlap_px):
    """Left edge of every strip when the columns KEPT by cut-and-butt are contiguous in the tissue: the cut removed
    exactly what neighbouring strips showed twice. Returns (left_edges, overlap), where overlap is the tissue the cut
    columns of one seam covered, i.e. how much neighbouring strips overlap under this assumption."""
    edges = pixel_positions(n_px, fill_fraction_temporal, width, edges=True) + 0.5 * width     # 0 .. width
    lo, hi = int(np.ceil(overlap_px / 2)), int(np.floor(overlap_px / 2))
    step = edges[n_px - hi] - edges[lo]                    # last kept edge of one strip to first kept edge of the next
    return np.arange(n_strips) * step, float(width - step)


def plane_geometry(session, ops, overlaps_um=None, md=None, layout=None):
    """Where the columns of the plane behind one extraction sit in space. ``ops`` is the extraction's suite2p ops.

    An extraction of a cut-and-butt movie gets the sinusoid model: the number of raw pixels cut per seam follows from
    the plane width (and must agree with the ``olapNNpx`` in the movie's name), the temporal fill fraction and the
    strip layout come from the session metadata. An extraction of an ``--undistort`` movie already has evenly spaced
    columns and gets them back unchanged.

    Where the strips sit relative to each other (``layout``):
      'header'  as the header has them: edge to edge in every session so far. Tissue under the cut columns is missing
                from the plane, so positions step across each seam by that much.
      'butted'  the kept columns are contiguous in the tissue: the cut removed exactly what the two strips showed
                twice. This is what the cut was chosen for in recordings from before 2023-05-05, whose strips overlap
                although the header says otherwise (metadata.py: ``md['mrois']['overlap']``; 12 px by hand for
                2022-10-13 to 18, which is 7.0 um of tissue, against 5 to 7 um measured from the seams).
      None      (default) 'header', unless the metadata says the strips overlap. Then neighbours overlap by the
                tissue under the number of pixels MEASURED by hand, which is 'butted' when that many were cut; where
                no number was measured, 'butted' with a warning.
    ``overlaps_um`` overrides both: how much neighbours overlap (one number for all seams, or one per seam; e.g. a
    measured seam, see fit_seams).

    Two things older metadata files do not hold are filled in, and the returned dict says from where:
      fill fraction     the raw file's header when the file is here, else the metadata's copy of it, else from the
                        pixel count of a line or FILL_FRACTION_ASSUMED, both with a warning (resolve_fill_fraction)
      uniform sampling  metadata, else the raw file's header, else assumed True: no session checked so far differs
    The sinusoid can be confirmed from the ROIs themselves, with no raw file: see roi_shape_check.

    Returns a dict: ``x_um`` and ``dx_um`` (centre and width of every column), ``nominal_um`` (column * nominal pixel,
    the positions used so far), ``y_um_per_px``, ``kind`` ('cut_and_butt' or 'undistorted'), and what it was built
    from. Also ``seams_um`` and ``field_edges_um``: where neighbouring strips meet and where the field ends along x,
    in the coordinates of ``x_um`` (for roi_seam_distance). An --undistort movie has them only when the overlaps its
    stitch used are known: from ``overlaps_um`` or from its ``*_stitch.json`` (stitch_record).
    Raises ValueError when the plane cannot be related to the strips."""
    md = sessionio.load_metadata(session) if md is None else md
    lx = int(ops['Lx'])
    res = np.asarray(md['fov']['resolution_umpx'], float).ravel()
    source = sessionio.extraction_source(ops) or ''
    out = {'source': source, 'n_columns': lx, 'y_um_per_px': float(res[1]), 'nominal_um_per_px': float(res[0]),
           'nominal_um': np.arange(lx) * float(res[0])}
    if '_preprocd_undist_' in source:
        pixel = float(res[1])
        record = stitch_record(session, ops)
        if record:
            pixel = float(record['pixel_um'])
        out.update(kind='undistorted', x_um=np.arange(lx) * pixel, dx_um=np.full(lx, pixel), pixel_um=pixel)
        # Where the strips sit on the canvas (stitch_plan): the first strip starts at 0 and column j is centred at
        # (j + 0.5) pixels, so a tissue position is x_um plus half a pixel. Needs the overlaps the stitch used.
        given = overlaps_um if overlaps_um is not None else (record or {}).get('overlaps_um')
        n, strip = md.get('n_strips'), md.get('strip')
        if given is not None and n and strip is not None:
            width = float(np.asarray(strip['size_um'])[0])
            overlaps = np.broadcast_to(np.asarray(given, float), (int(n) - 1,)).copy()
            left_edges = np.concatenate([[0.0], np.cumsum(width - overlaps)])
            if abs(lx * pixel - (left_edges[-1] + width)) <= pixel:       # this layout does make a canvas of this width
                out.update(n_strips=int(n), width_um=width, left_edges=left_edges, overlaps_um=overlaps,
                           seams_um=0.5 * (left_edges[:-1] + width + left_edges[1:]) - 0.5 * pixel,
                           field_edges_um=np.array([0.0, left_edges[-1] + width]) - 0.5 * pixel)
        return out
    n, strip = md.get('n_strips'), md.get('strip')
    if not n or strip is None or not md.get('mrois'):
        raise ValueError('%s: the metadata holds no strip layout, so column positions cannot be corrected'
                         % sessionio.session_slug(session))
    n = int(n)
    w, width = int(np.asarray(strip['size_px'])[0]), float(np.asarray(strip['size_um'])[0])
    cut = n * w - lx
    if n > 1 and (cut < 0 or cut % (n - 1)):
        raise ValueError('%s: a plane %d columns wide cannot come from %d strips of %d px by cutting the same number '
                         'of pixels at every seam' % (sessionio.session_slug(session), lx, n, w))
    overlap_px = cut // (n - 1) if n > 1 else 0
    if n == 1 and cut:
        raise ValueError('%s: the plane is %d columns wide, the one strip has %d' % (sessionio.session_slug(session), lx, w))
    named = re.search(r'_olap(\d+)px', source)
    if named and int(named.group(1)) != overlap_px:
        raise ValueError('%s: the movie %s names %d px per seam, but its width of %d columns means %d'
                         % (sessionio.session_slug(session), source, int(named.group(1)), lx, overlap_px))

    # The raw file's header first, then the metadata's copy of it, then the backups, which warn (resolve_fill_fraction).
    f_t, f_source = resolve_fill_fraction(session, md, n_px=w)
    uniform, u_source = md.get('uniform_sampling'), 'metadata'
    if uniform is None:
        uniform, u_source = (raw_header_scan(session) or {}).get('uniformSampling'), 'raw file header'
    if uniform is None:
        uniform, u_source = True, 'assumed'

    f_model = float(f_t) if uniform else 0.0
    if layout not in (None, 'header', 'butted'):
        raise ValueError("layout must be None, 'header' or 'butted', got %r" % (layout,))
    if overlaps_um is not None:
        overlaps = np.broadcast_to(np.asarray(overlaps_um, float), (n - 1,))
        left_edges, layout = np.concatenate([[0.0], np.cumsum(width - overlaps)]), 'given overlaps'
        out['overlaps_um'] = overlaps.copy()
    else:
        butt_px = overlap_px                       # 'butted' on request: the columns that were kept are contiguous
        if layout is None:
            layout = 'butted' if md['mrois'].get('overlap') else 'header'
            measured = md['mrois'].get('overlap_px')
            if layout == 'butted' and isinstance(measured, (int, np.integer)) and not isinstance(measured, bool):
                # The overlap measured by hand, in raw pixels per seam. Where the plane was cut by fewer pixels (two
                # sessions of 2022-10-14: 12 measured, 2 cut) the tissue between the two is in the plane twice, and
                # its columns get the same position twice, which is right.
                butt_px = int(measured)
            elif layout == 'butted':
                warn('%s: the metadata says the strips overlap but not by how much: the %d px cut per seam are taken '
                     'to be exactly what the strips showed twice, which may be off by a few um per seam'
                     % (sessionio.session_slug(session), overlap_px))
        if layout == 'butted':
            overlap = butted_left_edges(n, w, f_model, width, butt_px)[1]
            left_edges = np.arange(n) * (width - overlap)
            out['overlaps_um'] = np.full(n - 1, overlap)
            out['butted_px'] = int(butt_px)
        else:
            centres = np.array([float(r['center_deg'][0]) for r in md['mrois']['lrsort']]) * float(md['objective_resolution'])
            left_edges = centres - centres[0]
    x, dx = plane_columns_um(n, w, f_model, width, overlap_px, left_edges)
    strip_of, raw_px = cut_and_butt_columns(n, w, overlap_px)
    half = 0.5 * width / w                         # x_um is the tissue position minus half a nominal pixel
    out.update(kind='cut_and_butt', x_um=x, dx_um=dx, n_strips=n, n_px=w, width_um=width, overlap_px=int(overlap_px),
               fill_fraction_temporal=float(f_t), fill_fraction_source=f_source, uniform_sampling=bool(uniform),
               uniform_sampling_source=u_source, left_edges=left_edges, layout=layout, strip=strip_of, raw_px=raw_px,
               seams_um=0.5 * (left_edges[:-1] + width + left_edges[1:]) - half,
               field_edges_um=np.array([left_edges[0], left_edges[-1] + width]) - half)
    return out


def stitch_record(session, ops):
    """The *_stitch.json that reshape_mrois_to_planes.py --undistort wrote for the movie an extraction read
    (pixel size, overlaps of the strips, ...), or None. Looked for among the session's files, then next to the movie
    where the extraction read it (its path in ops)."""
    import json
    name = os.path.splitext(sessionio.extraction_source(ops) or '')[0] + '_stitch.json'
    folders = [session]
    for key in ('h5py', 'tiff_list', 'filelist'):
        value = ops.get(key)
        if isinstance(value, (list, tuple, np.ndarray)):
            value = value[0] if len(value) else None
        if value:
            folders.append(os.path.dirname(str(value)))
            break
    for folder in folders:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            with open(path) as f:
                return json.load(f)
    return None


def column_strip(geometry):
    """The strip (0, 1, ... from the left) that every column of a plane was scanned in. geometry: plane_geometry.

    A cut-and-butt plane keeps whole raw columns, so this is exact. In an --undistort plane the strips are divided at
    the seam positions, which is the middle of each overlap where neighbours were blended. Used by
    neuropil_masks.grown_neuropil_masks(column_strip=...) to keep a neuropil mask inside the ROI's own strip.
    Raises ValueError when the plane's seams are not known (an --undistort movie without its *_stitch.json)."""
    if 'strip' in geometry:
        return np.asarray(geometry['strip'], dtype=int)
    if 'seams_um' in geometry:
        return np.searchsorted(np.asarray(geometry['seams_um'], float), np.asarray(geometry['x_um'], float)).astype(int)
    raise ValueError('the strips of this plane are not known: plane_geometry returned no seams (an --undistort movie '
                     'needs the overlaps of its stitch, from its *_stitch.json or overlaps_um)')


def roi_seam_distance(rois, geometry):
    """Where every ROI sits relative to the seams between neighbouring strips. rois: the suite2p stat array.
    geometry: plane_geometry of the extraction.

    Why: next to a seam the signal of an ROI follows the brain's position (the strip edge and the start-of-sweep ramp
    are there), with opposite signs on the two sides of the seam. Tuning is not biased by it, but trial-to-trial
    measures are: ROIs on the same side of a seam share that signal (mROI_undistort_stitch_study.md, "Are ROIs next
    to a seam trustworthy?"). How close is too close is the caller's choice.

    The position of an ROI is its TRUE centroid along x (every pixel where its column sits), whatever positions the
    analysis uses otherwise. A seam is the middle of the tissue two neighbouring strips share where they overlap, the
    line where they touch, or the middle of the gap between them.

    Returns a dict of per-ROI arrays:
      'seam_um'        distance of the centroid from the nearest seam, in um of tissue (inf when there is one strip)
      'seam_side'      -1 left of that seam, +1 right of it (0 when there is one strip)
      'seam_index'     which seam, counted from the left (-1 when there is one strip)
      'spans_seam'     the mask has pixels on both sides of a seam (cut-and-butt plane: pixels from two strips)
      'field_edge_um'  distance of the centroid from the nearest outer edge of the field along x: the outer edges of
                       the first and the last strip are strip edges too
    Raises ValueError when the geometry does not say where the seams are (an --undistort movie whose stitch record is
    not found): no silent fall back."""
    if 'seams_um' not in geometry:
        raise ValueError('the plane geometry of %s does not say where the strips meet (an --undistort movie needs its '
                         '*_stitch.json, or overlaps_um): seam distances cannot be given' % (geometry.get('source') or 'this movie'))
    x_um, seams = np.asarray(geometry['x_um'], float), np.asarray(geometry['seams_um'], float)
    edges = np.asarray(geometry['field_edges_um'], float)
    cols = [np.asarray(r['xpix'], int) for r in rois]
    cx = np.array([x_um[c].mean() for c in cols], float)
    n = len(cols)
    out = {'field_edge_um': np.minimum(cx - edges[0], edges[1] - cx)}
    if seams.size == 0:
        out.update(seam_um=np.full(n, np.inf), seam_side=np.zeros(n, int), seam_index=np.full(n, -1),
                   spans_seam=np.zeros(n, bool))
        return out
    k = np.argmin(np.abs(cx[:, None] - seams[None, :]), axis=1) if n else np.zeros(0, int)
    signed = cx - seams[k]
    if geometry['kind'] == 'cut_and_butt':
        strip = geometry['strip']
        spans = np.array([strip[c].min() != strip[c].max() for c in cols], bool)
    else:
        spans = np.array([x_um[c].min() < seams[i] < x_um[c].max() for c, i in zip(cols, k)], bool)
    out.update(seam_um=np.abs(signed), seam_side=np.where(signed < 0, -1, 1), seam_index=k, spans_seam=spans)
    return out


def roi_shape_check(rois, geometry, min_px=6, n_bins=8):
    """Does the sinusoid show in the ROIs themselves? No raw data needed. A round cell covers more columns where the
    pixels are small: its width along x relative to its height along y should follow nominal pixel / true pixel, 0.80
    at a strip centre and about 1.85 at the edges for a fill fraction of 0.718.

    This is a SIGN that the model applies to an extraction, not a measurement of it. Masks are drawn by Cellpose at one
    diameter and are pulled towards round, and brain motion mixes strip positions in the mean image they were found
    on, so shapes vary less than the pixel size does: in Cadbury20221016d152643tUTC the slope below is 0.40, while the
    texture ruler on raw frames gives 0.96 of the model (pixel_size_profile).

    Returns a dict: ``slope`` of log(measured width ratio) on log(prediction) (0 = the shapes do not vary across the
    strip, 1 = they vary as much as the pixel size) with its correlation ``r``; the same after each ROI's width is
    measured in true space (``slope_corrected`` = slope - 1); and, in ``n_bins`` bins of distance from the strip
    centre, the ROI count with the median ratio before and after, and the model's prediction."""
    if geometry['kind'] != 'cut_and_butt':
        raise ValueError('the shape check is for extractions of cut-and-butt planes')
    x_um, y_res = geometry['x_um'], geometry['y_um_per_px']
    u_col = (2.0 * geometry['raw_px'] + 1 - geometry['n_px']) / geometry['n_px']     # -1 .. 1 across the strip
    rows = []
    for r in rois:
        xp, yp = np.asarray(r['xpix'], int), np.asarray(r['ypix'], int)
        if len(xp) < min_px or len(np.unique(geometry['strip'][xp])) > 1:       # seam-straddling ROIs: not one shape
            continue
        sy = np.std(yp) * y_res
        sx_nominal, sx_true = np.std(xp) * geometry['nominal_um_per_px'], np.std(x_um[xp])
        if sy <= 0 or sx_nominal <= 0:
            continue
        pred = geometry['nominal_um_per_px'] / np.mean(geometry['dx_um'][xp])
        rows.append((abs(np.mean(u_col[xp])), sx_nominal / sy, sx_true / sy, pred))
    if len(rows) < 20:
        return {'n': len(rows), 'slope': np.nan, 'r': np.nan, 'slope_corrected': np.nan, 'bins': []}
    u, before, after, pred = np.array(rows).T
    slope = float(np.polyfit(np.log(pred), np.log(before), 1)[0])
    slope_c = float(np.polyfit(np.log(pred), np.log(after), 1)[0])
    edges = np.linspace(0, 1, n_bins + 1)
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (u >= lo) & (u < hi)
        if m.any():
            bins.append({'u_lo': float(lo), 'u_hi': float(hi), 'n': int(m.sum()), 'ratio': float(np.median(before[m])),
                         'ratio_corrected': float(np.median(after[m])), 'predicted': float(np.median(pred[m]))})
    return {'n': len(rows), 'slope': slope, 'r': float(np.corrcoef(np.log(pred), np.log(before))[0, 1]),
            'slope_corrected': slope_c, 'bins': bins}


def stitch_report(session, mode='crossfade', seam='auto', n_frames=300, min_agreement=0.7, on_disagreement='warn',
                  subpixel=True, old_overlap_px=None, out_png=None, ramp='select'):
    """Plan and apply the stitching on the mean of sampled raw frames, print what was found, and save a figure that
    compares it with the cut-and-butt stitching used so far."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    slug = sessionio.session_slug(session)
    plan, info = plan_session(session, None, mode, seam, None, min_agreement, on_disagreement, n_frames, subpixel, ramp)
    s, mean_strips = info['settings'], info['mean_strips']
    w, width, yres = int(s['strip_px'][0]), float(s['strip_um'][0]), float(s['resolution_umpx'][1])
    new = stitch(mean_strips, plan)
    if old_overlap_px is None:                                   # what the existing extraction was stitched with
        try:
            ops = np.load(os.path.join(sessionio.find_suite2p_dir(session), 'plane0', 'ops.npy'), allow_pickle=True).item()
            old_overlap_px = int(round((len(mean_strips) * w - int(ops['Lx'])) / (len(mean_strips) - 1)))
        except Exception:                                        # noqa: BLE001
            old_overlap_px = 0
    old = cut_and_butt(mean_strips, old_overlap_px)
    print('%s | overlap mode %s | seams: %s | sub-pixel %s | odd/even line offset %+.2f raw px'
          % (slug, mode, seam, subpixel, info['line_offset']))
    print('stitched plane: %d x %d px of %.2f um = %.1f um wide (cut-and-butt with %d px per seam: %d px, nominally %.1f um)'
          % (new.shape[0], new.shape[1], plan['pixel'], new.shape[1] * plan['pixel'], old_overlap_px, old.shape[1],
             old.shape[1] * width / w))
    print('   seams measured by: %s' % info['seam_method'])
    for i, a in enumerate(info['agreement']):
        fit = info['fits'][i] if info['fits'] else None
        if fit is None:
            detail = ''
        elif 'n_pairs' in fit:                                   # column matching (fit_seams)
            detail = ' (%d matched column pairs, scatter %.2f px, %s)' % (
                fit['n_pairs'], fit['misfit'], 'trusted' if info['trusted'][i] else 'NOT trusted, filled in')
        elif 'score' in fit:                                     # registration (register_seams)
            detail = ' (registration score %.2f on %d columns, %s)' % (
                fit['score'], fit['columns'], 'found' if fit['found'] else 'NO shared tissue found, filled in')
        else:                                                    # fall-off (fit_seams_falloff): one value for all seams
            detail = ' (fall-off, this seam alone %.2f um, largest similarity across it %s)' % (
                fit['overlap'], 'n/a' if fit['peak'] is None else '%.2f' % fit['peak'])
        print('   seam %d|%d: overlap %6.2f um, row offset %+.2f%s | overlap spans %d columns, the two copies correlate %s'
              % (i, i + 1, plan['overlaps'][i], plan['row_shift'][i + 1] - plan['row_shift'][i], detail,
                 a['columns'], 'n/a' if not np.isfinite(a['r']) else '%.2f (even lines %.2f, odd %.2f)' % (a['r'], a['r_even'], a['r_odd'])))
    if info['gain'] is not None:
        g = info['gain']
        print('   start-of-sweep ramp (dark level %.1f): even lines dim over the first %d px of a line (first pixel %.2f), '
              'odd lines over the last %d px (last pixel %.2f)'
              % (info['dark'], int(np.sum(g[0, :w // 2] < 0.9)), g[0, 0], int(np.sum(g[1, w // 2:] < 0.9)), g[1, -1]))
        left = info['ramp_left']
        print('   ramp mode "%s": %s. Dimming left in the stitched plane: %.1f%% of its pixels are below 0.9 of full '
              'brightness, the dimmest at %.2f'
              % (info['ramp'], {'select': 'no value rescaled, full-brightness copy taken where one exists',
                                'lines': 'as select, then every dimmed sample left replaced by the mean of the '
                                         'full-brightness lines above and below it',
                                'drop': 'as select, then every column that still holds a dimmed sample emptied',
                                'correct': 'every frame flat-fielded', 'none': 'gain ignored'}[info['ramp']],
                 100 * float(np.mean(left < 0.9)), float(np.nanmin(left))))
    if info['disagree']:
        print('   WARNING: %d seam(s) disagree below %.2f' % (len(info['disagree']), min_agreement))
    fig, ax = plt.subplots(2, 2, figsize=(16, 11), gridspec_kw={'width_ratios': [2.2, 1]})
    seams_x_new = plan['left_edges'][1:] / plan['pixel']
    k = int(np.nanargmax([a['r'] if np.isfinite(a['r']) else -1 for a in info['agreement']])) if info['agreement'] else 0
    rows = slice(new.shape[0] // 2 - min(new.shape[0] // 2, 110), new.shape[0] // 2 + min(new.shape[0] // 2, 110))
    for r_, img, px, title, seams_x in (
            (0, old, width / w, 'so far: cut %d raw px per seam and butt (pixels evenly spaced in time)' % old_overlap_px,
             np.cumsum([p_ for p_ in ([w - old_overlap_px // 2] + [w - old_overlap_px] * (len(mean_strips) - 2))])),
            (1, new, plan['pixel'], 'undistorted, seams placed to a fraction of a pixel, overlap mode "%s"' % mode, seams_x_new)):
        v = np.percentile(img, [1, 99.7])
        ax[r_, 0].imshow(img, cmap='gray', vmin=v[0], vmax=v[1], aspect=yres / px if False else 'auto', interpolation='nearest',
                         extent=[0, img.shape[1] * px, img.shape[0] * yres, 0])
        for sx in seams_x:
            ax[r_, 0].axvline(sx * px, color='c', lw=0.5, alpha=0.6)
        ax[r_, 0].set_title(title, fontsize=10); ax[r_, 0].set_xlabel('x (um, at each image\'s own pixel size)'); ax[r_, 0].set_ylabel('y (um)')
        c = seams_x[k] * px
        half = 0.45 * width
        cols = slice(max(int((c - half) / px), 0), int((c + half) / px))
        ax[r_, 1].imshow(img[rows, cols], cmap='gray', vmin=v[0], vmax=v[1], aspect=px / yres, interpolation='nearest')
        ax[r_, 1].set_title('zoom on seam %d|%d' % (k, k + 1), fontsize=10); ax[r_, 1].set_xticks([]); ax[r_, 1].set_yticks([])
    fig.suptitle('%s: stitching the mROI strips (mean of %d raw frames), ramp mode "%s"' % (slug, n_frames, info['ramp']),
                 fontsize=12)
    fig.tight_layout()
    out_png = out_png or paths.output('mroi_stitch_%s_mode-%s_seam-%s_ramp-%s_%s.png' % (slug, mode, seam, info['ramp'], STAMP))
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=110); plt.close(fig)
    print('saved %s' % out_png)
    return plan, info, new


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--session', required=True, help='session slug (or a unique prefix of one), or a session folder')
    ap.add_argument('--frames', type=int, default=300, help='raw frames to sample')
    ap.add_argument('--stitch', action='store_true', help='plan and show the stitching instead of the geometry report')
    ap.add_argument('--overlap-mode', default='crossfade', choices=OVERLAP_MODES,
                    help='how the two copies of the tissue in an overlap are combined (see overlap_weights)')
    ap.add_argument('--seam', default='auto',
                    help="'auto' (default: register the shared tissue, and where no seam shows any, one spacing from the "
                         "fall-off of similarity), 'register', 'falloff', 'fit' (match shared columns, the default until "
                         "2026-12-29), 'nominal' (header layout), or an overlap in um")
    ap.add_argument('--no-subpixel', action='store_true', help='round seam positions and row offsets to whole pixels')
    ap.add_argument('--min-agreement', type=float, default=0.7,
                    help='lowest correlation between the two copies in an overlap before a blending mode complains')
    ap.add_argument('--on-disagreement', default='warn', choices=['warn', 'error', 'ignore'])
    ap.add_argument('--ramp', default='select', choices=RAMP_MODES,
                    help="start-of-sweep brightness ramp: 'select' never rescales and takes the full-brightness copy "
                         "where strips overlap, 'correct' flat-fields every frame, 'none' ignores it (see stitch_plan)")
    ap.add_argument('--ramp-checks', action='store_true',
                    help='measure whether the ramp is a fixed, purely multiplicative gain (what --ramp correct assumes)')
    ap.add_argument('--flyback-level', action='store_true',
                    help='measure the additive level (detector offset plus display light) of every raw frame from the '
                         'flyback rows and write output/flyback_level/<slug>_flyback_level_<UTC>.npz, the file the '
                         'optional additive-level subtraction reads (sessionio.load_additive_level)')
    a = ap.parse_args()
    session = a.session if os.path.isdir(a.session) else paths.session(a.session)
    if a.flyback_level:
        level = measure_flyback_level(session)
        slug = sessionio.session_slug(session)
        out = save_flyback_level(paths.output('flyback_level', '%s%s_%s.npz' % (slug, sessionio.FLYBACK_LEVEL_TAG, STAMP)), level)
        mean, base = level['mean'][:, 0], level['baseline'][:, 0]
        print('%s: %d frames, %d flyback samples per frame' % (slug, mean.size, level['n_samples']))
        print('   additive level (flyback mean):       mean %6.1f counts, SD %.2f, range %.1f to %.1f'
              % (mean.mean(), mean.std(), mean.min(), mean.max()))
        print('   detector baseline (histogram peak):  mean %6.1f counts, SD %.2f, range %.1f to %.1f'
              % (base.mean(), base.std(), base.min(), base.max()))
        print('   display light (level - baseline):    mean %6.1f counts, SD %.2f | in ten equal parts of the recording: %s'
              % ((mean - base).mean(), (mean - base).std(), ' '.join('%.1f' % v.mean() for v in np.array_split(mean - base, 10))))
        for name, m in level['movies'].items():
            print('   preprocessed movie %s (%s, written %s) sits %s the raw recording'
                  % (name.split('_preprocd_')[-1], m['dtype'], datetime.fromtimestamp(m['written']).strftime('%Y-%m-%d'),
                     'an UNKNOWN amount above' if np.isnan(m['shift']) else '%+.0f counts above' % m['shift']))
        for name, e in level['extractions'].items():
            print('   extraction %s: F = %.1f x (raw %+.0f)%s' % (name, e['scale'], e['shift'], '' if e['exact'] else ', shift fitted to a whole count'))
        if not level['extractions']:
            print('   no extraction could be related to the raw recording')
        print('saved %s' % out)
    elif a.ramp_checks:
        print_ramp_checks(ramp_checks(session))
    elif a.stitch:
        stitch_report(session, a.overlap_mode, a.seam, a.frames, a.min_agreement, a.on_disagreement, not a.no_subpixel,
                      ramp=a.ramp)
    else:
        report(session, n_frames=a.frames)


if __name__ == '__main__':
    main()
