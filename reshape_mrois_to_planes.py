#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import h5py
import itertools
import json
import numpy as np
import os
from ScanImageTiffReader import ScanImageTiffReader
from warnings import warn

import metadata
from fileio import is_tiff


def json_serializer(obj):
    from datetime import date, datetime, time
    if isinstance(obj, (datetime, date, time)):
        return obj.isoformat()
    else:
        # warn('Type {} not serializable.'.format(type(obj)))
        return str(obj)


# Parse command line options
parser = argparse.ArgumentParser()
parser.add_argument('source',
                    help='Path to a ScanImage TIFF data file. [required]')
parser.add_argument('-o', '--overlap', type=int, default=0,
                    help='Overlapping pixels between MROIs. [optional, default: 0]')
parser.add_argument('-fv', '--fill_value', type=int, default=0,
                    help='Intensity value with which to fill empty regions, in the output data type. '
                         '[optional, default: 0]')
parser.add_argument('--output_dtype', default='int16', choices=['int16', 'uint16'],
                    help="Data type of the saved movie. 'int16' (default since 2026-12) saves the values as recorded: "
                         "ScanImage data is signed 16-bit, negative values included, nothing is added and suite2p "
                         "reads it unchanged. 'uint16' is the behavior from 2024-08 to 2026-12: the absolute value of "
                         "the recording's minimum is added to EVERY pixel so that nothing is negative, and suite2p "
                         "then halves the unsigned movie, so F becomes 0.5 x (raw + shift). [optional, default: int16]")
parser.add_argument('--undistort', action='store_true',
                    help='Undo the resonant-axis sinusoid and the odd/even line offset on each strip first, then place '
                         'the strips to a fraction of a pixel and combine their overlaps as --overlap_mode says (see '
                         'mroi_geometry.py); --ramp says what happens to the start-of-sweep brightness ramp. Writes '
                         '*_preprocd_undist_<mode>.* and leaves the session metadata files untouched. '
                         '[optional, default: off = cut --overlap pixels and butt]')
parser.add_argument('--overlap_mode', default='crossfade', choices=['crossfade', 'split', 'average', 'left', 'right'],
                    help='With --undistort: how the two copies of the tissue in an overlap are combined. '
                         '[optional, default: crossfade]')
parser.add_argument('--ramp', default='select', choices=['select', 'lines', 'drop', 'correct', 'none'],
                    help="With --undistort: the start-of-sweep brightness ramp at the strip edges (every sweep of the "
                         "mirror starts dim, on one line parity at each strip edge). 'select' never rescales a pixel "
                         "value and takes the full-brightness copy where strips overlap, and leaves the dimmed samples "
                         "in where they do not; 'lines' does the same and then replaces every dimmed sample that is "
                         "left by the mean of the full-brightness lines directly above and below it (nothing "
                         "rescaled, no tissue lost; the mode for strips that only touch); 'drop' empties every column "
                         "that still holds a dimmed sample (for tests: that tissue is gone from the movie); 'correct' "
                         "divides every frame by the measured gain (flat-field); 'none' ignores the ramp. "
                         "[optional, default: select]")
parser.add_argument('--ramp_threshold', type=float, default=0.9,
                    help="With --ramp lines or drop: a sample counts as dimmed when it kept less than this share of "
                         "full brightness. [optional, default: 0.9]")
parser.add_argument('--seam', default='auto',
                    help="With --undistort: where neighbouring strips sit. Every method but 'nominal' and a number "
                         "measures the seams from mean images of this recording's own raw frames. 'auto' is one rule "
                         "for every recording: 'register' where the strips share tissue and 'falloff' where no seam "
                         "does, so it fits every strip layout; 'register' measures every seam by registering the "
                         "tissue both strips show to a fraction of a pixel (needs strips that overlap by about 3 raw "
                         "pixels or more); 'falloff' measures ONE overlap for all seams from how fast the tissue's "
                         "texture loses its similarity with distance, which also works for strips that only touch or "
                         "leave a gap; 'fit', the default until 2026-12-29, measures every seam by matching the "
                         "columns the two strips share (reads 0.2 to 0.5 um high and needs about 7 um of overlap; a "
                         "seam it cannot measure gets the header layout); 'nominal' uses the header layout; a number "
                         "is an overlap in um for every seam (negative: a gap). The *_stitch.json records the method "
                         "used and what it measured. [optional, default: auto]")
parser.add_argument('--refine_seams', action='store_true',
                    help="With --undistort --seam fit: move each seam to where its two copies agree best. This was "
                         "done by default until 2026-12-29 and is biased (it lands 1.6 um too low on synthetic strips "
                         "with a known overlap), so it is off unless asked for. [optional]")
parser.add_argument('--fill_fraction', default='header',
                    help="With --undistort: the temporal fill fraction of the resonant sweep, which sets the shape of "
                         "the sinusoid that is undone. 'header' is the recording's own value, read from the raw file's "
                         "header (if the header has none, the session metadata, then the pixel count of a line, then "
                         "0.718, the last two with a warning); 'measure' takes it from the texture of raw frames (a "
                         "check at fine pixels, not reliable at 3 um pixels); a number is used as given. The "
                         "*_stitch.json records the value and where it came from. [optional, default: header]")
parser.add_argument('--canvas_pixel_um', type=float, default=None,
                    help="With --undistort: the pixel size of the saved movie ALONG X, in um. Default: the pixel size "
                         "along y, so that pixels are square. A smaller value keeps the fine sampling the resonant "
                         "mirror gives at the strip edges, where raw pixels are about half the nominal size (1.6 um "
                         "at 3 um pixels), at the price of pixels that are no longer square: the movie is finer along "
                         "x than along y, and everything downstream that counts in pixels has to know (cell diameter "
                         "as a (y, x) pair, neuropil masks, block sizes). The *_stitch.json records the value. "
                         "[optional, default: the y pixel size]")
parser.add_argument('--no_subpixel', action='store_true',
                    help='With --undistort: round seam positions and row offsets to whole pixels. [optional]')
parser.add_argument('--min_agreement', type=float, default=0.7,
                    help='With --undistort: lowest correlation between the two copies of an overlap before a blending '
                         'mode complains. [optional, default: 0.7]')
parser.add_argument('--on_disagreement', default='warn', choices=['warn', 'error', 'ignore'],
                    help='With --undistort: what to do when the two copies disagree. [optional, default: warn]')
parser.add_argument('--no_flyback_level', action='store_true',
                    help='Do not write *_flyback_level.npz. By default the additive level of every frame (detector '
                         'baseline plus stimulus-display light, measured on the beam-blanked flyback rows between the '
                         'MROIs, which no preprocessed file keeps) is saved beside the output. Nothing is subtracted '
                         'from the data. [optional]')
parser.add_argument('--no_tif', action='store_true',
                    help='Do not write the TIFF copy of the movie. The HDF5 file holds the same frames and is what '
                         'process_with_suite2p.py reads; the TIFF doubles the disk space and the writing time. '
                         '[optional, default: write both]')
parser.add_argument('--chunk_frames', type=int, default=0,
                    help='Work through the recording this many frames at a time (500 is a good value) instead of '
                         'holding all of it in memory, which takes about five times the size of the raw file. The '
                         'saved files are the same either way, with or without --undistort. Single-plane data only so '
                         'far. [optional, default: 0 = the whole recording at once]')
opts = parser.parse_args()

if os.path.isfile(opts.source):
    source = opts.source
    source_path = os.path.split(source)[0]
    source_base = os.path.basename(source)
    source_name = os.path.splitext(source_base)[0]
    source_ext = os.path.splitext(source_base)[1]
else:
    raise argparse.ArgumentTypeError('Source file does not exist ({}).'.format(opts.sourcefile))

overlap_px = opts.overlap
fill_value = opts.fill_value


if not is_tiff(source):
    raise RuntimeError('Source file must be a TIFF stack.')


p = dict()
p['save'] = dict()
p['save']['hdf5'] = True
p['save']['tif'] = not opts.no_tif
p['save']['metadata'] = True
p['save']['mean'] = True
p['save']['video'] = True
p['overwrite_warn'] = False

simd = metadata.get_metadata(source)
md = metadata.extract_useful_metadata(simd)

# TODO use metadata overlap if exists?
if md['mrois']['overlap'] and md['mrois']['overlap_px'] is None:
    warn('Overlap between MROIs may require calculation, which is not yet supported.')
if md['n_planes'] != 1:
    RuntimeError('Handing multi-plane data is not yet implemented.')

# The recording is worked through either all at once (the default) or --chunk_frames frames at a time. Both ways run
# the same functions below on a block of raw frames, so the saved files are the same.
chunk_frames = opts.chunk_frames
if chunk_frames < 0:
    raise argparse.ArgumentTypeError('--chunk_frames cannot be negative ({}).'.format(chunk_frames))
if chunk_frames and md['n_planes'] != 1:
    raise RuntimeError('--chunk_frames handles single-plane data only so far.')
if opts.undistort and md['n_planes'] != 1:
    raise RuntimeError('--undistort handles single-plane data only so far.')
if type(overlap_px) is not int:
    overlap_px = int(overlap_px)
sp = source_path + os.path.sep
# Signed 16-bit by default: the raw data is signed 16-bit, so its values fit as they are and nothing has to be added.
# With the unsigned type any negative value forces a shift of the whole movie (see --output_dtype).
final_dtype = np.dtype(opts.output_dtype).type
if opts.undistort:
    # Every option that changes the pixels of the movie is in its name, so that two movies made differently can sit
    # side by side and an extraction's ops say which one it read. A name without an option means what it meant when
    # the first movies were written. So the seam method is named unless it is 'fit', the default until 2026-12-29:
    # a movie made with today's default carries '_seamauto', and a name without '_seam' stays a column-matched one.
    preproc_tag = 'undist_{}'.format(opts.overlap_mode) + ('' if opts.ramp == 'select' else '_ramp{}'.format(opts.ramp))
    if opts.ramp in ('lines', 'drop') and opts.ramp_threshold != 0.9:
        preproc_tag += 'thr{:g}'.format(opts.ramp_threshold).replace('.', 'p')
    if opts.seam != 'fit':
        preproc_tag += '_seam{}'.format(opts.seam).replace('.', 'p').replace('-', 'm')
    if opts.refine_seams:
        preproc_tag += '_refined'
    if opts.fill_fraction != 'header':
        preproc_tag += '_ff{}'.format(opts.fill_fraction).replace('.', 'p')
    if opts.canvas_pixel_um is not None:
        preproc_tag += '_xpx{:g}um'.format(opts.canvas_pixel_um).replace('.', 'p')
    p['save']['metadata'] = False  # the session metadata files describe the classic geometry: leave them alone
else:
    preproc_tag = 'olap{:02d}px'.format(overlap_px)
warned = set()


def warn_once(key, message):
    """A warning that is raised for the first block it applies to, not for every block."""
    if key not in warned:
        warned.add(key)
        warn(message)


def order_axes(data):
    """Image data as read from the file -> the order frames, x/w/cols, y/h/rows, z/planes."""
    if data.ndim == 4:
        # Assume data consists of multiple 3-D volumes sampled across time.
        data = np.swapaxes(data, 1, 2)  # yields: frames, x/w/cols, y/h/rows, z/planes
    elif data.ndim == 3:
        # Assume data consists of a 2-D plane sampled across time.
        data = np.swapaxes(data, 1, 2)  # yields: frames, x/w/cols, y/h/rows
        data = np.expand_dims(data, 3)  # yields: frames, x/w/cols, y/h/rows, z/planes
    elif data.ndim == 2:
        # Assume data consists of a 2-D plane sampled once.
        data = np.swapaxes(data, 0, 1)  # yields: x/w/cols, y/h/rows
        data = np.expand_dims(data, (0, 3))  # yields: frames, x/w/cols, y/h/rows, z/planes
    else:
        raise Exception('Unsupported or misconfigured data dimensionality.')
    return data


def split_mrois(data):
    """Views of the MROIs in ``data`` (frames, x, y, z): planes_mrois[plane, mroi] is (frames, x, y)."""
    # Divide long acquisition strip into MROI chunks.
    planes_mrois = np.empty((md['n_planes'], md['n_mrois']), dtype=np.ndarray)
    for i_plane in range(md['n_planes']):
        y_start = 0
        for i_mroi in range(md['n_mrois']):
            y_start, y_end = md['mrois']['lrsort'][i_mroi]['acqstrip_ys_px']
            planes_mrois[i_plane, i_mroi] = data[:, :, y_start:y_end, i_plane]
    return planes_mrois


def measure_flyback(data):
    """The additive level of every frame of ``data`` (frames, x, y, z): the mean, histogram peak and median of the
    beam-blanked flyback rows between the MROIs, each (frames, planes). None when there are no such rows."""
    import mroi_geometry
    flyback_gaps = mroi_geometry.gaps_between([r['acqstrip_ys_px'] for r in md['mrois']['lrsort']])
    if not flyback_gaps:
        return None
    levels = [mroi_geometry.flyback_level_of_frames(np.swapaxes(data[:, :, :, i_plane], 1, 2), flyback_gaps)
              for i_plane in range(md['n_planes'])]
    level = {k: np.stack([lv[k] for lv in levels], axis=1) for k in ('mean', 'median', 'baseline')}
    level.update(gaps=flyback_gaps, source=source_base,
                 n_samples=sum(g1 - g0 for g0, g1 in flyback_gaps) * data.shape[1])
    return level


def plan_undistort(mean_strips):
    """The stitch plan for --undistort from the mean of raw strips sampled across the recording (n_strips, rows, px).
    Also puts what was found into md['stitch'] and writes it to *_stitch.json."""
    import mroi_geometry
    seam = opts.seam if opts.seam in ('fit', 'register', 'falloff', 'auto', 'nominal') else float(opts.seam)
    fill_fraction = opts.fill_fraction if opts.fill_fraction in ('header', 'measure') else float(opts.fill_fraction)
    plan, stitch_info = mroi_geometry.plan_session(source_path, mean_strips, mode=opts.overlap_mode, seam=seam,
                                                   pixel=opts.canvas_pixel_um, min_agreement=opts.min_agreement,
                                                   on_disagreement=opts.on_disagreement,
                                                   subpixel=not opts.no_subpixel, ramp=opts.ramp,
                                                   fill_fraction=fill_fraction, ramp_threshold=opts.ramp_threshold,
                                                   refine=opts.refine_seams)
    # ramp_left: how much of full brightness every pixel of the saved movie has (1 = no dimming left; NaN = a column
    # emptied by --ramp drop). ramp_left_before: the same before --ramp lines or drop acted.
    left, before = stitch_info['ramp_left'], stitch_info['ramp_left_before']
    md['stitch'] = {'overlap_mode': opts.overlap_mode, 'seam': opts.seam, 'refine_seams': bool(opts.refine_seams),
                    'pixel_um': plan['pixel'], 'row_um': float(md['fov']['resolution_umpx'][1]),
                    'ramp': opts.ramp, 'ramp_threshold': float(opts.ramp_threshold),
                    'ramp_left_min': float(np.nanmin(left)),
                    'ramp_left_fraction_below_0p9': float(np.nanmean(left < 0.9)),
                    'ramp_fraction_dimmed_before': float(np.mean(before < opts.ramp_threshold)),
                    'ramp_fraction_emptied': float(np.mean(np.isnan(left))),
                    'w_px': plan['n_canvas'], 'overlaps_um': plan['overlaps'].tolist(),
                    'row_shift_px': plan['row_shift'].tolist(), 'line_offset_px': plan['line_offset'],
                    'dark': plan['dark'], 'fill_fraction_temporal': plan['fill_fraction_temporal'],
                    'fill_fraction_source': stitch_info['fill_fraction_source'],
                    'fill_fraction_header': stitch_info['fill_fraction_header'],
                    'agreement': [a['r'] for a in stitch_info['agreement']]}
    # Which estimate placed the strips ('auto' resolves to 'register' or 'falloff'), and what it measured per seam.
    md['stitch']['seam_method'] = stitch_info['seam_method']
    if stitch_info['seam_method'] == 'falloff' and stitch_info['fits']:
        md['stitch']['falloff_overlap_per_seam_um'] = [float(f['overlap']) for f in stitch_info['fits']]
        md['stitch']['falloff_peak_similarity'] = [None if f['peak'] is None else float(f['peak'])
                                                    for f in stitch_info['fits']]
    elif seam in ('register', 'auto') and stitch_info['fits']:
        md['stitch']['register_overlap_per_seam_um'] = [float(f['overlap']) for f in stitch_info['fits']]
        md['stitch']['register_score'] = [float(f['score']) for f in stitch_info['fits']]
        md['stitch']['register_found'] = [bool(f['found']) for f in stitch_info['fits']]
    with open(source_path + os.path.sep + source_name + '_preprocd_' + preproc_tag + '_stitch.json', 'w') as sjf:
        json.dump(md['stitch'], sjf, indent=4, sort_keys=True)
    return plan


def stitch_undistorted(planes_mrois, plan):
    """Undistort every strip, then stitch (mroi_geometry.py). Order: line offset and sinusoid first, then the seams,
    with the start-of-sweep ramp handled as --ramp says. Registration comes afterwards, in suite2p.
    Returns float32 (frames, x, y, z)."""
    import mroi_geometry
    strips = [np.swapaxes(planes_mrois[0, i_mroi], 1, 2) for i_mroi in range(md['n_mrois'])]  # views: frames, rows, px
    return np.swapaxes(mroi_geometry.stitch_movie(strips, plan), 1, 2)[..., np.newaxis]  # frames, x, y, z


def cut_and_butt(planes_mrois):
    """Generate volume from MROIs: cut --overlap pixels per seam and butt the strips together.
    Returns float32 (frames, x, y, z), NaN where no MROI covers."""
    n_f = planes_mrois[0, 0].shape[0]
    n_x = md['fov']['w_px'] - (overlap_px * (md['n_mrois'] - 1))
    n_y = md['fov']['h_px']  # [len(md['fov']['positions_deg'][a]) for a in range(2)]
    n_z = md['n_planes']
    mroi_sizes_px = np.array([r['size_px'] for r in md['mrois']['lrsort']], dtype=int)
    mroi_corners_tl_px = np.array([r['corner_tl_px'] for r in md['mrois']['lrsort']], dtype=int)
    # print('n_f={} n_x={} n_y={} n_z={}'.format(n_f, n_x, n_y, n_z))

    volume = np.full((n_f, n_x, n_y, n_z), np.nan, dtype=np.float32)
    # volume = np.empty((n_f, n_x, n_y, n_z), dtype=np.uint16)
    # print('volume shape: {}'.format(volume.shape))

    for i_plane in range(n_z):
        plane_w = n_x
        # plane_w = n_x - (overlap_px * (md['n_mrois'] - 1))
        plane_h = n_y
        # canvas = np.zeros((n_f, plane_w, plane_h), dtype=np.float32)
        canvas = np.full((n_f, plane_w, plane_h), np.nan, dtype=np.float32)
        # print('canvas shape: {}'.format(canvas.shape))
        xe_canv = plane_w
        for i_mroi in range(md['n_mrois']):
            if i_mroi == 0:
                xs_canv = 0
                xe_canv = xs_canv + mroi_sizes_px[i_mroi, 0] - int(np.floor(overlap_px / 2))
                xs_mroi = xs_canv
                xe_mroi = xe_canv
            elif i_mroi != md['n_mrois'] - 1:
                xs_canv = xe_canv
                xe_canv = xs_canv + mroi_sizes_px[i_mroi, 0] - overlap_px
                x_mroi_width = mroi_sizes_px[i_mroi][0] - overlap_px
                xs_mroi = int(np.ceil(overlap_px / 2))
                xe_mroi = xs_mroi + x_mroi_width
            else:
                xs_canv = xe_canv
                xe_canv = plane_w
                xs_mroi = np.ceil(overlap_px / 2).astype(int)
                xe_mroi = mroi_sizes_px[i_mroi][0]
            # print(xs_canv, xe_canv, xs_mroi, xe_mroi)
            # print('xs_canv={} xe_canv={}'.format(xs_canv, xe_canv))

            ys_canv = mroi_corners_tl_px[i_mroi, 1]
            ye_canv = ys_canv + mroi_sizes_px[i_mroi, 1]

            canvas[:, xs_canv:xe_canv, ys_canv:ye_canv] = planes_mrois[i_plane, i_mroi][:, xs_mroi:xe_mroi]

        # shift_x_varied_seams = int(round((overlap_seams_this_plane - min(overlaps_planes)) * (n_mrois - 1) / 2))
        shift_x = 0  # accumulated_shifts[i_plane, 0] + shift_x_varied_seams
        shift_y = 0  # accumulated_shifts[i_plane, 1]

        end_x = shift_x + canvas.shape[1]
        end_y = shift_y + canvas.shape[2]

        volume[:, shift_x:end_x, shift_y:end_y, i_plane] = canvas
    del canvas, planes_mrois
    return volume


def fill_empty(volume):
    """Regions that no MROI covers (NaN) get --fill_value."""
    if np.any(np.isnan(volume)):
        warn_once('empty', 'Empty regions (NaNs) found in processed volume, ' +
                  'filling with pixels with intensity {} ({}).'.format(fill_value, opts.output_dtype))
        volume = np.nan_to_num(volume, nan=fill_value)
    return volume


def to_output_dtype(volume, known_shift=None):
    """A float volume -> the saved data type. Returns (volume, output_shift), where output_shift is what was added to
    every saved value: recorded, because it moves the zero of every F trace.

    ``known_shift=None``: the volume is the whole recording and the shift is found here, just enough to bring its
    minimum into range. A number: the volume is one block of a recording whose shift was settled beforehand (it has to
    be ONE number for the whole movie), and a value that is still out of range afterwards is an error."""
    volume = fill_empty(volume)
    lowest = np.iinfo(final_dtype).min
    if known_shift is None:
        output_shift = 0.0
        if np.any(volume < lowest):
            output_shift = float(lowest - np.min(volume))  # just enough to bring the minimum into range
            warn('Intensity values below the minimum ({} < {}), '.format(np.min(volume), lowest) +
                 'adjusted by adding {} to all pixels.'.format(output_shift))
            volume = volume + output_shift
    else:
        output_shift = known_shift
        if output_shift:
            volume = volume + output_shift
        if np.any(volume < lowest):
            raise RuntimeError('Intensity values below the minimum ({} < {}) in a block '.format(np.min(volume), lowest) +
                               'although the shift for the whole recording is {}.'.format(output_shift))
    if np.any(volume > np.iinfo(final_dtype).max):
        warn_once('clipped', 'Intensity values above maximum ({} > {}) clipped.'.format(np.max(volume),
                                                                                   np.iinfo(final_dtype).max))
        volume = np.clip(volume, np.iinfo(final_dtype).min, np.iinfo(final_dtype).max)
    if volume.dtype != final_dtype:
        if np.issubdtype(volume.dtype, np.floating):
            # --undistort interpolates, so its values are not whole numbers: round them. Casting alone cuts the fraction
            # off, which lowers every pixel by half a count on average. Whole-number values (the classic path) are unchanged.
            np.rint(volume, out=volume)
        volume = volume.astype(final_dtype)
    return volume, output_shift


def reshape_in_chunks():
    """Work through the recording --chunk_frames frames at a time and write the movie as it goes, so that memory use
    does not grow with the length of the recording. Every block goes through the same functions as the whole
    recording does without --chunk_frames, and the HDF5 and TIFF files come out the same.

    Returns what the rest of the script needs: the first frames of the saved movie (for the mean-image rescaling and
    the video clip), the mean image of the whole movie, the flyback level (or None), and the output shift."""
    n_frames = md['n_frames']
    try:
        reader = ScanImageTiffReader(source)
    except Exception:
        warn('ScanImageTiffReader failed to load the data, trying with tifffile.')
        reader = None

    def read_block(beg, end):
        """Raw frames beg to end in the order frames, x/w/cols, y/h/rows, z/planes."""
        if reader is not None:
            data = reader.data(beg=beg, end=end)  # initial order: frames, y/h/rows, x/w/cols
        else:
            import tifffile
            data = tifffile.imread(source, key=range(beg, end))
        if data.ndim == 2:
            data = data[np.newaxis]
        return order_axes(data)

    plan = None
    if opts.undistort:
        # The same frames the whole-recording path averages: every frame_step-th one. Sums of 16-bit values are exact
        # in float64, so the mean does not depend on how the frames were read.
        frame_step = max(1, n_frames // 300)
        picked = range(0, n_frames, frame_step)
        total = None
        for i_frame in picked:
            planes_mrois = split_mrois(read_block(i_frame, i_frame + 1))
            strips = np.stack([np.swapaxes(planes_mrois[0, i_mroi], 1, 2)[0] for i_mroi in range(md['n_mrois'])])
            total = strips.astype(np.float64) if total is None else total + strips
        plan = plan_undistort((total / len(picked)).astype(np.float32))

    def assemble(data):
        planes_mrois = split_mrois(data)
        return stitch_undistorted(planes_mrois, plan) if opts.undistort else cut_and_butt(planes_mrois)

    starts = range(0, n_frames, chunk_frames)
    # The shift that brings the values into the output type is ONE number for the whole movie, so it has to be known
    # before the first block is written. Signed output never needs one: the classic path copies signed 16-bit values
    # and --undistort averages them with weights that sum to 1 (ramp 'select' or 'none'). The unsigned type does, and
    # so can ramp 'correct', which divides by a gain: for those the recording is assembled once beforehand to find
    # its minimum.
    output_shift = 0.0
    if opts.output_dtype == 'uint16' or (opts.undistort and opts.ramp == 'correct'):
        lowest = None
        for beg in starts:
            block_min = np.min(fill_empty(assemble(read_block(beg, min(beg + chunk_frames, n_frames)))))
            lowest = block_min if lowest is None else min(lowest, block_min)
            print('Finding the minimum: frames {} to {} of {}.'.format(beg, min(beg + chunk_frames, n_frames), n_frames))
        if lowest < np.iinfo(final_dtype).min:
            output_shift = float(np.iinfo(final_dtype).min - lowest)  # just enough to bring the minimum into range
            warn('Intensity values below the minimum ({} < {}), '.format(lowest, np.iinfo(final_dtype).min) +
                 'adjusted by adding {} to all pixels.'.format(output_shift))

    level_parts = []
    measure_level = [not opts.no_flyback_level]

    def saved_blocks():
        """Blocks of the movie as it is saved: final data type, order frames, y, x."""
        for beg in starts:
            end = min(beg + chunk_frames, n_frames)
            data = read_block(beg, end)
            if measure_level[0]:
                # See the note where the level is measured for the whole recording, further down.
                try:
                    level = measure_flyback(data)
                    if level is None:
                        warn('No flyback rows between the MROIs: the additive level was not saved.')
                        measure_level[0] = False
                    else:
                        level_parts.append(level)
                except Exception as e:
                    warn('Could not measure the flyback level ({}: {}).'.format(type(e).__name__, e))
                    measure_level[0] = False
            volume = to_output_dtype(assemble(data), output_shift)[0]
            del data
            print('Reshaped frames {} to {} of {}.'.format(beg, end, n_frames))
            yield np.swapaxes(volume, 1, 2)[..., 0]  # frames, y, x (single plane)

    blocks = saved_blocks()
    first = next(blocks)
    n_y, n_x = first.shape[1:]
    md_str = json.dumps(md, default=json_serializer)

    h5f, h5d = None, None
    if p['save']['hdf5']:
        save_path_h5 = sp + source_name + '_preprocd_' + preproc_tag + '.h5'
        if os.path.isfile(save_path_h5) and p['overwrite_warn']:
            warn('Preprocessed HDF5 ouput already exists, overwriting ({}).'.format(save_path_h5))
        h5f = h5py.File(save_path_h5, 'w')
        h5d = h5f.create_dataset('data', shape=(n_frames, n_y, n_x), dtype=final_dtype)
        h5f.attrs.create('metadata', str(md_str))

    n_head = max(500, int(np.ceil(30 * md['framerate'])))  # what the mean-image rescaling and the video clip read
    head = []
    volume_sum = np.zeros((n_y, n_x), dtype=np.float64)

    def written_blocks():
        n_done = 0
        for block in itertools.chain([first], blocks):
            if h5d is not None:
                h5d[n_done:n_done + len(block)] = block
            np.add(volume_sum, block.sum(axis=0, dtype=np.float64), out=volume_sum)
            if n_done < n_head:
                head.append(block[:n_head - n_done].copy())
            n_done += len(block)
            yield block
        if n_done != n_frames:
            raise RuntimeError('Read {} frames, the recording has {}.'.format(n_done, n_frames))

    if p['save']['tif']:
        save_path_tif = sp + source_name + '_preprocd_' + preproc_tag + '.tif'
        if os.path.isfile(save_path_tif) and p['overwrite_warn']:
            warn('Preprocessed TIF ouput already exists, overwriting ({}).'.format(save_path_tif))

        import tifffile

        # Fed frame by frame with the shape given up front, tifffile writes the same file as it does for the whole
        # array at once (checked byte for byte). Writing block after block instead starts a new image series each time.
        # BigTIFF has to be asked for: tifffile switches to it on its own for a whole array above this size, but it
        # cannot see the size of frames that arrive one by one.
        datasize = n_frames * n_y * n_x * np.dtype(final_dtype).itemsize
        tifffile.imwrite(save_path_tif, (frame for block in written_blocks() for frame in block),
                         shape=(n_frames, n_y, n_x), dtype=final_dtype, description=md_str,
                         bigtiff=datasize > 2 ** 32 - 2 ** 25)
    else:
        for _ in written_blocks():
            pass
    if h5f is not None:
        h5f.close()
    if reader is not None:
        reader.close()

    flyback_level = None
    if measure_level[0] and level_parts:
        flyback_level = {k: np.concatenate([lv[k] for lv in level_parts]) for k in ('mean', 'median', 'baseline')}
        flyback_level.update({k: level_parts[0][k] for k in ('gaps', 'source', 'n_samples')})
    return np.concatenate(head), volume_sum / n_frames, flyback_level, output_shift


if chunk_frames:
    volume, volume_mean, flyback_level, output_shift = reshape_in_chunks()
else:
    try:
        with ScanImageTiffReader(source) as tif:
            data = tif.data()  # initial order: frames, y/h/rows, x/w/cols, z/planes
    except:
        warn('ScanImageTiffReader failed to load the data, trying with tifffile.')
        import tifffile
        data = tifffile.imread(source)  # initial order: frames, y/h/rows, x/w/cols, z/planes

    data = order_axes(data)
    planes_mrois = split_mrois(data)

    flyback_level = None
    if not opts.no_flyback_level:
        # Keep the additive level of every frame: the mean, histogram peak and median of the beam-blanked flyback rows
        # between the MROIs. These rows are cut away below and exist in no preprocessed file, so this is the only record
        # of the detector baseline and of the stimulus-display light. The image data is NOT changed. A failure here must
        # not cost the run. The file is written further down, once the shift applied to the saved values is known.
        try:
            flyback_level = measure_flyback(data)
            if flyback_level is None:
                warn('No flyback rows between the MROIs: the additive level was not saved.')
        except Exception as e:
            warn('Could not measure the flyback level ({}: {}).'.format(type(e).__name__, e))

    # Clear original image data from memory.
    del data

    if opts.undistort:
        strips = [np.swapaxes(planes_mrois[0, i_mroi], 1, 2) for i_mroi in range(md['n_mrois'])]  # views: frames, rows, px
        frame_step = max(1, md['n_frames'] // 300)
        mean_strips = np.stack([s[::frame_step].mean(0, dtype=np.float64) for s in strips]).astype(np.float32)
        del strips
        volume = stitch_undistorted(planes_mrois, plan_undistort(mean_strips))
        del planes_mrois
    else:
        volume = cut_and_butt(planes_mrois)
        del planes_mrois

    volume, output_shift = to_output_dtype(volume)

    volume = np.squeeze(np.swapaxes(volume, 1, 2))
    volume_mean = None  # taken from the whole volume further down

md_str = json.dumps(md, default=json_serializer)

if flyback_level is not None:
    # The level is in raw counts. The saved movie sits ``output_shift`` above the raw recording (0 for signed output)
    # and suite2p halves it on reading if it is unsigned. Both facts are recorded against the movie's file names, with
    # the time of writing, so that the level can be put into the units of an extraction later
    # (sessionio.load_additive_level).
    try:
        from time import time
        import mroi_geometry
        flyback_level['movies'] = {source_name + '_preprocd_' + preproc_tag + ext:
                                   {'shift': output_shift, 'dtype': np.dtype(final_dtype).name, 'written': time()}
                                   for ext in ('.h5', '.tif')}
        mroi_geometry.save_flyback_level(sp + source_name + '_flyback_level.npz', flyback_level)
    except Exception as e:
        warn('Could not save the flyback level ({}: {}).'.format(type(e).__name__, e))

if p['save']['hdf5'] and not chunk_frames:  # with --chunk_frames the movie was written block by block above
    save_path_h5 = sp + source_name + '_preprocd_' + preproc_tag + '.h5'
    if os.path.isfile(save_path_h5) and p['overwrite_warn']:
        warn('Preprocessed HDF5 ouput already exists, overwriting ({}).'.format(save_path_h5))
    h5f = h5py.File(save_path_h5, 'w')
    h5f.create_dataset('data', data=volume)
    h5f.attrs.create('metadata', str(md_str))
    h5f.close()
    del h5f

if p['save']['tif'] and not chunk_frames:
    save_path_tif = sp + source_name + '_preprocd_' + preproc_tag + '.tif'
    if os.path.isfile(save_path_tif) and p['overwrite_warn']:
        warn('Preprocessed TIF ouput already exists, overwriting ({}).'.format(save_path_tif))

    import tifffile

    tifffile.imwrite(save_path_tif, volume, description=md_str)

if p['save']['metadata']:
    import pickle

    save_path_mdp = sp + source_name + '_metadata.pickle'
    if os.path.isfile(save_path_mdp) and p['overwrite_warn']:
        warn('Metadata file already exists, overwriting ({}).'.format(save_path_mdp))
    with open(save_path_mdp, 'wb') as mdpf:
        pickle.dump(md, mdpf)

    save_path_mdj = sp + source_name + '_metadata.json'
    if os.path.isfile(save_path_mdj) and p['overwrite_warn']:
        warn('Metadata file already exists, overwriting ({}).'.format(save_path_mdj))
    with open(save_path_mdj, 'w') as mdjf:
        json.dump(md, mdjf, indent=4, sort_keys=True, default=json_serializer)

if p['save']['mean']:
    save_path_mean = sp + source_name + '_preprocd_' + preproc_tag + '_mean.png'

    from cv2 import imwrite
    from skimage.exposure import rescale_intensity
    from skimage.io import imsave
    from skimage.util import img_as_ubyte

    if volume_mean is None:
        volume_mean = np.mean(volume, axis=0)
    # else: --chunk_frames, where ``volume`` holds only the first frames and the mean of the whole movie was summed up
    # block by block (sums of 16-bit values are exact in float64, so it is the same mean)
    pl, ph = np.percentile(volume_mean, [1, 99.9])
    # out_range is given explicitly: with a negative lower percentile (signed data, dark pixels below zero) the default
    # output range becomes -1 to 1 and img_as_ubyte then clips the lower half of the picture to black.
    volume_mean_rescale = img_as_ubyte(rescale_intensity(volume_mean, in_range=(pl, ph), out_range=(0.0, 1.0)))

    if os.path.isfile(save_path_mean) and p['overwrite_warn']:
        warn('Preprocessed mean image already exists, overwriting ({}).'.format(save_path_mean))
    imwrite(save_path_mean, volume_mean_rescale)

    volume_rescale_mean = volume_mean_rescale
    if np.median(volume_mean_rescale) < 20:
        save_path_mean_rescaled = sp + source_name + '_preprocd_' + preproc_tag + '_mean_rescaled.png'

        # float32, and out_range given explicitly, for the same reason as above: signed frames with negative values
        # would otherwise be rescaled into a range whose lower half img_as_ubyte clips to black.
        subvolume = volume[0:np.min([500, volume.shape[0]]).astype(int)].astype(np.float32)
        high = 100.0
        while np.median(volume_rescale_mean) < 20 and high > 0:
            high = high - 0.5
            print('Rescaling mean image. (median = {}, high = {})'.format(np.median(volume_mean_rescale), high))
            pl, ph = np.percentile(subvolume, [0, high])
            volume_rescale = img_as_ubyte(rescale_intensity(subvolume, in_range=(pl, ph), out_range=(0.0, 1.0)))
            volume_rescale_mean = np.mean(volume_rescale, axis=0)

        if os.path.isfile(save_path_mean_rescaled) and p['overwrite_warn']:
            warn('Preprocessed mean rescaled image already exists, overwriting ({}).'.format(save_path_mean_rescaled))
        imwrite(save_path_mean_rescaled, volume_rescale_mean)

if p['save']['video']:
    save_path_video = sp + source_name + '_preprocd_' + preproc_tag + '_clip.mp4'
    if os.path.isfile(save_path_video) and p['overwrite_warn']:
        warn('Video clip already exists, overwriting ({}).'.format(save_path_video))

    from cv2 import VideoWriter_fourcc, VideoWriter
    from skimage.exposure import rescale_intensity
    from skimage.io import imsave
    from skimage.transform import rescale
    from skimage.util import img_as_ubyte

    def write_video(filepath, stack, framerate=20.0):
        # Not sure what the actual limits are.
        video_max_w = 2 ** 13  # 4096
        video_max_h = 2 ** 13  # 2160
        (z, h, w) = stack.shape[0:3]
        ratio_w = w / video_max_w
        ratio_h = h / video_max_h
        ratio_max = max(ratio_w, ratio_h)
        if ratio_max > 1:
            warn('Frame size exceeds the codec maximum. The video output will be downsampled.')
            dw = round(w / ratio_max)
            dh = round(h / ratio_max)
            print('resizing to w={} h={}'.format(dw, dh))
            dstack = np.empty([z, dh, dw], dtype=np.float64)
            dstack.fill(np.nan)
            for dz in range(z):
                dstack[dz] = rescale(stack[dz], (1 / ratio_max), anti_aliasing=True)
            stack = dstack
        (z, h, w) = stack.shape[0:3]
        if stack.dtype != 'uint8':
            stack = rescale_intensity(stack, out_range=(0, 1))
            stack = img_as_ubyte(stack)
        codec = VideoWriter_fourcc(*'mp4v')
        video_writer = VideoWriter(filepath, codec, framerate, (w, h), isColor=False)
        for f in range(z):
            video_writer.write(stack[f])
        video_writer.release()

    n_f = np.min([np.ceil(30 * md['framerate']).astype(int), volume.shape[0]])
    v = volume[0:n_f]
    pl, ph = np.percentile(v, [1, 99.9])
    v = rescale_intensity(v, in_range=(pl, ph))
    write_video(save_path_video, v, framerate=md['framerate'])
