#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from glob import glob
import numpy as np
import os
import suite2p
import sys
from warnings import warn

import indicators
import neuropil_masks
import sessionio

# TODO Write a function to merge registered TIF files into a single file and also save as registered h5.


def int_if_integral(diameter):
    """Return an int for integer-valued diameters (14.0 -> 14), otherwise the value unchanged.

    suite2p 0.14.x treats ops['diameter'] as a (y, x) pair unless it is an int: registration's
    compute_enhanced_mean_image does np.array(diameter)[1], which raises IndexError on a float
    (0-d array). argparse type=float and session metadata both hand us floats, so coerce here.
    Found 2026-11-17 when the Cadbury20221016d152643tUTC anchor run died after a 2.3 h registration.
    """
    try:
        if float(diameter) == int(diameter):
            return int(diameter)
    except (TypeError, ValueError):
        return diameter
    warn('non-integer cellpose diameter {} will break suite2p 0.14.x registration (needs int or a pair)'
         .format(diameter))
    return diameter


# Parse command line options
parser = argparse.ArgumentParser()
parser.add_argument(
    'source',
    help='Path to a ScanImage TIFF data file. [required]')
parser.add_argument(
    '-ps', '--preprocstr', type=str, default='*preprocd_olap00px*.h5',
    help='String contained in filename of preprocessed data file. [optional, default: \'*preprocd_olap00px*\']')
# Detection / extraction overrides for parameter sweeps (roadmap item 1). Each defaults to None = keep the
# hard-coded value below, so plain invocations behave exactly as before; the save_folder name encodes the
# effective detection settings, so every sweep point lands in its own folder next to the existing ones.
parser.add_argument('--anatomical-only', type=int, default=None,
                    help='cellpose mode: 0=functional, 1=max/mean, 2=mean_img, 3=mean_img_enhanced, 4=max_proj. [default: 3]')
parser.add_argument('--diameter', type=float, default=None,
                    help='cellpose cell diameter (px); default = metadata neuron diameter - 1. 0 = cellpose auto. In a '
                         'movie whose pixels are not square this is the diameter along y (see --diameter-x).')
parser.add_argument('--diameter-x', type=float, default=None,
                    help='cell diameter along x (px), for a movie whose pixels are not square: an --undistort movie made '
                         'with --canvas_pixel_um. suite2p then takes the diameter as a (y, x) pair and stretches the '
                         'image along y by their ratio before cellpose sees it. [default: --diameter times the y pixel '
                         'size over the x pixel size, read from the movie\'s *_stitch.json; equal to --diameter when the '
                         'pixels are square]')
parser.add_argument('--cellprob', type=float, default=None,
                    help='cellpose cellprob_threshold, -6 (most permissive) .. 6. [default: -3.5; v9 uses -6]')
parser.add_argument('--flow', type=float, default=None,
                    help='cellpose flow_threshold; higher = more ROIs kept. [default: 1.5; v9 uses 0]')
parser.add_argument('--threshold-scaling', type=float, default=None,
                    help='functional-detection threshold multiplier; lower = more ROIs. [default: 0.2]')
parser.add_argument('--max-overlap', type=float, default=None,
                    help='allowed ROI overlap fraction. [default: 0.9; v9 uses 0.75]')
parser.add_argument('--spatial-hp-cp', type=float, default=None,
                    help='cellpose spatial high-pass window (fraction of diameter) applied to the mean image before '
                         'detection. [default: suite2p default 0 = off; v9 uses 0.5]')
parser.add_argument('--keep-bin', action='store_true',
                    help='keep the registered binary for FISSA / detection-only re-runs and move it into the '
                         'save folder (<save_folder>/plane0/data.bin) instead of the default suite2p/plane0 scratch '
                         'location (~2 bytes/px/frame, e.g. ~17 GB for the Cadbury20221016d152643tUTC session). [default: delete it]')
parser.add_argument('--no-reg-tif', action='store_true', help='do not write registered TIFF stacks (saves disk).')
parser.add_argument('--batch-size', type=int, default=None,
                    help='frames suite2p holds in memory at a time. Every frame is registered on its own against one '
                         'reference, so this sets the memory needed and not the result. Lower it when a large field '
                         'does not fit: memory grows with pixels per frame times this number. '
                         '[default: 2000 above 2000 frames, 1000 above 1000, otherwise the whole recording]')
parser.add_argument('--neuropil-shape', type=str, default=neuropil_masks.DEFAULT_SHAPE,
                    choices=['rectangle', 'diamond', 'disc', 'circle'],
                    help="shape of the neuropil mask around every ROI. 'circle' = every pixel inside one circle about "
                         "the ROI's center of mass, minus the ROI and a ring around it; 'diamond' = suite2p's own "
                         "\"circular\" mask (grown from the ROI's outline along rows and columns), built fast; 'disc' = "
                         "grown from the outline in a straight line; 'rectangle' = suite2p's default, as in every "
                         "extraction made before 2026-12-27. 'circle' and 'disc' are NOT reproducible with stock "
                         "suite2p. See neuropil_masks.py. [default: {}]".format(neuropil_masks.DEFAULT_SHAPE))
parser.add_argument('--neuropil-own-strip', action='store_true',
                    help='keep every neuropil mask inside the scan strip of its ROI, so that it never averages pixels '
                         'scanned 31 to 43 ms before or after the ROI (2pRAM strips). Removes the sign flip of pair '
                         'correlations at the seams of 3 um/px sessions; not a suite2p option; needs an HDF5 movie '
                         'and any shape but the rectangle. See neuropil_masks.py. [default: off]')
parser.add_argument('--bidiphase', type=str, default='auto', choices=['auto', 'on', 'off'],
                    help="suite2p's own correction of the offset between odd and even lines: it estimates a whole-pixel "
                         "offset from the first frames and moves the odd lines of EVERY frame by it. 'on' = let suite2p "
                         "do that, as in every extraction made before 2026-12-30; 'off' = never; 'auto' = measure the "
                         "offset in the middle of every scan strip, to a fraction of a pixel, and let suite2p apply its "
                         "shift only if that offset rounds to a whole pixel or more, with a warning. suite2p's own "
                         "estimate, over whole lines and inside the strips, is measured and printed beside it. "
                         "The same rule for a classic and an --undistort movie. The measurement is printed in every "
                         "mode (HDF5 movies), and a disagreement with the mode chosen is warned about. A movie that "
                         "cannot be measured goes by its kind: off if the reshape step aligned its lines (--undistort), "
                         "on otherwise. [default: auto]")
parser.add_argument('--indicator', type=str, default='jGCaMP8s',
                    help="indicator for the tau lookup, e.g. 'jGCaMP8s', 'ribo-jGCaMP8s', 'soma-jGCaMP8s'. [default: jGCaMP8s]")
parser.add_argument('--tag', type=str, default='', help='extra suffix appended to save_folder (e.g. a sweep label).')
opts = parser.parse_args()

if os.path.isfile(opts.source):
    # Absolute from here on: suite2p stores these paths in ops.npy (save path, movie path), and later readers must
    # find the files whatever folder they are started from. It also keeps a path given relative to the working
    # folder from being joined to its own folder a second time further down (found 2026-12-21).
    source = os.path.abspath(opts.source)
    source_path = os.path.split(source)[0]
    source_base = os.path.basename(source)
    source_name = os.path.splitext(source_base)[0]
    source_ext = os.path.splitext(source_base)[1]
else:
    raise argparse.ArgumentTypeError('Source file does not exist ({}).'.format(opts.source))

preproc_str = opts.preprocstr

# Find preprocessed data file.
# source_preproc = os.path.splitext(os.path.basename(source_name))[0] + '_preprocd_olap00px.h5'
# if not os.path.isfile(os.path.join(source_path, source_preproc)):
#     warn('Preprocessed file does not exist ({}).'.format(source_preproc))

preproc_list = [f for f in glob(os.path.join(source_path, preproc_str))
                if os.path.isfile(f)]

if len(preproc_list) > 0:
    pp_path = preproc_list[0]
    if len(preproc_list) > 1:
        warn('Found multiple matching preprocessed data files, using the first one: {}'.format(pp_path))
    if os.path.isfile(pp_path):
        source_preproc = pp_path
    else:
        raise RuntimeError('Could not find preprocessed data file.')
else:
    raise RuntimeError('Could not find preprocessed data file.')

# Load metadata -- prefer the *_metadata.pickle that reshape_mrois_to_planes.py saved next to the data (same keys,
# instant); sessionio.load_metadata falls back to parsing the raw ScanImage TIFF only if no pickle exists (that
# parse scans the whole multi-GB file and takes minutes).
md = sessionio.load_metadata(source_path)

# Pixels of the movie: square unless it is an --undistort movie made with --canvas_pixel_um, which is finer along x
# than along y. Its *_stitch.json (written by reshape_mrois_to_planes.py next to the movie) holds both pixel sizes.
# pixel_x_per_y = x pixel size / y pixel size. It sets the cell diameter along x, the number of pixels a neuropil mask
# must hold (the same area of tissue as with square pixels), and the shape of the 'circle' neuropil mask.
pixel_x_per_y = 1.0
stitch = None  # the movie's stitch record, for an --undistort movie only
stitch_json = os.path.splitext(source_preproc)[0] + '_stitch.json'
if os.path.isfile(stitch_json):
    import json
    with open(stitch_json) as stitch_file:
        stitch = json.load(stitch_file)
    if stitch.get('pixel_um') and stitch.get('row_um'):
        pixel_x_per_y = float(stitch['pixel_um']) / float(stitch['row_um'])
        if abs(pixel_x_per_y - 1.0) < 1e-6:
            pixel_x_per_y = 1.0
        else:
            print('Movie pixels are {:g} um along x and {:g} um along y.'.format(stitch['pixel_um'], stitch['row_um']))

# Initialize options without suite2p defaults.
ops = dict()
db = dict()
# Optionally import saved ops.
# ops = np.load('ops.npy', allow_pickle=True).item()

# Set input options specific to this data.
# db['data_path'] = [source_path]
db['save_path0'] = source_path
# db['save_folder'] is set at the end to label with important settings.
db['fast_disk'] = []  # Path for storing temporary binary, defaults to 'save_path0'.
db['subfolders'] = []
db['look_one_level_down'] = False
# Move the binary from 'fast_disk' (default: <session>/suite2p/plane0/) into 'save_folder' when it is kept, so a
# retained data.bin lives next to the extraction it belongs to and a later registration run cannot overwrite it.
db['move_bin'] = bool(opts.keep_bin)
ppext = os.path.splitext(os.path.basename(source_preproc))[1]
if ppext == '.h5' or ppext == '.hdf5':
    # db['h5py'] = [os.path.join(source_path, source_preproc)]
    # source_preproc comes from the glob above and already holds its folder. Joining source_path in front again was
    # harmless only for absolute paths (os.path.join drops what precedes an absolute part) and doubled relative ones.
    db['h5py'] = source_preproc
    db['h5py_key'] = 'data'
elif ppext == '.tif' or ppext == '.tiff':
    db['tiff_list'] = [source_preproc]
elif ppext == '.nwb':
    db['nwb_file'] = source_preproc
    # db['nwb_driver'] = ''
    # db['nwb_series'] = ''
db['ignore_flyback'] = []  # Planes to be ignored as flyback.
db['force_sktiff'] = False  # Force use of scikit-image for reading TIFFs.
db['bruker'] = False
db['bruker_bidirectional'] = False

# Set processing options specific to system.
db['multiplane_parallel'] = False  # Run parallel pipeline on server.

# Set options related to a variety of categories.
# - Imaging and indicator settings
db['nplanes'] = 1
db['nchannels'] = 1
db['functional_chan'] = 1
# Sensor decay time constant for suite2p = the exponential-decay TIME CONSTANT of the OASIS deconvolution
# kernel (fall to 1/e). Selected from the named indicator via the indicators lookup, which carries the value
# and its published/empirical provenance (indicators.py); tau = published 1-AP half-decay / ln2. Set
# `indicator` to the construct imaged -- 'jGCaMP8s' (default), 'ribo-jGCaMP8s', 'soma-jGCaMP8s', 'GCaMP6s', ...
# (The previous hard-coded 0.6 was a GCaMP6f value.) Empirical per-session decay: report_indicator_tau.py.
indicator = opts.indicator
db['tau'] = indicators.indicator_tau(indicator)
db['fs'] = md['framerate']
db['mesoscan'] = False  # Load json file containing mesoscope metadata.
# db['frames_include'] = -1  # Process only a subset of # frames.

# - Bidirectional phase offset settings
# With do_bidiphase suite2p estimates ONE whole-pixel offset between odd and even lines from the first nimg_init
# frames (phase correlation over whole lines) and, if it is not 0, moves the odd lines of EVERY frame by it before
# registering. For a classic movie that is the only correction of the line offset there is (suite2p applied 1 px in
# 174 of the 414 extractions that existed on 2026-12-30). An --undistort movie is different: the reshape step has
# already aligned the lines in raw-pixel space to a fraction of a pixel (its *_stitch.json records line_offset_px),
# so suite2p's estimate can only be 0 or wrong. It WAS wrong once: 1 px (1.5 um) for the Curly20231103d162355tUTC
# `select` movie at 1.5 um, driven by the strip edges, where the start of every sweep is dim on one line parity
# (mroi_geometry.suite2p_line_shift). A classic movie has the same strip edges, so the same can happen to it.
# Hence --bidiphase auto goes by a MEASUREMENT and not by the kind of movie (DH, 2026-12-30): the offset is
# measured the way suite2p does, on the frames it would use, over whole lines (suite2p's own answer) and in the
# middle of every strip (the answer without the strip edges). suite2p's shift is turned on only if a whole-pixel
# offset shows inside the strips, with a warning: that catches a classic movie that needs it and a stitched movie
# whose lines the stitch left misaligned. The rule, the fallback for a movie that cannot be measured, and every
# message are in mroi_geometry.line_shift_plan. The measurement runs in every mode, so that 'on' and 'off' are
# checked against it too. It also gives the offset inside the strips to a FRACTION of a pixel, from the mean of the
# same frames (mroi_geometry.measure_line_shift), and THAT number, rounded to the nearest whole pixel, is what
# 'auto' goes by: suite2p's estimate reads a small offset low in narrow blocks and would let a real 1 px pass.
# suite2p moves whole pixels only, so a classic movie keeps whatever fraction it has (about half a pixel in the two
# sessions measured), and that is printed.
lines_aligned_by_stitch = stitch is not None and stitch.get('line_offset_px') is not None
if ppext in ('.h5', '.hdf5'):
    import h5py
    import mroi_geometry
    # Scan strips side by side in the plane: from the stitch record, else from the session metadata (1 if neither
    # says, which measures the middle of the frame).
    n_strips = (len(stitch['overlaps_um']) + 1 if stitch is not None and stitch.get('overlaps_um') is not None
                else int(md.get('n_mrois') or 1))
    with h5py.File(source_preproc, 'r') as movie_file:
        movie = movie_file[db['h5py_key']]
        picked = np.linspace(0, movie.shape[0], 1 + min(500, movie.shape[0]), dtype=int)[:-1]  # ops['nimg_init'] below

        def movie_chunks():
            for start in range(0, len(picked), 20):
                yield np.stack([movie[int(i)] for i in picked[start:start + 20]])

        try:
            measured = mroi_geometry.measure_line_shift(movie_chunks(), n_strips)
        except ValueError as too_narrow:  # strips narrower than the search: the plan then goes by the kind of movie
            print('Line shift not measured: {}.'.format(too_narrow))
            measured = {}
    line_shift = mroi_geometry.line_shift_plan(opts.bidiphase, measured.get('whole_lines'), measured.get('inside_strips'),
                                               lines_aligned_by_stitch, measured.get('needed_px'))
else:
    import mroi_geometry
    line_shift = mroi_geometry.line_shift_plan(opts.bidiphase, lines_aligned_by_stitch=lines_aligned_by_stitch)
ops['do_bidiphase'] = line_shift['do_bidiphase']
for line in line_shift['notes']:
    print(line)
print("suite2p's own line shift (do_bidiphase): {} (--bidiphase {}).".format(
    'ON' if ops['do_bidiphase'] else 'OFF', opts.bidiphase))
for line in line_shift['warnings']:
    warn(line)
# db['bidiphase'] = 0
# db['bidi_corrected'] = False  # Do bidirectional scan correction during registration?

# - Rigid registration settings
ops['do_registration'] = True
# db['align_by_chan'] = 1
ops['keep_movie_raw'] = False  # Save binary file of non-registered frames.
ops['delete_bin'] = not opts.keep_bin  # Delete binary file of registered frames (--keep-bin retains data.bin).
ops['reg_tif'] = not opts.no_reg_tif  # Save registered image stacks.
ops['reg_tif_chan2'] = False
# ops['force_refImg'] = False  # Use refImg from path stored in saved ops.
ops['two_step_registration'] = False  # Run registration twice (for low SNR data), requires 'keep_movie_raw' to be True.
ops['nimg_init'] = 500  # Template image frame size.
if md['n_frames'] > 2000:
    batch_size = 2000
elif md['n_frames'] > 1000:
    batch_size = 1000
else:
    batch_size = md['n_frames']
if opts.batch_size is not None:
    if opts.batch_size < 1:
        raise argparse.ArgumentTypeError('--batch-size must be at least 1 ({}).'.format(opts.batch_size))
    batch_size = min(opts.batch_size, md['n_frames'])
ops['batch_size'] = batch_size
# ops['subpixel'] = 10  # Precision of subpixel registration (in 1/subpixel steps).
# ops['maxregshift'] = 0.1  # Max allowed rigid shift as a fraction of frame size.
# ops['smooth_sigma'] = 1.15  # Gaussian SD (px) for smoothing phase correlation between the template and frame.
# ops['smooth_sigma_time'] = 0  # Gaussian SD (frames) for smoothing phase correlation between the template and frame.
# ops['th_badframes'] = 1.0  # Set threshold for throwing out bad frames, with lower values excluding more frames.
# ops['norm_frames'] = True  # Normalize frames before shift detection.
# ops['pad_fft'] = False  # Pad image before running FFT.

# - Single-photon (1P) registration settings
ops['1Preg'] = False
# ops['spatial_hp_reg'] = 42  # Spatial high-pass filtering window before registration.
# ops['pre_smooth'] = 0  # Gaussian SD for smoothing before spatial high-pass filtering.
# ops['spatial_taper'] = 40  # Amount (px) to taper image edges before registration. Set > 3*ops[‘smooth_sigma’].

# - Non-rigid registration settings
ops['nonrigid'] = True
ops['block_size'] = [128, 128]  # Edge size (px) of blocks.
ops['snr_thresh'] = 1.2  # SNR threshold for phase correlation peak to noise. Smooths until above. Set 1 no smoothing.
ops['maxregshiftNR'] = 5.0  # Max non-rigid pixel shift relative to rigid result.

# - Cell detection settings
# Anatomical cell detection settings to use cellpose to detect ROIs (if anatomical_only > 0)
#     Options for anatomical_only are: 1 = max_proj / mean_img, 2 = mean_img, 3 = mean_img_enhanced, 4 = max_proj
# The image cellpose sees is suite2p's own, as recorded. The flat-fielded mean image of flat_field.py (dim strip edges
# of an --undistort movie divided out) is an image output for figures and deliberately NOT a detection option here
# (DH, 2026-12-31): tested on Curly20231103d162355tUTC it added 862 ROIs with no signal and no tuned ones, with no
# harm to traces shown either. The numbers are in the comment above flat_field.flat_field_mean_image.
ops['anatomical_only'] = 3 if opts.anatomical_only is None else opts.anatomical_only
if ops['anatomical_only'] > 0:
    if md['fov']['neurondiameter_px'] is not None:
        # Set estimated cell diameter (px) for cellpose.
        ops['diameter'] = int_if_integral(md['fov']['neurondiameter_px'] - 1)  # TODO * * * TEMPORARY HACK NEED PX SIZE EST 2pRAM
        print('Estimated diameter for cellpose anatomical ROI detection is {}px.'.format(md['fov']['neurondiameter_px']))
    else:
        # Set diameter to 0 for automatic estimation.
        ops['diameter'] = 0
    ops['cellprob_threshold'] = -3.5  # Threshold of input to sigmoid cell probability function, varying from -6 to 6.
    ops['flow_threshold'] = 1.5  # Maximum error of flows for each mask. Increase for more ROIs, decrease for fewer.
    if opts.diameter is not None:
        ops['diameter'] = int_if_integral(opts.diameter)
    if ops['diameter'] and (opts.diameter_x is not None or pixel_x_per_y != 1.0):
        # Pixels that are not square: suite2p takes the diameter as a (y, x) pair and resizes the image along y by
        # x / y before cellpose, so that a round cell is round again there (suite2p/detection/anatomical.py).
        diameter_x = opts.diameter_x if opts.diameter_x is not None else ops['diameter'] / pixel_x_per_y
        ops['diameter'] = [ops['diameter'], int_if_integral(diameter_x)]
        print('Pixels are not square: cell diameter {} px along y, {} px along x.'.format(*ops['diameter']))
    if opts.cellprob is not None:
        ops['cellprob_threshold'] = opts.cellprob
    if opts.flow is not None:
        ops['flow_threshold'] = opts.flow
    if opts.spatial_hp_cp is not None:
        ops['spatial_hp_cp'] = opts.spatial_hp_cp  # Spatial high-pass filtering window size (v9: 0.5).
    # ops['spatial_hp_cp'] = 0  # Spatial high-pass filtering window size.
    # ops['pretrained_model'] = 'cyto'  # Path to pretrained model.
    # ops['chan2_thres']  # Threshold for detecting an ROI in channel 2.
# Functional cell detection settings
ops['roidetect'] = True
ops['sparse_mode'] = True  # Use 'sparse_mode' algorithm.
ops['denoise'] = False  # Denoise before cell detection in 'sparse_mode'.
# Documentation says 'smooth_masks' defaults to True, but it is not set in default_ops().
# ops['smooth_masks'] = True  # Smooth ROI masks in final pass of cell detection.
ops['connected'] = True  # Require ROI pixels to be fully connected.
# Check resolution to determine spatial scale.
#     Options for spatial_scale are: 0 = multi-scale, 1 = 6px, 2 = 12px, 3 = 24px, 4 = 48px
spatial_scales = {1: 6, 2: 12, 3: 24, 4: 48}
if ops['anatomical_only'] <= 0:
    if md['fov']['neurondiameter_px'] is not None:
        ssv = min(spatial_scales.values(), key=lambda x: abs(x - md['fov']['neurondiameter_px']))
        ssk = list(spatial_scales.keys())[list(spatial_scales.values()).index(ssv)]
        ops['spatial_scale'] = ssk
        print('Estimated diameter for functional ROI detection is {} pixels, '.format(md['fov']['neurondiameter_px']) +
              'using spatial scale {} ({}px).'.format(ssk, ssv))
    else:
        spatial_scales = None
        ops['spatial_scale'] = 0
ops['nbinned'] = 5000  # Max binned frames for cell detection, default 5000.
ops['max_iterations'] = 25  # 50
ops['threshold_scaling'] = 0.2  # Multiplier for ROI detection threshold. Lower values yield more ROIs. Default '1.0'.
ops['max_overlap'] = 0.9  # Allowed overlap proportion between ROIs. Default '0.75'.
if opts.threshold_scaling is not None:
    ops['threshold_scaling'] = opts.threshold_scaling
if opts.max_overlap is not None:
    ops['max_overlap'] = opts.max_overlap
ops['high_pass'] = 100  # Mean subtraction across time is performed with window of size ‘high_pass’ (frames?).
ops['spatial_hp_detect'] = 25.0  # Spatial high-pass window size for neuropil subtraction.

# - Neuropil extraction settings
ops['neuropil_extract'] = True
ops['allow_overlap'] = False  # Extract fluorescence signal from overlapping regions of ROIs.
ops['inner_neuropil_radius'] = 2  # Number of pixels to keep between ROI and neuropil donut. Default '2'.
ops['min_neuropil_pixels'] = 350  # Minimum number (px) used to compute neuropil.
if pixel_x_per_y != 1.0:
    # Pixels finer along x than along y: more of them for the same area of tissue as 350 square pixels.
    ops['min_neuropil_pixels'] = int(round(350 / pixel_x_per_y))
ops['pixel_x_per_y'] = pixel_x_per_y  # Not a suite2p setting: a record of the movie's pixel shape (1 = square).
ops['lam_percentile'] = 50.0  # Percentile of neuropil area to ignore when excluding cell ROIs. Default '50.0'.
# Shape of the neuropil mask (DH, 2026-12-27). suite2p's default ('False') grows the mask as the ROI's bounding
# RECTANGLE, only because that is quick to compute: the rectangle's corners sample neuropil farther from the cell than
# its sides do. 'True' grows the mask evenly around the ROI's own outline ("circular"), which suite2p itself computes
# 10 times slower than the rectangle. neuropil_masks.py builds exactly suite2p's circular masks (identical pixels)
# with one distance transform per ROI, about 200 times faster than suite2p does, so the evenly grown mask now costs
# less than the rectangle. Reasons and measurements: the header of neuropil_masks.py. Extractions made before this
# date used the rectangle: --neuropil-shape rectangle brings it back (suite2p's own code then runs unchanged).
# --neuropil-shape disc gives a true round surround instead (straight-line distance). That one is NOT a suite2p
# option: it also runs with circular_neuropil = True, so only the two records below tell it from the diamond.
# DEFAULT SINCE 2026-12-29 (DH): 'circle', every pixel inside one circle about the ROI's center of mass, minus the ROI
# and the ring around it. It does not copy the ROI's outline, which on a cut-and-butt 2pRAM plane is itself distorted
# by the resonant scan. Not a suite2p option either (same two records); neuropil_masks.DEFAULT_SHAPE is the one line
# to change, and --neuropil-shape diamond gives the stock-suite2p-reproducible mask back for one run.
ops['circular_neuropil'] = neuropil_masks.circular_setting(opts.neuropil_shape)
# Not suite2p settings: records in ops.npy of the shape asked for and of the code that built the masks.
ops['neuropil_shape'] = opts.neuropil_shape
ops['neuropil_mask_builder'] = neuropil_masks.BUILDERS[opts.neuropil_shape]
# Optional and off by default: masks that stay inside the scan strip of their ROI (--neuropil-own-strip; the header of
# neuropil_masks.py says what it repairs and its limits). The strip of every column of the plane comes from the
# session metadata and the width of the movie.
ops['neuropil_own_strip'] = bool(opts.neuropil_own_strip)
neuropil_column_strip = None
if opts.neuropil_own_strip:
    if opts.neuropil_shape == 'rectangle':
        raise argparse.ArgumentTypeError('--neuropil-own-strip needs --neuropil-shape circle, diamond or disc: the '
                                         'rectangle is built by suite2p itself.')
    if ppext not in ('.h5', '.hdf5'):
        raise argparse.ArgumentTypeError('--neuropil-own-strip needs an HDF5 movie (to read the plane width).')
    import h5py
    import mroi_geometry
    with h5py.File(source_preproc, 'r') as h5file:
        plane_width = int(h5file[db['h5py_key']].shape[-1])
    neuropil_column_strip = mroi_geometry.column_strip(
        mroi_geometry.plane_geometry(source_path, {'Lx': plane_width, 'h5py': source_preproc}, md=md))
    print('Neuropil masks stay inside their own strip: {} strips across {} columns.'.format(
        len(np.unique(neuropil_column_strip)), plane_width))

# - Spike deconvolution settings
ops['spikedetect'] = True
# Method for computing baseline of teach fluorescence trace.
#     Options are: 'maximin', 'prctile', 'constant', 'constant_percentile'.
ops['baseline'] = 'maximin'
ops['win_baseline'] = 60  # Maximin filter window size (sec).
ops['sig_baseline'] = 10  # Gaussian filter width (sec) for filtering before baseline estimation.
ops['prctile_baseline'] = 8  # Percentile of trace to use as 'constant_percentile' baseline.
ops['neucoeff'] = 0.7  # Neuropil signal subtraction coefficient. Default '0.7'.

# - Cell classifier settings
ops['soma_crop'] = True  # Crop dendrites for cell classification stats like compactness.
# ops['use_builtin_classifier'] = False
# ops['classifier_path'] = ''

# - Output settings
ops['report_time'] = True  # Output processing time metrics for each plane in timing dictionary.
ops['save_nwb'] = False
ops['save_mat'] = False
if ops['roidetect'] and ops['anatomical_only'] <= 0 and ops['spatial_scale'] != 0:
    db['save_folder'] = 'suite2p_func{}px'.format(spatial_scales[ops['spatial_scale']])
elif ops['anatomical_only'] > 0:
    # {:g} keeps the historical folder names (14 -> '14px', -3.5 -> 'pt-3p5', 1.5 -> 'ft1p5') while giving clean
    # names for sweep values passed as floats (-6.0 -> 'pt-6', 0.0 -> 'ft0').
    if isinstance(ops['diameter'], list):
        d_str = '{:g}x{:g}px'.format(*ops['diameter'])  # (y, x) pair for pixels that are not square
    elif ops['diameter'] > 0:
        d_str = '{:g}px'.format(ops['diameter'])
    else:
        d_str = '0'
    cpt_str = '{:g}'.format(ops['cellprob_threshold']).replace('.', 'p')
    ft_str = '{:g}'.format(ops['flow_threshold']).replace('.', 'p')
    db['save_folder'] = 'suite2p_cellpose{}_d{}_pt{}_ft{}'.format(ops['anatomical_only'], d_str, cpt_str, ft_str)
if opts.tag:
    db['save_folder'] += '_' + opts.tag
# ops['reg_file'] = os.path.join(db['save_path0'], db['save_folder'], 'plane0', 'data.bin')

# Run suite2p.
print('Running suite2p with save_folder: {}'.format(db['save_folder']))
s2pops = suite2p.default_ops()
runops = {**s2pops, **ops}
# suite2p builds its circular neuropil masks slowly; have it call the distance-transform builder for them instead
# (same masks for 'diamond', a true disc for 'disc'; see ops['circular_neuropil'] above). The rectangle branch is left
# to suite2p.
if opts.neuropil_shape != 'rectangle':
    neuropil_masks.use_in_suite2p(opts.neuropil_shape, column_strip=neuropil_column_strip, x_per_y=pixel_x_per_y)
ops_out = None  # stays None if run_s2p raises; the ops_in files below are still written for provenance
try:
    ops_out = suite2p.run_s2p(ops=runops, db=db)
    print(set(ops_out.keys()).difference(ops.keys()))
except ValueError as value_error:
    warn('suite2p failed to run properly: {}'.format(value_error))
except Exception as error:
    warn('suite2p failed to run properly: {}'.format(error))

# At least for hdf5 inputs, suite2p creates its default folder for converting image data to a binary file.
# Remove it if it exists and is empty.
default_suite2p_folder = 'suite2p'
default_suite2p_path = os.path.join(source_path, default_suite2p_folder)
if db['save_folder'] != default_suite2p_folder:
    if os.path.isdir(default_suite2p_path):
        contents = os.listdir(default_suite2p_path)
        for c in contents:
            cp = os.path.join(default_suite2p_path, c)
            if os.path.isdir(cp):
                subcontents = os.listdir(cp)
                if not subcontents:
                    os.rmdir(cp)
                else:
                    warn('Not removing suite2p sub-directory ({}), not empty.'.format(cp))
            else:
                warn('Not removing suite2p default directory ({}), not empty.'.format(default_suite2p_path))
                break
        contents = os.listdir(default_suite2p_path)
        if not contents:
            os.rmdir(default_suite2p_path)
        else:
            warn('Not removing suite2p default directory ({}), not empty.'.format(default_suite2p_path))

# Save options separately from suite2p.
save_folder_path = os.path.join(db['save_path0'], db['save_folder'])
save_opsin_path = os.path.join(save_folder_path, 'ops_in.npy')
save_opsnodb_path = os.path.join(save_folder_path, 'ops_in_nodb.npy')
save_opsdbonly_path = os.path.join(save_folder_path, 'ops_in_dbonly.npy')
save_opsout_path = os.path.join(save_folder_path, 'ops_out.npy')
ops_in = {**ops, **db}
np.save(save_opsin_path, ops_in)
np.save(save_opsnodb_path, ops)
np.save(save_opsdbonly_path, db)
if ops_out is None:
    # run_s2p failed (warned above): no ops_out to save; exit non-zero so callers and background tasks see it.
    sys.exit('suite2p run failed for save_folder {}; see warnings above'.format(db['save_folder']))
np.save(save_opsout_path, ops_out)
