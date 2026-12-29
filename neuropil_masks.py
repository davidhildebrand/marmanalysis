#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Neuropil masks for suite2p extractions: the surround of an ROI grown evenly in every direction ("circular"), built
with ONE distance transform per ROI. Used for every new extraction (DH's decision, 2026-12-27).

FOUR SHAPES, and which one new extractions get. 'rectangle' is suite2p's default and every extraction made before
2026-12-27 has it. 'diamond' is suite2p's own "circular" option, built fast here, the default from 2026-12-27 to
2026-12-29. 'disc' is a ring of even width around the ROI's outline. 'circle' is one circle about the ROI's center
of mass and is the DEFAULT SINCE 2026-12-29 (``DEFAULT_SHAPE``). Each has its own section below. The sections are in
the order the shapes were built, so the first ones speak of the diamond as "this module".

WHAT A NEUROPIL MASK IS
suite2p reads an ROI's neuropil trace (Fneu) as the plain mean of the pixels of a mask around the ROI. The mask starts
``inner_neuropil_radius`` pixels outside the ROI, leaves out every pixel that belongs to a detected cell, and is grown
5 pixels per round until it holds more than ``min_neuropil_pixels`` usable pixels (or for 100 rounds).

WHY NOT SUITE2P'S OWN TWO WAYS OF GROWING IT
  1. ``circular_neuropil = False``, suite2p's DEFAULT: each round widens the BOUNDING RECTANGLE of the ROI by 5 pixels
     on every side. It is the default because it is cheap to compute, and suite2p's own docstrings say so ("slower if
     circular", "(SLOW)"). The rectangle does not follow the cell: its corners lie farther from the ROI than its
     sides, so how far away the neuropil is sampled depends on the direction and on how the ROI happens to sit on the
     pixel grid.
  2. ``circular_neuropil = True``: each step adds the four neighbors of every pixel, so the mask follows the ROI's own
     outline and holds every usable pixel within the same number of steps of it. That is the surround one would draw
     by hand, but suite2p builds it slowly: every one of the steps sorts the whole pixel list again (np.unique), and
     every ROI allocates and searches a full-frame image. Measured on the 14,619 ROIs of Curly20231103d162355tUTC
     (2026-12-25): 28.9 ms per ROI, 422 s in all, 10 times the rectangle (2.9 ms per ROI, 42 s).

WHAT THIS MODULE DOES INSTEAD
"Grown k steps to the four neighbors" is the same set of pixels as "at most k steps along rows and columns from the
ROI", which is the city-block distance. One distance transform in a small window around the ROI therefore gives every
round of suite2p's growth at once, and the rule that picks the round is suite2p's own, unchanged. The result is
IDENTICAL to suite2p's ``circular_neuropil = True``, pixel for pixel: 554 of 554 ROIs of Curly20231103d162355tUTC and
492 of 492 of Cadbury20221016d152643tUTC against suite2p 0.14.4 (2026-12-27, chosen to include the ROIs nearest the
frame's edges, the widest masks, and the largest ROIs), and tests/test_neuropil_masks.py against suite2p itself in
both installed versions. It takes 0.14 ms per ROI: 2.1 s for the same 14,619 ROIs. That is about 200 times faster than
suite2p's circular option and about 20 times faster than its rectangle.

So nothing about the extraction is private to this code: stock suite2p with ``circular_neuropil = True`` gives the
same masks, the same Fneu, and the same corrected traces. Only the waiting differs. Every extraction made this way
records ``circular_neuropil = True`` in its ops.npy.

THREE THINGS TO KNOW
  * "Circular" is suite2p's word. The steps run along rows and columns, so the outline is the ROI's own shape with
    slanted corners (a diamond around every ROI pixel), not a disc. A Euclidean distance transform gives a true disc
    at nearly the same speed, but no stock suite2p setting would reproduce it, so it is an option and not the default
    (``shape='disc'``, further down).
  * Extractions made before 2026-12-27 used the rectangle. The two masks of one ROI share about two thirds of their
    pixels (median 0.68 on Curly20231103d162355tUTC, 0.65 on Cadbury20221016d152643tUTC), so Fneu and the
    neuropil-corrected traces of a new extraction are not sample for sample those of an old one.
    ``circular_neuropil`` in ops.npy says which one an extraction has.
  * Neither shape knows about 2pRAM strip seams, and this choice does not repair what happens there (a mask that
    reaches into the neighboring strip mixes pixels scanned 31 to 43 ms apart: mROI_undistort_stitch_study.md; the
    repair is the own-strip option further down). For the same number of pixels the circular mask is wider along rows
    and columns (median 40 against 31 columns on Curly20231103d162355tUTC), so somewhat MORE masks cross a seam (20.5%
    against 15.4% of ROIs there, 23.0% against 19.7% on Cadbury20221016d152643tUTC), while an ROI right at a seam
    keeps slightly more of its mask in its own strip (0.56 against 0.54 within 6 um on Curly, 0.61 against 0.58 on
    Cadbury).

THE TRUE DISC, AS AN OPTION (DH, 2026-12-27: "Even if we don't ultimately use it, I would like the option")
``shape='disc'`` measures the distance to the ROI in a straight line (Euclidean distance transform) instead of along
rows and columns. Everything else is suite2p's rule, unchanged: the inner ring, the pixels of cells left out, 5 pixels
per round until the mask holds more than ``min_neuropil_pixels``. The result is a ring of even width around the ROI's
outline, which is what the Suite2p paper describes: pixels averaged in a "donut"-like area around the ROI, drawn as
annuli in its Figure 3 (Pachitariu et al. 2016, bioRxiv, https://doi.org/10.1101/061507). Neither that paper nor
suite2p's code or settings give a reason for the rectangle or for growing by four neighbors, other than speed.
  * NOT A SUITE2P OPTION. No setting of stock suite2p gives these masks, so an extraction made with ``shape='disc'``
    can only be reproduced with this module. It still runs under ``circular_neuropil = True`` (that is the branch of
    suite2p this module replaces), so ops.npy also records ``neuropil_shape = 'disc'`` and the builder's name. Read
    THOSE to tell a disc from a diamond.
  * Measured 2026-12-27 on both sessions (mROI_undistort_stitch_study.md): rectangle, diamond, and disc give traces of
    the same level, the same frame-to-frame noise, and the same coupling of F to Fneu, within 1%. Corrected traces
    agree at r 0.985 to 0.997 between shapes. So the disc is the cleaner definition, not a measured improvement.
  * At the same number of rounds a disc holds more pixels than a diamond (median 542 against 429 on Curly, 506
    against 474 on Cadbury), and it takes about 1.5 times as long to build (5.4 s against 3.5 s for 14,619 ROIs).

MASKS THAT STAY IN THE ROI'S OWN STRIP, AS AN OPTION, OFF BY DEFAULT (built 2026-12-27, after the test given here)
A 2pRAM plane is stitched from strips that are scanned one after another: the same row of two neighboring strips is 31
to 43 ms apart. A neuropil mask that reaches across a seam therefore averages pixels scanned at two different moments,
and the neuropil correction subtracts the neighboring strip's moment from an ROI of this strip. With ``column_strip``
(the strip of every column of the plane, ``mroi_geometry.column_strip``) a mask may use only pixels of the strip under
the ROI's mean column, and grows along the strip instead until it holds enough of them.
  * Why: on Curly20231103d162355tUTC (3 um pixels, a fifth of the masks cross a seam) trial-to-trial correlations of
    pairs 30 to 60 um apart are 0.087 for two ROIs on the same side of a seam and -0.028 across it, against 0.048 in
    the strip interior. With own-strip masks they are 0.058 and +0.002, and with the brain's position regressed out
    as well 0.035 and 0.031 against 0.041: the seam effect is gone. Tuning is not affected either way (selective ROIs
    106 against 110, the difference being threshold crossings). Details: mROI_undistort_stitch_study.md.
  * Not needed where masks hardly reach a seam: Cadbury20221016d152643tUTC (1 um pixels) shows no sign flip.
  * Limits. The masks are drawn on the REGISTERED plane, and registration moves every frame by the brain's
    displacement, so "the strip of a column" is exact only on average: off by the brain's motion along x (0.4 pixel SD
    on Curly, 4 pixels on Cadbury). An ROI that itself spans a seam is given the strip of its mean column. In an
    ``--undistort`` plane with blended overlaps the strips are divided at the middle of each overlap.
  * Not a suite2p option, with either shape. ops.npy records ``neuropil_own_strip = True``.

THE CIRCLE ABOUT THE ROI'S CENTER OF MASS, THE DEFAULT FOR NEW EXTRACTIONS SINCE 2026-12-29 (DH: "The neuropil being
a circle from the cell ROI center of mass seems like the most sensible approach to me", and, on leaving stock suite2p
behind: "we can also just share our code to make sure people can run the same analysis")
``shape='circle'``: every usable pixel inside ONE circle drawn about the ROI's center of mass, except the ROI itself
and the pixels within ``inner_neuropil_radius`` of its outline.
  * Why this one. The three shapes above all grow from the ROI's OUTLINE (or its bounding box), so the surround
    inherits the ROI's shape. On a cut-and-butt 2pRAM plane that shape is itself distorted: the resonant mirror
    samples evenly in time, so a round cell is drawn up to 1.4 times wider than tall at a strip edge and narrower at
    its center (mroi_geometry.py). A circle about one point does not copy the outline, whatever the ROI looks like:
    the neuropil is always sampled out to the same distance from the cell's center, in every direction.
  * The rule, kept as close to suite2p's as the shape allows. The center is the mean row and mean column of the
    ROI's pixels (suite2p hands this code the pixels of an ROI, not their weights). The circle starts where it
    just holds the whole ROI plus the inner ring, and its radius grows 5 pixels per round (suite2p's step) until the
    mask holds more than ``min_neuropil_pixels`` usable pixels, for at most 100 rounds. Pixels of detected cells are
    left out, as in every shape.
  * Pixels that are not square (``x_per_y``). An ``--undistort`` movie made with ``--canvas_pixel_um`` is finer
    along x than along y. A circle in pixels would then be an ellipse in the tissue. ``x_per_y`` (the x pixel size
    divided by the y pixel size, 1 for square pixels) makes every distance of this shape a distance in units of the
    y pixel, so the circle is round in the tissue. Only this shape uses it: the other three count steps in pixels.
  * NOT A SUITE2P OPTION. Like the disc it runs under ``circular_neuropil = True``; ops.npy records
    ``neuropil_shape = 'circle'`` and the builder's name. Measured 2026-12-27 on two sessions, no shape gives better
    traces than another (within 1% in level, frame noise, and coupling of F to Fneu), so this is the definition that
    makes the most sense, not a measured gain.

    grown_neuropil_masks(ypixs, xpixs, cell_pix, ..., shape=, column_strip=, x_per_y=)   the masks, same output as suite2p's
    use_in_suite2p(shape=, column_strip=, x_per_y=)             make suite2p call it for circular_neuropil = True
"""
import numpy as np
from scipy.ndimage import distance_transform_cdt, distance_transform_edt

EXTEND_BY = 5        # pixels added per round: hard-coded in suite2p.extraction.masks.create_neuropil_masks
MAX_ROUNDS = 100     # suite2p stops growing after this many rounds, however few pixels the mask holds
# 'diamond' = suite2p's circular_neuropil = True; 'rectangle' is suite2p's own default code and is not built here
SHAPES = ('diamond', 'disc', 'circle')
DEFAULT_SHAPE = 'circle'       # for NEW extractions (DH, 2026-12-29). One line to change it back: 'diamond'.
BUILDERS = {'diamond': 'neuropil_masks.grown_neuropil_masks (city-block distance transform; same pixels as suite2p '
                       'circular_neuropil=True)',
            'disc': 'neuropil_masks.grown_neuropil_masks (Euclidean distance transform: a true disc around the ROI; NOT a '
                    'suite2p option)',
            'circle': 'neuropil_masks.grown_neuropil_masks (one circle about the ROI center of mass, minus the ROI and its '
                      'inner ring; NOT a suite2p option)',
            'rectangle': 'suite2p (rectangle)'}
BUILDER = BUILDERS[DEFAULT_SHAPE]


def circle_neuropil_mask(ypix, xpix, ok, inner, min_pixels, x_per_y=1.0):
    """The 'circle' shape for one ROI: (rows, columns) of the usable pixels inside one circle about the ROI's center
    of mass, without the ROI and the ring of ``inner`` around its outline. ``ok``: (Ly, Lx) bool, the pixels a mask
    may use. ``x_per_y``: x pixel size over y pixel size; distances are in units of the y pixel. See the module
    header for the rule."""
    Ly, Lx = ok.shape
    cy, cx = float(ypix.mean()), float(xpix.mean())
    start = float(np.hypot(ypix - cy, (xpix - cx) * x_per_y).max()) + inner       # just holds the ROI and its inner ring
    rounds = 4                                                                    # enough for most ROIs: a small window
    while True:
        reach = start + rounds * EXTEND_BY                                        # the window holds every circle up to here
        y0, y1 = max(0, int(np.floor(cy - reach))), min(Ly, int(np.ceil(cy + reach)) + 1)
        x0, x1 = max(0, int(np.floor(cx - reach / x_per_y))), min(Lx, int(np.ceil(cx + reach / x_per_y)) + 1)
        roi = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        roi[ypix - y0, xpix - x0] = True
        from_centre = np.hypot((np.arange(y0, y1) - cy)[:, None], ((np.arange(x0, x1) - cx) * x_per_y)[None, :])
        # outside the ROI and its inner ring (straight-line distance to the outline, in the same units)
        free = ok[y0:y1, x0:x1] & (distance_transform_edt(~roi, sampling=(1.0, x_per_y)) > inner)
        dist = np.sort(from_centre[free])
        # A window that is the whole frame holds every pixel there is, so all 100 rounds can be counted in it.
        whole_frame = y0 == 0 and x0 == 0 and y1 == Ly and x1 == Lx
        radius, found = start, False
        for k in range(1, (MAX_ROUNDS if whole_frame else min(rounds, MAX_ROUNDS)) + 1):
            radius = start + k * EXTEND_BY
            if np.searchsorted(dist, radius, side='right') > min_pixels:
                found = True
                break
        if found or rounds >= MAX_ROUNDS or whole_frame:
            rows, cols = np.nonzero(free & (from_centre <= radius))
            return rows + y0, cols + x0
        rounds = min(MAX_ROUNDS, 2 * rounds)                                      # the window was too small


def grown_neuropil_masks(ypixs, xpixs, cell_pix, inner_neuropil_radius=2, min_neuropil_pixels=350, shape='diamond',
                         column_strip=None, x_per_y=1.0):
    """Neuropil masks grown evenly around every ROI, from one distance transform per ROI.

    ypixs, xpixs : per ROI, the rows and columns of its pixels
    cell_pix     : (Ly, Lx), nonzero where a pixel belongs to a detected cell (suite2p's create_cell_pix); those pixels
                   are never part of a neuropil mask
    shape        : 'diamond' = distance along rows and columns from the ROI's outline, exactly suite2p's
                   ``circular_neuropil = True``; 'disc' = straight-line distance from the outline; 'circle' = one
                   circle about the ROI's center of mass (see the module header for each)
    column_strip : None, or the strip of every column of the plane (length Lx, ``mroi_geometry.column_strip``). Then a
                   mask uses only pixels of the strip under the ROI's mean column (see the module header)
    x_per_y      : x pixel size divided by y pixel size, for movies whose pixels are not square. Used by 'circle'
                   only (see the module header)
    Returns a list with one array per ROI: the mask's pixels as flat indices (row * Lx + column), ascending, as
    suite2p.extraction.masks.create_neuropil_masks returns them (for 'diamond' without ``column_strip``, the same
    pixels as its circular=True).
    """
    if shape not in SHAPES:
        raise ValueError('shape must be one of %s, not %r' % (', '.join(SHAPES), shape))
    cell_pix = np.asarray(cell_pix)
    Ly, Lx = cell_pix.shape
    if column_strip is not None:
        column_strip = np.asarray(column_strip)
        if column_strip.shape != (Lx,):
            raise ValueError('column_strip must name the strip of each of the %d columns, got shape %s' % (Lx, column_strip.shape))
    usable = cell_pix < 0.5
    inner, min_pixels = int(inner_neuropil_radius), int(min_neuropil_pixels)
    x_per_y = float(x_per_y)
    if not x_per_y > 0:
        raise ValueError('x_per_y must be positive, got %r' % (x_per_y,))
    masks = []
    if shape == 'circle':
        for ypix, xpix in zip(ypixs, xpixs):
            ypix, xpix = np.asarray(ypix, dtype=np.int64), np.asarray(xpix, dtype=np.int64)
            if ypix.size == 0:                                    # an ROI without pixels has no surround
                masks.append(np.zeros(0, dtype=np.int64))
                continue
            ok = usable
            if column_strip is not None:
                # only pixels scanned in the ROI's own strip count and can be taken
                ok = usable & (column_strip == column_strip[int(np.rint(xpix.mean()))])[None, :]
            rows, cols = circle_neuropil_mask(ypix, xpix, ok, inner, min_pixels, x_per_y)
            masks.append(np.sort(np.ravel_multi_index((rows, cols), (Ly, Lx))))
        return masks
    for ypix, xpix in zip(ypixs, xpixs):
        ypix, xpix = np.asarray(ypix, dtype=np.int64), np.asarray(xpix, dtype=np.int64)
        if ypix.size == 0:                                        # an ROI without pixels has no surround
            masks.append(np.zeros(0, dtype=np.int64))
            continue
        # A window that reaches `margin` pixels past the ROI on every side holds EVERY pixel within `margin` steps of
        # the ROI, so the counts below are complete up to that distance. Four rounds are enough for most ROIs, and a
        # small window is what makes this fast; when more rounds are needed the window is widened and redone.
        margin = inner + 4 * EXTEND_BY
        while True:
            y0, y1 = max(0, ypix.min() - margin), min(Ly, ypix.max() + margin + 1)
            x0, x1 = max(0, xpix.min() - margin), min(Lx, xpix.max() + margin + 1)
            roi = np.zeros((y1 - y0, x1 - x0), dtype=bool)
            roi[ypix - y0, xpix - x0] = True
            if shape == 'diamond':
                steps = distance_transform_cdt(~roi, metric='taxicab')    # steps along rows and columns to the ROI
            else:
                # Straight-line distance, rounded UP to whole pixels: "within k pixels" is then steps <= k, exactly
                # (the square root of a whole number that is a perfect square comes out exact, so ceil is safe).
                steps = np.ceil(distance_transform_edt(~roi)).astype(np.int64)
            ok = usable[y0:y1, x0:x1]
            if column_strip is not None:
                # only pixels scanned in the ROI's own strip count and can be taken: the mask grows along the strip
                own = column_strip[int(np.rint(xpix.mean()))]
                ok = ok & (column_strip[x0:x1] == own)[None, :]
            within = np.cumsum(np.bincount(steps[ok], minlength=margin + 1))   # usable pixels within each distance
            whole_frame = y0 == 0 and x0 == 0 and y1 == Ly and x1 == Lx
            complete_to = np.inf if whole_frame else margin

            def count(k):
                return within[min(k, len(within) - 1)]

            # suite2p's rule: start at the inner ring and grow 5 pixels per round while the mask holds too few usable
            # pixels (those of the inner ring do not count), for at most 100 rounds.
            reach = inner
            for _ in range(MAX_ROUNDS):
                if reach > complete_to or count(reach) - count(inner) > min_pixels:
                    break
                reach += EXTEND_BY
            if reach <= complete_to:
                break
            margin = max(reach, 2 * margin)                       # the window was too small to count that far
        rows, cols = np.nonzero(ok & (steps <= reach) & (steps > inner))
        masks.append(np.ravel_multi_index((rows + y0, cols + x0), (Ly, Lx)))
    return masks


def circular_setting(shape):
    """The value suite2p's ``circular_neuropil`` must have for a shape: False only for its own rectangle."""
    if shape not in SHAPES + ('rectangle',):
        raise ValueError('neuropil shape must be rectangle, %s, not %r' % (' or '.join(SHAPES), shape))
    return shape != 'rectangle'


def use_in_suite2p(shape=DEFAULT_SHAPE, column_strip=None, x_per_y=1.0):
    """Make suite2p build its ``circular_neuropil = True`` masks with :func:`grown_neuropil_masks`, in this shape
    and, with ``column_strip``, inside each ROI's own strip. ``x_per_y``: x pixel size over y pixel size, for a
    movie whose pixels are not square (used by the 'circle' shape).

    suite2p.extraction.masks.create_masks looks its mask builder up by name when it runs, so replacing that name is
    enough for the whole pipeline (suite2p 0.14.x and 1.x alike). Only the circular branch is replaced: with
    ``circular_neuropil = False`` suite2p's own rectangle code runs, untouched. The caller still has to ASK for the
    circular branch (``ops['circular_neuropil'] = True``, or ``settings['extraction']['circular_neuropil'] = True`` in
    suite2p 1.x; :func:`circular_setting` gives the value for a shape). suite2p has no way to pass a shape or a strip
    layout along, so both are held here: calling this again sets them for the runs that follow (``column_strip=None``
    turns the own-strip rule off again). Returns the replacement.
    """
    if shape not in SHAPES:
        raise ValueError('shape must be one of %s, not %r' % (', '.join(SHAPES), shape))
    import suite2p.extraction as s2p_extraction
    import suite2p.extraction.masks as s2p_masks
    stock = s2p_masks.create_neuropil_masks
    if getattr(stock, 'stock', None) is not None:                # already replaced: only shape and strips may change
        stock.shape, stock.column_strip, stock.x_per_y = shape, column_strip, float(x_per_y)
        return stock

    def create_neuropil_masks(ypixs, xpixs, cell_pix, inner_neuropil_radius=2, min_neuropil_pixels=350, circular=False):
        if not circular:
            return stock(ypixs, xpixs, cell_pix, inner_neuropil_radius, min_neuropil_pixels, circular=False)
        return grown_neuropil_masks(ypixs, xpixs, cell_pix, inner_neuropil_radius, min_neuropil_pixels,
                                    shape=create_neuropil_masks.shape, column_strip=create_neuropil_masks.column_strip,
                                    x_per_y=create_neuropil_masks.x_per_y)

    create_neuropil_masks.shape, create_neuropil_masks.column_strip = shape, column_strip
    create_neuropil_masks.x_per_y = float(x_per_y)
    create_neuropil_masks.stock = stock                          # suite2p's own function, for tests and comparisons
    create_neuropil_masks.__doc__ = stock.__doc__
    s2p_masks.create_neuropil_masks = create_neuropil_masks
    if getattr(s2p_extraction, 'create_neuropil_masks', None) is stock:
        s2p_extraction.create_neuropil_masks = create_neuropil_masks
    return create_neuropil_masks
