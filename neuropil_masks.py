#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Neuropil masks for suite2p extractions: the surround of an ROI grown evenly in every direction ("circular"), built
with ONE distance transform per ROI. Used for every new extraction (DH's decision, 2026-12-27).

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
    slanted corners (a diamond around every ROI pixel), not a disc. A Euclidean distance transform would give a true
    disc at the same speed, but no stock suite2p setting would reproduce it, so it is not used.
  * Extractions made before 2026-12-27 used the rectangle. The two masks of one ROI share about two thirds of their
    pixels (median 0.68 on Curly20231103d162355tUTC, 0.65 on Cadbury20221016d152643tUTC), so Fneu and the
    neuropil-corrected traces of a new extraction are not sample for sample those of an old one.
    ``circular_neuropil`` in ops.npy says which one an extraction has.
  * Neither shape knows about 2pRAM strip seams, and this choice does not repair what happens there (a mask that
    reaches into the neighboring strip mixes pixels scanned 31 to 43 ms apart: mROI_undistort_stitch_study.md). For the
    same number of pixels the circular mask is wider along rows and columns (median 40 against 31 columns on
    Curly20231103d162355tUTC), so somewhat MORE masks cross a seam (20.5% against 15.4% of ROIs there, 23.0% against
    19.7% on Cadbury20221016d152643tUTC), while an ROI right at a seam keeps slightly more of its mask in its own
    strip (0.56 against 0.54 within 6 um on Curly, 0.61 against 0.58 on Cadbury).

    grown_neuropil_masks(ypixs, xpixs, cell_pix, ...)   the masks, same arguments and output as suite2p's function
    use_in_suite2p()                                    make suite2p call it for circular_neuropil = True
"""
import numpy as np
from scipy.ndimage import distance_transform_cdt

EXTEND_BY = 5        # pixels added per round: hard-coded in suite2p.extraction.masks.create_neuropil_masks
MAX_ROUNDS = 100     # suite2p stops growing after this many rounds, however few pixels the mask holds
BUILDER = 'neuropil_masks.grown_neuropil_masks (city-block distance transform; same pixels as suite2p circular_neuropil=True)'


def grown_neuropil_masks(ypixs, xpixs, cell_pix, inner_neuropil_radius=2, min_neuropil_pixels=350):
    """suite2p's ``circular_neuropil = True`` neuropil masks, from one distance transform per ROI.

    ypixs, xpixs : per ROI, the rows and columns of its pixels
    cell_pix     : (Ly, Lx), nonzero where a pixel belongs to a detected cell (suite2p's create_cell_pix); those pixels
                   are never part of a neuropil mask
    Returns a list with one array per ROI: the mask's pixels as flat indices (row * Lx + column), ascending, exactly as
    suite2p.extraction.masks.create_neuropil_masks(..., circular=True) returns them.
    """
    cell_pix = np.asarray(cell_pix)
    Ly, Lx = cell_pix.shape
    usable = cell_pix < 0.5
    inner, min_pixels = int(inner_neuropil_radius), int(min_neuropil_pixels)
    masks = []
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
            steps = distance_transform_cdt(~roi, metric='taxicab')    # steps along rows and columns to the ROI
            ok = usable[y0:y1, x0:x1]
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


def use_in_suite2p():
    """Make suite2p build its ``circular_neuropil = True`` masks with :func:`grown_neuropil_masks`.

    suite2p.extraction.masks.create_masks looks its mask builder up by name when it runs, so replacing that name is
    enough for the whole pipeline (suite2p 0.14.x and 1.x alike). Only the circular branch is replaced: with
    ``circular_neuropil = False`` suite2p's own rectangle code runs, untouched. Calling this twice is harmless.
    The caller still has to ASK for the circular mask (``ops['circular_neuropil'] = True``, or
    ``settings['extraction']['circular_neuropil'] = True`` in suite2p 1.x). Returns the replacement.
    """
    import suite2p.extraction as s2p_extraction
    import suite2p.extraction.masks as s2p_masks
    stock = s2p_masks.create_neuropil_masks
    if getattr(stock, 'stock', None) is not None:                # already replaced
        return stock

    def create_neuropil_masks(ypixs, xpixs, cell_pix, inner_neuropil_radius=2, min_neuropil_pixels=350, circular=False):
        if not circular:
            return stock(ypixs, xpixs, cell_pix, inner_neuropil_radius, min_neuropil_pixels, circular=False)
        return grown_neuropil_masks(ypixs, xpixs, cell_pix, inner_neuropil_radius, min_neuropil_pixels)

    create_neuropil_masks.stock = stock                          # suite2p's own function, for tests and comparisons
    create_neuropil_masks.__doc__ = stock.__doc__
    s2p_masks.create_neuropil_masks = create_neuropil_masks
    if getattr(s2p_extraction, 'create_neuropil_masks', None) is stock:
        s2p_extraction.create_neuropil_masks = create_neuropil_masks
    return create_neuropil_masks
