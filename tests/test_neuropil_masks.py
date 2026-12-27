"""neuropil_masks.py: the distance-transform neuropil masks must be suite2p's ``circular_neuropil = True`` masks, pixel
for pixel. Checked against the rule written out the slow, obvious way (no suite2p needed) and against suite2p's own
function, in whichever suite2p this interpreter has (0.14.x in venv_s2p014, 1.x in .venv)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import neuropil_masks as nm  # noqa: E402


def grow(img, n):
    """Add the four neighbors of every True pixel, n times (what suite2p's extendROI does, on a whole image)."""
    for _ in range(n):
        out = img.copy()
        out[1:] |= img[:-1]
        out[:-1] |= img[1:]
        out[:, 1:] |= img[:, :-1]
        out[:, :-1] |= img[:, 1:]
        img = out
    return img


def written_out(ypix, xpix, cell_pix, inner, min_pixels):
    """suite2p.extraction.masks.create_neuropil_masks(circular=True) for one ROI, step by step on full-frame images."""
    usable = cell_pix < 0.5
    roi = np.zeros(cell_pix.shape, bool)
    roi[ypix, xpix] = True
    ring = grow(roi, inner)
    n_ring = int((usable & ring).sum())
    big, rounds = ring.copy(), 0
    while rounds < 100 and int((usable & big).sum()) - n_ring <= min_pixels:
        big = grow(big, 5)
        rounds += 1
    return np.flatnonzero(usable & big & ~ring)


def scene(seed, Ly, Lx, n_rois, radius=(2.0, 5.0), crowd=None):
    """Random blob ROIs, some of them on the frame's edges and corners. ``crowd`` = (rows, columns) slices that are
    filled with cell pixels, so masks next to them have to grow many rounds."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:Ly, :Lx]
    centers = [(0, 0), (0, Lx - 1), (Ly - 1, 0), (Ly - 1, Lx - 1), (0, Lx // 2), (Ly // 2, 0), (Ly - 1, Lx // 3), (Ly // 3, Lx - 1)]
    centers += [(rng.uniform(0, Ly - 1), rng.uniform(0, Lx - 1)) for _ in range(max(0, n_rois - len(centers)))]
    ypixs, xpixs = [], []
    cell_pix = np.zeros((Ly, Lx), bool)
    for cy, cx in centers[:n_rois]:
        ry, rx = rng.uniform(*radius), rng.uniform(*radius)            # elongated blobs: the outline matters
        blob = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
        blob[int(round(cy)), int(round(cx))] = True
        y, x = np.nonzero(blob)
        ypixs.append(y)
        xpixs.append(x)
        cell_pix |= blob & (rng.random((Ly, Lx)) < 0.8)                # as create_cell_pix: most ROI pixels, not all
    if crowd is not None:
        cell_pix[crowd] = True
    return ypixs, xpixs, cell_pix


SCENES = [dict(seed=1, Ly=90, Lx=120, n_rois=40),                                                # sparse field
          dict(seed=2, Ly=90, Lx=120, n_rois=260),                                               # dense field
          dict(seed=3, Ly=140, Lx=160, n_rois=30, crowd=(slice(20, 120), slice(30, 130))),       # many rounds needed
          dict(seed=4, Ly=24, Lx=28, n_rois=10, radius=(1.0, 2.5)),                              # frame too small: 100 rounds
          dict(seed=5, Ly=60, Lx=400, n_rois=50, radius=(3.0, 8.0))]                             # large ROIs, wide plane


@pytest.mark.parametrize('kw', SCENES)
@pytest.mark.parametrize('inner,min_pixels', [(2, 350), (0, 60), (4, 900)])
def test_same_pixels_as_the_rule_written_out(kw, inner, min_pixels):
    ypixs, xpixs, cell_pix = scene(**kw)
    got = nm.grown_neuropil_masks(ypixs, xpixs, cell_pix, inner, min_pixels)
    assert len(got) == len(ypixs)
    for y, x, mask in zip(ypixs, xpixs, got):
        np.testing.assert_array_equal(mask, written_out(y, x, cell_pix, inner, min_pixels))


def test_mask_leaves_out_cells_the_roi_and_its_inner_ring():
    ypixs, xpixs, cell_pix = scene(seed=6, Ly=90, Lx=120, n_rois=40)
    for y, x, mask in zip(ypixs, xpixs, nm.grown_neuropil_masks(ypixs, xpixs, cell_pix, 2, 350)):
        my, mx = np.unravel_index(mask, cell_pix.shape)
        assert not cell_pix[my, mx].any()
        steps = np.abs(my[:, None] - y[None, :]) + np.abs(mx[:, None] - x[None, :])   # city-block distance to the ROI
        nearest = steps.min(1)
        assert nearest.min() > 2 and len(mask) > 350
        # evenly grown: every usable pixel at most as far as the farthest mask pixel is in the mask
        yy, xx = np.mgrid[:cell_pix.shape[0], :cell_pix.shape[1]]
        d_all = (np.abs(yy[..., None] - y) + np.abs(xx[..., None] - x)).min(-1)
        expect = np.flatnonzero((d_all > 2) & (d_all <= nearest.max()) & ~cell_pix)
        np.testing.assert_array_equal(mask, expect)


def test_roi_without_pixels_gets_an_empty_mask():
    cell_pix = np.zeros((20, 20), bool)
    got = nm.grown_neuropil_masks([np.zeros(0, int), np.array([10])], [np.zeros(0, int), np.array([10])], cell_pix, 2, 50)
    assert got[0].size == 0 and got[1].size > 50


# ------------------------------------------------------------------------------------------- against suite2p ----
def stock_builder(masks_module):
    f = masks_module.create_neuropil_masks
    return getattr(f, 'stock', f)


@pytest.mark.parametrize('kw', SCENES)
def test_same_pixels_as_suite2p_circular(kw):
    masks = pytest.importorskip('suite2p.extraction.masks')
    ypixs, xpixs, cell_pix = scene(**kw)
    theirs = stock_builder(masks)(ypixs, xpixs, cell_pix, 2, 350, circular=True)
    ours = nm.grown_neuropil_masks(ypixs, xpixs, cell_pix, 2, 350)
    for a, b in zip(theirs, ours):
        np.testing.assert_array_equal(np.sort(a), b)


def test_use_in_suite2p_replaces_only_the_circular_branch_and_reaches_create_masks():
    masks = pytest.importorskip('suite2p.extraction.masks')
    import suite2p
    stock = stock_builder(masks)
    before = masks.create_neuropil_masks
    ypixs, xpixs, cell_pix = scene(seed=7, Ly=90, Lx=120, n_rois=60)
    box = stock(ypixs, xpixs, cell_pix, 2, 350, circular=False)
    circ = stock(ypixs, xpixs, cell_pix, 2, 350, circular=True)
    try:
        installed = nm.use_in_suite2p()
        assert masks.create_neuropil_masks is installed and installed.stock is stock
        assert nm.use_in_suite2p() is installed                         # a second call does not wrap it again
        for a, b in zip(box, masks.create_neuropil_masks(ypixs, xpixs, cell_pix, 2, 350, circular=False)):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(circ, masks.create_neuropil_masks(ypixs, xpixs, cell_pix, 2, 350, circular=True)):
            np.testing.assert_array_equal(np.sort(a), b)
        # the pipeline's own entry point: create_masks must end up in the replacement (it looks the name up when called)
        calls = []
        real = nm.grown_neuropil_masks

        def counting(*args, **kwargs):
            calls.append(len(args[0]))
            return real(*args, **kwargs)

        nm.grown_neuropil_masks = counting
        try:
            stats = [{'ypix': y, 'xpix': x, 'lam': np.ones(len(y), np.float32), 'radius': 4.0, 'overlap': np.zeros(len(y), bool)}
                     for y, x in zip(ypixs, xpixs)]
            v1 = int(str(getattr(suite2p, 'version', None) or getattr(suite2p, '__version__', '0')).split('.')[0]) >= 1
            if v1:
                _, neu = masks.create_masks(stats, 90, 120, circular_neuropil=True)
                _, neu_box = masks.create_masks(stats, 90, 120, circular_neuropil=False)
            else:
                ops = {'allow_overlap': False, 'inner_neuropil_radius': 2, 'min_neuropil_pixels': 350, 'lam_percentile': 50.0}
                _, neu = masks.create_masks(stats, 90, 120, ops=dict(ops, circular_neuropil=True))
                _, neu_box = masks.create_masks(stats, 90, 120, ops=dict(ops, circular_neuropil=False))
        finally:
            nm.grown_neuropil_masks = real
        assert calls == [len(stats)]                                    # once, for the circular request only
        used = masks.create_cell_pix(stats, Ly=90, Lx=120, lam_percentile=50.0)
        for a, b in zip(stock(ypixs, xpixs, used, 2, 350, circular=True), neu):
            np.testing.assert_array_equal(np.sort(a), b)
        for a, b in zip(stock(ypixs, xpixs, used, 2, 350, circular=False), neu_box):
            np.testing.assert_array_equal(a, b)
    finally:
        masks.create_neuropil_masks = before
        import suite2p.extraction as s2p_extraction
        if getattr(s2p_extraction, 'create_neuropil_masks', None) is not None:
            s2p_extraction.create_neuropil_masks = stock
