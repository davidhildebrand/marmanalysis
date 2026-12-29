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
    for shape in nm.SHAPES:
        got = nm.grown_neuropil_masks([np.zeros(0, int), np.array([10])], [np.zeros(0, int), np.array([10])], cell_pix, 2, 50,
                                      shape=shape)
        assert got[0].size == 0 and got[1].size > 50


# -------------------------------------------------------------------------------------------- the true disc ----
def disc_written_out(ypix, xpix, cell_pix, inner, min_pixels):
    """The same rule with the straight-line distance to the ROI, computed pixel by pixel on the full frame."""
    usable = cell_pix < 0.5
    yy, xx = np.mgrid[:cell_pix.shape[0], :cell_pix.shape[1]]
    d2 = ((yy[..., None] - ypix) ** 2 + (xx[..., None] - xpix) ** 2).min(-1)      # squared distance, whole numbers
    n_ring = int((usable & (d2 <= inner ** 2)).sum())
    reach, rounds = inner, 0
    while rounds < 100 and int((usable & (d2 <= reach ** 2)).sum()) - n_ring <= min_pixels:
        reach += 5
        rounds += 1
    return np.flatnonzero(usable & (d2 <= reach ** 2) & (d2 > inner ** 2))


@pytest.mark.parametrize('kw', [k for k in SCENES if k['Ly'] * k['Lx'] * k['n_rois'] < 3e6])
@pytest.mark.parametrize('inner,min_pixels', [(2, 350), (0, 60), (4, 900)])
def test_disc_is_the_rule_with_straight_line_distance(kw, inner, min_pixels):
    ypixs, xpixs, cell_pix = scene(**kw)
    got = nm.grown_neuropil_masks(ypixs, xpixs, cell_pix, inner, min_pixels, shape='disc')
    for y, x, mask in zip(ypixs, xpixs, got):
        np.testing.assert_array_equal(mask, disc_written_out(y, x, cell_pix, inner, min_pixels))


def test_disc_is_round_where_the_diamond_is_not():
    """One-pixel ROI in an empty frame: the diamond reaches as far along rows as the disc and 0.71 as far diagonally."""
    cell_pix = np.zeros((101, 101), bool)
    y, x = [np.array([50])], [np.array([50])]
    reach = {}
    for shape in nm.SHAPES:
        my, mx = np.unravel_index(nm.grown_neuropil_masks(y, x, cell_pix, 2, 350, shape=shape)[0], cell_pix.shape)
        dy, dx = np.abs(my - 50), np.abs(mx - 50)
        on_diagonal = dy == dx
        reach[shape] = (dx[dy == 0].max(), np.hypot(dy, dx)[on_diagonal].max(), np.hypot(dy, dx).max())
    along, diagonal, farthest = reach['disc']
    assert diagonal > 0.9 * along and farthest <= along                 # round: no pixel beyond the reach along a row
    along, diagonal, farthest = reach['diamond']
    assert abs(diagonal / along - 2 ** -0.5) < 0.06 and farthest == along
    along, diagonal, farthest = reach['circle']
    assert diagonal > 0.9 * along and farthest <= along                 # round as well
    with pytest.raises(ValueError):
        nm.grown_neuropil_masks(y, x, cell_pix, 2, 350, shape='hexagon')


# --------------------------------------------------------------------- the circle about the centre of mass ----
def circle_written_out(ypix, xpix, cell_pix, inner, min_pixels, x_per_y=1.0):
    """The 'circle' rule pixel by pixel on the full frame: one circle about the mean row and column of the ROI,
    without the ROI and the pixels within ``inner`` of its outline; the radius starts where the circle just holds
    the ROI plus that ring and grows 5 per round until more than ``min_pixels`` usable pixels are inside."""
    usable = cell_pix < 0.5
    yy, xx = np.mgrid[:cell_pix.shape[0], :cell_pix.shape[1]]
    cy, cx = ypix.mean(), xpix.mean()
    from_centre = np.hypot(yy - cy, (xx - cx) * x_per_y)
    to_roi = np.sqrt(((yy[..., None] - ypix) ** 2 + ((xx[..., None] - xpix) * x_per_y) ** 2).min(-1))
    free = usable & (to_roi > inner)
    start = np.hypot(ypix - cy, (xpix - cx) * x_per_y).max() + inner
    radius = start
    for k in range(1, 101):
        radius = start + 5 * k
        if int((free & (from_centre <= radius)).sum()) > min_pixels:
            break
    return np.flatnonzero(free & (from_centre <= radius))


@pytest.mark.parametrize('kw', [k for k in SCENES if k['Ly'] * k['Lx'] * k['n_rois'] < 3e6])
@pytest.mark.parametrize('inner,min_pixels', [(2, 350), (0, 60), (4, 900)])
def test_circle_is_the_rule_written_out(kw, inner, min_pixels):
    ypixs, xpixs, cell_pix = scene(**kw)
    got = nm.grown_neuropil_masks(ypixs, xpixs, cell_pix, inner, min_pixels, shape='circle')
    for y, x, mask in zip(ypixs, xpixs, got):
        np.testing.assert_array_equal(mask, circle_written_out(y, x, cell_pix, inner, min_pixels))


def test_circle_does_not_copy_the_outline_of_the_roi():
    """A long thin ROI in an empty frame. The disc follows its outline, so it reaches much farther from the centre
    along the ROI than across it. The circle reaches equally far from the centre in every direction."""
    cell_pix = np.zeros((161, 161), bool)
    y, x = [np.full(31, 80)], [np.arange(65, 96)]                       # one row, 31 columns, centre (80, 80)
    far = {}
    for shape in ('disc', 'circle'):
        my, mx = np.unravel_index(nm.grown_neuropil_masks(y, x, cell_pix, 2, 350, shape=shape)[0], cell_pix.shape)
        far[shape] = (np.abs(mx[my == 80] - 80).max(), np.abs(my[mx == 80] - 80).max())   # along the ROI, across it
    assert far['disc'][0] > far['disc'][1] + 10
    assert abs(far['circle'][0] - far['circle'][1]) <= 1
    my, mx = np.unravel_index(nm.grown_neuropil_masks(y, x, cell_pix, 2, 350, shape='circle')[0], cell_pix.shape)
    assert np.hypot(my - 80, mx - 80).max() <= far['circle'][0] + 1e-9   # nothing outside the circle
    to_roi = np.hypot(my[:, None] - y[0][None, :], mx[:, None] - x[0][None, :]).min(1)
    assert to_roi.min() > 2                                              # the ROI and the ring around it are left out


def test_circle_is_round_in_the_tissue_when_pixels_are_not_square():
    """x pixels half the size of y pixels (x_per_y = 0.5): the mask spans twice as many columns as rows."""
    cell_pix = np.zeros((161, 321), bool)
    y, x = [np.array([80, 80])], [np.array([160, 161])]
    mask = nm.grown_neuropil_masks(y, x, cell_pix, 2, 350, shape='circle', x_per_y=0.5)[0]
    my, mx = np.unravel_index(mask, cell_pix.shape)
    rows, cols = np.abs(my - 80).max(), np.abs(mx - 160.5).max()
    assert abs(cols / rows - 2.0) < 0.15
    np.testing.assert_array_equal(mask, circle_written_out(y[0], x[0], cell_pix, 2, 350, x_per_y=0.5))
    with pytest.raises(ValueError):
        nm.grown_neuropil_masks(y, x, cell_pix, 2, 350, shape='circle', x_per_y=0.0)


# ------------------------------------------------------------------------------- masks inside the own strip ----
def test_own_strip_masks_use_only_the_strip_of_their_roi():
    kw = dict(seed=5, Ly=60, Lx=400, n_rois=50, radius=(3.0, 8.0))
    ypixs, xpixs, cell_pix = scene(**kw)
    strips = np.repeat(np.arange(5), 80)                               # five strips of 80 columns
    free = nm.grown_neuropil_masks(ypixs, xpixs, cell_pix, 2, 350)
    crossed = 0
    for shape in nm.SHAPES:
        own = nm.grown_neuropil_masks(ypixs, xpixs, cell_pix, 2, 350, shape=shape, column_strip=strips)
        for y, x, mask, loose in zip(ypixs, xpixs, own, free):
            mine = strips[int(np.rint(x.mean()))]
            assert (strips[mask % 400] == mine).all() and len(mask) > 350
            if shape == 'diamond':
                # the same as calling the pixels of every other strip "cells", on the full frame
                blocked = cell_pix | (strips != mine)[None, :]
                np.testing.assert_array_equal(mask, written_out(y, x, blocked, 2, 350))
                if (strips[loose % 400] == mine).all():
                    np.testing.assert_array_equal(mask, loose)          # nothing to cut: the mask is unchanged
                else:
                    crossed += 1
                    assert not np.array_equal(mask, loose)
    assert crossed >= 5                                                # the scene does put masks across seams
    with pytest.raises(ValueError):
        nm.grown_neuropil_masks(ypixs, xpixs, cell_pix, 2, 350, column_strip=strips[:-1])


def test_column_strip_of_a_plane():
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import mroi_geometry as mg
    np.testing.assert_array_equal(mg.column_strip({'strip': [0, 0, 1, 1, 2]}), [0, 0, 1, 1, 2])
    # an --undistort plane: columns left of a seam belong to the left strip
    got = mg.column_strip({'x_um': np.arange(10) * 3.0, 'seams_um': np.array([8.5, 20.0])})
    np.testing.assert_array_equal(got, [0, 0, 0, 1, 1, 1, 1, 2, 2, 2])
    with pytest.raises(ValueError):
        mg.column_strip({'x_um': np.arange(10) * 3.0})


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
        installed = nm.use_in_suite2p('diamond')
        assert masks.create_neuropil_masks is installed and installed.stock is stock
        assert nm.use_in_suite2p('diamond') is installed                # a second call does not wrap it again
        for a, b in zip(box, masks.create_neuropil_masks(ypixs, xpixs, cell_pix, 2, 350, circular=False)):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(circ, masks.create_neuropil_masks(ypixs, xpixs, cell_pix, 2, 350, circular=True)):
            np.testing.assert_array_equal(np.sort(a), b)
        # the disc goes through the same replaced branch; asking again switches the shape, the rectangle stays suite2p's
        assert nm.use_in_suite2p('disc') is installed and installed.shape == 'disc'
        disc = nm.grown_neuropil_masks(ypixs, xpixs, cell_pix, 2, 350, shape='disc')
        got = masks.create_neuropil_masks(ypixs, xpixs, cell_pix, 2, 350, circular=True)
        assert any(not np.array_equal(np.sort(a), b) for a, b in zip(circ, disc))      # really another mask
        for a, b in zip(disc, got):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(box, masks.create_neuropil_masks(ypixs, xpixs, cell_pix, 2, 350, circular=False)):
            np.testing.assert_array_equal(a, b)
        # the own-strip rule is passed on the same way, and switched off again by the next call without it
        strips = np.repeat(np.arange(3), 40)
        assert nm.use_in_suite2p('diamond', column_strip=strips).column_strip is strips
        got = masks.create_neuropil_masks(ypixs, xpixs, cell_pix, 2, 350, circular=True)
        for a, b in zip(nm.grown_neuropil_masks(ypixs, xpixs, cell_pix, 2, 350, column_strip=strips), got):
            np.testing.assert_array_equal(a, b)
        assert all((strips[m % 120] == strips[int(np.rint(x.mean()))]).all() for m, x in zip(got, xpixs))
        assert nm.use_in_suite2p('diamond').shape == 'diamond' and installed.column_strip is None
        assert nm.circular_setting('rectangle') is False and nm.circular_setting('diamond') and nm.circular_setting('disc')
        assert nm.circular_setting('circle')
        with pytest.raises(ValueError):
            nm.use_in_suite2p('hexagon')
        # the circle about the centre of mass, the default shape, with the pixel shape passed on
        assert nm.DEFAULT_SHAPE == 'circle' and nm.use_in_suite2p().shape == 'circle' and installed.x_per_y == 1.0
        got = masks.create_neuropil_masks(ypixs, xpixs, cell_pix, 2, 350, circular=True)
        for a, b in zip(nm.grown_neuropil_masks(ypixs, xpixs, cell_pix, 2, 350, shape='circle'), got):
            np.testing.assert_array_equal(a, b)
        assert nm.use_in_suite2p('circle', x_per_y=0.5).x_per_y == 0.5
        got = masks.create_neuropil_masks(ypixs, xpixs, cell_pix, 2, 350, circular=True)
        for a, b in zip(nm.grown_neuropil_masks(ypixs, xpixs, cell_pix, 2, 350, shape='circle', x_per_y=0.5), got):
            np.testing.assert_array_equal(a, b)
        nm.use_in_suite2p('diamond')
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
