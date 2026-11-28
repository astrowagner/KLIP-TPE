"""The noise-weighted combination's variance over the frames with data (RunConfig.nw_var).

After a user's note of 2026-11-27.  ``nw_ang_comb`` turns the frames back to the pupil with NaN as 0 and
took each pixel's variance over every frame, so where a fraction f of the frames hold data the variance
came out about f times too small and those frames' edge pixels were weighted up.  ``nan_var`` takes it
over the frames whose data, turned back, cover the pixel's whole bilinear stencil, and a pixel with fewer
than 3 such frames takes the median variance of the others.

A user's note of 2026-11-28 found that the frames' finite pixels end at the reduction zone's own edge too,
so one NaN anywhere in the frames turned the rule on there.  The reducers now pass the masks of
``klip.residual_masks``, which leave the zone's edge out, as the partitions' counts do.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from conftest import build_synthetic_run
from klip_tpe import RunConfig, Runner
from klip_tpe.injection import GaussianPSF
from klip_tpe.klip import (MASK_ON, _var_on_data, derotate, nw_ang_comb, residual_counts, residual_masks,
                            rotate_ccw, turn_mask)
from klip_tpe.reducer import Dataset, KLIPReducer, ReductionRequest
from klip_tpe.synthetic import synthetic_klip_dataset

PX = 0.05
LAM = 3.89 * PX / 206265 * 8.2
QUIET = (lambda s: None)


def _quarter_turn_frames(n=12, size=40, seed=1):
    """Frames at 0, 90, 180 and 270 deg, so every turn is exact, with NaN over part of some."""
    rng = np.random.default_rng(seed)
    angles = np.array([90.0 * (i % 4) for i in range(n)])
    dr = rng.normal(size=(n, size, size))
    yy, xx = np.mgrid[0:size, 0:size]
    disk = np.hypot(xx - (size - 1) / 2, yy - (size - 1) / 2) <= 17.0
    dr[:, ~disk] = np.nan
    for i in range(0, n, 3):
        dr[i, :, : 8 + i] = np.nan                                  # an edge in some frames
    return dr, angles, disk


def test_the_variance_is_over_the_frames_that_hold_data_and_matches_an_independent_count():
    dr, angles, _ = _quarter_turn_frames()
    n = dr.shape[0]
    V = np.stack([np.nan_to_num(rotate_ccw(np.where(np.isfinite(dr[i]), dr[i], 0.0), -angles[i], cval=0.0))
                  for i in range(n)])
    old = np.var(V, axis=0, ddof=1)
    got = _var_on_data(V, dr, angles, old)
    # independently: the frames turned back by whole quarter turns, their data masks with them
    back = np.stack([np.rot90(dr[i], k=int(angles[i] // 90)) for i in range(n)])   # rotate_ccw(-a) = rot90(k=a/90)
    on = np.isfinite(back)
    cnt = on.sum(axis=0)
    mean = np.where(on, back, 0).sum(0) / np.maximum(cnt, 1)
    want = (np.where(on, back - mean, 0) ** 2).sum(0) / np.maximum(cnt - 1, 1)
    ok = cnt >= 3
    np.testing.assert_allclose(got[ok], want[ok], rtol=1e-9, atol=1e-12)
    assert (got[~ok] == np.median(got[ok & (got > 0)])).all(), "fewer than 3 frames: the median of the others"
    part = ok & (cnt < n)
    assert part.sum() > 50
    np.testing.assert_array_equal(got[cnt == n], old[cnt == n])     # every frame has data: as before
    assert np.median(old[part] / got[part]) < 0.95                   # the old rule's came out too small


def test_where_part_of_the_frames_hold_data_the_variance_is_their_scatter():
    rng = np.random.default_rng(2)
    n, size = 40, 48
    angles = np.zeros(n)
    dr = rng.normal(size=(n, size, size))
    dr[: n // 2, :, :24] = np.nan                                    # half the frames lack the left half
    V = np.nan_to_num(dr)
    old = np.var(V, axis=0, ddof=1)
    new = _var_on_data(V, dr, angles, old)
    assert np.median(old[:, :20]) == pytest.approx(0.5, rel=0.1)     # about f = 1/2 of the frames' variance
    assert np.median(new[:, :20]) == pytest.approx(1.0, rel=0.1)
    # and the combination no longer favors the frames that cover the left half
    img_old = nw_ang_comb(dr, angles)
    img_new = nw_ang_comb(dr, angles, nan_var=True)
    np.testing.assert_allclose(img_new[:, 30:], img_old[:, 30:], rtol=1e-12)
    np.testing.assert_allclose(img_new[:, :20], np.nanmean(dr, axis=0)[:, :20], rtol=1e-9)


def test_klip_fm_frames_take_the_science_frames_variance():
    dr, angles, _ = _quarter_turn_frames(seed=3)
    model = np.where(np.isfinite(dr), 0.01, np.nan)
    a = nw_ang_comb(model, angles, ref_cube=dr, nan_var=True)
    b = nw_ang_comb(model, angles, ref_cube=dr)
    assert np.isfinite(a).sum() == np.isfinite(b).sum()
    np.testing.assert_allclose(a[np.isfinite(a)], 0.01, rtol=1e-9)    # a constant model stays constant


def test_the_card_takes_the_same_variance():
    from klip_tpe import klip_gpu as kg
    dr, angles, disk = _quarter_turn_frames(seed=4)
    a = nw_ang_comb(dr, angles, nan_var=True)
    b = kg.nw_ang_comb(kg.Backend("numpy"), dr, angles, nan_var=True)
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True)


def _moving() -> Dataset:
    ds = synthetic_klip_dataset(nframes=24, size=64, pa_span=90, seed=4)
    cube = np.array(ds.cube, np.float32)
    for t in range(cube.shape[0]):
        cube[t, :, :14 + (t % 5)] = np.nan
    return Dataset(cube, ds.angles, ds.tags, texp=ds.texp, name="moving", meta=dict(ds.meta or {}))


PARAMS = dict(k_klip=4, bin=2, filter=7, n_ang=2, angsep=0.3, anglemax=360.0, inrad=6, outrad=24, fast=False,
              n_min_ref=4, corr_thresh=0.0, noise_max=10.0, coronoise_max=10.0)


def test_the_reducers_take_the_rule_on_frames_that_hold_nan_alone():
    from klip_tpe.gpu_reducer import GPUKLIPReducer
    clean = KLIPReducer(synthetic_klip_dataset(nframes=24, size=64, pa_span=90, seed=4), PX, LAM, 8.2,
                        injection_model=GaussianPSF(4.0, star_flux=1e4), outrad_cap=30)
    assert clean.defaults["nw_var"] == "data"
    a = clean.reduce(ReductionRequest(dict(PARAMS), None)).image
    b = clean.reduce(ReductionRequest(dict(PARAMS, nw_var="all"), None)).image
    np.testing.assert_array_equal(a, b)                              # frames without NaN: as before
    red = KLIPReducer(_moving(), PX, LAM, 8.2, injection_model=GaussianPSF(4.0, star_flux=1e4), outrad_cap=30)
    new = red.reduce(ReductionRequest(dict(PARAMS), None)).image
    old = red.reduce(ReductionRequest(dict(PARAMS, nw_var="all"), None)).image
    assert not np.allclose(new, old, equal_nan=True)
    g = GPUKLIPReducer.from_cpu(red)
    g.backend_name = "numpy"
    card = g.reduce(ReductionRequest(dict(PARAMS), None)).image
    np.testing.assert_array_equal(np.isnan(card), np.isnan(new))
    assert np.nanmax(np.abs(card - new)) <= 1e-3 * float(np.nanstd(new))
    with pytest.raises(ValueError, match="nw_var"):
        red.reduce(ReductionRequest(dict(PARAMS, nw_var="some"), None))


def test_new_runs_take_the_variance_over_the_frames_with_data_and_saved_runs_keep_theirs(tmp_path):
    assert RunConfig().nw_var == "data"
    d = RunConfig(ann_edges=[8, 30]).to_dict()
    d.pop("nw_var")
    assert RunConfig.from_dict(d).nw_var == "all"                    # a run saved before 2026-11-28
    red, space, obj, samp, cfg = build_synthetic_run(n_iter=[3, 3], n_init=2, param_verify=False, stitch_every=0)
    r = Runner(red, space, obj, samp, cfg, str(tmp_path), log=QUIET)
    seen = []
    for sub in r.reducer.reducers.values():
        orig = sub.reduce

        def spy(req, _orig=orig):
            seen.append(req.params.get("nw_var"))
            return _orig(req)
        sub.reduce = spy
    r.ia = 0
    r._reduce(r.space.decode(r.space.default_vector()), None)
    assert seen and set(seen) == {"data"}


def _annulus(n=16, size=48, inrad=6.0, outrad=18.0, seed=5, north=0.0):
    """Residual frames NaN outside an annulus, turned by angles that are not quarter turns.

    Every third frame lacks the pupil's left strip inside the annulus, as a detector's edge would.
    Returns the pupil frames, their copies derotated by the angles and ``north``, the angles and the
    zone.
    """
    rng = np.random.default_rng(seed)
    angles = np.linspace(0.0, 75.0, n)
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.hypot(xx - (size - 1) / 2, yy - (size - 1) / 2)
    zone = (r >= inrad) & (r <= outrad)
    res = rng.normal(size=(n, size, size))
    res[:, ~zone] = np.nan
    res[::3, :, :12] = np.nan
    return res, derotate(res, angles, north), angles, zone


def _back(dr, angles):
    """The derotated frames turned back to the pupil with NaN as 0, as nw_ang_comb turns them."""
    return np.stack([np.nan_to_num(rotate_ccw(np.where(np.isfinite(dr[i]), dr[i], 0.0), -float(angles[i]), cval=0.0))
                     for i in range(dr.shape[0])])


@pytest.mark.parametrize("north", [0.0, 1.3])
def test_the_reduction_zones_own_edge_is_not_a_lack_of_data(north):
    # with a true north the frames turn back by their angles alone, as the reducers turn them, and the
    # variance's floor reaches the zone's edge
    res, dr, angles, zone = _annulus(north=north)
    n, size = res.shape[0], res.shape[-1]
    masks, nf = residual_masks(res, angles, north, zone=zone)
    assert masks is not None and masks.shape == res.shape and masks.dtype == bool and nf == n
    np.testing.assert_array_equal(masks.sum(axis=0), residual_counts(res, angles, north, zone=zone)[0])
    np.testing.assert_array_equal(residual_masks(res, angles, north, zone=zone, threads=3)[0], masks)
    V = _back(dr, angles)
    old = np.var(V, axis=0, ddof=1)
    got = _var_on_data(V, masks, angles, old)
    # the pupil pixels near the zone where the strip leaves some frames without data
    on = np.stack([turn_mask(masks[i], -float(angles[i])) >= MASK_ON for i in range(n)])
    near = ndimage.binary_dilation(zone, iterations=3)
    part = (on.sum(axis=0) < n) & near
    xx = np.mgrid[0:size, 0:size][1]
    assert part.any() and not (part & (xx >= 24)).any()             # on the strip's side alone
    np.testing.assert_array_equal(got[near & ~part], old[near & ~part])
    inner = ndimage.binary_erosion(zone, iterations=3) & part
    assert np.median(old[inner] / got[inner]) < 0.95                 # the strip's lack of data still counts
    # the image, away from the sky pixels the strip's variance reaches, is as before to the bit, where the
    # frames' finite pixels, which end at the zone's edge too, changed it along the edge
    reach = ndimage.binary_dilation(np.any([turn_mask(part, float(a)) > 0 for a in angles], axis=0))
    img_old = nw_ang_comb(dr, angles)
    img_new = nw_ang_comb(dr, angles, nan_var=True, data=masks)
    img_fin = nw_ang_comb(dr, angles, nan_var=True)
    clear = np.isfinite(img_old) & ~reach
    assert clear.sum() > 200
    np.testing.assert_array_equal(img_new[clear], img_old[clear])
    rim = clear & ~ndimage.binary_erosion(np.isfinite(img_old), iterations=2)
    assert rim.sum() > 50 and np.mean(img_fin[rim] != img_old[rim]) > 0.3


def test_a_zone_whose_frames_hold_no_nan_combines_as_before_whatever_nan_lie_outside_it():
    from klip_tpe.gpu_reducer import GPUKLIPReducer
    ds = synthetic_klip_dataset(nframes=24, size=64, pa_span=90, seed=4)
    cube = np.array(ds.cube, np.float32)
    cube[5, 2, 2] = np.nan                                           # one pixel, far outside the zone
    red = KLIPReducer(Dataset(cube, ds.angles, ds.tags, texp=ds.texp, name="stray", meta=dict(ds.meta or {})),
                      PX, LAM, 8.2, injection_model=GaussianPSF(4.0, star_flux=1e4), outrad_cap=30)
    assert red.has_nan
    new = red.reduce(ReductionRequest(dict(PARAMS), None))
    old = red.reduce(ReductionRequest(dict(PARAMS, nw_var="all"), None))
    assert new.counts is None
    np.testing.assert_array_equal(new.image, old.image)
    g = GPUKLIPReducer.from_cpu(red)
    g.backend_name = "numpy"
    np.testing.assert_array_equal(g.reduce(ReductionRequest(dict(PARAMS), None)).image,
                                  g.reduce(ReductionRequest(dict(PARAMS, nw_var="all"), None)).image)


def test_the_card_finds_the_same_frames_with_data_and_takes_the_same_variance():
    from klip_tpe import klip_gpu as kg
    be = kg.Backend("numpy")
    res, dr, angles, zone = _annulus(seed=6)
    m_cpu, n_cpu = residual_masks(res, angles, zone=zone)
    m_dev, n_dev = kg.residual_masks(be, res, angles, zone)
    np.testing.assert_array_equal(be.asnumpy(m_dev), m_cpu)
    assert n_dev == n_cpu
    assert kg.residual_masks(be, np.where(zone, 1.0, np.nan)[None].repeat(3, 0), angles[:3], zone) == (None, 3)
    a = nw_ang_comb(dr, angles, nan_var=True, data=m_cpu)
    b = kg.nw_ang_comb(be, dr, angles, nan_var=True, data=m_dev)
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True)
    assert not np.allclose(a, nw_ang_comb(dr, angles, nan_var=True), equal_nan=True)
