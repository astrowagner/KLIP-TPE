"""The masked KLIP fit (KLIPParams.nan_fit, RunConfig.klip_nan_fit), after a user's note of 2026-11-27.

Zero-filled, a reference's NaN edge entered the KL basis as a step to 0, and a target pixel outside some
references' data got a model biased toward 0, which on NOMIC's Procyon_3 and 4 left false features at
low coverage.  The masked fit takes each target, zone by zone, on P, the pixels where it and every one of
its references hold data, and leaves the rest of the zone NaN for it.  Without NaN it is the zero-filled
fit, to the bit.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import build_synthetic_run
from klip_tpe import RunConfig, Runner
from klip_tpe.injection import GaussianPSF
from klip_tpe.klip import KLIPParams, arcdist_deg, klip_annular, reference_mask, zone_indices
from klip_tpe.metrics import Source
from klip_tpe.reducer import Dataset, KLIPReducer, ReductionRequest
from klip_tpe.synthetic import synthetic_klip_dataset

PX = 0.05
LAM = 3.89 * PX / 206265 * 8.2
BASE = dict(k_klip=4, inrad=4.0, outrad=30.0, n_min_ref=4)
PATHS = [dict(fast=True), dict(fast=False, angsep=0.5, n_ang=2), dict(fast=False, angsep=0.5, gram="zone"),
         dict(fast=False, k_scan=True), dict(fast=False, angsep=0.5, spat_mean=True),
         dict(fast=False, angsep=0.3, temp_mean=True)]
QUIET = (lambda s: None)


@pytest.fixture(scope="module")
def frames():
    ds = synthetic_klip_dataset(nframes=24, size=64, pa_span=90, seed=4)
    cube = np.array(ds.cube, np.float32)
    moving = cube.copy()
    for t in range(cube.shape[0]):
        moving[t, :, :14 + (t % 5)] = np.nan                    # the edge moves from frame to frame
    return cube, moving, np.asarray(ds.angles, float)


def _fit(cube, ang, nan_fit, **kw):
    return klip_annular(cube, ang, KLIPParams(**dict(BASE, **kw), nan_fit=nan_fit), 4.0)


def _same(a, b):
    return np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[np.isfinite(a)], b[np.isfinite(b)])


@pytest.mark.parametrize("kw", PATHS)
def test_without_nan_the_masked_fit_is_the_zero_filled_one(frames, kw):
    cube, _, ang = frames
    m, im = _fit(cube, ang, "masked", **kw)
    z, iz = _fit(cube, ang, "zero", **kw)
    assert _same(m, z)
    assert im["nan_fit"] == "masked" and im["masked_fits"] == 0 and iz["nan_fit"] == "zero"
    assert "masked_fits" not in iz


@pytest.mark.parametrize("kw", PATHS)
def test_a_target_has_residuals_only_where_it_and_its_references_hold_data(frames, kw):
    _, cube, ang = frames
    m, info = _fit(cube, ang, "masked", **kw)
    fin = np.isfinite(cube) if m.ndim == 3 else np.broadcast_to(np.isfinite(cube), m.shape)
    assert not np.isfinite(m[~fin]).any()
    assert info["masked_fits"] > 0 and info["masked_short"] == 0 and info["masked_px"] > 0
    z, _ = _fit(cube, ang, "zero", **kw)
    assert np.isfinite(z).sum() > np.isfinite(m).sum(), "the zero fill models pixels some references lack"


def test_a_references_nan_strip_blanks_exactly_the_targets_that_use_it(frames):
    cube, _, ang = frames
    cube = cube.copy()
    j = 20
    cube[j, 40:46, :] = np.nan                                     # a strip in one frame, in the zone
    kw = dict(fast=False, angsep=1.0, anglemax=40.0)
    m, info = _fit(cube, ang, "masked", **kw)
    n, ny, nx = cube.shape
    zone = np.zeros(ny * nx, bool)
    zone[zone_indices((ny, nx), BASE["inrad"], BASE["outrad"], 0.0, 360.0)] = True
    zone = zone.reshape(ny, nx)
    strip = np.zeros((ny, nx), bool)
    strip[40:46, :] = True
    angsep_deg = 1.0 * abs(arcdist_deg(BASE["inrad"], BASE["outrad"], 4.0))
    users = [t for t in range(n) if t != j and reference_mask(ang, t, angsep_deg, 40.0)[j]]
    others = [t for t in range(n) if t != j and t not in users]
    assert users and others
    for t in users:
        assert np.isnan(m[t][strip & zone]).all() and np.isfinite(m[t][~strip & zone]).all()
    for t in others:
        assert np.isfinite(m[t][zone]).all()
    assert np.isnan(m[j][strip & zone]).all(), "the frame's own NaN"
    assert info["masked_fits"] == len(users) + 1


def test_the_masked_fit_projects_on_the_references_modes_over_the_pixels_with_data(frames):
    _, cube, ang = frames
    kw = dict(fast=False, angsep=0.5, anglemax=360.0)
    m, _ = _fit(cube, ang, "masked", **kw)
    n, ny, nx = cube.shape
    idx = zone_indices((ny, nx), BASE["inrad"], BASE["outrad"], 0.0, 360.0)
    flat = cube.reshape(n, -1)[:, idx].astype(float)
    angsep_deg = 0.5 * abs(arcdist_deg(BASE["inrad"], BASE["outrad"], 4.0))
    for t in (0, 7, 23):
        refs = reference_mask(ang, t, angsep_deg, 360.0)
        P = np.isfinite(flat[t]) & np.isfinite(flat[refs]).all(axis=0)
        assert 50 < P.sum() < np.isfinite(flat[t]).sum()
        R = flat[refs][:, P]
        _, _, vt = np.linalg.svd(R, full_matrices=False)
        W = vt[:BASE["k_klip"]].T                                  # the top-k right singular vectors
        want = flat[t, P] - (flat[t, P] @ W) @ W.T
        got = m[t].reshape(-1)[idx][P]
        np.testing.assert_allclose(got, want, rtol=0, atol=2e-5 * float(np.std(want)))
        assert np.isnan(m[t].reshape(-1)[idx][~P]).all()


def test_a_zone_with_too_few_pixels_stays_nan(frames):
    _, cube, ang = frames
    m, info = _fit(cube, ang, "masked", fast=False, angsep=0.5, nan_min_px=10 ** 6)
    assert info["masked_short"] > 0 and info["masked_fits"] == 0
    z = np.isfinite(_fit(cube, ang, "masked", fast=False, angsep=0.5)[0])
    assert np.isfinite(m).sum() < z.sum()


def test_the_shared_basis_fits_every_target_where_every_frame_holds_data(frames):
    _, cube, ang = frames
    m, info = _fit(cube, ang, "masked", fast=True)
    n, ny, nx = cube.shape
    idx = zone_indices((ny, nx), BASE["inrad"], BASE["outrad"], 0.0, 360.0)
    every = np.isfinite(cube.reshape(n, -1)[:, idx]).all(axis=0)
    for t in range(n):
        np.testing.assert_array_equal(np.isfinite(m[t].reshape(-1)[idx]), every)
    # with a fixed reference cube, its NaN strip blanks every target there
    clean = frames[0]
    ref = np.array(clean[::2], np.float32)
    ref[3, 50:54, :] = np.nan
    mr, ir = klip_annular(clean, ang, KLIPParams(**BASE, fast=True), 4.0, ref_cube=ref)
    zr, _ = klip_annular(clean, ang, KLIPParams(**BASE, fast=True, nan_fit="zero"), 4.0, ref_cube=ref)
    zone = np.zeros(ny * nx, bool)
    zone[idx] = True
    zone = zone.reshape(ny, nx)
    assert np.isnan(mr[:, 50:54][:, zone[50:54]]).all() and np.isfinite(zr[:, 50:54][:, zone[50:54]]).all()
    assert ir["masked_fits"] == n


def test_the_zone_gram_fits_a_target_with_nan_as_the_per_target_path(frames):
    _, cube, ang = frames
    a, _ = _fit(cube, ang, "masked", fast=False, angsep=0.5, gram="zone")
    b, _ = _fit(cube, ang, "masked", fast=False, angsep=0.5, gram="target")
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9 * float(np.nanstd(b)), equal_nan=True)


@pytest.mark.parametrize("kw", [dict(fast=True), dict(fast=False, angsep=0.5)])
def test_klip_fm_models_the_same_pixels(frames, kw):
    _, cube, ang = frames
    n, ny, nx = cube.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    model = np.exp(-0.5 * ((xx - 45.0) ** 2 + (yy - 31.5) ** 2) / 1.7 ** 2)[None].repeat(n, axis=0)
    res, info, fm = klip_annular(cube, ang, KLIPParams(**BASE, **kw), 4.0, fm_cube=model.astype(np.float32))
    np.testing.assert_array_equal(np.isfinite(fm), np.isfinite(res))
    assert info["masked_fits"] > 0


def _has_card() -> bool:
    try:
        import cupy
        return int(cupy.cuda.runtime.getDeviceCount()) > 0
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.skipif(
    not _has_card(), reason="no CUDA card"))])
def test_the_card_fits_the_targets_the_nan_reach_as_the_cpu(frames, backend):
    from klip_tpe.gpu_reducer import GPUKLIPReducer
    ds0 = synthetic_klip_dataset(nframes=24, size=64, pa_span=90, seed=4)
    ds = Dataset(frames[1], ds0.angles, ds0.tags, texp=ds0.texp, name="moving", meta=dict(ds0.meta or {}))
    red = KLIPReducer(ds, PX, LAM, 8.2, injection_model=GaussianPSF(4.0, star_flux=1e4), outrad_cap=30)
    g = GPUKLIPReducer.from_cpu(red)
    g.backend_name = backend                                   # NumPy stands in for the card where there is none
    params = dict(k_klip=4, bin=2, filter=7, n_ang=2, angsep=0.3, anglemax=360.0, inrad=6, outrad=24, fast=False,
                  n_min_ref=4, corr_thresh=0.0, noise_max=10.0, coronoise_max=10.0)
    for extra in ({}, dict(angsep=0.0), dict(angsep=0.8, anglemax=50.0)):
        for inj in (None, [Source(0.8, 30.0, 3e-3), Source(0.9, 200.0, 3e-3)]):
            q = dict(params, **extra)
            a = red.reduce(ReductionRequest(q, inj))
            b = g.reduce(ReductionRequest(q, inj))
            np.testing.assert_array_equal(np.isnan(a.image), np.isnan(b.image))
            assert np.nanmax(np.abs(a.image - b.image)) <= 1e-3 * float(np.nanstd(a.image))
            assert a.meta["masked_fits"] == b.meta["masked_fits"] > 0
            assert a.meta["masked_px"] == b.meta["masked_px"]
    assert g.stats["cpu_jobs"] == 0


def test_the_reducer_takes_the_rule_from_the_request(frames):
    ds0 = synthetic_klip_dataset(nframes=24, size=64, pa_span=90, seed=4)
    ds = Dataset(frames[1], ds0.angles, ds0.tags, texp=ds0.texp, name="moving", meta=dict(ds0.meta or {}))
    red = KLIPReducer(ds, PX, LAM, 8.2, injection_model=GaussianPSF(4.0, star_flux=1e4), outrad_cap=30)
    assert red.defaults["klip_nan_fit"] == "masked"
    params = dict(k_klip=4, bin=1, filter=0, n_ang=1, angsep=0.3, anglemax=360.0, inrad=6, outrad=24,
                  n_min_ref=4, corr_thresh=0.0, noise_max=10.0, coronoise_max=10.0)
    a = red.reduce(ReductionRequest(params, None))
    b = red.reduce(ReductionRequest(dict(params, klip_nan_fit="zero"), None))
    assert a.meta["nan_fit"] == "masked" and b.meta["nan_fit"] == "zero"
    assert np.isfinite(a.image).sum() <= np.isfinite(b.image).sum()
    assert not np.allclose(a.image, b.image, equal_nan=True)
    with pytest.raises(ValueError, match="klip_nan_fit"):
        red.reduce(ReductionRequest(dict(params, klip_nan_fit="hole"), None))


def test_new_runs_fit_masked_and_saved_runs_keep_the_zero_fill(tmp_path):
    assert RunConfig().klip_nan_fit == "masked"
    d = RunConfig(ann_edges=[8, 30]).to_dict()
    d.pop("klip_nan_fit")
    assert RunConfig.from_dict(d).klip_nan_fit == "zero"           # a run saved before 2026-11-28
    red, space, obj, samp, cfg = build_synthetic_run(n_iter=[3, 3], n_init=2, param_verify=False, stitch_every=0)
    r = Runner(red, space, obj, samp, cfg, str(tmp_path / "new"), log=QUIET)
    seen = []
    for sub in r.reducer.reducers.values():                       # synthetic reducers: the requests carry it
        orig = sub.reduce

        def spy(req, _orig=orig):
            seen.append(req.params.get("klip_nan_fit"))
            return _orig(req)
        sub.reduce = spy
    r.ia = 0
    r._reduce(r.space.decode(r.space.default_vector()), None)
    assert seen and set(seen) == {"masked"}
    red2, space2, obj2, samp2, cfg2 = build_synthetic_run(klip_nan_fit="zero", n_iter=[3, 3], n_init=2)
    r2 = Runner(red2, space2, obj2, samp2, cfg2, str(tmp_path / "old"), log=QUIET)
    assert r2.cfg.klip_nan_fit == "zero"


def test_a_run_on_frames_with_nan_that_keeps_the_zero_fill_says_so(frames, tmp_path):
    from klip_tpe import CalibrationConfig, MawetPeakSNR, Objective, Param, PositionSampler, SearchSpace
    ds0 = synthetic_klip_dataset(nframes=24, size=64, pa_span=90, seed=4)
    ds = Dataset(frames[1], ds0.angles, ds0.tags, texp=ds0.texp, name="moving", meta=dict(ds0.meta or {}))
    for mode, said in (("zero", True), ("masked", False)):
        red = KLIPReducer(ds, PX, LAM, 8.2, injection_model=GaussianPSF(4.0, star_flux=1e4), outrad_cap=30)
        lines = []
        cfg = RunConfig(ann_edges=[6, 28], n_iter=2, n_init=2, seed=1, calibration=CalibrationConfig(forced=[1e-3]),
                        save_fits=False, save_eval_images=False, write_setup_files=False, fm_curve=False,
                        klip_nan_fit=mode)
        Runner(red, SearchSpace([Param("k_klip", 1, 10, "int", default=5)]),
               Objective(MawetPeakSNR(pxscale=PX, fwhm=red.fwhm), clean_subtract=True),
               PositionSampler(fwhm_as=red.fwhm * PX), cfg, str(tmp_path / mode), log=lines.append)
        assert red.defaults["klip_nan_fit"] == mode
        assert any("NaN enter the fit as 0" in s for s in lines) == said
