"""The S/N maps' noise map, from the residual frames' counts (RunConfig.snr_noise).

After a user's note of 2026-11-27.  The S/N maps took one noise per radius, the larger of the band's
standard deviation and MAD sigma, from the pixels the coverage mask left, and applied it to every pixel
of the radius, so where few frames hold data the map read false 5 sigma features (1,149 pixels above 5
in the note's annulus).  Now each image is divided by its expected noise over its median before the
matched filter (``reducer.expected_noise``, ``products.snr_map(noise=)``), the pixels where fewer than
``snr_min_coverage`` of the residual frames hold data are left blank, and the stitches stitch their
annuli' noise maps as they stitch the images (``stitch.stitch_noise``).
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from klip_tpe import CalibrationConfig, MawetPeakSNR, Objective, Param, PositionSampler, RunConfig, SearchSpace
from klip_tpe.injection import GaussianPSF
from klip_tpe.products import snr_map
from klip_tpe.reducer import (Dataset, EvalImages, KLIPReducer, PartitionedReducer, combine_stack,
                              expected_noise, pixel_weights)
from klip_tpe.runner import Runner
from klip_tpe.space import Config
from klip_tpe.stitch import read_fits, stitch_noise, stitch_tiles
from klip_tpe.synthetic import synthetic_klip_dataset

PX = 0.05
LAM = 3.89 * PX / 206265 * 8.2
QUIET = (lambda s: None)


def test_one_image_s_noise_is_the_frames_noise_over_the_root_of_their_number():
    counts = np.array([[10.0, 5.0, 1.0], [0.0, 10.0, 2.5]])
    img = np.ones((2, 3))
    img[1, 2] = np.nan
    ev = EvalImages(img, counts=[counts], n_frames=[10], frame_noise=[2.0])
    got = expected_noise(ev, min_coverage=0.2)
    want = 2.0 / np.sqrt(counts)
    assert got[0, 0] == pytest.approx(want[0, 0]) and got[0, 1] == pytest.approx(want[0, 1])
    assert np.isnan(got[0, 2]), "a tenth of the frames, below the floor"
    assert np.isnan(got[1, 0]) and np.isnan(got[1, 2]), "no frame, and an image without data"
    assert expected_noise(EvalImages(img, counts=[None], n_frames=[None], frame_noise=[2.0])) is None
    full = expected_noise(EvalImages(img, counts=[None], n_frames=[4], frame_noise=[2.0]))
    assert full[0, 0] == pytest.approx(1.0)


def test_partitions_noise_follows_their_weights():
    rng = np.random.default_rng(1)
    c = rng.integers(1, 20, size=(3, 6, 7)).astype(float)
    n = [20, 25, 30]
    s = [1.0, 2.0, 1.5]
    stack = rng.normal(size=(3, 6, 7))
    for mode in ("coverage", "inverse_variance"):
        w = pixel_weights(mode, [1.0, 1.0, 1.0], list(c), n, s, stack.shape)
        ev = EvalImages(combine_stack(stack, w), stack, np.ones(3), ["a", "b", "c"], counts=list(c), n_frames=n,
                        frame_noise=s, weight_maps=w)
        got = expected_noise(ev, min_coverage=0.0)
        var = np.asarray(s)[:, None, None] ** 2 / c
        want = np.sqrt((w ** 2 * var).sum(0)) / w.sum(0)
        np.testing.assert_allclose(got, want, rtol=1e-6)
        if mode == "inverse_variance":
            np.testing.assert_allclose(got, 1.0 / np.sqrt((c / np.asarray(s)[:, None, None] ** 2).sum(0)), rtol=1e-6)


def test_the_expected_noise_matches_a_monte_carlo_of_partitions_frame_means():
    rng = np.random.default_rng(2)
    shape, n_mc = (24, 24), 400
    parts = [(30, 1.0), (15, 1.4)]                                     # frames and noise per frame
    cover = []
    for nf, _ in parts:                                                # each frame's data: a moving edge
        m = np.ones((nf,) + shape, bool)
        for t in range(nf):
            m[t, :, : rng.integers(0, 20)] = False
        cover.append(m)
    counts = [m.sum(axis=0).astype(float) for m in cover]
    imgs = []
    for _ in range(n_mc):
        stack = []
        for (nf, sg), m in zip(parts, cover):
            fr = np.where(m, sg * rng.normal(size=(nf,) + shape), np.nan)
            with np.errstate(invalid="ignore"):
                stack.append(np.nanmean(fr, axis=0))
        st = np.stack(stack)
        w = pixel_weights("coverage", [1.0, 1.0], counts, [p[0] for p in parts], [p[1] for p in parts], st.shape)
        imgs.append(combine_stack(st, w))
    emp = np.nanstd(np.stack(imgs), axis=0, ddof=1)
    ev = EvalImages(imgs[0], st, np.ones(2), ["a", "b"], counts=counts, n_frames=[p[0] for p in parts],
                    frame_noise=[p[1] for p in parts], weight_maps=w)
    want = expected_noise(ev, min_coverage=0.0)
    ok = np.isfinite(want) & np.isfinite(emp)
    assert ok.sum() > 300
    r = emp[ok] / want[ok]
    assert np.median(r) == pytest.approx(1.0, abs=0.03) and np.percentile(r, 95) < 1.2


def test_a_noise_map_flattens_the_s_n_map_where_the_noise_varies():
    rng = np.random.default_rng(3)
    n = 81
    yy, xx = np.mgrid[0:n, 0:n]
    sigma = np.where(xx < 15, 4.0, 1.0)                                # a strip covered by few frames
    img = sigma * rng.normal(size=(n, n))
    plain = snr_map(img, 3.0, rmin=5)
    flat = snr_map(img, 3.0, rmin=5, noise=sigma)
    ring = (np.hypot(xx - 40, yy - 40) > 10) & (np.hypot(xx - 40, yy - 40) < 38)
    assert np.nanmax(np.abs(plain[ring & (xx < 12)])) > 5.0, "one noise per radius: false features"
    assert np.nanmax(np.abs(flat[ring])) < 5.0
    assert np.nanstd(flat[ring & (xx < 12)]) == pytest.approx(np.nanstd(flat[ring & (xx > 20)]), rel=0.25)
    # NaN in the noise map is blank in the S/N map, and a noise map of one value changes nothing
    holes = sigma.copy()
    holes[:, :10] = np.nan
    assert np.isnan(snr_map(img, 3.0, rmin=5, noise=holes)[:, :10]).all()
    np.testing.assert_allclose(snr_map(img, 3.0, rmin=5, noise=np.full((n, n), 7.0)), snr_map(img, 3.0, rmin=5),
                               rtol=1e-9, equal_nan=True)


def test_the_stitch_s_noise_is_the_weighted_mean_s():
    n = 41
    a, b = np.ones((n, n)), 2.0 * np.ones((n, n))
    na, nb = np.full((n, n), 3.0), np.full((n, n), 4.0)
    tiles = [(0.0, 10.0), (10.0, np.inf)]
    pads = [(0.0, 2.0), (2.0, 0.0)]
    st = stitch_tiles([a, b], tiles, [1.0, 3.0], pads=pads)
    nz = stitch_noise([na, nb], [a, b], tiles, [1.0, 3.0], pads=pads)
    yy, xx = np.mgrid[0:n, 0:n]
    rr = np.hypot(xx - 20, yy - 20)
    band = (rr > 8.5) & (rr < 11.5)
    np.testing.assert_allclose(st[band], (1.0 * 1 + 3.0 * 2) / 4.0)
    np.testing.assert_allclose(nz[band], np.sqrt(1.0 * 9 + 9.0 * 16) / 4.0)
    np.testing.assert_allclose(nz[rr < 7], 3.0)
    np.testing.assert_allclose(nz[rr > 13], 4.0)
    assert stitch_noise([na, None], [a, b], tiles, pads=pads) is None, "an annulus without a noise map: none"
    nb2 = nb.copy()
    nb2[20, 30] = np.nan
    assert np.isnan(stitch_noise([na, nb2], [a, b], tiles, pads=pads)[20, 30])


def _moving(seed=4, first=14) -> Dataset:
    ds = synthetic_klip_dataset(nframes=24, size=64, pa_span=90, seed=seed)
    cube = np.array(ds.cube, np.float32)
    for t in range(cube.shape[0]):
        cube[t, :, :first + (t % 5)] = np.nan
    return Dataset(cube, ds.angles, ds.tags, texp=ds.texp, name="moving", meta=dict(ds.meta or {}))


def test_on_frames_with_a_moving_edge_the_image_over_its_expected_noise_is_flat_with_coverage():
    reds = {"a": KLIPReducer(_moving(4, 14), PX, LAM, 8.2, injection_model=GaussianPSF(4.0, star_flux=1e4),
                             outrad_cap=30),
            "b": KLIPReducer(_moving(5, 17), PX, LAM, 8.2, injection_model=GaussianPSF(4.0, star_flux=1e4),
                             outrad_cap=30)}
    pr = PartitionedReducer(reds)
    pr.combine = "coverage"
    p = dict(k_klip=6, bin=1, filter=0, n_ang=1, angsep=0.3, anglemax=360.0, inrad=8, outrad=26, fast=False,
             n_min_ref=4, corr_thresh=0.0, noise_max=10.0, coronoise_max=10.0)
    ev = pr.reduce_config(Config(params=p, per_partition={"a": dict(p), "b": dict(p)}, selected=["a", "b"],
                                 x=np.zeros(0)))
    sig = expected_noise(ev, min_coverage=0.05)
    cov = sum(c for c in ev.counts) / float(sum(ev.n_frames))
    z = ev.image / sig
    ok = np.isfinite(z)
    lo, hi = ok & (cov < 0.6), ok & (cov > 0.95)
    assert lo.sum() > 80 and hi.sum() > 300
    r_new = np.nanstd(z[lo]) / np.nanstd(z[hi])
    r_old = np.nanstd(ev.image[lo]) / np.nanstd(ev.image[hi])
    assert r_old > 1.15, "the thinly covered pixels are noisier"
    assert 0.8 < r_new < 1.2, "over its expected noise the image is even"


def _run(tmp_path, name, **kw):
    red = KLIPReducer(_moving(), PX, LAM, 8.2, injection_model=GaussianPSF(4.0, star_flux=1e4), outrad_cap=30)
    cfg = RunConfig(ann_edges=[6, 16, 28], n_iter=2, n_init=2, seed=1, fm_curve=False, write_setup_files=False,
                    calibration=CalibrationConfig(forced=[1e-3, 1e-3]), **kw)
    r = Runner(red, SearchSpace([Param("k_klip", 1, 8, "int", default=4)]),
               Objective(MawetPeakSNR(pxscale=PX, fwhm=red.fwhm), clean_subtract=True),
               PositionSampler(fwhm_as=red.fwhm * PX), cfg, str(tmp_path / name), log=QUIET)
    r.run()
    return r, str(tmp_path / name)


def test_a_run_writes_the_noise_maps_and_its_s_n_maps_take_them(tmp_path):
    from astropy.io import fits
    r, d = _run(tmp_path, "new")
    for ia in (1, 2):
        nz = read_fits(os.path.join(d, f"annulus{ia:02d}", "best_noise.fits"))
        img = read_fits(os.path.join(d, f"annulus{ia:02d}", "best_clean.fits"))
        assert nz is not None and nz.shape == img.shape
        assert np.isfinite(nz).sum() > 100 and not np.isfinite(nz[~np.isfinite(img)]).any()
    nst = read_fits(os.path.join(d, "klip_stitched_noise.fits"))
    assert nst is not None and np.isfinite(nst).sum() > 300
    h = fits.getheader(os.path.join(d, "klip_stitched_snr.fits"))
    assert h["SNRNOISE"] == "expected noise map" and h["SNRMINCV"] == pytest.approx(0.05)
    snr = read_fits(os.path.join(d, "klip_stitched_snr.fits"))
    assert np.isnan(snr[~np.isfinite(nst)]).all(), "blank where the noise map is"
    # a run saved before 2026-11-28 keeps its S/N maps, and writes no noise map
    dd = RunConfig(ann_edges=[6, 28]).to_dict()
    dd.pop("snr_noise")
    assert RunConfig.from_dict(dd).snr_noise is False
    _, d2 = _run(tmp_path, "old", snr_noise=False)
    assert not os.path.exists(os.path.join(d2, "klip_stitched_noise.fits"))
    assert not os.path.exists(os.path.join(d2, "annulus01", "best_noise.fits"))
    assert "SNRNOISE" not in fits.getheader(os.path.join(d2, "klip_stitched_snr.fits"))
