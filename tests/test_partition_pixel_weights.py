"""The partitions combined pixel by pixel by their frames with data (RunConfig.partition_combine).

After a user's note of 2026-11-27.  On frames that hold NaN, such as NOMIC's past the detector's edge,
one weight per partition drew a bright or dark line along each partition's coverage edge, where its
image comes from a few frames and entered the combination at full weight.  ``"coverage"``, the default of
new runs, weights each partition at each pixel by the fraction of its residual frames with data there,
``"inverse_variance"`` by its frames there over its noise per frame, and ``"scalar"`` keeps one weight per
partition, as runs saved before do.  The synthetic cubes here are NaN left of a column, as in
test_coverage.py, so the edge turns with the frames.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import build_synthetic_run
from klip_tpe import RunConfig, Runner
from klip_tpe.injection import GaussianPSF
from klip_tpe.klip import MASK_ON, residual_counts, residual_noise, turn_mask
from klip_tpe.reducer import (Dataset, EvalImages, KLIPReducer, PartitionedReducer, Reducer, ReductionResult,
                              combine_stack, pixel_weights)
from klip_tpe.space import Config
from klip_tpe.synthetic import synthetic_klip_dataset
from klip_tpe.verify import combine_nights, night_stim

PX = 0.05
LAM = 3.89 * PX / 206265 * 8.2                      # FWHM about 4 px
PARAMS = dict(k_klip=4, bin=2, filter=7, n_ang=2, angsep=0.3, anglemax=360.0, inrad=6, outrad=24, fast=False,
              n_min_ref=4, corr_thresh=0.0, noise_max=10.0, coronoise_max=10.0)
QUIET = (lambda s: None)


def _edge(ds: Dataset, first: int) -> Dataset:
    cube = np.array(ds.cube, np.float32)
    cube[:, :, :first] = np.nan
    return Dataset(cube, ds.angles, ds.tags, texp=ds.texp, name="edge", meta=dict(ds.meta or {}))


def _reducer(ds: Dataset) -> KLIPReducer:
    return KLIPReducer(ds, PX, LAM, 8.2, injection_model=GaussianPSF(4.0, star_flux=1e4), outrad_cap=30)


def _parts(nan: bool, combine: str) -> PartitionedReducer:
    a = synthetic_klip_dataset(nframes=24, size=64, pa_span=90, seed=4)
    b = synthetic_klip_dataset(nframes=16, size=64, pa_span=60, seed=5)
    if nan:
        a, b = _edge(a, 18), _edge(b, 14)
    pr = PartitionedReducer({"a": _reducer(a), "b": _reducer(b)})
    pr.combine = combine
    return pr


def _reduce(pr: PartitionedReducer, k_scan: bool = False, **over) -> EvalImages:
    p = dict(PARAMS, **over)
    cfg = Config(params=p, per_partition={"a": dict(p), "b": dict(p)}, selected=["a", "b"], x=np.zeros(0))
    return pr.reduce_config(cfg, k_scan=k_scan)


def test_combine_stack_takes_a_map_per_image():
    rng = np.random.default_rng(1)
    st = rng.normal(size=(3, 5, 6))
    st[1, 0, :] = np.nan
    w = np.array([1.0, 2.0, 0.5])
    np.testing.assert_array_equal(combine_stack(st, np.broadcast_to(w[:, None, None], st.shape)),
                                  combine_stack(st, w))
    m = rng.uniform(0.1, 1.0, size=st.shape)
    m[2, 3, 4] = 0.0                                                   # no weight: left out there
    got = combine_stack(st, m)
    fin = np.isfinite(st)
    want = (np.where(fin, st, 0) * m).sum(0) / (fin * m).sum(0)
    np.testing.assert_allclose(got, want, rtol=1e-12)
    # a scan's stack, (m, nk, ny, nx), with a map per partition shared by every k
    scan = rng.normal(size=(3, 4, 5, 6))
    np.testing.assert_allclose(combine_stack(scan, m[:, None])[2], combine_stack(scan[:, 2], m), rtol=1e-12)


def test_residual_counts_count_the_frames_whose_data_cover_a_pixel():
    n, size = 6, 40
    angles = np.linspace(-30.0, 30.0, n)
    yy, xx = np.mgrid[0:size, 0:size]
    rr = np.hypot(xx - 19.5, yy - 19.5)
    zone = (rr >= 4) & (rr <= 15)
    res = np.where(zone, 1.0, np.nan)[None].repeat(n, axis=0)
    # frames without NaN in the zone, every turn inside the frame: every pixel has every frame
    assert residual_counts(res, angles, zone=zone) == (None, n)
    # a strip of NaN in two frames counts where their turned data no longer cover the pixel
    res[1, :, :12] = np.nan
    res[4, :, :9] = np.nan
    res[5] = np.nan                                                    # a dropped target counts nowhere
    counts, nf = residual_counts(res, angles, zone=zone)
    assert nf == n - 1
    want = np.zeros((size, size))
    for t in range(n - 1):
        m = np.isfinite(res[t]) | ~zone                                # the zone's own edge does not count
        want += turn_mask(m, angles[t]) >= MASK_ON
    near = (rr >= 2) & (rr <= 17)                                      # the zone and the pixels around it
    np.testing.assert_array_equal(counts[near], want[near])
    assert counts[zone].max() == n - 1 and counts[zone].min() == n - 3
    # threads give the same counts, and so does each frame's own true north
    np.testing.assert_array_equal(residual_counts(res, angles, zone=zone, threads=3)[0], counts)
    np.testing.assert_array_equal(residual_counts(res, angles - 5.0, np.full(n, 5.0), zone=zone)[0], counts)


def test_a_turn_that_brings_in_pixels_from_outside_the_frame_counts_them_as_without_data():
    n, size = 4, 30
    angles = np.array([0.0, 20.0, 40.0, 60.0])
    yy, xx = np.mgrid[0:size, 0:size]
    zone = np.hypot(xx - 14.5, yy - 14.5) <= 16.0                     # past the frame's inscribed circle
    res = np.where(zone, 1.0, np.nan)[None].repeat(n, axis=0)
    counts, nf = residual_counts(res, angles, zone=zone)
    assert nf == n and counts is not None
    assert counts[14, 14] == n and counts[4, 3] < n                  # turned past the frame's edge
    assert counts[zone].min() < n


def test_residual_frames_without_a_finite_pixel_count_no_frames():
    # every target dropped, or every residual NaN: no frame with data, where a reshape used to raise
    zone = np.zeros((20, 20), bool)
    zone[5:15, 5:15] = True
    assert residual_counts(np.full((3, 20, 20), np.nan), np.zeros(3), zone=zone) == (None, 0)


def test_residual_noise_is_the_robust_scatter_where_every_frame_has_data():
    rng = np.random.default_rng(2)
    dr = 3.0 * rng.normal(size=(20, 50, 50))
    dr[:, :, :5] = np.nan
    dr[3, 30:, :] = 1e6                                                 # outliers the MAD shrugs off
    assert residual_noise(dr) == pytest.approx(3.0, rel=0.03)
    assert residual_noise(dr, max_values=5000) == pytest.approx(3.0, rel=0.06)
    assert np.isnan(residual_noise(np.full((3, 2, 2), np.nan)))


def test_frames_without_nan_combine_as_before():
    old, new = _reduce(_parts(False, "scalar")), _reduce(_parts(False, "coverage"))
    assert new.combine == "coverage" and new.weight_maps is None and all(c is None for c in new.counts)
    np.testing.assert_array_equal(new.image, old.image)
    assert old.combine == "scalar" and old.n_frames == new.n_frames == [12, 8]       # bins of 2
    # a scan too, every k
    s_old, s_new = _reduce(_parts(False, "scalar"), k_scan=True), _reduce(_parts(False, "coverage"), k_scan=True)
    np.testing.assert_array_equal(s_new.image, s_old.image)


def test_with_nan_each_partition_weighs_by_the_fraction_of_its_frames_there():
    ev = _reduce(_parts(True, "coverage"))
    old = _reduce(_parts(True, "scalar"))
    assert ev.combine == "coverage" and ev.weight_maps.shape == (2, 64, 64)
    np.testing.assert_array_equal(ev.stack, old.stack)                 # each partition's image as before
    frac = np.stack([np.asarray(c, float) / n for c, n in zip(ev.counts, ev.n_frames)])
    np.testing.assert_allclose(ev.weight_maps, frac)
    np.testing.assert_allclose(ev.image, combine_stack(ev.stack, frac), rtol=1e-12, equal_nan=True)
    # where every frame of both partitions has data, the plain mean of the two, as before
    full = (frac == 1.0).all(axis=0) & np.isfinite(old.image)
    assert full.sum() > 500
    np.testing.assert_allclose(ev.image[full], old.image[full], rtol=1e-12)
    # where one partition has few of its frames, it weighs less, as one weight each did not
    part = np.isfinite(ev.stack).all(axis=0) & (frac[0] < 0.5) & (frac[1] == 1.0) & (frac[0] > 0)
    assert part.sum() > 20
    assert not np.allclose(ev.image[part], old.image[part])
    # a pixel whose bilinear stencil no frame covers whole has no weight
    assert np.isfinite(old.image).sum() >= np.isfinite(ev.image).sum()


def test_inverse_variance_weighs_frames_over_the_noise_per_frame():
    ev = _reduce(_parts(True, "inverse_variance"))
    assert ev.combine == "inverse_variance"
    s = np.asarray(ev.frame_noise, float)
    assert np.all(s > 0)
    want = np.stack([np.asarray(c, float) / sj ** 2 for c, sj in zip(ev.counts, s)])
    np.testing.assert_allclose(ev.weight_maps, want)
    # without NaN it is one weight per partition, its frames over its noise per frame
    clean = _reduce(_parts(False, "inverse_variance"))
    w = np.asarray(clean.weight_maps)
    assert w.shape == (2, 1, 1)
    np.testing.assert_allclose(w[:, 0, 0], np.asarray(clean.n_frames) / np.asarray(clean.frame_noise) ** 2)
    # a scan weighs each number of KL modes by its own noise
    scan = _reduce(_parts(True, "inverse_variance"), k_scan=True)
    nk = scan.image.shape[0]
    assert np.shape(scan.frame_noise[0]) == (nk,) and scan.weight_maps.shape == (2, nk, 64, 64)
    np.testing.assert_allclose(scan.partition_weights(1, 2),
                               np.asarray(scan.counts[1], float) / scan.frame_noise[1][2] ** 2)
    cov = _reduce(_parts(True, "coverage"), k_scan=True)
    assert cov.weight_maps.shape == (2, 1, 64, 64)
    np.testing.assert_allclose(cov.partition_weights(0, 3), np.asarray(cov.counts[0], float) / cov.n_frames[0])


def test_pixel_weights_take_each_partitions_own_weight_and_refuse_what_cannot_be_weighted():
    c = np.array([[1.0, 2.0], [0.0, 4.0]])
    w = pixel_weights("coverage", [2.0, 1.0], [c, None], [4, 3], [1.0, 1.0], (2, 2, 2))
    np.testing.assert_allclose(w[0], 2.0 * c / 4)
    np.testing.assert_allclose(w[1], np.ones((2, 2)))
    assert pixel_weights("scalar", [1.0, 1.0], [c, c], [4, 4], [1.0, 1.0], (2, 2, 2)) is None
    assert pixel_weights("coverage", [1.0, 1.0], [c, None], [4, None], [1.0, 1.0], (2, 2, 2)) is None
    assert pixel_weights("inverse_variance", [1.0, 1.0], [c, c], [4, 4], [1.0, np.nan], (2, 2, 2)) is None
    with pytest.raises(ValueError, match="partition_combine"):
        pixel_weights("mosaic", [1.0], [c], [4], [1.0], (1, 2, 2))


class _NoCounts(Reducer):
    """A backend whose results carry no frame counts, as pyKLIP's or VIP's."""

    def __init__(self, value: float):
        self.value = value
        self.pxscale, self.fwhm, self.lam_over_d_px, self.angle_convention = PX, 4.0, 3.9, "pa"
        self.supports_kscan = False

    def reduce(self, req):
        return ReductionResult(np.full((8, 8), self.value), 1.0, {})


def test_a_backend_that_does_not_count_combines_with_one_weight_each():
    lines = []
    pr = PartitionedReducer({"a": _NoCounts(1.0), "b": _NoCounts(3.0)}, log=lines.append)
    pr.combine = "coverage"
    cfg = Config(params={}, per_partition={"a": {}, "b": {}}, selected=["a", "b"], x=np.zeros(0))
    ev = pr.reduce_config(cfg)
    assert ev.combine == "scalar" and ev.weight_maps is None
    np.testing.assert_array_equal(ev.image, np.full((8, 8), 2.0))
    assert sum("one weight each" in s for s in lines) == 1
    pr.reduce_config(cfg)
    assert sum("one weight each" in s for s in lines) == 1, "said once"


def test_the_verify_combines_the_nights_with_their_maps():
    rng = np.random.default_rng(3)
    st = rng.normal(size=(3, 6, 7))
    st[0, :, :2] = np.nan
    m = rng.uniform(0.2, 1.0, size=st.shape)
    np.testing.assert_allclose(combine_nights(st, m, [0, 1, 2]), combine_stack(st, m), rtol=1e-12, equal_nan=True)
    w = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(night_stim(st, np.broadcast_to(w[:, None, None], st.shape)), night_stim(st, w),
                               rtol=1e-12, equal_nan=True)
    fin = np.isfinite(st)
    mn = combine_stack(st, m)
    sd = np.sqrt((m * np.where(fin, st - mn, 0) ** 2).sum(0) / (m * fin).sum(0))
    got = night_stim(st, m)
    ok = np.isfinite(got)
    assert ok.sum() > 30
    np.testing.assert_allclose(got[ok], (mn / np.maximum(sd, 0.3 * np.median(sd[sd > 0])))[ok], rtol=1e-12)


def test_the_card_counts_the_same_frames_and_noise(tmp_path):
    from klip_tpe import klip_gpu as kg
    from klip_tpe.gpu_reducer import GPUKLIPReducer
    be = kg.Backend("numpy")
    rng = np.random.default_rng(4)
    n, size = 7, 48
    angles = np.linspace(-40.0, 25.0, n)
    yy, xx = np.mgrid[0:size, 0:size]
    zone = (np.hypot(xx - 23.5, yy - 23.5) >= 5) & (np.hypot(xx - 23.5, yy - 23.5) <= 21)
    res = np.where(zone, rng.normal(size=(n, size, size)), np.nan)
    res[2, :, :15] = np.nan
    res[6] = np.nan
    c_cpu, n_cpu = residual_counts(res, angles, zone=zone)
    c_dev, n_dev = kg.residual_counts(be, res, angles, zone)
    assert n_cpu == n_dev == n - 1
    np.testing.assert_array_equal(c_dev, c_cpu)
    assert kg.residual_noise(be, res) == residual_noise(res)
    # and the GPU reducer hands them back as the CPU reducer does
    ds = _edge(synthetic_klip_dataset(nframes=24, size=64, pa_span=90, seed=4), 18)
    red = _reducer(ds)
    g = GPUKLIPReducer.from_cpu(red)
    g.backend_name = "numpy"
    from klip_tpe.reducer import ReductionRequest
    a = red.reduce(ReductionRequest(dict(PARAMS), None))
    b = g.reduce(ReductionRequest(dict(PARAMS), None))
    assert g.stats["gpu_jobs"] == 1
    assert a.n_frames == b.n_frames
    np.testing.assert_array_equal(a.counts, b.counts)
    assert b.frame_noise == pytest.approx(a.frame_noise, rel=1e-4)


def test_new_runs_combine_by_coverage_and_saved_runs_keep_one_weight(tmp_path):
    assert RunConfig().partition_combine == "coverage"
    d = RunConfig(ann_edges=[8, 30]).to_dict()
    d.pop("partition_combine")
    assert RunConfig.from_dict(d).partition_combine == "scalar"        # a run saved before 2026-11-28
    red, space, obj, samp, cfg = build_synthetic_run(n_iter=[3, 3], n_init=2, param_verify=False, stitch_every=0)
    r = Runner(red, space, obj, samp, cfg, str(tmp_path / "new"), log=QUIET)
    assert r.reducer.combine == "coverage"
    lines = []
    red2, space2, obj2, samp2, cfg2 = build_synthetic_run(partition_combine="scalar", n_iter=[3, 3], n_init=2)
    r2 = Runner(red2, space2, obj2, samp2, cfg2, str(tmp_path / "old"), log=lines.append)
    assert r2.reducer.combine == "scalar" and any("partition_combine scalar" in s for s in lines)
    with pytest.raises(ValueError, match="partition_combine"):
        Runner(*build_synthetic_run(partition_combine="nope"), str(tmp_path / "bad"), log=QUIET)


def test_a_resumed_run_keeps_the_combination_it_began_with(tmp_path):
    from klip_tpe import CalibrationConfig, ValidationConfig
    red, space, obj, samp, cfg = build_synthetic_run(
        ann_edges=[8, 30], n_iter=[3], n_init=2, param_verify=False, stitch_every=0, fm_curve=False,
        partition_combine="scalar", calibration=CalibrationConfig(recal_budget=0),
        validation=ValidationConfig(n_top=1, n_valid=1))
    Runner(red, space, obj, samp, cfg, str(tmp_path), log=QUIET).run()
    red2, _, obj2, samp2, _ = build_synthetic_run()
    r = Runner.resume(str(tmp_path), red2, obj2, samp2, log=QUIET)
    assert r.cfg.partition_combine == "scalar" and red2.combine == "scalar"
