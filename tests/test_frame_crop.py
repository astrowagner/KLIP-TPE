"""Each reduction on frames cropped to what its zone needs (``frame_crop``, a user's note of 2026-11-30).

A reduction made its frames at the input's size, and only KLIP kept to the zone, so every annulus of a run
paid for the largest frames any of them needed: a run out to 4.9" needs 660 px frames for its inner annuli
too.  What must hold:

* the crop is centered on the star by whole pixels, keeps the frame's parity, and reaches the zone, the
  high-pass box's half-width and the rotation's margin,
* inside the zone the images, the KLIP-FM image, the frames with data and the noise per frame are the full
  frames' to float precision, outside the zone both images are NaN, on the CPU, on its whole-cube path and
  on the card,
* the steps that read a whole frame keep the full frames: the destriping, a high-pass that spreads NaN, a
  backend's own subtraction and the extras, and so does a bin without data in the crop,
* a new run crops, a run saved before 2026-12-01 keeps the full frames, and every request carries the rule.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from klip_tpe import Runner, cli, klip
from klip_tpe.gpu_reducer import GPUKLIPReducer
from klip_tpe.injection import GaussianPSF
from klip_tpe.metrics import Source
from klip_tpe.reducer import Dataset, KLIPReducer, ReductionRequest, frame_crop_window, set_frame_crop
from klip_tpe.runner import RunConfig
from klip_tpe.synthetic import synthetic_klip_dataset

from conftest import build_synthetic_run

PX = 0.05
LAM = 3.89 * PX / 206265 * 8.2
PARAMS = dict(k_klip=4, bin=2, filter=7, n_ang=2, angsep=0.3, anglemax=360.0, inrad=6, outrad=20, fast=False,
              n_min_ref=4, corr_thresh=0.0, noise_max=10.0, coronoise_max=10.0)
INJ = [Source(0.7, 30.0, 3e-3), Source(0.8, 200.0, 3e-3)]
FM = [Source(0.7, 30.0, 3e-3)]
QUIET = lambda *a, **k: None          # noqa: E731
opencv_ok = klip._opencv_check()[0] is not None


def _reducer(size=128, edge=None, ref=False, frames=None, cls=KLIPReducer):
    ds = synthetic_klip_dataset(nframes=24, size=size, pa_span=90, seed=4)
    cube = np.array(ds.cube, np.float32)
    if edge is not None:
        for t in (range(cube.shape[0]) if frames is None else frames):
            cube[t, :, :edge + (t % 5)] = np.nan        # an edge that moves from frame to frame
    refs = None
    if ref:
        refs = np.array(synthetic_klip_dataset(nframes=10, size=size, pa_span=0, seed=9).cube, np.float32)
    ds = Dataset(cube, ds.angles, ds.tags, texp=ds.texp, name="crop", meta=dict(ds.meta or {}), ref_cube=refs)
    return cls(ds, PX, LAM, 8.2, injection_model=GaussianPSF(4.0, star_flux=1e4), outrad_cap=60)


def _same(a, b):
    """Assert two images equal to float precision, NaN at the same pixels."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    fin = np.isfinite(a)
    assert np.array_equal(fin, np.isfinite(b)), "NaN at other pixels"
    assert fin.any()
    assert np.max(np.abs(a[fin] - b[fin])) <= 4 * np.finfo(np.float32).eps * np.max(np.abs(a[fin]))


def _pair(red, extra=None, **kw):
    """Reduce a request on the full frames and on the crop."""
    p = dict(PARAMS, **(extra or {}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (red.reduce(ReductionRequest(dict(p, frame_crop=False), **kw)),
                red.reduce(ReductionRequest(dict(p, frame_crop=True), **kw)))


def test_the_crop_is_centered_on_the_star_and_reaches_the_zone():
    # 128 px, a zone out to 21 px, a box of 7: 21 + 3 + 3 = 27 px each way, 54 px kept
    assert frame_crop_window((128, 128), 21.0, 7) == (37, 91, 37, 91)
    for n in (128, 129, 660, 661):
        y0, y1, x0, x1 = frame_crop_window((n, n), 30.4, 25)
        m = y1 - y0
        assert m % 2 == n % 2 and y0 == (n - m) // 2 and (y0, y1) == (x0, x1)
        assert y0 + (m - 1) / 2 == (n - 1) / 2 and y0 + m / 2 == n / 2, "the star and the zones' center stay"
        assert (m - 1) / 2 >= 30.4 + 12 + 2.5
    assert frame_crop_window((64, 64), 40.0, 7) is None, "nothing to crop"
    assert frame_crop_window((128, 64), 21.0, 7) == (37, 91, 5, 59)
    assert frame_crop_window((128, 50), 21.0, 7) == (37, 91, 0, 50), "an axis too short to crop stays whole"
    # a zones' center off the frame's widens the crop
    assert frame_crop_window((128, 128), 21.0, 7, (64 + 5.0, 64.0)) == (32, 96, 32, 96)


@pytest.mark.parametrize("label,extra,kw", [
    ("plain", {}, {}),
    ("injected", {}, {"injections": INJ}),
    ("k_scan", {}, {"injections": INJ, "k_scan": True}),
    ("klip-fm", {}, {"injections": INJ, "fm_sources": FM}),
    ("whole-cube steps", {"prep_fused": False}, {"injections": INJ, "fm_sources": FM}),
    ("zone center", {"zone_center": [65.5, 62.0]}, {"injections": INJ}),
    ("binned before the high-pass", {"hp_order": "binned"}, {"injections": INJ, "fm_sources": FM}),
    ("ardi", {"use_rdi": True, "rdi_mode": "ardi"}, {"injections": INJ}),
    ("rdi", {"use_rdi": True, "rdi_mode": "rdi"}, {"injections": INJ}),
])
def test_the_crop_gives_the_full_frames_images(label, extra, kw):
    red = _reducer(ref=bool(extra.get("use_rdi")))
    full, cr = _pair(red, extra, **kw)
    assert cr.meta.get("frame_crop") and "frame_crop" not in full.meta, label
    assert cr.image.shape == full.image.shape
    _same(cr.image, full.image)
    assert (full.fm_image is None) == ("fm_sources" not in kw)
    if full.fm_image is not None:
        _same(cr.fm_image, full.fm_image)
    np.testing.assert_allclose(np.asarray(cr.frame_noise, float), np.asarray(full.frame_noise, float), rtol=1e-6)
    assert cr.n_frames == full.n_frames


def _same_counts(cr, full):
    """The frames with data where the image has values, and none outside the crop."""
    on = np.isfinite(full.image)
    assert on.any() and full.counts is not None and cr.counts is not None
    np.testing.assert_array_equal(cr.counts[on], full.counts[on])
    assert np.any((full.counts[on] > 0) & (full.counts[on] < full.n_frames)), "the edge reaches the zone"
    (y0, y1), (x0, x1) = [((n - m) // 2, (n - m) // 2 + m) for n, m in zip(full.image.shape, cr.meta["frame_crop"])]
    out = np.ones(full.image.shape, bool)
    out[y0:y1, x0:x1] = False
    assert not cr.counts[out].any()


def test_an_edge_through_the_zone_gives_the_same_frames_with_data():
    red = _reducer(size=129, edge=50)
    assert red.has_nan and red.defaults["hp_nan_aware"]
    full, cr = _pair(red, injections=INJ)
    assert cr.meta["frame_crop"] == [57, 57]
    _same(cr.image, full.image)
    _same_counts(cr, full)


@pytest.mark.skipif(not opencv_ok, reason="no precise OpenCV (OpenCV 5) here")
def test_under_opencv_the_crop_is_as_close_to_scipy_as_the_full_frames():
    """OpenCV's rotation departs from scipy's in proportion to the frame's size, so under it the crop and the
    full frames differ by about 1e-4 of the noise, and by more at a pixel on the zone's edge that a frame's
    data reach in one and not the other.  The crop lies as close to scipy's image as the full frames do."""
    red = _reducer()
    exact = _pair(red, injections=INJ)[0].image.astype(float)
    klip.set_rotation_backend("opencv")
    try:
        full, cr = _pair(red, injections=INJ)
    finally:
        klip.set_rotation_backend("scipy")
    a, b = full.image.astype(float), cr.image.astype(float)
    assert np.array_equal(np.isfinite(a), np.isfinite(b))
    fin = np.isfinite(a)
    sd = np.std(exact[fin])
    assert np.percentile(np.abs(a - b)[fin], 99) < 1e-3 * sd
    assert np.percentile(np.abs(b - exact)[fin], 99) <= 2 * np.percentile(np.abs(a - exact)[fin], 99) + 1e-6 * sd


def test_the_card_crops_its_frames_too():
    red = _reducer(size=129, edge=50)
    g = GPUKLIPReducer.from_cpu(red)
    g.backend_name = "numpy"
    full, cr = _pair(g, injections=INJ)
    assert cr.meta.get("device") == "gpu" and full.meta.get("device") == "gpu"
    assert cr.meta["frame_crop"] == [57, 57] and "frame_crop" not in full.meta
    _same(cr.image, full.image)
    _same_counts(cr, full)
    cpu = red.reduce(ReductionRequest(dict(PARAMS, frame_crop=True), INJ))
    assert np.nanmax(np.abs(cpu.image - cr.image)) < 1e-4 * np.nanstd(cpu.image)


def test_the_card_places_its_injections_as_in_the_full_frames():
    from klip_tpe import klip_gpu as kg
    be = kg.Backend("numpy")
    red = _reducer(size=129)
    cube = np.asarray(red.data.cube, np.float32)
    y0, y1, x0, x1 = frame_crop_window(cube.shape[1:], 22.0, 7)
    src = [Source(0.83, 47.0, 2e-3), Source(1.07, 251.0, 2e-3)]       # 17 and 21 px, off the pixel grid
    args = (red.data.angles, src, red.model, PX, 0.0)
    whole = kg.inject(be, cube, *args)
    crop = kg.inject(be, np.ascontiguousarray(cube[:, y0:y1, x0:x1]), *args, origin=(y0, x0))
    np.testing.assert_array_equal(crop, whole[:, y0:y1, x0:x1])


class _OwnSubtraction(KLIPReducer):
    """A backend with a subtraction of its own, which the crop leaves on the full frames."""

    def _subtract(self, *a, **k):
        return super()._subtract(*a, **k)


def test_the_steps_that_read_a_whole_frame_keep_it():
    red = _reducer()
    assert "frame_crop" not in _pair(red, extras=True, injections=INJ)[1].meta, "the extras span the frame"
    assert "frame_crop" not in _pair(red, {"do_destripe": True, "destripe_clip": 3.0})[1].meta
    nan = _reducer(edge=10, frames=[0, 1])
    assert "frame_crop" not in _pair(nan, {"hp_nan_aware": False})[1].meta, "a high-pass that spreads NaN"
    assert "frame_crop" not in _pair(_reducer(cls=_OwnSubtraction))[1].meta
    # a bin without data in the crop, which the full frames keep for its data outside: the full frames,
    # said in the notes
    ds = synthetic_klip_dataset(nframes=24, size=128, pa_span=90, seed=4)
    cube = np.array(ds.cube, np.float32)
    cube[:2, 26:102, 26:102] = 0.0
    red2 = KLIPReducer(Dataset(cube, ds.angles, ds.tags, texp=ds.texp, name="hole"), PX, LAM, 8.2,
                       injection_model=GaussianPSF(4.0, star_flux=1e4), outrad_cap=60)
    full, cr = _pair(red2, {"bin": 1})
    assert "frame_crop" not in cr.meta and cr.meta.get("frame_crop_note")
    assert full.meta["n_binned"] == cr.meta["n_binned"] == 24
    np.testing.assert_array_equal(cr.image, full.image)
    # and on the card
    g = GPUKLIPReducer.from_cpu(red2)
    g.backend_name = "numpy"
    gfull, gcr = _pair(g, {"bin": 1})
    assert gcr.meta.get("device") == "gpu" and "frame_crop" not in gcr.meta and gcr.meta.get("frame_crop_note")
    np.testing.assert_array_equal(gcr.image, gfull.image)


def test_a_mask_reads_the_full_frame():
    red = _reducer()
    seen = []

    def mask(img):
        seen.append(img.shape)
        return img
    red.mask_fn = mask
    full, cr = _pair(red, injections=INJ)
    assert seen == [(128, 128), (128, 128)]
    _same(cr.image, full.image)


def test_a_new_run_crops_and_a_run_saved_before_keeps_the_full_frames(tmp_path):
    assert RunConfig().frame_crop is True
    d = RunConfig(ann_edges=[8, 30]).to_dict()
    assert RunConfig.from_dict(dict(d)).frame_crop is True, "a resume keeps it"
    d.pop("frame_crop")
    assert RunConfig.from_dict(d).frame_crop is False, "a run saved before 2026-12-01"
    red = _reducer()
    assert red.defaults["frame_crop"] is False, "the library's own reduction keeps the full frames"
    assert set_frame_crop(red, True) == [None] and red.defaults["frame_crop"] is True
    # every request of a run carries the run's rule
    for on in (True, False):
        reds, space, obj, samp, cfg = build_synthetic_run(n_iter=[3, 3], n_init=2, param_verify=False,
                                                          stitch_every=0, frame_crop=on)
        r = Runner(reds, space, obj, samp, cfg, str(tmp_path / str(on)), log=QUIET)
        seen = []
        for sub in r.reducer.reducers.values():
            orig = sub.reduce

            def spy(req, _orig=orig):
                seen.append(req.params.get("frame_crop"))
                return _orig(req)
            sub.reduce = spy
        r.ia = 0
        r._reduce(r.space.decode(r.space.default_vector()), None)
        assert seen and set(seen) == {on}


def test_the_option_reaches_the_run_config():
    def args(*extra):
        return cli._build_parser().parse_args(["near", "--root", "data"] + list(extra))
    assert "frame_crop" not in cli._protocol_config(args())
    assert cli._protocol_config(args("--frame-crop", "off"))["frame_crop"] is False
    assert cli._protocol_config(args("--frame-crop", "on"))["frame_crop"] is True
    g = cli._build_parser().parse_args(["generic", "--cube", "c.fits", "--frame-crop", "off"])
    assert cli._protocol_config(g)["frame_crop"] is False


def test_the_cost_estimate_counts_the_crop():
    red = _reducer(size=256)
    full = red.cost_estimate(dict(PARAMS, frame_crop=False), n_inject=2)
    crop = red.cost_estimate(dict(PARAMS, frame_crop=True), n_inject=2)
    assert crop < 0.5 * full
    # a step that keeps the full frames costs them
    destriped = dict(PARAMS, do_destripe=True, destripe_clip=3.0)
    assert red.cost_estimate(dict(destriped, frame_crop=True)) == red.cost_estimate(dict(destriped, frame_crop=False))


def test_the_records_keep_the_crop_notes():
    from klip_tpe.runner import _crop_notes
    part = {"a": {"frame_crop": [56, 56], "params": {}}, "b": {"params": {}},
            "c": {"frame_crop_note": "a bin had no data in the crop: the full frames"}}
    assert _crop_notes(part) == {"frame_crop": {"a": [56, 56]},
                                 "frame_crop_note": {"c": "a bin had no data in the crop: the full frames"}}
    assert _crop_notes({"frame_crop": [57, 57], "params": {}}) == {"frame_crop": [57, 57]}, "one reducer's own"
    assert _crop_notes({"params": {}}) == {} and _crop_notes(None) == {} and _crop_notes({}) == {}
    # the clean images' reasons join the injected images'
    clean = {"a": {"frame_crop_note": "x"}, "b": {"frame_crop": [56, 56]}}
    assert _crop_notes({"a": {"frame_crop": [56, 56]}}, clean) == {"frame_crop": {"a": [56, 56]},
                                                                    "frame_crop_note": {"a": "x"}}


@pytest.mark.parametrize("parts", [False, True])
def test_a_runs_records_say_which_reductions_cropped(tmp_path, parts):
    import json
    from klip_tpe import CalibrationConfig, MawetPeakSNR, Objective, Param, PositionSampler, SearchSpace
    from klip_tpe.reducer import PartitionedReducer
    red = PartitionedReducer({"a": _reducer(), "b": _reducer()}) if parts else _reducer()
    one = red.reducers["a"] if parts else red
    space = SearchSpace([Param("k_klip", 1, 10, "int", default=5)])
    if parts:
        space.with_selection("two_slot", partitions=["a", "b"], max_drop=1)
    obj = Objective(MawetPeakSNR(pxscale=PX, fwhm=one.fwhm), clean_subtract=True)
    cfg = RunConfig(ann_edges=[6, 20], n_iter=2, n_init=2, seed=1, calibration=CalibrationConfig(forced=[1e-3]),
                    save_fits=False, save_eval_images=False, write_setup_files=False, fm_curve=False)
    d = tmp_path / "run"
    Runner(red, space, obj, PositionSampler(fwhm_as=one.fwhm * PX), cfg, str(d), log=QUIET).run()
    recs = [json.loads(ln) for ln in open(d / "results.jsonl")]
    assert recs and all("frame_crop" in r["meta"] for r in recs)
    for r in recs:
        crop = r["meta"]["frame_crop"]
        if parts:
            assert set(crop) == set(r["meta"]["selected"]) and len({tuple(v) for v in crop.values()}) == 1
            crop = next(iter(crop.values()))
        assert len(crop) == 2 and 40 <= crop[0] < 128
