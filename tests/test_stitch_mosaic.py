"""The linear mosaic at the seams (RunConfig.stitch_blend "mosaic", the default since 2026-11-28).

Each edge two annuli share is padded by 2 px on each side, and each pixel of that band is the mean of the
two annuli' images weighted by each one's response to a point source over its noise variance there,
T(r)/sigma(r)^2, the weights of a radio linear mosaic.  The responses are measured at the end of a run by
injecting sources across the band, once per annulus, configuration and seam, recorded in
final_results.json and taken as measured by a resume and by the commands that read the run.  On the
paper's beta Pic run the 1/sigma^2 blend lost every position just inside the 12 px seam and ownership
those just outside it.  These weights lost none (2026-11-28).
"""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import build_synthetic_run
from klip_tpe import CalibrationConfig, RunConfig, Runner, ValidationConfig
from klip_tpe.metrics import star_center
from klip_tpe.stitch import seam_weight_maps, stitch_stacks, stitch_tiles

QUIET = (lambda s: None)
N = 61


def _radius(n=N):
    cx, cy = star_center((n, n))
    yy, xx = np.mgrid[0:n, 0:n]
    return np.hypot(xx - cx, yy - cy)


def _seam(resp_in, resp_out, sig_in, sig_out, edge=12.0):
    radii = list(np.arange(edge - 2.5, edge + 2.51, 0.5))
    return {"inner": 0, "outer": 1, "edge": edge, "band": 2.0, "radii": radii,
            "resp": [list(np.broadcast_to(resp_in, len(radii)).astype(float)),
                     list(np.broadcast_to(resp_out, len(radii)).astype(float))],
            "sigma": [list(np.broadcast_to(sig_in, len(radii)).astype(float)),
                      list(np.broadcast_to(sig_out, len(radii)).astype(float))]}


def test_the_band_is_weighted_by_response_over_noise_variance():
    rr = _radius()
    band = np.abs(rr - 12.0) <= 2.0
    # beta Pic's 12 px seam: annulus 1 holds 90 times annulus 2's flux at 15 times its noise
    m = seam_weight_maps((N, N), 2, [_seam(0.09, 0.001, 2.25, 0.15)])
    assert np.allclose(m[0][band], 0.09 / 2.25 ** 2) and np.allclose(m[1][band], 0.001 / 0.15 ** 2)
    assert np.all(m[0][~band] == 1.0) and np.all(m[1][~band] == 1.0)
    # an annulus that keeps nothing of a source gets no weight, whatever its noise
    z = seam_weight_maps((N, N), 2, [_seam(0.09, -0.002, 2.25, 0.01)])
    assert np.all(z[1][band] == 0.0) and np.all(z[0][band] > 0)
    # where neither keeps anything, or nothing was measured, the two weigh equally
    e = seam_weight_maps((N, N), 2, [_seam(0.0, np.nan, 1.0, 1.0)])
    assert np.all(e[0][band] == 1.0) and np.all(e[1][band] == 1.0)
    # the weights follow the radius between the radii measured
    s = _seam(0.09, 0.001, 2.25, 0.15)
    s["resp"][0] = list(np.linspace(0.1, 0.0, len(s["radii"])))
    g = seam_weight_maps((N, N), 2, [s])
    inner, outer = band & (rr < 11.0), band & (rr > 13.0)
    assert g[0][inner].min() > g[0][outer].max()


def test_the_stitch_takes_a_weight_map_per_image():
    rr = _radius()
    a, b = np.full((N, N), 1.0), np.full((N, N), 4.0)
    tiles, pads = [(0.0, 12.0), (12.0, np.inf)], [(0.0, 2.0), (2.0, 0.0)]
    m = seam_weight_maps((N, N), 2, [_seam(0.09, 0.001, 2.25, 0.15)])
    st = stitch_tiles([a, b], tiles, m, pads=pads)
    band = np.abs(rr - 12.0) <= 2.0
    w0, w1 = 0.09 / 2.25 ** 2, 0.001 / 0.15 ** 2
    assert np.allclose(st[band], (w0 * 1.0 + w1 * 4.0) / (w0 + w1))
    assert np.all(st[rr < 10.0] == 1.0) and np.all(st[rr > 14.0] == 4.0)
    # numbers still work as before, and a map and a number mix
    assert np.array_equal(stitch_tiles([a, b], tiles, [1.0, 3.0], pads=pads),
                          stitch_tiles([a, b], tiles, np.array([1.0, 3.0]), pads=pads))
    mix = stitch_tiles([a, b], tiles, [m[0], 1.0], pads=pads)
    assert np.allclose(mix[band], (w0 * 1.0 + 4.0) / (w0 + 1.0))
    # the per-partition stacks take the same maps
    cube, ids = stitch_stacks([a[None], b[None]], [["p"], ["p"]], tiles, m, pads=pads)
    assert ids == ["p"] and np.allclose(cube[0], st, equal_nan=True)
    with pytest.raises(ValueError, match="weights for"):
        stitch_tiles([a, b], tiles, [1.0], pads=pads)


def _runner(tmp_path, **kw):
    base = dict(ann_edges=[8, 20, 30, 45], n_iter=[6, 6, 6], n_init=3, param_verify=False, stitch_every=0,
                calibration=CalibrationConfig(recal_budget=0), validation=ValidationConfig(n_top=1, n_valid=1),
                mosaic_angles=4)
    base.update(kw)
    red, space, obj, samp, cfg = build_synthetic_run(**base)
    return Runner(red, space, obj, samp, cfg, str(tmp_path), log=QUIET), (red, space, obj, samp)


def test_a_new_run_takes_the_mosaic_and_saved_runs_keep_their_rule(tmp_path):
    assert RunConfig().stitch_blend == "mosaic"
    d = RunConfig(ann_edges=[8, 20, 30]).to_dict()
    assert RunConfig.from_dict(d).stitch_blend == "mosaic"
    assert RunConfig.from_dict(dict(d, stitch_blend="own")).stitch_blend == "own"     # 2026-11-25 to 27
    d.pop("stitch_blend")
    assert RunConfig.from_dict(d).stitch_blend == "weighted"                         # before 2026-11-25
    r, _ = _runner(tmp_path / "n")
    assert r._mosaic_on()
    assert r._tile_pads([(8.0, 20.0), (20.0, 30.0), (30.0, 45.0)]) == [(0.0, 2.0), (2.0, 2.0), (2.0, 0.0)]
    # the IDL predecessor's stitch weighs every annulus equally, the mosaic or not
    assert not _runner(tmp_path / "l", legacy_stitch=True)[0]._mosaic_on()


@pytest.fixture(scope="module")
def mosaic_run(tmp_path_factory):
    """A finished three-annulus run under the mosaic, with every response measurement counted."""
    calls = []
    keep = Runner._seam_response

    def counted(self, m, radii, angles, contrast):
        calls.append((int(m["annulus"]), float(np.mean(radii))))
        return keep(self, m, radii, angles, contrast)
    Runner._seam_response = counted
    try:
        d = tmp_path_factory.mktemp("mosaic") / "run"
        r, objs = _runner(d)
        lines = []
        r.log = lines.append
        r.run()
    finally:
        Runner._seam_response = keep
    return str(d), objs, list(calls), lines


def test_a_run_measures_each_seam_once_and_records_it(mosaic_run):
    d, objs, calls, lines = mosaic_run
    # two seams, each annulus' response measured once at each, whatever stage needed it first
    assert sorted(calls) == [(0, 20.0), (1, 20.0), (1, 30.0), (2, 30.0)]
    fr = json.load(open(os.path.join(d, "final_results.json")))
    seams = fr["stitch_mosaic"]
    assert [s["edge"] for s in seams] == [20.0, 30.0] and [s["annuli"] for s in seams] == [[1, 2], [2, 3]]
    for s in seams:
        assert s["band"] == 2.0 and s["radii"] == [round(s["edge"] + v, 3) for v in np.arange(-2.5, 2.51, 0.5)]
        assert len(s["resp"]) == len(s["sigma"]) == 2 and all(len(v) == 11 for v in s["resp"] + s["sigma"])
        assert len(s["angles"]) == 4 and s["contrast"] > 0 and len(s["config_ids"]) == 2
        assert np.all(np.isfinite(np.asarray(s["sigma"], float)[:, 4:7]))
        assert "inner" not in s and "measured" not in s
    assert any("seam at 20 px, the linear mosaic (" in ln and "reductions at contrast" in ln for ln in lines)
    from astropy.io import fits
    h = fits.getheader(os.path.join(d, "klip_stitched.fits"))
    assert h["STBLEND"] == "mosaic" and h["MOSAIC"] == 2


def test_the_stitch_is_the_mosaic_of_the_annuli_and_a_resume_measures_nothing(mosaic_run):
    d, (red, space, obj, samp), calls, _ = mosaic_run
    keep = Runner._seam_response
    again = []
    Runner._seam_response = lambda self, *a, **k: again.append(1) or keep(self, *a, **k)
    try:
        r = Runner.resume(d, red, obj, samp, log=QUIET)
        res = [x for x in r.results if x is not None]
        out = r._final_stitch(res)
    finally:
        Runner._seam_response = keep
    assert again == [] and [s["measured"] for s in out["mosaic"]] == [[False, False], [False, False]]
    items = [r._annulus_images(x.annulus) for x in res]
    tiles = r._tiles([tuple(i["zone"]) for i in items])
    pads = r._tile_pads(tiles, annuli=[tuple(i["zone"]) for i in items])
    maps = seam_weight_maps(items[0]["clean"].shape, 3, out["mosaic"])
    want = r._maybe_flatten(stitch_tiles([i["clean"] for i in items], r._image_tiles(tiles), maps, pads=pads))
    assert np.allclose(out["clean"], want, equal_nan=True)
    # the bands differ from the 1/sigma^2 blend's
    blend = r._maybe_flatten(stitch_tiles([i["clean"] for i in items], r._image_tiles(tiles), out["weights"],
                                          pads=pads))
    rr = _radius(want.shape[0])
    band = (np.abs(rr - 20.0) <= 2.0) & np.isfinite(want)
    assert not np.allclose(want[band], blend[band])
    # the weights a command that reads the run takes are the same maps (chainfit)
    w, seams = r._stitch_weight_set(res, items, tiles, pads)
    assert seams is not None and all(np.array_equal(a, b) for a, b in zip(w, maps))


def test_a_rereduction_takes_the_run_s_measurements(mosaic_run, tmp_path):
    d, (red, space, obj, samp), _, _ = mosaic_run
    keep = Runner._seam_response
    again = []
    Runner._seam_response = lambda self, *a, **k: again.append(1) or keep(self, *a, **k)
    try:
        r = Runner.resume(d, red, obj, samp, same_frames=False, log=QUIET)
        rec = r.rereduce(str(tmp_path / "re"), verify=False, log=QUIET)
    finally:
        Runner._seam_response = keep
    assert again == []
    run = json.load(open(os.path.join(d, "final_results.json")))["stitch_mosaic"]
    assert rec["stitch_blend"] == "mosaic" and rec["stitch_mosaic"] == run


def test_a_seam_without_a_contrast_is_weighed_equally(mosaic_run):
    d, (red, space, obj, samp), _, _ = mosaic_run
    lines = []
    r = Runner.resume(d, red, obj, samp, log=lines.append)
    r._mosaic_cache, r._mosaic_loaded = {}, True              # nothing measured before
    res = [x for x in r.results if x is not None][:2]
    members = [dict(r._mosaic_member(x, r._annulus_images(x.annulus)), contrast=None) for x in res]
    tiles = r._tiles([m["zone"] for m in members])
    assert r._mosaic_seams(members, tiles, r._tile_pads(tiles, annuli=[m["zone"] for m in members])) == []
    assert any("left to equal weights (no calibrated contrast)" in ln for ln in lines)


def test_the_final_grid_and_the_commands_name_the_mosaic():
    from klip_tpe import cli
    from klip_tpe.final_grid import _pads_text, _stitch_record
    sc = SimpleNamespace(zones=[(8.0, 20.0), (20.0, 30.0)], tiles=[(8.0, 20.0), (20.0, 30.0)],
                         pads=[(0.0, 2.0), (2.0, 0.0)], overlap_pads=False, blend="mosaic")
    rec = _stitch_record(sc, SimpleNamespace(cfg=SimpleNamespace(stitch_overlap_pads=False)))
    assert rec["blend"] == "mosaic" and rec["edge_pads_px"] == [2.0]
    assert "weighted by the two annuli' responses over their noise variance (stitch blend mosaic)" in _pads_text(rec)
    p = cli._build_parser()
    assert cli._protocol_config(p.parse_args(["near", "--stitch-blend", "mosaic"]))["stitch_blend"] == "mosaic"
    for cmd in (["rereduce"], ["elect"], ["rescore"]):
        assert p.parse_args(cmd + ["--stitch-blend", "mosaic"]).stitch_blend == "mosaic"


def test_the_final_grid_weights_its_backgrounds_by_the_mosaic(mosaic_run, tmp_path):
    from klip_tpe.final_grid import FinalGridConfig, run_final_grid
    d, (red, space, obj, samp), _, _ = mosaic_run
    keep = Runner._seam_response
    again = []
    Runner._seam_response = lambda self, *a, **k: again.append(1) or keep(self, *a, **k)
    lines = []
    try:
        r = Runner.resume(d, red, obj, samp, same_frames=False, log=QUIET)
        rec = run_final_grid(r, str(tmp_path / "fg"), config=FinalGridConfig(mode="on", n_pa=2, curve_snr="off",
                                                                              finalists=1), log=lines.append)
    finally:
        Runner._seam_response = keep
    assert again == []                                     # the run's own winners: measured already
    st = rec["stitch"]
    assert st["blend"] == "mosaic" and [s["annuli"] for s in st["mosaic"]["start"]] == [[1, 2], [2, 3]]
    assert json.load(open(tmp_path / "fg" / "election.json"))["stitch"]["mosaic"]["start"][0]["edge"] == 20.0
    assert any("each pixel of a band weighted by the two annuli' responses" in ln for ln in lines)


def test_a_final_grid_started_again_measures_each_seam_once(mosaic_run, tmp_path):
    # a run made before the mosaic records no responses, and the stage that reads it in chunks writes
    # nothing to it, so it keeps them beside its readings (a user's note of 2026-11-28)
    import shutil
    from klip_tpe.final_grid import FinalGridConfig, run_final_grid
    d, (red, space, obj, samp), _, _ = mosaic_run
    run = str(tmp_path / "run")
    shutil.copytree(d, run)
    fp = os.path.join(run, "final_results.json")
    fr = json.load(open(fp))
    fr.pop("stitch_mosaic")
    with open(fp, "w") as f:
        json.dump(fr, f)
    fc = FinalGridConfig(mode="on", n_pa=2, curve_snr="off", finalists=1)
    out = str(tmp_path / "fg")
    keep = Runner._seam_response
    calls, lines = [], []
    Runner._seam_response = lambda self, *a, **k: calls.append(1) or keep(self, *a, **k)
    try:
        r1 = Runner.resume(run, red, obj, samp, same_frames=False, log=QUIET)
        first = run_final_grid(r1, out, config=fc, log=QUIET)
        n_first = len(calls)
        r2 = Runner.resume(run, red, obj, samp, same_frames=False, log=QUIET)
        again = run_final_grid(r2, out, config=fc, log=lines.append)
    finally:
        Runner._seam_response = keep
    assert n_first == 4 and len(calls) == 4                  # two seams, each annulus' response measured once
    kept = json.load(open(os.path.join(out, "state", "stitch_mosaic.json")))
    assert sorted(sm["edge"] for sm in kept) == [20.0, 30.0]
    assert any("the responses at 2 seams kept from the last start" in ln for ln in lines)
    # the same seams and responses either way, NaN where a radius lies outside an annulus' data
    assert json.dumps(first["stitch"]["mosaic"], sort_keys=True) == json.dumps(again["stitch"]["mosaic"], sort_keys=True)
    assert getattr(r2, "_mosaic_keep", None) is None          # nothing more is written once the stage ends
    assert "stitch_mosaic" not in json.load(open(fp))          # and nothing to the run


def test_a_failed_measurement_leaves_the_seam_to_equal_weights(mosaic_run, tmp_path):
    import shutil
    d, (red, space, obj, samp), _, _ = mosaic_run
    run = str(tmp_path / "run")
    shutil.copytree(d, run)
    lines = []
    r = Runner.resume(run, red, obj, samp, log=lines.append)
    r._mosaic_cache, r._mosaic_loaded = {}, True              # nothing measured before

    def boom(self, *a, **k):
        raise RuntimeError("no card")
    keep = Runner._seam_response
    Runner._seam_response = boom
    try:
        out = r._final_stitch([x for x in r.results if x is not None])
    finally:
        Runner._seam_response = keep
    assert out["mosaic"] == [] and np.isfinite(out["clean"]).any()
    assert sum("left to equal weights (the measurement failed: RuntimeError: no card)" in ln for ln in lines) == 2
