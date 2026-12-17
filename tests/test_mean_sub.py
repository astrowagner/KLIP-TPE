"""The KLIP's mean setting: none, spatial, temporal or both (a user's note of 2026-12-16).

``mean_sub`` names what KLIP subtracts before the projection: nothing, each frame's mean over the
zone (``spat_mean``), the references' mean frame (``temp_mean``), or both.  A run searches it with
``--mean-sub search`` or fixes it to one value, "none" by default, as every run before 2026-12-17
reduced.  What must hold:

* A setting has one name, whatever alias it is given by, and a name that is none is refused.
* The target is centered on the same pixels' mean as the references it is fitted on, so a target
  among its own references leaves no residual at full rank under every setting.  With both, until
  2026-12-17, each residual kept minus the references' grand mean over the zone.
* The two orders of "both" are one setting.
* The forward model centers as KLIP does, so it is KLIP's derivative under every setting, on
  every path.
* ``mean_sub`` and the two flags make the same images, and each setting changes them.
* The search space searches the setting, pins it or fixes it, and the command line asks for it,
  for the built-in KLIP only.
* The card makes the CPU's images under every setting on frames whose edge moves
  (tests/test_gpu_reducer.py has the zero-filled cases).
* A run records the setting, searched or fixed, in its records, its parameter table and its
  image's FITS history.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pytest

from klip_tpe import CalibrationConfig, Param, Runner, SearchSpace, ValidationConfig
from klip_tpe.injection import GaussianPSF, inject_sources
from klip_tpe.klip import (MEAN_SUB_ALIASES, MEAN_SUBS, KLIPParams, _center_target, check_mean_sub, klip_annular,
                           klip_basis, klip_fm_zone, mean_flags, mean_sub_of)
from klip_tpe.metrics import Source
from klip_tpe.reducer import KLIPReducer, ReductionRequest
from klip_tpe.space import kgrid
from klip_tpe.synthetic import synthetic_klip_dataset

PX = 0.05
FWHM = 4.0
LOD = FWHM / 1.028
LAM = 1e-6
DIAM = LAM * 206265.0 / (LOD * PX)          # so that lam/D = LOD px at PX arcsec/px


def _frames(seed: int = 0, m: int = 12, npx: int = 300) -> np.ndarray:
    """Frames with a strong mean frame and an offset each, so that every mean matters."""
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((m, npx)) * np.linspace(3, 1, m)[:, None] + rng.standard_normal(npx) * 5
            + rng.normal(4.0, 2.0, (m, 1)))


def _rel(a, b) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# ----------------------------------------------------------------------------- names
def test_a_setting_has_one_name():
    assert check_mean_sub(None) == check_mean_sub("") == "none"
    assert check_mean_sub(" Both ") == "both"
    for alias, name in MEAN_SUB_ALIASES.items():
        assert check_mean_sub(alias) == name
    for name in MEAN_SUBS:
        assert check_mean_sub(name) == name and mean_sub_of(*mean_flags(name)) == name
    assert mean_flags("spatial") == (True, False) and mean_flags("temporal") == (False, True)
    with pytest.raises(ValueError, match="mean_sub is one of"):
        check_mean_sub("median")


# ----------------------------------------------------------------------------- the centering
@pytest.mark.parametrize("name", MEAN_SUBS)
def test_a_target_among_its_references_leaves_no_residual(name):
    s, t = mean_flags(name)
    R = _frames()
    Z = klip_basis(R, R.shape[0], spat_mean=s, temp_mean=t)
    T = R[3:4]
    Tc = _center_target(T, R, s, t)
    scale = float(np.abs(R).max())
    assert np.abs(Tc - (Tc @ Z.T) @ Z).max() < 1e-9 * scale
    if name == "both":
        # the target before 2026-12-17: its own mean, then the raw references' mean frame
        old = T - T.mean(axis=1, keepdims=True) - R.mean(axis=0, keepdims=True)
        np.testing.assert_allclose(old - (old @ Z.T) @ Z, -R.mean(), atol=1e-9 * scale)
        assert abs(R.mean()) > 1.0, "the offset the fix removes"


def test_the_two_orders_of_both_are_one():
    R, T = _frames(1), _frames(2, m=3)

    def spat(X):
        return X - X.mean(axis=1, keepdims=True)
    # the references, each on its own mean then their mean frame out, or the other way round
    np.testing.assert_allclose(spat(R) - spat(R).mean(axis=0), spat(R - R.mean(axis=0)), atol=1e-12)
    # the target, on the references' mean frame as either order leaves it
    np.testing.assert_allclose(_center_target(T, R, True, True), spat(T - R.mean(axis=0)), atol=1e-12)
    np.testing.assert_allclose(_center_target(T, R, True, True), spat(T) - spat(R).mean(axis=0), atol=1e-12)


# ----------------------------------------------------------------------------- the forward model
@pytest.mark.parametrize("name", MEAN_SUBS)
def test_the_forward_model_is_klips_derivative(name):
    """The zone's forward model against KLIP's finite difference, with the planet in the references
    (ADI), in none of them (RDI), and with no mode at all."""
    s, t = mean_flags(name)
    R = _frames()
    m, npx = R.shape
    M = np.zeros((m, npx))
    for i in range(m):
        M[i, 20 + 3 * i:26 + 3 * i] = np.hanning(6)
    k, eps = 5, 1e-4

    def klip(T_, R_, kk=k):
        Tc = _center_target(T_, R_, s, t)
        if kk == 0:
            return Tc
        Z = klip_basis(R_, kk, spat_mean=s, temp_mean=t)
        return Tc - (Tc @ Z.T) @ Z

    fd = (klip(R + eps * M, R + eps * M) - klip(R, R)) / eps
    assert _rel(klip_fm_zone(R, M, R, M, k, spat_mean=s, temp_mean=t), fd) < 1e-4
    if name != "none":
        # the forward model before 2026-12-17 decomposed the raw frames, KLIP without the means
        assert _rel(klip_fm_zone(R, M, R, M, k), fd) > 1e-2
    T = _frames(5, m=3)
    fd = (klip(T + eps * M[:3], R) - klip(T, R)) / eps
    assert _rel(klip_fm_zone(R, None, T, M[:3], k, spat_mean=s, temp_mean=t), fd) < 1e-6
    fd = (klip(R + eps * M, R + eps * M, 0) - klip(R, R, 0)) / eps
    assert _rel(klip_fm_zone(R, M, R, M, 0, spat_mean=s, temp_mean=t), fd) < 1e-8


@pytest.mark.parametrize("path", ["fast", "target", "zone gram"])
def test_the_forward_model_follows_the_setting_on_every_path(path):
    """klip_annular's forward model against an injection a thousand times fainter, on frames with
    and without holes (the masked fit)."""
    ds = synthetic_klip_dataset(nframes=30, size=48, pa_span=40.0, seed=2)
    mcube = inject_sources(np.zeros_like(ds.cube), ds.angles, [Source(11 * PX, 40.0, 0.001)],
                           GaussianPSF(FWHM, star_flux=1e4), PX)
    holes = np.array(ds.cube, float)
    holes[3, 20:24, 5:12] = np.nan
    holes[11, 30:33, 28:36] = np.nan
    kw = {"fast": True} if path == "fast" else {"fast": False, "angsep": 0.3, "anglemax": 30, "n_min_ref": 2,
                                                 "gram": "zone" if path == "zone gram" else "target"}
    for cube in (np.array(ds.cube, float), holes):
        for name in MEAN_SUBS:
            s, t = mean_flags(name)
            p = KLIPParams(k_klip=4, inrad=3, outrad=20, n_ang=2, spat_mean=s, temp_mean=t, nan_fit="masked", **kw)
            res, _, fm = klip_annular(cube, ds.angles, p, LOD, fm_cube=mcube)
            res2, _ = klip_annular(cube + 1e-3 * mcube, ds.angles, p, LOD)
            fd = (res2 - res) / 1e-3
            ok = np.isfinite(fd)
            assert np.array_equal(ok, np.isfinite(fm)), (path, name)
            assert _rel(fm[ok], fd[ok]) < 2e-2, (path, name, _rel(fm[ok], fd[ok]))


# ----------------------------------------------------------------------------- the reducer
def test_mean_sub_and_the_flags_make_the_same_images():
    ds = synthetic_klip_dataset(nframes=40, size=64, pa_span=40.0, seed=1)
    red = KLIPReducer(ds, PX, LAM, DIAM, injection_model=GaussianPSF(FWHM, star_flux=1e4), fwhm_px=FWHM,
                      outrad_cap=28.0, defaults={"corr_thresh": None})
    base = {"k_klip": 5, "fast": False, "angsep": 0.5, "anglemax": 20, "n_min_ref": 3, "inrad": 4, "outrad": 26,
            "filter": 0}
    img = {n: red.reduce(ReductionRequest(dict(base, mean_sub=n))).image for n in MEAN_SUBS}
    both = red.reduce(ReductionRequest(dict(base, spat_mean=True, temp_mean=True))).image
    assert np.array_equal(both, img["both"], equal_nan=True)
    assert np.array_equal(red.reduce(ReductionRequest(dict(base))).image, img["none"], equal_nan=True)
    # the setting wins over the flags where a request carries both
    got = red.reduce(ReductionRequest(dict(base, mean_sub="temporal", spat_mean=True))).image
    assert np.array_equal(got, img["temporal"], equal_nan=True)
    sig = float(np.nanstd(img["none"]))
    for n in MEAN_SUBS[1:]:
        assert np.nanmax(np.abs(img[n] - img["none"])) > 1e-3 * sig, f"{n} changed nothing"
    with pytest.raises(ValueError, match="mean_sub is one of"):
        red.reduce(ReductionRequest(dict(base, mean_sub="median")))


def test_the_card_reduces_frames_with_a_moving_edge_under_every_setting():
    from test_card_bins_nan import PARAMS, _moving_edge

    from klip_tpe.gpu_reducer import GPUKLIPReducer
    ds = _moving_edge()
    red = KLIPReducer(ds, PX, 3.89 * PX / 206265 * 8.2, 8.2, injection_model=GaussianPSF(4.0, star_flux=1e4),
                      outrad_cap=30)
    g = GPUKLIPReducer.from_cpu(red)
    g.backend_name = "numpy"
    inj = [Source(0.8, 30.0, 3e-3), Source(0.9, 200.0, 3e-3)]
    jobs = [(name, fit, 4, 0) for name in MEAN_SUBS[1:] for fit in ("masked", "zero")]
    jobs += [("both", "masked", 0, 0), ("temporal", "masked", 4, 8)]
    for name, fit, k, compact in jobs:
        g.compact = compact
        p = dict(PARAMS, mean_sub=name, klip_nan_fit=fit, k_klip=k)
        a = red.reduce(ReductionRequest(dict(p), inj)).image
        b = g.reduce(ReductionRequest(dict(p), inj)).image
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        assert np.nanmax(np.abs(a - b)) <= 1e-4 * float(np.nanstd(a)), (name, fit, k, compact)
    assert g.stats["gpu_jobs"] == len(jobs), "the device path ran, not the CPU fallback"


# ----------------------------------------------------------------------------- the space and the command line
class _FakeNight:
    def __init__(self, n):
        class D:
            nframes = n
        self.data = D()


class _FakeNear:
    def __init__(self, nights=("n1", "n2"), nframes=400):
        self.reducers = {p: _FakeNight(nframes) for p in nights}

    def partitions(self):
        return list(self.reducers)

    def frame_angles(self, pid):
        return np.linspace(-40, 40, 50)


def test_the_space_searches_pins_or_fixes_the_setting():
    from klip_tpe.instruments.near import make_space
    red = _FakeNear()
    sp = make_space(red)
    assert sp.fixed["mean_sub"] == "none" and not any(b.startswith("mean_sub") for b in sp.bases)
    assert make_space(red, mean_sub="spat_temp").fixed["mean_sub"] == "both"
    assert make_space(red, pin={"temp_mean": True}).fixed["mean_sub"] == "temporal"
    sp = make_space(red, mean_sub="search")
    names = [p.name for p in sp.params if p.base == "mean_sub"]
    assert names == ["mean_sub_n1", "mean_sub_n2"] and "mean_sub" not in sp.fixed
    p = sp.params[sp.names.index("mean_sub_n1")]
    assert p.kind == "categorical" and list(p.choices) == list(MEAN_SUBS) and p.default == "none"
    c = sp.decode(sp.default_vector())
    assert c.params["mean_sub"] == "none" and {c.per_partition[q]["mean_sub"] for q in ("n1", "n2")} == {"none"}
    x = sp.encode({"mean_sub": "none"}, {"n1": {"mean_sub": "temporal"}, "n2": {"mean_sub": "temporal"}})
    assert sp.decode(x).per_partition["n2"]["mean_sub"] == "temporal"
    # pinned while searched: the setting named, as a constant
    sp = make_space(red, mean_sub="search", pin={"mean_sub": "spat"})
    assert sp.fixed["mean_sub"] == "spatial" and not any(b.startswith("mean_sub") for b in sp.bases)
    with pytest.raises(ValueError, match="mean_sub is one of"):
        make_space(red, mean_sub="median")


def test_the_command_line_asks_for_the_setting(monkeypatch):
    from klip_tpe import cli
    from klip_tpe.instruments import near
    a = cli._build_parser().parse_args(["near", "--mean-sub", "search"])
    assert a.mean_sub == "search"
    assert cli._build_parser().parse_args(["near"]).mean_sub is None
    with pytest.raises(SystemExit):
        cli._build_parser().parse_args(["near", "--mean-sub", "median"])
    seen = {}
    monkeypatch.setattr(near, "make_space", lambda red, **kw: seen.update(kw) or "space")
    ns = argparse.Namespace(global_block=False, k_max=None, no_framesel=False, fast=False, no_selection=False,
                            opt_width=False, width_range=[12.0, 24.0], k_mode="search", mean_sub="temporal",
                            backend="klip")
    assert cli.build_near_space(object(), ns) == "space" and seen["mean_sub"] == "temporal"
    ns.backend = "pyklip"
    with pytest.raises(SystemExit, match="--backend pyklip"):
        cli.build_near_space(object(), ns)
    ns.mean_sub = "none"
    assert cli.build_near_space(object(), ns) == "space"


# ----------------------------------------------------------------------------- a run's records
def _run(d, mean_sub):
    from klip_tpe import MawetPeakSNR, Objective, PartitionedReducer, PositionSampler, RunConfig
    from klip_tpe.synthetic import make_synthetic_partitions
    parts = ["n1", "n2"]
    red = PartitionedReducer(make_synthetic_partitions(parts, k_opts=[6, 12]))
    block = [Param("bin", 5, 30, "int", default=12), Param("k_klip", 1, 30, "int", grid=kgrid(30), default=5)]
    fixed = {"spat_mean": False, "temp_mean": False}
    if mean_sub == "search":
        block.append(Param("mean_sub", 0, 3, "categorical", choices=list(MEAN_SUBS), default="none"))
    else:
        fixed["mean_sub"] = mean_sub
    space = SearchSpace(fixed=fixed).replicate(block, parts).with_selection("two_slot", partitions=parts)
    obj = Objective(MawetPeakSNR(pxscale=red.pxscale, fwhm=red.fwhm), clean_subtract=True)
    samp = PositionSampler(fwhm_as=red.fwhm * red.pxscale)
    cfg = RunConfig(ann_edges=[8, 30, 45], n_iter=[10, 8], n_init=3, seed=11, defaults={"k_klip": 5},
                    param_verify=False, stitch_every=0, calibration=CalibrationConfig(recal_budget=0),
                    validation=ValidationConfig(n_top=2, n_valid=2))
    return Runner(red, space, obj, samp, cfg, str(d), log=lambda s: None).run()


@pytest.mark.parametrize("mean_sub", ["temporal", "search"])
def test_a_run_records_the_setting(tmp_path, mean_sub):
    fits = pytest.importorskip("astropy.io.fits")
    d = tmp_path / "run"
    results = _run(d, mean_sub)
    fin = json.loads((d / "final_results.json").read_text())
    kept = []
    for _a, r in zip(fin["annuli"], results):
        pp = r.final_config["per_partition"]
        vals = {pp[str(q)]["mean_sub"] if str(q) in pp else pp[q]["mean_sub"] for q in r.final_partitions}
        assert vals <= set(MEAN_SUBS), vals
        kept.append(vals.pop() if len(vals) == 1 else "mixed")
        if mean_sub == "temporal":
            assert kept[-1] == "temporal"
    setup = json.loads((d / "run_setup.json").read_text())
    drawn = {b["mean_sub"] for ln in (d / "results.jsonl").read_text().splitlines() if ln.strip()
             for b in json.loads(ln)["config"]["per_partition"].values()}
    if mean_sub == "search":
        assert any(p["name"] == "mean_sub_n1" and p["kind"] == "categorical" for p in setup["space"]["params"])
        assert len(drawn) >= 2 and drawn <= set(MEAN_SUBS), drawn
    else:
        assert setup["space"]["fixed"]["mean_sub"] == "temporal" and drawn == {"temporal"}
    # the parameter table: the column before the partitions, and each block's own at the end
    rows = [ln.split() for ln in (d / "klip_stitched_params.txt").read_text().splitlines()
            if ln.strip() and not ln.startswith("#")]
    head = next(r for r in rows if r[0] == "ann")
    assert head[-2:] == ["mean", "partitions"]
    main = [r for r in rows if r[0] in ("1", "2") and r[1] not in ("n1", "n2")]
    assert [r[-2] for r in main] == kept
    blocks = [r for r in rows if r[0] in ("1", "2") and r[1] in ("n1", "n2")]
    assert blocks and all(r[-1] in MEAN_SUBS for r in blocks)
    hist = "\n".join(str(v) for v in fits.getheader(d / "klip_stitched.fits").get("HISTORY", []))
    for i, m in enumerate(kept):
        line = next(ln for ln in hist.splitlines() if ln.strip().startswith(f"a{i + 1} ["))
        assert (f" mean {m} " in line + " ") == (m != "none"), line
