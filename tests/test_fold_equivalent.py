"""A new run records each proposal at one point of the configurations that reduce as it does.

From a user's note of 2026-11-28 (FLIP's rerun of tutorial 03's searches).  The PSF-filter search's 16
winners were 9 distinct images.  High-pass widths 0 and 1 gave one image, and so did 4 and 5
(:func:`klip_tpe.klip.highpass` raises an even width by one and leaves 1 or less unfiltered), and in ADI
every ``k_klip`` from 2 up gave one, since the basis holds only the other roll's two frames.  What must hold:

* a width of 1 or less goes to the least one in the range, an even width to the odd one above it,
* a ``k_klip`` past the references a configuration leaves goes to their number, on a grid to the first grid
  value at or above it, and not at all where a partition's number is not known,
* the reducers count those references, pyKLIP's by its own rule and the built-in engine's as an upper bound,
* the folded and unfolded configurations reduce to the same image,
* a new run folds, a run saved before does not, and neither does a run that mirrors the IDL predecessor.
"""
from __future__ import annotations

import numpy as np
import pytest

from klip_tpe import MawetPeakSNR, Objective, PositionSampler, Runner, RunConfig
from klip_tpe.feasibility import fold_highpass, fold_k_klip
from klip_tpe.reducer import Dataset, KLIPReducer, PartitionedReducer, ReductionRequest
from klip_tpe.space import Param, SearchSpace, kgrid

from conftest import build_synthetic_run


def _space(*params):
    sp = SearchSpace()
    for p in params:
        sp.add(p)
    return sp


def test_the_high_pass_widths_fold_onto_one_boxcar():
    sp = _space(Param("filter", 0, 25, "int"), Param("n_ang", 1, 8, "int"))
    got = {w: int(fold_highpass(np.array([float(w), 3.0]), sp)[0]) for w in range(26)}
    assert got[0] == got[1] == 0 and got[2] == got[3] == 3 and got[4] == got[5] == 5 and got[24] == 25
    assert all(v % 2 == 1 or v == 0 for v in got.values())
    assert fold_highpass(np.array([4.0, 4.0]), sp)[1] == 4.0, "only the filter"
    top = _space(Param("filter", 1, 24, "int"))
    assert fold_highpass(np.array([1.0]), top)[0] == 1.0 and fold_highpass(np.array([24.0]), top)[0] == 24.0


def test_k_klip_folds_onto_the_references_left():
    sp = _space(Param("k_klip", 1, 18, "int", grid=kgrid(18)),
                Param("mode", 0, 2, "categorical", choices=["ADI", "RDI", "ADI+RDI"]))
    pools = {"ADI": 2, "RDI": 9, "ADI+RDI": 11}

    def fn(pid, params, outrad):
        return pools[params["mode"]]
    for mode, want in (("ADI", 2), ("RDI", 9), ("ADI+RDI", 11)):
        m = ["ADI", "RDI", "ADI+RDI"].index(mode)
        assert fold_k_klip(np.array([18.0, m]), sp, fn, zone=(6, 45))[0] == want, mode
        assert fold_k_klip(np.array([1.0, m]), sp, fn, zone=(6, 45))[0] == 1.0
    assert fold_k_klip(np.array([18.0, 0]), sp, lambda *a: None)[0] == 18.0, "not known, not folded"
    wide = _space(Param("k_klip", 1, 60, "int", grid=kgrid(60)))
    assert 22 not in kgrid(60) and 25 in kgrid(60)
    assert fold_k_klip(np.array([60.0]), wide, lambda *a: 22, zone=(6, 45))[0] == 25.0, \
        "22 references stand at the grid's 25, which stands for all of them"
    assert fold_k_klip(np.array([20.0]), wide, lambda *a: 22, zone=(6, 45))[0] == 20.0


def _two_rolls(n_ref=9):
    rng = np.random.default_rng(3)
    cube = rng.normal(size=(4, 41, 41)).astype("f4")
    ref = rng.normal(size=(n_ref, 41, 41)).astype("f4") if n_ref else None
    return Dataset(cube, np.array([0.0, 0.0, 10.0, 10.0]), None, ref_cube=ref)


def test_the_reducers_count_the_references():
    pk = pytest.importorskip("klip_tpe.backends.pyklip")
    pytest.importorskip("pyklip")
    r = pk.PyKLIPReducer(_two_rolls(), pxscale=0.063, lam_m=4.4e-6, diam_m=6.5, fwhm_px=2.3, defaults={"mode": "ADI"})
    assert [r.reference_pool({"mode": m}, 45.0) for m in ("ADI", "RDI", "ADI+RDI")] == [2, 9, 11]
    assert r.reference_pool({"mode": "ADI", "bin": 2}, 45.0) == 1, "the rolls binned"
    adi = pk.PyKLIPReducer(_two_rolls(0), pxscale=0.063, lam_m=4.4e-6, diam_m=6.5, fwhm_px=2.3)
    assert adi.reference_pool({"mode": "RDI"}, 45.0) == 2, "no reference star: ADI, as the reduction falls back"
    k = KLIPReducer(_two_rolls(), pxscale=0.063, lam_m=4.4e-6, diam_m=6.5, fwhm_px=2.3)
    assert k.reference_pool({}, 45.0) == 4, "angsep 0: one basis holds every frame"
    assert k.reference_pool({"use_rdi": True, "rdi_mode": "rdi"}, 45.0) == 9
    assert k.reference_pool({"use_rdi": True, "rdi_mode": "ardi"}, 45.0) == 13
    pr = PartitionedReducer({"a": k, "b": r})
    assert pr.reference_pool("b", {"mode": "ADI"}, 45.0) == 2 and pr.reference_pool(None, {}, 45.0) is None
    assert pr.highpass_boxcar


def test_a_folded_configuration_reduces_as_its_original():
    """The high-pass and the clipped k give the same image to the bit."""
    k = KLIPReducer(_two_rolls(0), pxscale=0.063, lam_m=4.4e-6, diam_m=6.5, fwhm_px=2.3)
    base = dict(inrad=4.0, outrad=16.0, n_ang=1, angsep=0.0, bin=1)
    for a, b in (({"filter": 4, "k_klip": 3}, {"filter": 5, "k_klip": 3}),
                 ({"filter": 1, "k_klip": 3}, {"filter": 0, "k_klip": 3}),
                 ({"filter": 0, "k_klip": 18}, {"filter": 0, "k_klip": 4})):
        ia = k.reduce(ReductionRequest(params=dict(base, **a))).image
        ib = k.reduce(ReductionRequest(params=dict(base, **b))).image
        assert np.array_equal(ia, ib, equal_nan=True), (a, b)


def test_a_new_run_folds_and_one_saved_before_does_not(tmp_path):
    """And the synthetic reducers of the other tests, which have no such equivalences, fold nothing."""
    assert RunConfig().fold_equivalent is True
    assert RunConfig.from_dict({"ann_edges": [8, 30]}).fold_equivalent is False
    red = PartitionedReducer({"r": KLIPReducer(_two_rolls(0), pxscale=0.063, lam_m=4.4e-6, diam_m=6.5, fwhm_px=2.3)})
    space = _space(Param("filter", 0, 25, "int", default=4), Param("k_klip", 1, 18, "int", grid=kgrid(18), default=10))
    obj = Objective(MawetPeakSNR(pxscale=0.063, fwhm=2.3), clean_subtract=True)
    r = Runner(red, space, obj, PositionSampler(fwhm_as=2.3 * 0.063), RunConfig(ann_edges=[4, 16], n_iter=2, n_init=1),
               str(tmp_path / "run"), log=lambda s: None)
    x = space.default_vector()
    assert r._project(x.copy(), False).tolist() == [5.0, 4.0], "4 frames, angsep 0: one basis holds all four"
    r.cfg.fold_equivalent = False
    assert r._project(x.copy(), False).tolist() == [4.0, 10.0]
    sred, sspace, sobj, ssamp, scfg = build_synthetic_run(ann_edges=[8, 30], n_iter=4, n_init=2)
    s = Runner(sred, sspace, sobj, ssamp, scfg, str(tmp_path / "synthetic"), log=lambda s: None)
    xs = sspace.default_vector()
    xs[sspace.names.index(next(n for n in sspace.names if n.startswith("k_klip")))] = 30.0
    assert np.array_equal(s._project(xs.copy(), False), sspace.sanitize(xs)), "nothing to fold"


def test_pyklip_reduces_a_folded_k_klip_as_its_original():
    """pyKLIP clips ``numbasis`` to the references it keeps: in each mode the number counted is where the
    images stop changing, and one fewer still gives another image."""
    pk = pytest.importorskip("klip_tpe.backends.pyklip")
    pytest.importorskip("pyklip")
    r = pk.PyKLIPReducer(_two_rolls(), pxscale=0.063, lam_m=4.4e-6, diam_m=6.5, fwhm_px=2.3, defaults={"mode": "ADI"})
    base = dict(inrad=4.0, outrad=16.0, n_ang=1, angsep=0.0, bin=1, filter=0)

    def img(mode, k):
        return r.reduce(ReductionRequest(params=dict(base, mode=mode, k_klip=k))).image
    for mode in ("ADI", "RDI", "ADI+RDI"):
        pool = r.reference_pool({"mode": mode}, 16.0)
        assert np.array_equal(img(mode, pool), img(mode, 18), equal_nan=True), mode
        assert not np.array_equal(img(mode, pool - 1), img(mode, pool), equal_nan=True), mode
