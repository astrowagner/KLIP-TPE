"""A short last bin folded into the bin before it (``RunConfig.bin_tail``, a user's note of 2026-12-14).

The binning closes a bin at ``bin`` frames or at the angle limit, so the frames left at the end make a last
bin of fewer frames.  On NOMIC's Procyon_4 frames a last bin of 4 frames beside 24 of 16 nearly doubled the
large-scale structure of an annulus' image.  What must hold:

* Under "fold" a last bin of fewer than half ``bin`` frames joins the bin before it, where their span of
  parallactic angle stays within the limit, else the two bins' frames make two of even size, where each
  stays within it.  A tail of half a bin or more, and one the limit keeps apart, as across a gap, stay
  bins of their own.  "keep" is the binning as it was.
* The reducer takes the rule from each request, else from its defaults, which keep the short bin, and
  counts its references under it.  The guard that counts references follows it too.
* A new run folds, a run saved before 2026-12-15 keeps the short bin, every request carries the run's rule,
  and the command line sets it for a new run and for the commands that read a finished run.
* On frames whose large-scale background changes from frame to frame, the folded image lies closer to the
  image without the leftover frames than the short bin's does.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from klip_tpe import cli
from klip_tpe.feasibility import ReferenceCountGuard, compose
from klip_tpe.feasibility import set_bin_tail as guards_bin_tail
from klip_tpe.klip import bin_angles, bin_frames, bin_groups
from klip_tpe.reducer import Dataset, KLIPReducer, ReductionRequest, set_bin_tail
from klip_tpe.runner import RunConfig
from klip_tpe.synthetic import synthetic_klip_dataset

PX, LAM, D = 0.0107, 3.8e-6, 8.2


def test_a_short_last_bin_folds_into_the_one_before():
    ang = np.linspace(-30.0, 30.0, 388)
    keep, fold = bin_groups(ang, 16, 90.0), bin_groups(ang, 16, 90.0, "fold")
    assert list(np.bincount(keep)[-3:]) == [16, 16, 4] and keep.max() + 1 == 25
    assert list(np.bincount(fold)[-2:]) == [16, 20] and fold.max() + 1 == 24
    assert np.all(np.diff(fold) >= 0), "the bins stay consecutive"
    ba = bin_angles(ang, 16, 90.0, "fold")
    assert ba.size == 24 and ba[-1] == pytest.approx(ang[-20:].mean())
    cube = np.random.default_rng(0).standard_normal((388, 8, 8)).astype(np.float32)
    bc, _, grp, _ = bin_frames(cube, ang, 16, 90.0, return_groups=True, tail="fold")
    assert bc.shape[0] == 24 and np.allclose(bc[-1], cube[-20:].mean(axis=0), atol=1e-6)
    assert np.array_equal(grp, fold)


def test_a_tail_of_half_a_bin_stays_and_the_angle_limit_shares_or_keeps_the_frames():
    ang = np.linspace(-30.0, 30.0, 392)                        # 24 bins of 16 and one of 8, half a bin
    assert list(np.bincount(bin_groups(ang, 16, 90.0, "fold"))[-2:]) == [16, 8]
    # 16 frames span 2.0 deg and 20 would span 2.5: the last two bins' frames make two of 10
    ang = np.linspace(0.0, 51.0, 388)
    grp = bin_groups(ang, 16, 2.2, "fold")
    assert list(np.bincount(grp)[-3:]) == [16, 10, 10] and grp.max() + 1 == 25
    assert all(np.ptp(ang[grp == b]) <= 2.2 for b in range(25)), "every bin keeps within the limit"
    # across a gap in the sequence neither fits: the short bin stays
    gap = np.concatenate([np.linspace(0.0, 50.5, 384), 56.0 + 0.13 * np.arange(4)])
    assert list(np.bincount(bin_groups(gap, 16, 2.2, "fold"))[-2:]) == [16, 4]
    assert np.array_equal(bin_groups(ang, 1, 2.2, "fold"), np.arange(388)), "no binning, nothing to fold"
    with pytest.raises(ValueError, match="bin_tail"):
        bin_groups(ang, 16, 2.2, "drop")


def _cube(n: int = 388, seed: int = 1, background: float = 0.0) -> Dataset:
    """A synthetic sequence, with a large-scale background that changes from frame to frame."""
    ds = synthetic_klip_dataset(nframes=n, size=80, pa_span=60.0, seed=seed, speckle_amp=50.0, noise=3.0)
    cube = ds.cube.astype(float)
    if background:
        rng = np.random.default_rng(100 + seed)
        for i in range(n):
            cube[i] += background * gaussian_filter(rng.standard_normal(cube.shape[1:]), 8.0)
    return Dataset(cube.astype(np.float32), ds.angles, ds.tags, texp=ds.texp, name=f"tail{seed}")


def _params(**kw):
    p = {"k_klip": 12, "bin": 16, "filter": 0, "n_ang": 1, "inrad": 6.0, "outrad": 30.0, "angsep": 0.0,
         "anglemax": 360.0}
    p.update(kw)
    return p


def test_the_reducer_takes_the_rule_from_the_request_and_its_defaults():
    red = KLIPReducer(_cube(), PX, LAM, D, outrad_cap=40)
    assert red.defaults["bin_tail"] == "keep", "a reducer used alone keeps the short bin"
    n = lambda **kw: red.reduce(ReductionRequest(_params(**kw), None, tag="t")).meta["n_binned"]
    assert n() == 25 and n(bin_tail="fold") == 24
    assert red.reference_pool(_params(), 30.0) == 25
    assert set_bin_tail(red, "fold") == [None]
    assert n() == 24 and red.reference_pool(_params(), 30.0) == 24
    with pytest.raises(ValueError, match="bin_tail"):
        set_bin_tail(red, "drop")


def test_the_card_folds_as_the_cpu_does():
    from klip_tpe.gpu_reducer import GPUKLIPReducer
    red = KLIPReducer(_cube(), PX, LAM, D, outrad_cap=40)
    g = GPUKLIPReducer.from_cpu(red)
    g.backend_name = "numpy"
    for tail in ("keep", "fold"):
        cpu = red.reduce(ReductionRequest(_params(bin_tail=tail), None, tag="t"))
        card = g.reduce(ReductionRequest(_params(bin_tail=tail), None, tag="t"))
        assert card.meta.get("device") == "gpu" and card.meta["n_binned"] == cpu.meta["n_binned"]
        assert np.nanmax(np.abs(card.image - cpu.image)) < 1e-4 * np.nanstd(cpu.image)
    assert card.meta["n_binned"] == 24


def test_the_synthetic_reducer_draws_as_before_whatever_the_rule():
    """Its images do not depend on the binning's rule, so the rule stays out of its seed, and a synthetic
    run draws what it drew before requests carried it."""
    from klip_tpe.metrics import Source
    from klip_tpe.synthetic import SyntheticReducer
    red = SyntheticReducer(k_opt=6, seed=3)
    p = {"k_klip": 6, "bin": 12, "inrad": 8.0, "outrad": 30.0}
    src = [Source(0.4, 30.0, 2e-3)]
    a = red.reduce(ReductionRequest(p, src, tag="t"))
    b = red.reduce(ReductionRequest(dict(p, bin_tail="fold"), src, tag="t"))
    assert np.array_equal(a.image, b.image, equal_nan=True)


def test_the_guard_counts_the_references_under_the_rule():
    ang = np.linspace(-30.0, 30.0, 388)
    g = ReferenceCountGuard(lambda pid: ang)
    p = {"bin": 16, "k_klip": 5}
    assert g.binned_angles(None, p, 30.0).size == 25
    assert guards_bin_tail(compose(g, None), "fold") == 1 and g.bin_tail == "fold"
    assert g.binned_angles(None, p, 30.0).size == 24
    assert g.binned_angles(None, dict(p, bin_tail="keep"), 30.0).size == 25, "a request's own rule first"


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_folded_tail_stays_closer_to_the_image_without_those_frames(seed):
    """The NOMIC note's test: 388 frames in bins of 16, a background that changes from frame to frame, the
    noise-weighted combination.  The image with the 4 frames folded differs from the image of the first 384
    alone by less than the image with them a bin of their own."""
    full = _cube(seed=seed, background=40.0)
    cut = Dataset(full.cube[:384], full.angles[:384], {k: v[:384] for k, v in full.tags.items()}, texp=full.texp,
                  name="cut")

    def image(ds, tail):
        red = KLIPReducer(ds, PX, LAM, D, outrad_cap=40)
        return red.reduce(ReductionRequest(_params(bin_tail=tail, comb_type="nwadi"), None, tag="t")).image
    yy, xx = np.mgrid[0:80, 0:80]
    zone = (np.hypot(xx - 39.5, yy - 39.5) > 10) & (np.hypot(xx - 39.5, yy - 39.5) < 28)
    base = image(cut, "keep")
    off_keep = float(np.nanstd((image(full, "keep") - base)[zone]))
    off_fold = float(np.nanstd((image(full, "fold") - base)[zone]))
    assert off_fold < off_keep, (off_fold, off_keep)


def test_a_new_run_folds_and_a_run_saved_before_keeps_the_short_bin():
    assert RunConfig(ann_edges=[8, 30], n_iter=[4]).bin_tail == "fold"
    d = RunConfig(ann_edges=[8, 30], n_iter=[4]).to_dict()
    d.pop("bin_tail")
    assert RunConfig.from_dict(d).bin_tail == "keep"


def test_every_request_carries_the_runs_rule(tmp_path):
    """Workers forked before the runner was built keep the reducers' old defaults, so the rule goes with the
    request, and the runner installs it on the reducer and on the guard that counts references."""
    from conftest import build_synthetic_run
    from klip_tpe import CalibrationConfig, Runner, ValidationConfig
    for tail in ("fold", "keep"):
        red, space, obj, samp, cfg = build_synthetic_run(ann_edges=[8, 20], n_iter=[4], n_init=2, param_verify=False,
                                                         calibration=CalibrationConfig(recal_budget=0),
                                                         validation=ValidationConfig(n_top=1, n_valid=1),
                                                         bin_tail=tail)
        r = Runner(red, space, obj, samp, cfg, str(tmp_path / tail), log=lambda s: None)
        seen = []

        def spy(cfg2, *a, _orig=r.reducer.reduce_config, _seen=seen, **kw):
            _seen.append((cfg2.params.get("bin_tail"), {d.get("bin_tail") for d in cfg2.per_partition.values()}))
            return _orig(cfg2, *a, **kw)
        r.reducer.reduce_config = spy
        r._reduce(space.decode(space.default_vector()), None, tag="t")
        assert seen and seen[0][0] == tail and seen[0][1] <= {tail}


def test_the_runner_installs_the_rule_on_the_reducer_and_the_guards():
    from types import SimpleNamespace

    from klip_tpe.runner import Runner
    red = KLIPReducer(_cube(), PX, LAM, D, outrad_cap=40)
    g = ReferenceCountGuard(lambda pid: np.linspace(-30.0, 30.0, 388))
    stub = SimpleNamespace(cfg=RunConfig(ann_edges=[8, 30], n_iter=[4]), reducer=red,
                           space=SimpleNamespace(project=compose(g, None)))
    Runner._install_bin_tail(stub)
    assert red.defaults["bin_tail"] == "fold" and g.bin_tail == "fold"
    assert red.reference_pool(_params(), 30.0) == 24
    stub.cfg.bin_tail = "keep"
    Runner._install_bin_tail(stub)
    assert red.defaults["bin_tail"] == "keep" and g.bin_tail == "keep"


def test_the_final_grids_readings_tell_the_rule_apart():
    """``elect`` keeps the final grid's readings in its directory and takes them up again, so readings made
    under the short bin are not taken for a stage that folds it.  A run saved before keeps its fingerprint."""
    from types import SimpleNamespace

    from klip_tpe.final_grid import FinalGrid

    def fingerprint(tail):
        cfg = RunConfig(ann_edges=[8, 30], n_iter=[4], bin_tail=tail)
        sc = SimpleNamespace(zones=[(8.0, 30.0)], tiles=[(8.0, 30.0)], itiles=[(0.0, 30.0)], pads=[(0.0, 0.0)],
                             known=[], mosaic_on=False)
        stub = SimpleNamespace(r=SimpleNamespace(cfg=cfg, reducer=SimpleNamespace(data_edits=None),
                                                 flatten_products=False),
                               _rules={}, sc=sc, fwhm=4.0, px=0.01, _exr=4.0, _side="given",
                               fc=SimpleNamespace(n_pa=3, sep_step_fwhm=1.0), floor=4.0, read_px=4.0,
                               fixed_weights=None)
        return FinalGrid.fingerprint(stub)
    keep, fold = fingerprint("keep"), fingerprint("fold")
    assert "bin_tail" not in keep and fold["bin_tail"] == "fold"
    assert {k: v for k, v in fold.items() if k != "bin_tail"} == keep


def test_the_command_line_sets_the_rule():
    p = cli._build_parser()
    near = ["near", "--root", "data"]
    assert "bin_tail" not in cli._protocol_config(p.parse_args(near))
    assert cli._protocol_config(p.parse_args(near + ["--bin-tail", "keep"]))["bin_tail"] == "keep"
    a = p.parse_args(["rereduce", "--root", "data", "--run-dir", "x", "--bin-tail", "fold"])
    assert a.bin_tail == "fold"

    class _R:
        def __init__(self):
            self.cfg = RunConfig(ann_edges=[8, 30], n_iter=[4], bin_tail="keep")
            self.installed = []

        def _install_partition_combine(self):
            pass

        def _install_nan_fit(self):
            pass

        def _install_bin_tail(self):
            self.installed.append(self.cfg.bin_tail)
    r = _R()
    cli._nan_rules_for_run(a, r)
    assert r.cfg.bin_tail == "fold" and r.installed == ["fold"]
