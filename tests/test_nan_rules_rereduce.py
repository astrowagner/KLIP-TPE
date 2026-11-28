"""rereduce, elect and rescore take the NaN rules of a user's note of 2026-11-27 for their reductions.

A run made before 2026-11-28 keeps one weight per partition, the zero-filled fit, the variance over every
frame and one noise per radius on a resume and a reread.  ``--partition-combine``, ``--klip-nan-fit``,
``--nw-var``, ``--snr-noise`` and ``--snr-min-coverage`` give a command that only reads the run the new
ones, as ``--stitch-blend`` gives it another seam rule.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np

from klip_tpe import CalibrationConfig, MawetPeakSNR, Objective, Param, PositionSampler, RunConfig, SearchSpace
from klip_tpe import cli
from klip_tpe.injection import GaussianPSF
from klip_tpe.reducer import Dataset, KLIPReducer
from klip_tpe.runner import Runner
from klip_tpe.synthetic import synthetic_klip_dataset

PX = 0.05
LAM = 3.89 * PX / 206265 * 8.2
QUIET = (lambda s: None)
OLD = dict(partition_combine="scalar", klip_nan_fit="zero", nw_var="all", snr_noise=False)


def _moving() -> Dataset:
    ds = synthetic_klip_dataset(nframes=24, size=64, pa_span=90, seed=4)
    cube = np.array(ds.cube, np.float32)
    for t in range(cube.shape[0]):
        cube[t, :, :14 + (t % 5)] = np.nan
    return Dataset(cube, ds.angles, ds.tags, texp=ds.texp, name="moving", meta=dict(ds.meta or {}))


def _parts():
    return (KLIPReducer(_moving(), PX, LAM, 8.2, injection_model=GaussianPSF(4.0, star_flux=1e4), outrad_cap=30),
            SearchSpace([Param("k_klip", 1, 8, "int", default=4)]),
            Objective(MawetPeakSNR(pxscale=PX, fwhm=4.0), clean_subtract=True), PositionSampler(fwhm_as=4.0 * PX))


def test_a_run_made_before_reduces_as_it_did_unless_the_command_says_otherwise(tmp_path):
    red, space, obj, samp = _parts()
    cfg = RunConfig(ann_edges=[6, 16, 28], n_iter=2, n_init=2, seed=1, fm_curve=False, write_setup_files=False,
                    calibration=CalibrationConfig(forced=[1e-3, 1e-3]), **OLD)
    Runner(red, space, obj, samp, cfg, str(tmp_path / "run"), log=QUIET).run()
    # read again as it was made: its own rules
    red2, _, obj2, samp2 = _parts()
    r = Runner.resume(str(tmp_path / "run"), red2, obj2, samp2, log=QUIET, same_frames=False)
    assert (r.cfg.klip_nan_fit, r.cfg.nw_var, r.cfg.snr_noise) == ("zero", "all", False)
    assert red2.defaults["klip_nan_fit"] == "zero" and red2.defaults["nw_var"] == "all"
    cli._nan_rules_for_run(SimpleNamespace(), r)
    assert r.cfg.klip_nan_fit == "zero", "nothing given: the run's own"
    # the command's rules
    a = SimpleNamespace(klip_nan_fit="masked", nw_var="data", snr_noise="on", snr_min_coverage=0.1,
                        partition_combine="coverage")
    cli._nan_rules_for_run(a, r)
    assert (r.cfg.klip_nan_fit, r.cfg.nw_var, r.cfg.snr_noise, r.cfg.snr_min_coverage, r.cfg.partition_combine) == \
        ("masked", "data", True, 0.1, "coverage")
    assert red2.defaults["klip_nan_fit"] == "masked" and red2.defaults["nw_var"] == "data"
    out = str(tmp_path / "re")
    r.rereduce(out, verify=False)
    assert os.path.exists(os.path.join(out, "klip_stitched_noise.fits"))
    assert not os.path.exists(os.path.join(str(tmp_path / "run"), "klip_stitched_noise.fits")), "the run is only read"
