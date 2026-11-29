"""New runs despike sparing a core, and a run keeps the rule it was made with.

From a user's note of 2026-11-28 (FLIP's rerun of tutorial 03's searches).  At NIRCam's 2.3 px per
FWHM the IDL predecessor's despike replaced part of HIP 65426 b's core, and the rule that spares a pixel
whose neighbors stand out with it (``declip_isolated``) came within 2.0 in S/N of no despike on all 27
images scored.  What must hold:

* the instruments' builders spare a core by default, and record it, except without a despike,
* the command line takes ``--declip-isolated`` and ``--no-declip-isolated``, a new run spares a core,
  and compare, replay and ``--from-idl-setup`` despike as the IDL predecessor does,
* a command on a run takes the run's own rule, and one that goes on with its search refuses another,
* a resumed or reproduced run keeps its own rule, whatever its objective was built with,
* the metric's own default, and so a record without the key, stay the IDL predecessor's rule.
"""
from __future__ import annotations

import json
import os

import pytest

from klip_tpe import CalibrationConfig, Runner, ValidationConfig, cli
from klip_tpe.instruments import generic, near, nomic
from klip_tpe.metrics import MawetPeakSNR, Objective

from conftest import build_synthetic_run


def _red():
    red, *_ = build_synthetic_run(ann_edges=[8, 30], n_iter=4, n_init=2)
    return red


def test_the_builders_spare_a_core_by_default():
    """And record it, so the run's record says which rule it scored with."""
    red = _red()
    for build in (generic.default_config, near.default_config, nomic.default_config):
        obj, _ = build(red)
        assert obj.metric.declip_isolated is True, build
        assert obj.describe()["metric"]["declip_isolated"] is True
        obj, _ = build(red, declip_isolated=False)
        assert obj.metric.declip_isolated is False and "declip_isolated" not in obj.describe()["metric"]
    obj, _ = generic.default_config(red, declip_nsig=None)
    assert obj.metric.declip_isolated is False, "no despike, nothing to spare"
    obj, _ = generic.default_config(red, metric="fmmf")
    assert obj.metric.declip_isolated is True
    assert MawetPeakSNR(pxscale=0.01, fwhm=4.0).declip_isolated is False, "a record without the key means this"


def _setup(d, isolated):
    os.makedirs(d, exist_ok=True)
    metric = {"name": "mawet_peak", **({"declip_isolated": True} if isolated else {})}
    with open(os.path.join(d, "run_setup.json"), "w") as f:
        json.dump({"objective": {"metric": metric}}, f)
    return d


def _settled(argv):
    a = cli._build_parser().parse_args(argv)
    cli._despike_for_run(a)
    return a.declip_isolated


def test_the_command_line_settles_the_rule(tmp_path):
    new = str(tmp_path / "new")
    assert _settled(["near", "--run-dir", new]) is True
    assert _settled(["near", "--run-dir", new, "--no-declip-isolated"]) is False
    assert _settled(["near", "--run-dir", new, "--from-idl-setup", "x"]) is False
    assert _settled(["near", "--run-dir", new, "--from-idl-setup", "x", "--declip-isolated"]) is True
    assert _settled(["compare", "--idl-run", "x", "--out", new]) is False
    assert _settled(["replay", "--idl-log", "x", "--run-dir", new]) is False
    with pytest.raises(SystemExit):
        cli._build_parser().parse_args(["near", "--declip-isolated", "--no-declip-isolated"])


def test_a_command_on_a_run_takes_its_rule(tmp_path):
    """An old run's record lacks the key, so it keeps the IDL predecessor's rule."""
    old = _setup(str(tmp_path / "old"), False)
    new = _setup(str(tmp_path / "new"), True)
    assert _settled(["resume", "--run-dir", old]) is False
    assert _settled(["resume", "--run-dir", new]) is True
    assert _settled(["resume", "--run-dir", old, "--no-declip-isolated"]) is False
    for argv in (["resume", "--run-dir", old, "--declip-isolated"],
                 ["extend", "--run-dir", new, "--n-iter", "9", "--no-declip-isolated"],
                 ["reproduce", "--run-dir", old, "--declip-isolated"]):
        with pytest.raises(SystemExit, match="goes on with that rule"):
            _settled(argv)
    assert _settled(["rereduce", "--run-dir", old]) is False
    assert _settled(["rereduce", "--run-dir", old, "--declip-isolated"]) is True, "a command that only reads the run"
    # a run command on a directory: the record counts only with a checkpoint beside it
    assert _settled(["near", "--run-dir", old]) is True
    with open(os.path.join(old, "checkpoint.json"), "w") as f:
        f.write("{}")
    assert _settled(["near", "--run-dir", old]) is False
    with pytest.raises(SystemExit, match="goes on with that rule"):
        _settled(["near", "--run-dir", old, "--declip-isolated"])


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """A finished run made with the IDL predecessor's despike, as every run before 2026-11-29."""
    d = str(tmp_path_factory.mktemp("despike") / "run")
    red, space, obj, samp, cfg = build_synthetic_run(ann_edges=[8, 30], n_iter=4, n_init=2,
                                                     validation=ValidationConfig(n_top=1, n_valid=1),
                                                     calibration=CalibrationConfig(recal_budget=0, n_remeasure=1))
    assert obj.metric.declip_isolated is False
    Runner(red, space, obj, samp, cfg, d, log=lambda s: None).run()
    return d, red, samp


def test_a_resumed_run_keeps_its_rule(made):
    d, red, samp = made
    obj = Objective(MawetPeakSNR(pxscale=red.pxscale, fwhm=red.fwhm, declip_isolated=True), clean_subtract=True)
    logs = []
    Runner.resume(d, red, obj, samp, log=logs.append)
    assert obj.metric.declip_isolated is False
    assert [s for s in logs if "follows the IDL predecessor" in s], logs
    obj2 = Objective(MawetPeakSNR(pxscale=red.pxscale, fwhm=red.fwhm), clean_subtract=True)
    logs = []
    Runner.resume(d, red, obj2, samp, log=logs.append)
    assert obj2.metric.declip_isolated is False and not [s for s in logs if "the despike" in s], logs


def test_a_reproduction_takes_the_runs_rule(made, tmp_path):
    d, red, samp = made
    obj = Objective(MawetPeakSNR(pxscale=red.pxscale, fwhm=red.fwhm, declip_isolated=True), clean_subtract=True)
    Runner.reproduce(d, str(tmp_path / "again"), red, obj, samp, log=lambda s: None)
    assert obj.metric.declip_isolated is False
