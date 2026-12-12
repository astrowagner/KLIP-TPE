"""A run reproduced from its records (``klip-tpe reproduce``, ``Runner.reproduce``, :mod:`klip_tpe.reproduce`).

From a user's note of 2026-11-28.  Under ``--batch auto`` the trials in flight move with the machine's timing,
and with them the trajectory, so the seed alone no longer gives the run.  The user asked for a way to
reproduce a run from its log files instead.  What must hold, on synthetic runs:

* the reproduction's trials are the run's, configuration, draws and score, its re-calibrations where the run made
  them, and its winners, so its records match the run's,
* that holds for a run whose trials in flight moved, reproduced at a fixed number,
* a run made before ``rng_states.jsonl`` reproduces its validation from the first candidate's pickle,
* an interrupted run is reproduced as far as its records go, and the report says so,
* the records are read as a resume reads them: a history starts at index 0, the first record of an index
  counts, and a gap is an error.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from klip_tpe import CalibrationConfig, ValidationConfig
from klip_tpe import runner as R
from klip_tpe.reducer import PartitionedReducer
from klip_tpe.reproduce import RNG_STATES, RecordsEnd, RecordedRun, _segments, record_draws
from klip_tpe.runner import RunCallback, Runner

from conftest import build_synthetic_run

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="the reducer's workers are forked")


def _rec(ia, i, phase="tpe", **meta):
    return {"annulus": ia, "index": i, "phase": phase, "x": [float(i)], "sources": [[0.5, 10.0 * i, 1e-3]],
            "score": float(i), "contrast": 1e-3, "meta": meta}


def test_the_records_are_read_as_a_resume_reads_them():
    recs = [_rec(0, 0, "seed"), _rec(0, 1), _rec(0, 2), _rec(0, 1), _rec(0, 2), _rec(0, 3),
            _rec(0, 0, "seed"), _rec(0, 1)]
    recs[3]["score"] = 99.0                          # a resume logged trial 2 again: the first counts
    segs = _segments(recs)
    assert [[r["index"] for r in s] for s in segs] == [[0, 1, 2, 3], [0, 1]]
    assert segs[0][1]["score"] == 1.0
    with pytest.raises(ValueError, match="misses evaluation"):
        _segments([_rec(0, 0, "seed"), _rec(0, 2)])
    assert record_draws(_rec(0, 1)) == [[(0.5, 10.0)]]
    two = _rec(0, 1, draw_sources=[[[0.4, 1.0, 1e-3]], [[0.6, 2.0, 1e-3]]])
    assert record_draws(two) == [[(0.4, 1.0)], [(0.6, 2.0)]]


def test_the_plan_hands_out_each_history_in_order(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    recs = [_rec(0, 0, "seed"), _rec(0, 1, card_shares=[40.0]), _rec(0, 2), _rec(0, 0, "seed"), _rec(0, 1),
            _rec(0, 2), _rec(0, 3)]
    recs[3]["contrast"] = 2e-3
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs) + '{"half a li')
    plan = RecordedRun(str(d))
    draws = plan.start(0)
    assert len(draws) == 7, "every draw of the annulus, seeds included"
    got = plan.take(5)
    assert [p.index for p in got] == [1, 2] and got[0].card_shares == [40.0] and got[1].card_shares is None
    assert plan.shares_for_tag("a1_e2") == [40.0] and plan.shares_for_tag("a1_seed") is None
    assert plan.reset_after(1) is None and plan.reset_after(2) == 2e-3
    assert not plan.search_done()
    plan.next_history()
    assert [p.index for p in plan.take(5)] == [1, 2, 3] and plan.reset_after(3) is None and plan.search_done()
    with pytest.raises(RecordsEnd):
        plan.calibration(1, 5)


def test_a_reproduction_sends_each_trial_where_its_record_says(tmp_path):
    """A run whose placement changed partway, as a resume can make it, is reproduced with each trial where its
    record says it went, not at the run's last placement (a note from the GitHub agent, 2026-11-30).  A whole
    trial records its card, -1 for the CPU workers, and a record without one is a split trial."""
    d = tmp_path / "run"
    d.mkdir()
    recs = [_rec(0, 0, "seed", card_shares=[50.0], trial_card=0), _rec(0, 1, card_shares=[50.0], trial_card=-1),
            _rec(0, 2, card_shares=[24.0]), _rec(0, 3, card_shares=[24.0], trial_card=0)]
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    plan = RecordedRun(str(d))
    plan.start(0)
    assert plan.placement_for_tag("a1_seed") == ("whole", 0) and plan.placement_for_tag("a1_e2") == ("whole", -1)
    assert plan.placement_for_tag("a1_e3") == ("split", None) and plan.placement_for_tag("a1_e4") == ("whole", 0)
    assert plan.placement_for_tag("a1_e9") is None and plan.placement_for_tag("a1_reseed") is None
    red, space, obj, samp, cfg = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    pr.card_share = 50.0
    r = Runner(pr, space, obj, samp, cfg, str(tmp_path / "out"), log=lambda s: None)
    r._repro, r._repro_place = plan, "whole"
    assert r._card_trial_where("a1_e2", [50.0]) == -1 and r._card_trial_where("a1_e4", [24.0]) == 0
    assert r._card_trial_where("a1_e3", [24.0]) is None, "split, though the run ended whole"
    r._repro_place = "split"
    assert r._card_trial_where("a1_seed", [50.0]) == 0, "whole, though the run ended split"
    assert r._card_trial_where("a1_e9", [50.0]) is None, "a tag of no trial takes the run's last placement"


# ------------------------------------------------------------------ whole runs

def _objs(**over):
    red, space, obj, samp, cfg = build_synthetic_run(**over)
    return PartitionedReducer(red.reducers, max_workers=4, pool="threads"), space, obj, samp, cfg


def _records(d):
    return [json.loads(ln) for ln in open(os.path.join(d, "results.jsonl")) if ln.strip()]


def _key(r):
    return (r["annulus"], r["index"], r["phase"], tuple(np.round(r["x"], 12)),
            tuple(tuple(np.round(s, 12)) for s in r["sources"]), r["score"], r["contrast"])


def _winners(d):
    out = []
    for name in sorted(os.listdir(d)):
        p = os.path.join(d, name, "winner.json")
        if name.startswith("annulus") and os.path.exists(p):
            w = json.load(open(p))
            out.append((w["winner_index"], w["winner_score"], w["validated"], w["contrast"]))
    return out


def _source(tmp_path, name="src", stop_at=None, **over):
    kw = dict(ann_edges=[8, 30, 45], n_iter=[14, 12], n_init=4, batch=3, n_remeasure=2,
              validation=ValidationConfig(n_top=2, n_valid=2), calibration=CalibrationConfig(recal_budget=0))
    kw.update(over)
    red, space, obj, samp, cfg = _objs(**kw)
    d = str(tmp_path / name)

    class Stop(RunCallback):
        def on_eval(self, runner, rec, inj, clean, is_best):
            if stop_at is not None and (runner.ia, rec.index) == stop_at:
                raise KeyboardInterrupt
    r = Runner(red, space, obj, samp, cfg, d, log=lambda s: None, callbacks=[Stop()])
    try:
        if stop_at is None:
            r.run()
        else:
            with pytest.raises(KeyboardInterrupt):
                r.run()
    finally:
        red.close()
    return d


def _reproduce(src, out, logs=None, **kw):
    red, space, obj, samp, _ = _objs()
    r = Runner.reproduce(src, out, red, obj, samp, log=(logs.append if logs is not None else lambda s: None), **kw)
    try:
        r.run()
    finally:
        red.close()
    return r


@pytest.fixture(scope="module")
def auto_run(tmp_path_factory):
    """A run whose trials in flight moved: a scripted controller, 3 -> 5 -> 7 -> 4 ..."""
    mp = pytest.MonkeyPatch()

    def scripted(b, lo, hi, wait, dry=None, cards=None):
        new = min(hi, b + 2) if b < 7 else max(lo, b - 3)
        return new, "more" if new > b else "fewer"
    mp.setattr(R, "batch_step", scripted)
    try:
        return _source(tmp_path_factory.mktemp("reproduce"), batch_auto=True, batch_min=2, batch_max=8,
                       batch_adapt_every=3)
    finally:
        mp.undo()


@pytest.mark.slow
def test_a_run_whose_trials_in_flight_moved_reproduces_as_recorded(auto_run, tmp_path):
    assert os.path.exists(os.path.join(auto_run, "batch.jsonl")), "the source's trials in flight moved"
    states = [json.loads(ln) for ln in open(os.path.join(auto_run, RNG_STATES))]
    assert [(e["annulus"], e["stage"]) for e in states] == [(1, "validation"), (2, "validation")]
    logs = []
    out = str(tmp_path / "rep")
    r = _reproduce(auto_run, out, logs)
    assert [_key(x) for x in _records(out)] == [_key(x) for x in _records(auto_run)]
    assert _winners(out) == _winners(auto_run) and len(_winners(out)) == 2
    rep = json.load(open(os.path.join(out, "reproduce_report.json")))
    assert rep["same"] and [a["n"] for a in rep["annuli"]] == [14, 12]
    assert all(a["exact"] == a["n"] and a["winner"]["same"] for a in rep["annuli"])
    assert any(ln == "reproduce: the run reproduced as recorded" for ln in logs), logs[-6:]
    assert any("reproduce: annulus 1: winner eval" in ln and ln.endswith("as recorded") for ln in logs)
    assert not os.path.exists(os.path.join(out, "batch.jsonl")), "the reproduction keeps its number fixed"
    assert r.cfg.batch_auto is False
    fin_a = json.load(open(os.path.join(auto_run, "final_results.json")))
    fin_b = json.load(open(os.path.join(out, "final_results.json")))
    assert [a["winner_score"] for a in fin_b["annuli"]] == [a["winner_score"] for a in fin_a["annuli"]]


@pytest.mark.slow
def test_a_run_made_before_the_rng_states_reproduces_its_validation_from_the_pickle(auto_run, tmp_path):
    src = str(tmp_path / "old")
    import shutil
    shutil.copytree(auto_run, src)
    os.remove(os.path.join(src, RNG_STATES))
    out = str(tmp_path / "rep")
    _reproduce(src, out)
    assert [_key(x) for x in _records(out)] == [_key(x) for x in _records(src)]
    assert _winners(out) == _winners(src)


@pytest.mark.slow
def test_a_recalibration_is_reproduced_where_the_run_made_it(tmp_path, monkeypatch):
    """The run restarted annulus 1 at trial 6 with twice the contrast.  The reproduction restarts there
    too, whatever its own scores would decide, and its two histories are the run's."""
    real = Runner._recal_check

    def once(self, ia, i):
        if ia == 0 and i == 5 and self._recal_done == 0 and getattr(self, "_repro", None) is None:
            return ("reset", 1.0, None, self.contrast * 2.0)
        return real(self, ia, i)
    monkeypatch.setattr(Runner, "_recal_check", once)
    src = _source(tmp_path, n_iter=[12, 10])
    recs = _records(src)
    starts = [k for k, x in enumerate(recs) if x["annulus"] == 0 and x["index"] == 0]
    assert len(starts) == 2, "the source restarted annulus 1"
    monkeypatch.setattr(Runner, "_recal_check", real)
    out = str(tmp_path / "rep")
    logs = []
    _reproduce(src, out, logs)
    assert [_key(x) for x in _records(out)] == [_key(x) for x in recs]
    assert _winners(out) == _winners(src)
    assert any("re-cal:" in ln and "restarting annulus" in ln for ln in logs)


@pytest.mark.slow
def test_an_interrupted_run_is_reproduced_as_far_as_its_records_go(tmp_path):
    src = _source(tmp_path, stop_at=(1, 6))
    out = str(tmp_path / "rep")
    logs = []
    _reproduce(src, out, logs)
    a, b = _records(src), _records(out)
    assert [_key(x) for x in b] == [_key(x) for x in a]
    assert len(_winners(out)) == 1 and not os.path.exists(os.path.join(out, "final_results.json"))
    rep = json.load(open(os.path.join(out, "reproduce_report.json")))
    assert rep["same"] and not rep["complete"] and [a_["n"] for a_ in rep["annuli"]] == [14, len(b) - 14]
    assert any("the run's records end in annulus 2's search" in ln for ln in logs), logs[-5:]
    red, space, obj, samp, _ = _objs()
    with pytest.raises(ValueError, match="holds a run"):
        Runner.reproduce(src, out, red, obj, samp)
    assert json.load(open(os.path.join(out, "checkpoint.json")))["reproduce_of"] == src
    with pytest.raises(RuntimeError, match="holds a reproduction of"):
        Runner.resume(out, red, obj, samp, log=lambda s: None).run()


@pytest.mark.slow
def test_without_the_generators_state_the_validation_draws_anew(auto_run, tmp_path):
    """The control: with neither ``rng_states.jsonl`` nor the candidates' pickles, the search is the run's
    and the validation draws other positions, which the log says."""
    import glob
    import shutil
    src = str(tmp_path / "bare")
    shutil.copytree(auto_run, src)
    os.remove(os.path.join(src, RNG_STATES))
    for p in glob.glob(os.path.join(src, "annulus*", "val_cand*.pkl")):
        os.remove(p)
    out = str(tmp_path / "rep")
    logs = []
    _reproduce(src, out, logs)
    assert [_key(x) for x in _records(out)][:14] == [_key(x) for x in _records(src)][:14]
    assert any("kept no generator state for annulus 1's validation" in ln for ln in logs), logs
    assert [w[1] for w in _winners(out)] != [w[1] for w in _winners(src)], "the validation drew anew"


def test_the_command_line_takes_reproduce_and_keeps_the_idl_replay():
    from klip_tpe import cli
    p = cli._build_parser()
    a = p.parse_args(["reproduce", "--run-dir", "runs/run_x"])
    assert a.func is cli.cmd_reproduce and a.out is None and a.batch is None and a.display
    a = p.parse_args(["reproduce", "--run-dir", "runs/run_x", "--out", "elsewhere", "--batch", "8", "--no-display"])
    assert (a.out, a.batch, a.display) == ("elsewhere", 8, False)
    assert p.parse_args(["replay", "--idl-log", "optimize_tpe_results.txt"]).func is cli.cmd_replay


@pytest.mark.slow
def test_reproduce_on_the_command_line(tmp_path, monkeypatch):
    """generic cubes: a run with two workers (and so the default --batch auto in flight), then ``klip-tpe
    reproduce`` with the run's own data arguments, which leaves the run's directory as it was."""
    import hashlib
    import pathlib
    from astropy.io import fits
    from klip_tpe import cli
    from klip_tpe.synthetic import synthetic_klip_dataset
    monkeypatch.setenv("KLIP_TPE_DATA", str(tmp_path / "home"))       # keep the run record here
    px = 0.05
    ds = synthetic_klip_dataset(nframes=36, size=64, pa_span=80, seed=4)
    psf = np.exp(-0.5 * ((np.mgrid[0:21, 0:21] - 10.0) ** 2).sum(0) / (4.0 / 2.3548) ** 2)
    for name, arr in (("angles", ds.angles), ("psf", psf), ("cube", ds.cube)):
        fits.writeto(tmp_path / f"{name}.fits", arr)
    data = ["--instrument", "generic", "--cube", str(tmp_path / "cube.fits"), "--angles", str(tmp_path / "angles.fits"),
            "--psf", str(tmp_path / "psf.fits"), "--pxscale", str(px), "--lam", str(3.89 * px / 206265 * 8.2),
            "--diam", "8.2", "--star-flux", "1e4", "--workers", "2", "--no-tags", "--names", "a"]
    run = tmp_path / "run"
    cli.main(["near", *data, "--run-dir", str(run), "--ann-edges", "7", "16", "25", "--n-iter", "6", "--n-init", "3",
              "--n-top", "1", "--n-valid", "2", "--use-contrast", "0.03", "--seed", "2", "--no-fm-curve",
              "--no-param-verify", "--no-display"])

    def snap(d):
        return {str(p.relative_to(d)): hashlib.md5(p.read_bytes()).hexdigest()
                for p in sorted(pathlib.Path(d).rglob("*")) if p.is_file()}
    before = snap(run)
    cfg = json.load(open(run / "checkpoint.json"))["config"]
    assert cfg["batch_auto"] is True and cfg["batch"] == 16, "the default for a new run"
    cli.main(["reproduce", *data, "--run-dir", str(run), "--no-display"])
    out = str(run) + "_reproduced"
    rep = json.load(open(os.path.join(out, "reproduce_report.json")))
    assert rep["same"] and rep["complete"] and [a["n"] for a in rep["annuli"]] == [6, 6], rep
    assert [_key(x) for x in _records(out)] == [_key(x) for x in _records(str(run))]
    assert snap(run) == before, "the run's directory is only read"
    with pytest.raises(SystemExit, match="holds a run"):
        cli.main(["reproduce", *data, "--run-dir", str(run), "--no-display"])


def test_the_records_note_the_repeats_that_hold_another_trial(tmp_path):
    """A reproduction follows the first record of each index, as a resume reads them, and notes how many repeats
    hold another trial than that first record, which a resume under ``--batch auto`` or the cards' lanes could log
    before 2026-12-11 (a note from the GitHub agent of that date)."""
    from klip_tpe.reproduce import count_repeats, same_trial
    recs = [{"annulus": 0, "index": i, "phase": "tpe", "x": [0.1 * i, 0.2], "score": float(i), "contrast": 1e-3,
             "sources": [[0.5, 30.0, 1e-3]], "wall_s": 1.0} for i in range(4)]
    recs.append(dict(recs[2], wall_s=9.0))                     # the same trial, other timings
    recs.append(dict(recs[3], x=[0.9, 0.9], score=7.0))        # another trial at index 3
    assert same_trial(recs[2], recs[4]) and not same_trial(recs[3], recs[5])
    assert count_repeats(recs) == (2, 1)
    assert count_repeats(recs[:4] + [dict(recs[0], contrast=2e-3)]) == (0, 0), "index 0 starts a history"
    assert count_repeats(recs[:1] + [dict(recs[0], wall_s=5.0)] + recs[1:4]) == (1, 0), \
        "but not a resume's repeat of the index 0 just before it"
    with open(os.path.join(str(tmp_path), "results.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    logs = []
    plan = RecordedRun(str(tmp_path), log=logs.append)
    assert plan.notes == ["annulus 1: results.jsonl repeats 2 evaluation(s) of a history, 1 of them another trial "
                          "than the first record of its index, and the reproduction follows the first"]
    assert logs == ["reproduce: " + plan.notes[0]] and plan.report()["notes"] == plan.notes
    assert [r["x"] for r in plan.segments[0][0]] == [r["x"] for r in recs[:4]], "the first of each"
