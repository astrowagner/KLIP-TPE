"""The trials in flight adjust themselves, and a resume can set them (``--batch auto``, ``resume --batch``).

From a user's note of 2026-11-28, on the card idling in the searches.  A model of NOMIC's Procyon_4 search
at bin 1 gave 1.4 times the pace at 24 trials in flight against 16, and 1.8 times at 32, since the CPU
workers sat mostly idle, while at large bins the main thread set the pace and more in flight only made the
proposals staler.  What must hold:

* the step goes up when the main thread waited and the workers had room, down when it hardly waited or
  the workers were full, within the bounds, and settles rather than swings,
* a pipelined search refills to the number asked, which the controller moves every so many trials, each
  change logged and kept in ``batch.jsonl``,
* auto keeps one trial in flight on a serial reducer,
* ``set_batch`` changes a run's number, or puts it on auto, logged and kept, and a run saved before keeps
  its number,
* the command line takes auto by default for a new run, and ``resume --batch N|auto``.
"""
from __future__ import annotations

import argparse
import json
import os

import pytest

from klip_tpe import CalibrationConfig, ValidationConfig, cli
from klip_tpe import runner as R
from klip_tpe.reducer import PartitionedReducer
from klip_tpe.runner import BATCH_AUTO_START, RunCallback, RunConfig, Runner, batch_step

from conftest import build_synthetic_run


def test_the_step_moves_toward_the_main_threads_pace():
    assert batch_step(16, 8, 64, wait=0.5, dry=0.5) == (20, "more"), "waited, and the workers had room"
    assert batch_step(16, 8, 64, wait=0.5, dry=0.0) == (14, "fewer"), "waited, but the workers were full"
    assert batch_step(16, 8, 64, wait=0.02, dry=0.5) == (14, "fewer"), "hardly waited: the main thread's pace"
    assert batch_step(16, 8, 64, wait=0.1, dry=0.5) == (16, "same")
    assert batch_step(16, 8, 64, wait=0.5, dry=0.1) == (16, "same"), "neither room nor full"
    assert batch_step(16, 8, 64, wait=0.5, dry=0.0, cards=[0.3]) == (20, "more"), "a card with room"
    assert batch_step(16, 8, 64, wait=0.5, dry=0.0, cards=[0.1]) == (16, "same"), \
        "the CPU workers full and the card idle: the share has to move, not the trials in flight"
    assert batch_step(16, 8, 64, wait=0.5, dry=0.6, cards=[0.97]) == (16, "same"), "the card full, the CPU idle"
    assert batch_step(16, 8, 64, wait=0.5, dry=0.3, cards=[0.97]) == (20, "more"), \
        "the card full beside CPU workers with some room: the balance itself"
    assert batch_step(16, 8, 64, wait=0.02, dry=0.0, cards=[0.1]) == (14, "fewer"), "hardly waited, as before"
    assert batch_step(16, 8, 64, wait=0.5, dry=0.0, cards=[0.95]) == (14, "fewer"), "the card full too"
    assert batch_step(16, 8, 64, wait=0.5) == (20, "more"), "nothing measured: room is assumed"
    assert batch_step(64, 8, 64, wait=0.5, dry=0.5) == (64, "same") and batch_step(8, 8, 64, wait=0.0) == (8, "same")
    assert batch_step(2, 1, 64, wait=0.5) == (4, "more") and batch_step(3, 1, 64, wait=0.0) == (2, "fewer")
    assert batch_step(40, 8, 64, wait=0.5, dry=0.5) == (50, "more") and batch_step(40, 8, 64, wait=0.0) == (35, "fewer")


def _runner(tmp_path, workers=4, **over):
    red, space, obj, samp, cfg = build_synthetic_run(**over)
    pr = PartitionedReducer(red.reducers, max_workers=workers, pool="threads")
    logs = []
    r = Runner(pr, space, obj, samp, cfg, str(tmp_path / "run"), log=logs.append)
    return r, logs


def _entries(r):
    p = os.path.join(r.run_dir, "batch.jsonl")
    return [json.loads(ln) for ln in open(p)] if os.path.exists(p) else []


def test_auto_keeps_one_trial_in_flight_on_a_serial_reducer(tmp_path):
    r, _ = _runner(tmp_path, workers=1, batch=BATCH_AUTO_START, batch_auto=True)
    assert r._batch_now() == 1 and not r._pipelined()
    r2, _ = _runner(tmp_path, workers=4, batch=BATCH_AUTO_START, batch_auto=True)
    assert r2._batch_now() == 16 and r2._pipelined()
    r2.cfg.batch = 1
    assert r2._pipelined(), "auto stays on the pipeline whatever its number"


def test_set_batch_changes_a_runs_number(tmp_path):
    r, logs = _runner(tmp_path, batch=1)
    r.set_batch("auto")
    assert (r.cfg.batch_auto, r.cfg.batch) == (True, BATCH_AUTO_START), "a run of one at a time starts auto at 16"
    assert any("trials in flight: auto, at 16 from now on (it was 1)" in ln for ln in logs), logs
    r.set_batch(24)
    assert (r.cfg.batch_auto, r.cfg.batch) == (False, 24)
    r.set_batch("auto")
    assert (r.cfg.batch_auto, r.cfg.batch) == (True, 24), "auto starts from the run's number"
    n = len(_entries(r))
    r.set_batch("auto")
    assert len(_entries(r)) == n and "as the run has been using" in logs[-1]
    e = _entries(r)
    assert [(x["batch"], x["auto"], x["previous"]) for x in e] == [(16, True, 1), (24, False, 16), (24, True, 24)]
    assert all(x["set"] for x in e)
    for bad in (0, "x", "-3"):
        with pytest.raises(ValueError):
            r.set_batch(bad)
    r.cfg.batch_mode = "sync"
    r.set_batch(12)
    assert r.cfg.batch_mode == "sync", "a number keeps whole batches"
    r.set_batch("auto")
    assert r.cfg.batch_mode == "pipeline" and "in the pipeline (it was whole batches)" in logs[-1]
    r.ia, r.history = 0, None
    st = json.loads(r._serialize_checkpoint(r._checkpoint_snapshot(False)))
    assert st["config"]["batch_auto"] is True and st["config"]["batch"] == 12
    old = dict(st["config"])
    for k in ("batch_auto", "batch_min", "batch_max", "batch_adapt_every"):
        old.pop(k)
    back = RunConfig.from_dict(old)
    assert back.batch_auto is False and back.batch == 12, "a run saved before keeps its number"


def test_the_command_line_takes_auto_for_a_new_run():
    assert cli._batch_value("auto") == "auto" and cli._batch_value("AUTO") == "auto" and cli._batch_value("12") == 12
    for bad in ("0", "x", "-2"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli._batch_value(bad)
    assert cli._batch_config("auto") == {"batch": BATCH_AUTO_START, "batch_auto": True}
    assert cli._batch_config(4) == {"batch": 4, "batch_auto": False}
    assert cli._batch_config(None) == {"batch": 1, "batch_auto": False}, "a command without --batch"
    p = cli._build_parser()
    sub = next(a for a in p._actions if isinstance(a, argparse._SubParsersAction))
    for cmd in ("near", "generic"):
        assert sub.choices[cmd].get_default("batch") == "auto", cmd
    a = p.parse_args(["resume", "--run-dir", "x"])
    assert a.batch is None, "a resume keeps the run's own"
    assert p.parse_args(["resume", "--run-dir", "x", "--batch", "auto"]).batch == "auto"
    assert p.parse_args(["resume", "--run-dir", "x", "--batch", "24"]).batch == 24
    with pytest.raises(SystemExit):
        p.parse_args(["resume", "--run-dir", "x", "--batch", "0"])


class _Flight(RunCallback):
    """The trials in flight and the number asked, at each search trial."""

    def __init__(self):
        self.seen = []

    def on_eval(self, runner, rec, inj, clean, is_best):
        if rec.phase not in ("seed", "reseed"):
            self.seen.append((rec.index, len(runner._inflight or ()), int(runner.cfg.batch)))


@pytest.mark.slow
def test_the_pipeline_refills_to_the_number_asked(tmp_path, monkeypatch):
    """A scripted controller: up by 2 until 7, then down by 3.  Each trial's refill brings the trials in
    flight up to the number asked when it was taken, never past the bound.  Fewer asked drain one a trial,
    since a trial that went out is never dropped.  Each change is logged and kept."""
    def scripted(b, lo, hi, wait, dry=None, cards=None):
        new = min(hi, b + 2) if b < 7 else max(lo, b - 3)
        return new, ("more" if new > b else "fewer" if new < b else "same")
    monkeypatch.setattr(R, "batch_step", scripted)
    r, logs = _runner(tmp_path, ann_edges=[8, 30], n_iter=[22], n_init=4, batch=3, batch_auto=True, batch_min=2,
                      batch_max=8, batch_adapt_every=3, validation=ValidationConfig(n_top=1, n_valid=1),
                      calibration=CalibrationConfig(recal_budget=0))
    flight = _Flight()
    r.callbacks = [flight]
    try:
        r.run()
    finally:
        r.reducer.close()
    recs = [json.loads(ln) for ln in open(os.path.join(r.run_dir, "results.jsonl"))]
    assert len(recs) == 22 and [x["index"] for x in recs] == list(range(22))
    e = _entries(r)
    assert e and all(x["auto"] and x["batch"] != x["previous"] and not x.get("set") for x in e)
    assert [x["batch"] for x in e][:3] == [5, 7, 4], [x["batch"] for x in e]
    assert any("trials in flight 3 -> 5: over the last 3 trials the main thread waited" in ln for ln in logs), \
        [ln for ln in logs if "trials in flight" in ln]
    assert any("3 trials in flight to start with, adjusted every 3 trials between 2 and 8" in ln for ln in logs)
    assert max(n for _, n, _ in flight.seen) <= 8
    drained = False
    for (i0, n0, asked0), (i1, n1, asked1) in zip(flight.seen, flight.seen[1:]):
        left = 22 - (i1 + 1)                    # trials not yet in the history when trial i1 came in
        assert n1 == max(n0 - 1, min(asked0, left)), (i1, n1, n0, asked0, left)
        drained = drained or (n1 == n0 - 1 and n1 > asked0)
    assert drained, "a drop to fewer drains one a trial"
