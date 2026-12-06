"""Each trial's record gives its reduction jobs by where they ran (``meta.job``, ``meta.job_clean``).

A card's cost model, fitted trial by trial, needs each trial's card seconds and CPU worker-seconds with its
estimated cost, which ``results.jsonl`` did not give (a user's note of 2026-12-05).  What must hold:

* the pool notes in each job's result where it ran, its seconds as the pool counts them toward the busy time,
  its estimated cost and, on the CPU workers, the seconds the worker timed reducing,
* a record sums its injected reduction's jobs by where they ran, and its clean reduction's apart, a cost only
  where every job has one,
* a trial of several draws sums every draw's jobs, and keeps its shared clean reduction's once.

``tests/test_card_worker.py`` checks the records of a run on worker processes and a stand-in card.
"""
from __future__ import annotations

import numpy as np

from klip_tpe.parallel import _note_job
from klip_tpe.reducer import ReductionResult
from klip_tpe.runner import EvalRecord, Runner, _job_seconds


def test_a_jobs_note_goes_into_its_result():
    res = ReductionResult(np.zeros((2, 2)))
    _note_job(res, "cpu", 1.234567, 0.5, work_s=1.1)
    assert res.meta["job"] == {"on": "cpu", "s": 1.2346, "cost": 0.5, "work_s": 1.1}
    _note_job(res, "card", 2.0, None, card=1)
    assert res.meta["job"] == {"on": "card", "s": 2.0, "card": 1}
    _note_job(RuntimeError("no meta"), "cpu", 1.0)        # an object without notes is left alone


def test_a_trials_jobs_sum_by_where_they_ran():
    meta = {"a": {"job": {"on": "cpu", "s": 1.5, "cost": 0.25, "work_s": 1.25}},
            "b": {"job": {"on": "cpu", "s": 2.0, "cost": 0.5, "work_s": 1.5}},
            "c": {"job": {"on": "card", "s": 0.5, "cost": 0.25, "card": 0}},
            "d": {"job": {"on": "card", "s": 0.75, "card": 1}},
            "e": {"params": {}}}
    assert _job_seconds(meta) == {"cpu": {"jobs": 2, "s": 3.5, "cost": 0.75, "work_s": 2.75},
                                  "card": {"jobs": 1, "s": 0.5, "cost": 0.25},
                                  "card1": {"jobs": 1, "s": 0.75}}
    meta["b"]["job"].pop("cost")
    assert "cost" not in _job_seconds(meta)["cpu"], "a cost only where every job has one"
    assert _job_seconds({"job": {"on": "cpu", "s": 1.0}, "params": {}}) == {"cpu": {"jobs": 1, "s": 1.0}}
    assert _job_seconds({"a": {"params": {}}}) == {} and _job_seconds(None) == {}


def _rec(score, job, clean=None):
    meta = {"job": job} if job else {}
    if clean:
        meta["job_clean"] = clean
    return EvalRecord(annulus=0, index=0, phase="tpe", x=[0.0], config={}, sources=[(0.5, 10.0, 1e-3)],
                      score=score, raw_score=score, per_source=[score], raw_per_source=[score],
                      clean_per_source=None, partition_snr={}, k_used=5, contrast=1e-3, wall_s=1.0, meta=meta)


def test_a_trial_of_several_draws_keeps_its_clean_reductions_jobs_once():
    clean = {"card": {"jobs": 2, "s": 1.0, "cost": 0.5}}
    recs = [_rec(3.0, {"card": {"jobs": 2, "s": 2.0, "cost": 1.0}}, clean),
            _rec(None, None, None),                          # a failed draw: no images, no jobs
            _rec(4.0, {"card": {"jobs": 2, "s": 3.0, "cost": 1.0}}, clean)]
    out = Runner._combine_draws(recs, recs[-1])
    assert out.meta["job"] == {"card": {"jobs": 4, "s": 5.0, "cost": 2.0}}
    assert out.meta["job_clean"] == clean
