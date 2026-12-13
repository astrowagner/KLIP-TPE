"""A trial's draws scored where they were reduced (Runner.SCORE_EARLY).

On a parallel reducer each draw's search score is made in the thread that ran its reduction,
as soon as its images and the trial's clean ones are back, so the main thread finds the trial
scored when its turn comes.  What must hold: the run is the run the main thread's scoring made,
record for record, and the search's scoring happens off the main thread.  A cap on the threads
scoring at once (``RunConfig.score_threads``, a user's note of 2026-12-12) holds, and changes
no record.
"""
from __future__ import annotations

import json
import os
import threading

import pytest

from conftest import build_synthetic_run
from klip_tpe import PartitionedReducer, RunConfig, ValidationConfig
from klip_tpe.runner import Runner


def _run(tmp_path, name, early, **over):
    red, space, obj, samp, _ = build_synthetic_run()
    pr = PartitionedReducer(red.reducers, max_workers=3, pool="threads")
    cfg = RunConfig(ann_edges=[8, 30], n_iter=[10], n_init=4, seed=5, defaults={"k_klip": 5}, n_remeasure=3,
                    batch=2, validation=ValidationConfig(n_top=1, n_valid=1), **over)
    run_dir = str(tmp_path / name)
    r = Runner(pr, space, obj, samp, cfg, run_dir, log=lambda s: None)
    r.SCORE_EARLY = early
    where = []
    orig = r._score_images

    def spy(*a, **kw):
        where.append(threading.current_thread() is threading.main_thread())
        return orig(*a, **kw)
    r._score_images = spy
    try:
        r.run()
    finally:
        pr.close()
    recs = [json.loads(ln) for ln in open(os.path.join(run_dir, "results.jsonl")) if ln.strip()]
    return recs, where


def _fields(recs):
    keep = ("draw_scores", "draw_raw_scores", "draw_sources", "draw_failed")
    return [(r["annulus"], r["index"], r["phase"], r["score"], r["raw_score"], r["per_source"],
             r["raw_per_source"], r["clean_per_source"], r["x"], {k: r["meta"].get(k) for k in keep})
            for r in recs]


@pytest.mark.slow
def test_scoring_where_reduced_changes_no_record(tmp_path):
    early, where_early = _run(tmp_path, "early", True)
    main, where_main = _run(tmp_path, "main", False)
    assert _fields(early) == _fields(main)
    assert all(where_main), "with the switch off every draw is scored on the main thread"
    off = len(where_early) - sum(where_early)
    assert off >= 3 * 10, f"the search's draws scored off the main thread: {off} of {len(where_early)}"


@pytest.mark.slow
def test_a_cap_on_the_threads_scoring_changes_no_record(tmp_path):
    """``RunConfig.score_threads`` changes which thread waits, not a score (a user's note of 2026-12-12)."""
    free, _ = _run(tmp_path, "free", True)
    capped, where = _run(tmp_path, "capped", True, score_threads=1)
    assert _fields(capped) == _fields(free)
    assert len(where) - sum(where) >= 3 * 10, "the cap leaves the scoring off the main thread"


def test_the_scoring_slots_cap_the_threads_scoring_at_once(tmp_path):
    """With ``RunConfig.score_threads`` at most that many reduction threads score their draws at once, each
    draw keeps its own score, and the threads' compute and their wait for a slot are counted for the annulus'
    lines (a user's note of 2026-12-12).  Without it nothing waits."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    red, space, obj, samp, cfg = build_synthetic_run()
    pr = PartitionedReducer(red.reducers, max_workers=3, pool="threads")
    try:
        r = Runner(pr, space, obj, samp, cfg, str(tmp_path / "par"), log=lambda s: None)
        assert r._score_early() and r._score_slots() is None, "no cap unless asked"
        lock, now, most = threading.Lock(), [0], [0]

        def score(res, clean, srcs):
            with lock:
                now[0] += 1
                most[0] = max(most[0], now[0])
            time.sleep(0.03)
            with lock:
                now[0] -= 1
            return ("scored", res)
        r._score_images = score
        r._needs_clean = lambda *a, **kw: False

        def draws(cap):
            r.cfg.score_threads = cap
            r._main_acc, most[0] = {"n": 0}, 0
            calls = r._scored_calls([(lambda i=i: i) for i in range(8)], [[] for _ in range(8)])
            with ThreadPoolExecutor(8) as ex:
                return list(ex.map(lambda c: c(), calls)), dict(r._main_acc)

        out, acc = draws(2)
        assert most[0] == 2, most
        assert [(o.images, o.score) for o in out] == [(i, ("scored", i)) for i in range(8)]
        assert r._score_slots() is r._score_slots(), "one set of slots for the number"
        # eight draws of 0.03 s through two slots: the last two waited for three pairs before them
        assert acc["thread_score_wait"] > 0.03 * 6, acc
        assert acc["thread_score"] >= 0.03 * 8 and 0.0 <= acc["thread_score_cpu"] < acc["thread_score"], acc
        out, acc = draws(0)
        assert most[0] > 2 and r._score_slots() is None
        assert acc["thread_score_wait"] < 0.03, "with no cap a draw does not wait to be scored"
        r.cfg.score_threads = 3
        assert r._score_slots()._value == 3, "a new number makes new slots"
    finally:
        pr.close()


def test_no_early_scoring_on_a_serial_reducer_or_for_a_forward_model_metric(tmp_path):
    red, space, obj, samp, cfg = build_synthetic_run()
    r = Runner(red, space, obj, samp, cfg, str(tmp_path / "serial"), log=lambda s: None)
    assert not r._score_early()
    calls = [lambda: 1, lambda: 2]
    assert r._scored_calls(calls, [[]]) == calls
    pr = PartitionedReducer(red.reducers, max_workers=3, pool="threads")
    try:
        r2 = Runner(pr, space, obj, samp, cfg, str(tmp_path / "par"), log=lambda s: None)
        assert r2._score_early()
        r2.objective.metric.needs_fm = True
        assert not r2._score_early()
    finally:
        pr.close()
