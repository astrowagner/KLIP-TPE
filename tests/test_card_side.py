"""The cards on lanes of their own (``--gpu-place side``, ``PartitionedReducer.card_place = "side"``).

From a user's note of 2026-12-06: a run with a card should never be slower than the CPU alone.  Under a share of
the trials the search waited for its oldest trial, a card's among them, while the CPU workers idled behind it, and
the share was only as good as its estimates of the two sides' speeds.  Each card now has a lane of its own beside
the CPU workers', with its own proposals and no share.  What must hold:

* the CPU workers' trials go out and come in when they do with no card, however fast or slow the card (a trial
  taking T on the CPU workers and g T on the card, g from 0.1 to 10), the card adds about the trials its speed
  allows, and the search never ends later than with no card,
* each record says its lane and the history's length it was asked at, a line every 25 trials gives each lane's
  pace, and the search drops a card's trials still running when the CPU workers' lane is done,
* the checkpoint keeps every lane's trials in flight and generator, a resume sends each trial on its lane again,
  and a run on the lanes reproduces from its records, in the history's order,
* a new run puts its cards on the side, a run saved before keeps its placement, and ``--workers auto`` leaves one
  worker's threads for each card's lane.

The card here is a stand-in on threads with fixed durations, one job at a time in the order sent, as a card's
queue takes them.  ``tests/test_card_worker.py`` runs the lanes on its stand-in card in worker processes.
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import json
import os
import re
import threading
import time

import numpy as np
import pytest

from klip_tpe import CalibrationConfig, PartitionedReducer, ValidationConfig, cli
from klip_tpe import runner as R
from klip_tpe.final_grid import FinalGridConfig
from klip_tpe.optimizers import History
from klip_tpe.parallel import CARD_PLACES, CARD_QUEUE, describe_card
from klip_tpe.reproduce import RecordedRun
from klip_tpe.runner import RunCallback, Runner

from conftest import build_synthetic_run


class _Card:
    """A stand-in card whose jobs take fixed seconds, one at a time, in the order sent."""

    def __init__(self, seconds: float, n: int = 1):
        self.seconds = float(seconds)
        self.ex = cf.ThreadPoolExecutor(1, thread_name_prefix="stand-in-card")
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.busy, self.jobs, self.t0, self.n = 0.0, 0, time.time(), int(n)
        self.out, self.dry, self.queued, self.t_tick = 0, 0.0, 0.0, time.time()

    def _tick(self):
        """Its idle time with nothing of its own and its jobs' waits since the last change, the lock held."""
        now = time.time()
        dt, self.t_tick = now - self.t_tick, now
        if self.out == 0:
            self.dry += dt
        elif self.out > 1:
            self.queued += (self.out - 1) * dt

    def run(self):
        def job():
            t = time.time()
            self.stop.wait(self.seconds)
            with self.lock:
                self._tick()
                self.busy += time.time() - t
                self.jobs += 1
                self.out -= 1
        with self.lock:
            self._tick()
            self.out += 1
        self.ex.submit(job).result()

    def close(self):
        self.stop.set()
        self.ex.shutdown(wait=False, cancel_futures=True)

    def summary(self):
        wall = max(time.time() - self.t0, 1e-9)
        with self.lock:
            self._tick()
        one = {"device": None, "share": 50.0, "workers": 1, "up": True, "ready": 1, "why_down": None,
               "info": {"name": "stand-in card"}, "jobs": self.jobs, "busy_s": self.busy,
               "idle_dry_s": self.dry, "queued_job_s": self.queued,
               "busy_fraction": self.busy / wall, "marked": self.jobs, "refused": {}, "memory": 0, "cost": 0.0,
               "cost_busy_s": 0.0, "cost_jobs": 0, "marked_cost": 0.0, "lost_cost": 0.0}
        cards = [dict(one, index=k) for k in range(self.n)]
        return {"share": 50.0 * self.n, "shares": [50.0] * self.n, "workers": self.n, "rule": "trial",
                "place": "side", "device": None, "devices": [None] * self.n, "up": True, "ready": self.n,
                "why_down": None, "info": one["info"], "jobs": self.jobs, "busy_s": self.busy,
                "busy_fraction": self.busy / wall, "marked": self.jobs, "refused": {}, "memory": 0, "cards": cards,
                "cpu": {"jobs": 0, "busy_s": 0.0, "workers": 4, "cost": 0.0, "cost_busy_s": 0.0, "cost_jobs": 0,
                        "idle_dry_s": 0.0}, "eligible": 0, "t": time.time()}


def _config(**over):
    kw = dict(ann_edges=[8, 30], n_iter=[16], n_init=3, seed=5, save_fits=False, candidates=False, verify=False,
              param_verify=False, batch=4, batch_mode="pipeline", n_remeasure=1, liveness_check="off",
              validation=ValidationConfig(n_top=1, n_valid=1), final_grid=FinalGridConfig(mode="off"),
              calibration=CalibrationConfig(recal_budget=0, forced=[1e-3]))
    kw.update(over)
    return kw


def _timed_runner(d, g=1.0, T=0.3, card=True, cache=True, logs=None, resume=False, callbacks=(), **over):
    """A runner on threads whose search trials take ``T`` on the CPU workers and ``g T`` on the stand-in card.

    With ``cache`` a search reduction returns its kind's first images after its wait, so the timing is the
    waits' alone, and without it every reduction is reduced."""
    red, space, obj, samp, cfg = build_synthetic_run(**_config(**over))
    pr = PartitionedReducer(red.reducers, max_workers=4, pool="threads")
    st = _Card(0.0)
    if card:
        pr.card_share = 50.0
        pr.card_summary = st.summary
    say = logs.append if logs is not None else (lambda s: None)
    if resume:
        r = Runner.resume(d, pr, obj, samp, log=say, callbacks=callbacks)
    else:
        r = Runner(pr, space, obj, samp, cfg, d, log=say, callbacks=callbacks)
    st.seconds = g * T / (int(r.cfg.n_remeasure) + (1 if r._needs_clean() else 0))
    orig, kept, lock, on_card = r._reduce, {}, threading.Lock(), []

    def reduce(cfg_, sources, k_scan=False, tag="", **kw):
        search = "_e" in tag and "val" not in tag
        if kw.get("card") and max(kw.get("card_shares") or [0.0]) > 0:
            on_card.append(tag)
            st.run()
        elif search:
            time.sleep(T)
        if not (search and cache):
            return orig(cfg_, sources, k_scan=k_scan, tag=tag)
        with lock:
            if (sources is None) not in kept:
                kept[sources is None] = orig(cfg_, sources, k_scan=k_scan, tag=tag)
        return kept[sources is None]
    r._reduce = reduce
    r._stand_in, r._on_card = st, on_card
    return r


def _records(d):
    return [json.loads(ln) for ln in open(os.path.join(d, "results.jsonl")) if ln.strip()]


def _search(d):
    """The search trials' records, their dispatch and the time they were taken, from the first CPU dispatch."""
    recs = [r for r in _records(d) if r["phase"] != "seed"]
    t0 = min(r["meta"]["t_dispatch"] for r in recs if r["meta"].get("trial_card", -1) < 0)
    return [(r["meta"].get("trial_card", -1), r["meta"]["t_dispatch"] - t0, r["meta"]["t_dispatch"] - t0 + r["wall_s"])
            for r in recs]


def _run(r):
    try:
        r.run()
    finally:
        r._stand_in.close()
        r.reducer.close()


# ------------------------------------------------------------------------ Kevin's rule

@pytest.fixture(scope="module")
def cpu_alone(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("side") / "cpu")
    _run(_timed_runner(d, card=False))
    return _search(d)


@pytest.mark.slow
@pytest.mark.parametrize("g", [0.1, 1.0, 10.0])
def test_a_run_with_a_card_is_never_slower_than_the_cpu_alone(tmp_path, cpu_alone, g):
    """With the card on, every CPU trial goes out and comes in when it did with the card off, the card adds the
    trials its speed allows, and the search never ends later, a slow card (g = 10) as a fast one (a user's note
    of 2026-12-06)."""
    T, tol = 0.3, 0.12
    logs = []
    d = str(tmp_path / "card")
    _run(_timed_runner(d, g=g, T=T, logs=logs))
    on = _search(d)
    cpu = [(a, b) for k, a, b in on if k < 0]
    off = [(a, b) for _, a, b in cpu_alone]
    assert cpu and len(cpu) <= len(off)
    for (a1, b1), (a0, b0) in zip(cpu, off):
        assert abs(a1 - a0) <= tol and abs(b1 - b0) <= tol, (g, cpu, off)
    end_on, end_off = max(b for _, _, b in on), max(b for _, b in off)
    assert end_on <= end_off + tol, (g, end_on, end_off)
    n_card = sum(1 for k, _, _ in on if k == 0)
    said = [re.search(r"so the (\d+) trials? still on", ln) for ln in logs]
    dropped = sum(int(m.group(1)) for m in said if m)
    assert len(on) + dropped == 15, "the budget counts the card's trials in flight"
    expect = end_on / (g * T)                      # the card's trials in the search's time, unless the budget ran out
    assert n_card <= expect + 1 and n_card >= min(expect, 15 - len(cpu) - dropped) - (CARD_QUEUE + 1), \
        (g, n_card, end_on, len(cpu), dropped)
    if g >= 10:
        assert n_card == 0 and dropped == CARD_QUEUE, "the search never waits for a slow card"
    else:
        assert n_card >= 2


# ------------------------------------------------------------------------ the search on the lanes

def test_the_lanes_records_lines_and_the_end_of_the_budget(tmp_path, monkeypatch):
    """Each record gives its lane and the history's length it was asked at, a line every LANE_NOTE_EVERY
    trials gives each lane's pace, and the CPU workers' last trial ends the search, dropping the card's trials
    still running."""
    monkeypatch.setattr(Runner, "LANE_NOTE_EVERY", 5)
    logs = []
    d = str(tmp_path / "run")
    r = _timed_runner(d, g=2.0, T=0.1, logs=logs)
    _run(r)
    recs = [x for x in _records(d) if x["phase"] != "seed"]
    assert {x["meta"]["trial_card"] for x in recs} == {-1, 0}
    assert all(0 < x["meta"]["asked_at"] <= x["index"] for x in recs), "asked from the history as it stood"
    assert [x["index"] for x in recs] == list(range(1, len(recs) + 1))
    assert any(ln.startswith("[ann 1] lanes: the CPU workers keep 4 trials in flight and the card 2 queued")
               for ln in logs), logs
    lines = [ln for ln in logs if ln.startswith("[ann 1] lanes over the last 5 trials")]
    assert lines and all("the CPU workers" in ln and "the card" in ln and "an hour" in ln for ln in lines), lines
    every = [json.loads(ln) for ln in open(os.path.join(d, "card_lanes.jsonl"))]
    assert len(every) == len(lines) and all(sum(e["trials"] for e in x["lanes"]) == 5 for x in every)
    assert [e["card"] for e in every[0]["lanes"]] == [-1, 0] and every[0]["lanes"][1]["busy"] is not None
    dropped = [ln for ln in logs if "dropped: the search never waits for a card" in ln]
    total = [ln for ln in logs if "the CPU workers' lane scored" in ln]
    assert len(total) == 1 and len(dropped) <= 1, total + dropped
    n_cpu = sum(x["meta"]["trial_card"] < 0 for x in recs)
    assert f"scored {n_cpu} trials and the card's {len(recs) - n_cpu}" in total[0]
    done = json.load(open(os.path.join(d, "annulus01", "annulus_done.json")))
    assert done["card"]["lanes"]["cpu"] == n_cpu and done["card"]["lanes"]["cards"] == [len(recs) - n_cpu]
    st = json.load(open(os.path.join(d, "checkpoint.json")))
    assert st["card_place"] == "side" and "card_shares" not in st
    summ = open(os.path.join(d, "bench_summary.txt")).read()
    assert "# card: lanes of their own (--gpu-place side)" in summ and "trials on the lanes: CPU workers" in summ
    # the card lane's search trials go to the card, and no other reduction is sent there whole.  The seed stays on the
    # CPU workers, and the jobs of the calibration, the validation and the stages after them go to a card that has a
    # worker free through the pool, which tests/test_card_worker.py tests (a user's note of 2026-12-08)
    assert r._on_card and all(re.fullmatch(r"a1_e\d+_(clean|inj)", t) for t in r._on_card), r._on_card
    assert any(ln.startswith("  validation cand 1/") for ln in logs), "a validation ran"


def test_a_sync_run_on_the_lanes_says_its_cpu_workers_lane_runs_as_the_pipeline(tmp_path):
    """``batch_mode "sync"`` keeps no batches on the lanes, and the log says so once (a note from the GitHub agent,
    2026-12-06)."""
    logs = []
    _run(_timed_runner(str(tmp_path / "run"), g=1.0, T=0.05, logs=logs, batch_mode="sync", batch=3, n_iter=[8]))
    said = [ln for ln in logs if "the run's batch_mode is \"sync\"" in ln]
    assert said == ['[ann 1] lanes: the run\'s batch_mode is "sync", but the CPU workers\' lane sends each next trial '
                    'as its oldest is in, as the pipeline does, not its 3 trials a batch at a time'], said


def test_a_lanes_trial_goes_wholly_to_its_lane(tmp_path):
    """A card lane's trial carries all of its card's share and the trial's every tag, its clean one first, and
    the CPU workers' lane's carries none.  A trial no lane sends, such as the seed, goes to the CPU workers."""
    red, space, obj, samp, cfg = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    pr.card_share, pr.card_device, pr.card_place = [40.0, 35.0], ["A", "B"], "side"
    r = Runner(pr, space, obj, samp, cfg, str(tmp_path / "run"), log=lambda s: None)
    r.ia = 0
    seen = []
    r._reduce = lambda cfg_, srcs, tag="", **kw: seen.append((tag, kw))
    cfg_ = space.decode(space.default_vector())
    for fn in r._trial_calls(cfg_, [[], []], "a1_e7", lane=1):
        fn()
    group = [t for t, _ in seen]
    assert group[0].endswith("_clean") and len(group) == 3
    assert all(kw == {"card": True, "card_group": group, "card_shares": [0.0, 100.0]} for _, kw in seen), seen
    assert r._card_trial_card.pop("a1_e7") == 1 and "a1_e7" not in r._card_trial_shares
    seen.clear()
    for fn in r._trial_calls(cfg_, [[]], "a1_e8", lane=-1):
        fn()
    assert len(seen) == 2 and all(kw == {} for _, kw in seen) and r._card_trial_card.pop("a1_e8") == -1
    assert r._card_trial_where("a1_seed", None) == -1 and r._card_adaptive() == 0
    assert r._card_shares_now() is None and r._card_shares_saved() == (None, False)
    pr.card_share = 0.0
    assert r._card_trial_where("a1_seed", None) is None, "no card, nothing to place"


def test_no_lanes_without_a_card_or_in_a_reproduction(tmp_path):
    """A card gets a lane when it is up and turned on, under the side, outside a reproduction."""
    red, space, obj, samp, cfg = build_synthetic_run()
    pr = PartitionedReducer(red.reducers, max_workers=4, pool="threads")
    st = _Card(0.0, n=2)
    pr.card_share, pr.card_place, pr.card_summary = 50.0, "side", st.summary
    r = Runner(pr, space, obj, samp, cfg, str(tmp_path / "run"), log=lambda s: None)
    try:
        assert r._card_lanes() == [0, 1]
        pr.card_summary = lambda: dict(st.summary(), cards=[dict(st.summary()["cards"][0], up=False),
                                                            st.summary()["cards"][1]])
        assert r._card_lanes() == [1], "a card out of the run gets no lane"
        pr.card_summary = lambda: dict(st.summary(), cards=[st.summary()["cards"][0],
                                                            dict(st.summary()["cards"][1], share=0.0)])
        assert r._card_lanes() == [0], "nor a card turned off (--gpu-share 50,0)"
        pr.card_place = "whole"
        assert r._card_lanes() == []
        pr.card_place, pr.card_share = "side", 0.0
        assert r._card_lanes() == []
        pr.card_share = 50.0
        r._repro = object()
        assert r._card_lanes() == [], "a reproduction takes its trials in the history's order"
    finally:
        st.close()
        pr.close()


# ------------------------------------------------------------------------ checkpoint, resume, re-calibration

def _lane_item(r, tag, lane, x=None, asked_at=1):
    x = r.space.default_vector() if x is None else x
    return {"phase": "tpe", "x": x, "cfg": r.space.decode(x), "tag": tag, "draws": [[]], "lane": lane,
            "asked_at": asked_at, "rng_after": {"a": 1}, "rng_before": {"b": 2}}


def test_the_checkpoint_keeps_every_lanes_trials_and_generator(tmp_path):
    """The trials in flight keep their lane, the history's length they were asked at and the generator before
    them, the CPU workers' first.  A resume takes trials of the lanes whose tags are this annulus' and continue
    the history, in any order, and asks again for others.  A search without the lanes takes them tagged from the
    next evaluation, in order."""
    red, space, obj, samp, cfg = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    pr.card_share, pr.card_place = 50.0, "side"
    logs = []
    r = Runner(pr, space, obj, samp, cfg, str(tmp_path / "run"), log=logs.append)
    r.ia, r.history = 0, History(space.ndim)
    for _ in range(5):
        r.history.append(space.default_vector(), 1.0)
    g = r._lane_rng(0, 0)
    g.random(3)
    r._lanes = [{"card": -1, "pend": collections.deque([_lane_item(r, "a1_e6", -1), _lane_item(r, "a1_e8", -1)])},
                {"card": 0, "pend": collections.deque([_lane_item(r, "a1_e5", 0, asked_at=2)])}]
    snap = r._checkpoint_snapshot(False)
    st = json.loads(r._serialize_checkpoint(snap))
    r._lanes = None
    assert [(d["tag"], d["lane"], d["asked_at"]) for d in st["pending"]] == [("a1_e6", -1, 1), ("a1_e8", -1, 1),
                                                                             ("a1_e5", 0, 2)]
    assert st["pending"][0]["rng_before"] == {"b": 2} and "card_shares" not in st["pending"][0]
    assert st["lane_rngs"] == [{"annulus": 0, "card": 0, "state": g.bit_generator.state}]
    r2 = Runner(pr, space, obj, samp, cfg, str(tmp_path / "run"), log=logs.append)
    r2._apply_checkpoint(st, same_frames=False)
    assert r2._lane_rng(0, 0).bit_generator.state == g.bit_generator.state, "the lane's generator goes on"
    assert r2._lane_rng(1, 0).bit_generator.state != g.bit_generator.state, "the next annulus starts its own"
    items = r2._resume_items(lanes=True)
    assert [(it["tag"], it["lane"], it["asked_at"]) for it in items] == [("a1_e6", -1, 1), ("a1_e8", -1, 1),
                                                                         ("a1_e5", 0, 2)], "in flight: 5 + 3"
    r2._resume_pending = st["pending"]
    assert [it["tag"] for it in r2._resume_items()] == ["a1_e6", "a1_e7", "a1_e8"], "tagged afresh, in order"
    for bad in (["a1_e8", "a1_e8"], ["a1_e8", "a1_e9", "a1_e7"], ["a2_e7", "a1_e8"]):    # twice, past 5 + 3, another
        r2._resume_pending = [dict(st["pending"][0], tag=t) for t in bad]
        assert r2._resume_items(lanes=True) == [], bad
    assert sum("do not continue the 5 evaluations of annulus 1: asked again" in ln for ln in logs) == 3


def test_a_recalibration_drops_every_lane_and_puts_the_generators_back(tmp_path):
    """The triggering trial's lane goes back to where it was after that trial, as the run's generator does with
    no card, and each other lane to where it was before its first trial dropped."""
    red, space, obj, samp, cfg = build_synthetic_run()
    r = Runner(PartitionedReducer(red.reducers), space, obj, samp, cfg, str(tmp_path / "run"), log=lambda s: None)
    a, b = np.random.default_rng(1), np.random.default_rng(2)
    a0, b0 = a.bit_generator.state, b.bit_generator.state
    a.random(5)
    b.random(5)

    class Q:
        closed = False

        def close(self):
            self.closed = True
    lanes = [{"card": -1, "rng": a, "q": Q(), "pend": collections.deque([{"tag": "a1_e9", "rng_before": {"x": 0}}])},
             {"card": 0, "rng": b, "q": Q(), "pend": collections.deque([{"tag": "a1_e7", "rng_before": b0}])}]
    r._card_trial_card.update({"a1_e9": -1, "a1_e7": 0})
    assert r._lanes_drop(lanes, trigger=(lanes[0], {"rng_after": a0})) == 2
    assert a.bit_generator.state == a0 and b.bit_generator.state == b0
    assert not lanes[0]["pend"] and not lanes[1]["pend"] and lanes[0]["q"].closed and lanes[1]["q"].closed
    assert not r._card_trial_card


@pytest.mark.slow
def test_a_resume_sends_each_trial_on_its_lane_again(tmp_path):
    """A run stopped with trials in flight on both lanes resumes them on their lanes before asking for anything
    new, and goes on to the end of its budget."""
    class Stop(RunCallback):
        def on_eval(self, runner, rec, inj, clean, is_best):
            if rec.index == 9:
                raise KeyboardInterrupt
    d = str(tmp_path / "run")
    r = _timed_runner(d, g=1.0, T=0.2, cache=False, callbacks=[Stop()], n_iter=[20])
    with pytest.raises(KeyboardInterrupt):
        _run(r)
    st = json.load(open(os.path.join(d, "checkpoint.json")))
    pend = st["pending"]
    assert pend and {p["lane"] for p in pend} == {-1, 0}, pend
    logs = []
    r2 = _timed_runner(d, g=1.0, T=0.2, cache=False, logs=logs, resume=True, n_iter=[20])
    _run(r2)
    recs = [x for x in _records(d) if x["annulus"] == 0]
    seen = {}
    for x in recs:                                 # the first record of each index, as a resume reads them
        seen.setdefault(x["index"], x)
    assert sorted(seen) == list(range(len(seen))) and len(seen) >= 20 - CARD_QUEUE
    after = [seen[i] for i in range(10, len(seen))]
    took = {tuple(np.round(p["x"], 12)): p["lane"] for p in pend}
    back = {tuple(np.round(x["x"], 12)): x["meta"]["trial_card"] for x in after}
    assert all(back.get(k, v) == v for k, v in took.items()), "each on its own lane"
    assert sum(k in back for k in took) >= len([p for p in pend if p["lane"] < 0]), "the CPU workers' all came in"
    assert not [ln for ln in logs if "asked again" in ln], logs


@pytest.mark.slow
def test_a_run_on_the_lanes_reproduces_as_recorded(tmp_path):
    """Its records give each trial's configuration, draws and lane, so a reproduction takes them in the history's
    order, each where it went, and every score comes out as recorded."""
    d = str(tmp_path / "src")
    _run(_timed_runner(d, g=0.5, T=0.05, cache=False, n_iter=[14], n_remeasure=2, batch=3))
    recs = _records(d)
    assert {x["meta"].get("trial_card") for x in recs if x["phase"] != "seed"} == {-1, 0}
    red, space, obj, samp, _ = build_synthetic_run()
    pr = PartitionedReducer(red.reducers, max_workers=4, pool="threads")
    out = str(tmp_path / "rep")
    try:
        Runner.reproduce(d, out, pr, obj, samp, log=lambda s: None).run()
    finally:
        pr.close()
    key = (lambda x: (x["index"], x["phase"], tuple(np.round(x["x"], 12)), x["score"]))
    assert [key(x) for x in _records(out)] == [key(x) for x in recs]
    plan = RecordedRun(d)
    plan.start(0)
    assert [plan.placement_for(x["index"]) for x in recs[1:]] == [("whole", x["meta"]["trial_card"]) for x in recs[1:]]


# ------------------------------------------------------------------------ the placement and the command line

def test_a_new_run_puts_its_cards_on_the_side(tmp_path):
    """A new run's placement is the side, and its checkpoint says so with no share.  A run saved before keeps its
    own, and a resume onto the side from whole trials sends the trials in flight on the CPU workers' lane."""
    red, space, obj, samp, cfg = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    pr.card_share, pr.card_adapt_every = 50.0, 25
    logs = []
    r = Runner(pr, space, obj, samp, cfg, str(tmp_path / "run"), log=logs.append)
    assert "side" in CARD_PLACES and r._card_place() == "side", "a new run"
    r.ia, r.history = 0, None
    st = json.loads(r._serialize_checkpoint(r._checkpoint_snapshot(False)))
    assert st["card_place"] == "side" and "card_shares" not in st
    whole = dict(st, card_place="whole", card_shares=[30.0], card_shares_auto=True)
    r2 = Runner(pr, space, obj, samp, cfg, str(tmp_path / "run"), log=logs.append)
    r2._apply_checkpoint(whole, same_frames=False)
    assert r2._card_place() == "whole" and r2._card_shares_now() == [30.0], "a resumed run keeps its own"
    pr.card_place = "side"
    r3 = Runner(pr, space, obj, samp, cfg, str(tmp_path / "run"), log=logs.append)
    r3._apply_checkpoint(whole, same_frames=False)
    r3.history = History(space.ndim)
    r3._resume_pending = [{"phase": "tpe", "x": list(space.default_vector()), "tag": "a1_e1", "draws": [[]],
                           "rng_after": {}, "card_shares": [30.0]}]
    items = r3._resume_items(lanes=True)
    assert len(items) == 1 and items[0]["card_shares"] is None and "lane" not in items[0]
    assert any("went out with shares of the trials, so they go out again on the CPU workers' lane now" in ln
               for ln in logs), logs
    pr.card_place, pr.card_shares_fixed_before = "whole", [20.0]      # card.json's 20 %, --gpu-share auto
    r4 = Runner(pr, space, obj, samp, cfg, str(tmp_path / "run"), log=logs.append)
    r4._apply_checkpoint(st, same_frames=False)
    assert r4._card_shares_now() == [50.0]
    assert any("the run's cards had lanes of their own (--gpu-place side), and now the share is of the trials "
               "(--gpu-place whole), so it starts at 50 %" in ln for ln in logs), logs


def test_the_cards_line_names_their_lanes():
    line = describe_card({"share": 50.0, "workers": 1, "ready": 1, "place": "side", "rule": "trial",
                          "info": {"name": "Card A"}})
    assert line == "1 worker on Card A, a lane of the search's trials of its own, beside the CPU workers'"
    assert PartitionedReducer.card_queue == CARD_QUEUE == 2


def test_the_command_line_puts_a_new_run_on_the_side_and_keeps_its_queue(tmp_path, monkeypatch):
    """``--gpu-place side`` and ``--gpu-queue auto`` for a new run, in ``card.json``.  A run of whole trials stays
    whole, a record without a placement stays split, and ``--gpu-queue`` is kept once given, a number as much as
    ``auto``, so a run saved with 2 keeps 2."""
    monkeypatch.setattr(cli, "_auto_card_share", lambda place="split": 50.0 if place in ("whole", "side") else 12.0)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def settle(run, extra=()):
        base = ["resume", "--root", str(tmp_path), "--run-dir", str(run)] + list(extra)
        a = cli._build_parser().parse_args(base)
        a._argv = base
        cli._card_for_run(a)
        return a

    new = tmp_path / "new"
    new.mkdir()
    a = settle(new)
    assert (a.gpu_place, a.gpu_share, a.gpu_queue) == ("side", 50.0, "auto")
    d = json.loads((new / "card.json").read_text())
    assert d["place"] == "side" and d["queue"] == "auto"
    red, *_ = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    cli._set_card(pr, a)
    assert pr.card_queue_auto and pr.card_queue == CARD_QUEUE and pr.describe()["card"]["queue"] == "auto"
    a = settle(new, ["--gpu-queue", "3"])
    assert a.gpu_queue == 3 and json.loads((new / "card.json").read_text())["queue"] == 3
    assert settle(new).gpu_queue == 3, "kept"
    cli._set_card(pr, a)
    assert pr.card_place == "side" and pr.card_queue == 3 and pr.card_share == 50.0 and not pr.card_queue_auto
    assert pr.describe()["card"]["place"] == "side" and pr.describe()["card"]["queue"] == 3
    whole = tmp_path / "whole"
    whole.mkdir()
    (whole / "card.json").write_text(json.dumps({"gpu_share": "auto", "gpu_workers": 1, "rule": "trial",
                                                 "adapt_every": 25, "place": "whole", "history": []}))
    a = settle(whole)
    assert (a.gpu_place, a.gpu_queue) == ("whole", "auto")
    assert "queue" not in json.loads((whole / "card.json").read_text()), "nothing changed, nothing written"
    old = tmp_path / "old"
    old.mkdir()
    (old / "card.json").write_text(json.dumps({"gpu_share": "auto", "gpu_workers": 3, "rule": "trial",
                                               "adapt_every": 25, "history": []}))
    assert settle(old).gpu_place == "split"
    a = settle(old, ["--gpu-place", "side"])
    assert a.gpu_place == "side" and json.loads((old / "card.json").read_text())["history"][-1]["previous"]["place"] \
        == "split"
    saved = tmp_path / "saved"                        # on the side with 2 queued, as runs were before 2026-12-08
    saved.mkdir()
    (saved / "card.json").write_text(json.dumps({"gpu_share": "auto", "gpu_workers": 1, "rule": "trial",
                                                 "adapt_every": 25, "place": "side", "queue": 2, "history": []}))
    assert settle(saved).gpu_queue == 2
    assert settle(saved, ["--gpu-queue", "auto"]).gpu_queue == "auto"
    assert json.loads((saved / "card.json").read_text())["queue"] == "auto"
    for bad in ("0", "two"):
        with pytest.raises(SystemExit, match="a whole number of trials from 1, or auto"):
            settle(saved, ["--gpu-queue", bad])


def test_workers_auto_leaves_each_cards_lane_a_worker(monkeypatch):
    """Under ``--gpu-place side`` with cards, ``--workers auto`` is one thread per core less ``--threads-per-job``
    a card (a user's note of 2026-12-06: 47 workers of 48).  A number, another placement or no card leaves it."""
    from klip_tpe import parallel
    monkeypatch.setattr(parallel, "physical_cores", lambda: 96)
    said = []

    def ns(**kw):
        base = dict(workers="auto", gpu_share=50.0, gpu_place="side", gpu_device=None, threads_per_job=2)
        base.update(kw)
        import argparse
        return argparse.Namespace(**base)
    assert cli._resolve_workers(ns(), said.append) == 94
    assert said == ["  --workers auto: 94 of the 96 cores, 2 threads less for the card's lane (--gpu-place side), "
                    "so the CPU workers' lane keeps its pace"]
    assert cli._resolve_workers(ns(gpu_device=["0", "1"]), said.append) == 92
    assert cli._resolve_workers(ns(workers="48"), said.append) == 48
    assert cli._resolve_workers(ns(gpu_place="whole"), said.append) == 96
    assert cli._resolve_workers(ns(gpu_share=0.0), said.append) == 96
    assert cli._resolve_workers(ns(gpu_share=None), said.append) == 96
    assert len(said) == 2


def test_the_trials_in_flight_leave_the_cards_lanes_out(tmp_path, monkeypatch):
    """Under ``--batch auto`` the CPU workers' lane's number moves on its own trials and on the main thread's wait
    for its oldest, a card's trial taken meanwhile not counting as busy, as with no card.  The cards' busy fractions
    are left out, since a card on the side never holds up the CPU workers' trials."""
    red, space, obj, samp, cfg = build_synthetic_run(batch=4, batch_mode="pipeline", batch_auto=True, batch_min=2,
                                                     batch_max=16, batch_adapt_every=2)
    pr = PartitionedReducer(red.reducers, max_workers=4, pool="threads")
    pr.card_share, pr.card_place = 50.0, "side"
    r = Runner(pr, space, obj, samp, cfg, str(tmp_path / "run"), log=lambda s: None)
    r._main_acc = {"wait": 5.0, "wait_cpu": 2.0}
    assert r._batch_measures()["wait"] == 2.0, "the wait for the CPU workers' oldest trial, a card's not counting"
    got = []
    monkeypatch.setattr(R, "batch_step", lambda b, lo, hi, wait, dry=None, cards=None: got.append(cards) or (b, "same"))
    t = [0.0]

    def measures():
        t[0] += 10.0
        return {"t": t[0], "wait": 0.0, "cpu": None,
                "card": {"t": t[0], "cards": [{"busy_s": t[0], "workers": 1, "up": True}]}}
    monkeypatch.setattr(r, "_batch_measures", measures)
    r._main_acc = {"wait": 0.0}
    for _ in range(5):
        r._batch_adapt(0)
    assert got and all(c is None for c in got), got
    pr.close()


# ---------------------------------------------------------------------------------------------------------
# the card's queue under --gpu-queue auto (a user's note of 2026-12-08: the card 55 to 74 % busy on short
# trials with 2 queued)
# ---------------------------------------------------------------------------------------------------------
def test_the_queue_steps_with_the_cards_idle_time():
    from klip_tpe.runner import CARD_QUEUE_MAX, card_queue_step
    assert CARD_QUEUE_MAX == 8
    assert card_queue_step(2, 2, 8, 0.32) == (3, "more"), "idle a third of the time with nothing of its own"
    assert card_queue_step(8, 2, 8, 0.5) == (8, "same"), "no more than the most"
    assert card_queue_step(4, 2, 8, 0.01, 1.6) == (3, "fewer"), "never short, a trial and a half's jobs to spare"
    assert card_queue_step(4, 2, 8, 0.01, 1.4) == (4, "same"), "never short, but too little to spare"
    assert card_queue_step(2, 2, 8, 0.0, 3.0) == (2, "same"), "no fewer than the fewest"
    assert card_queue_step(3, 2, 8, 0.05, 2.0) == (3, "same") and card_queue_step(3, 2, 8, None) == (3, "same")


def test_the_pool_counts_a_cards_idle_time_with_nothing_queued(monkeypatch):
    """A card worker idles only when its card's queue is empty, which the pool counts, and a job beyond the
    workers waits, which it counts too."""
    from klip_tpe import parallel as P
    pool = object.__new__(P.ProcessPool)
    pool.n, pool._busy, pool._waiting, pool.cpu_idle_queued, pool.cpu_idle_dry = 4, 4, [], 0.0, 0.0
    c = P._Card(0, None, 50.0, 2, "card")
    c.ready = 2
    pool._cards = [c]
    t = [100.0]
    monkeypatch.setattr(P.time, "perf_counter", lambda: t[0])
    pool._tick()                                      # the clock starts
    t[0] += 3.0
    pool._tick()                                      # 3 s with both workers idle and nothing queued
    assert c.idle_dry == pytest.approx(6.0) and c.queued == 0.0
    c.out = {1: None}
    t[0] += 2.0
    pool._tick()                                      # one worker busy, the other idle
    assert c.idle_dry == pytest.approx(8.0)
    c.out = {1: None, 2: None, 3: None, 4: None, 5: None}
    t[0] += 1.0
    pool._tick()                                      # both busy, three jobs waiting
    assert c.idle_dry == pytest.approx(8.0) and c.queued == pytest.approx(3.0)
    c.ok = False
    t[0] += 5.0
    pool._tick()
    assert c.idle_dry == pytest.approx(8.0), "a card out of the run counts no idle time"
    s = c.summary(10.0)
    assert s["idle_dry_s"] == pytest.approx(8.0) and s["queued_job_s"] == pytest.approx(3.0)


def test_a_card_that_runs_dry_gets_more_queued(tmp_path, monkeypatch):
    """A card that reduces its trials faster than they are scored runs dry on 2 queued, as on Procyon 8's outer
    annuli, so under ``--gpu-queue auto`` its queue goes up, with a line, each stretch's entry in
    ``card_lanes.jsonl`` gives it, and the checkpoint keeps it for a resume."""
    monkeypatch.setattr(Runner, "LANE_NOTE_EVERY", 5)
    logs = []
    d = str(tmp_path / "run")
    r = _timed_runner(d, g=0.1, T=0.3, logs=logs, n_iter=[40])
    r.reducer.card_queue_auto = True
    score = r._score_images

    def slow_score(*a, **kw):                 # the draws scored on the reduction threads, slower than the card
        time.sleep(0.12)
        return score(*a, **kw)
    r._score_images = slow_score
    _run(r)
    assert any(ln.startswith("[ann 1] lanes: the CPU workers keep 4 trials in flight and the card 2 queued to start "
                             "with, adjusted between 2 and 8 as it runs dry or has trials to spare") for ln in logs), logs
    ups = [ln for ln in logs if re.match(r"\[ann 1\] the card's queue (\d) -> (\d): over the last 5 trials it sat idle "
                                         r"with nothing of its own to do \d+ % of the time", ln)]
    assert ups, [ln for ln in logs if "queue" in ln]
    every = [json.loads(ln) for ln in open(os.path.join(d, "card_lanes.jsonl"))]
    card = [x["lanes"][1] for x in every]
    assert all(e["card"] == 0 and e["queue"] >= 2 and e["idle_dry"] is not None for e in card)
    assert max(e["queue"] for e in card) >= 3 and "queue" not in every[0]["lanes"][0]
    st = json.load(open(os.path.join(d, "checkpoint.json")))
    assert st["lane_queue"] == [{"card": 0, "queue": r._lane_queue[0]}] and r._lane_queue[0] >= 3
    r2 = _timed_runner(d, g=0.1, T=0.3, resume=True)
    r2.reducer.card_queue_auto = True
    assert r2._lane_queue == {0: r._lane_queue[0]}
    assert r2._lane_queue_start(0, [0]) == {0: r._lane_queue[0]}, "a resume goes on from where the queue was"
    r2.reducer.card_queue_auto = False
    assert r2._lane_queue_start(0, [0]) == {0: CARD_QUEUE}, "a number as set starts there"
