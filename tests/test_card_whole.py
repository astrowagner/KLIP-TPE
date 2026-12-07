"""Whole trials on the cards (``PartitionedReducer.card_place = "whole"``, ``--gpu-place whole``).

From a user's note of 2026-11-28, on the card idling in the searches.  Each trial sent the card a share of
its injected draws and kept its clean reduction on the CPU workers, and its score waited for that clean
reduction.  At NOMIC's bin 1 a CPU job took 10 to 18 times a card job, so the card got through its share
of a trial and waited.  A model of the pipeline gave whole trials on the card, the rest wholly on the CPU
workers, 1.2 to 1.45 times the pace.  What must hold:

* a whole trial goes to the card its tag picks, or to the CPU workers, each card taking its share of the
  trials over many, and a run and its resumes pick the same,
* the automatic share moves toward the point where the card and the CPU workers keep pace, from their job
  rates at full load, however long the trials queued (a user's note of 2026-11-29),
* a run of whole trials keeps them, a run saved before keeps the split placement, in its checkpoint and in
  ``card.json``, until asked, and a change of placement starts the automatic share again.  A new run takes
  whole trials from 2026-11-29 and puts its cards on the side from 2026-12-06 (``tests/test_card_side.py``).

``tests/test_card_worker.py`` runs whole trials on its stand-in card.
"""
from __future__ import annotations

import json
import os

import pytest

from klip_tpe import Runner, cli
from klip_tpe.optimizers import History
from klip_tpe.parallel import card_balance_whole, card_trial_pick, describe_card
from klip_tpe.reducer import PartitionedReducer

from conftest import build_synthetic_run


def test_a_whole_trial_goes_where_its_tag_picks():
    tags = [f"a1_e{e}" for e in range(1, 4001)]
    one = [card_trial_pick(t, [50.0]) for t in tags]
    assert one == [card_trial_pick(t, [50.0]) for t in tags], "the tag alone decides"
    assert set(one) == {0, None} and abs(one.count(0) / len(tags) - 0.5) < 0.03
    two = [card_trial_pick(t, [40.0, 35.0]) for t in tags]
    assert abs(two.count(0) / len(tags) - 0.40) < 0.03 and abs(two.count(1) / len(tags) - 0.35) < 0.03
    assert all((k == 0) == (card_trial_pick(t, [40.0]) == 0) for t, k in zip(tags, two)), \
        "the first card's trials are those it would take alone"
    assert card_trial_pick("a1_e1", [100.0]) == 0 and card_trial_pick("a1_e1", [0.0]) is None
    assert card_trial_pick("a1_e1", [0.0, 100.0]) == 1


def test_the_balance_of_whole_trials_follows_the_capacities():
    """card_balance_whole: the share at which the card's jobs a second at full load, over all of them, is its
    part of the jobs, moved by half the ratio in the power and at most a factor 2 a step."""
    # the CPU workers 8 x 10 jobs / 20 s = 4 jobs a second, the card 10 / 10 s = 1: a fifth of the jobs
    new, m = card_balance_whole((10, 20.0, 8), [(10, 10.0, 1)], [20.0])
    assert new == [20.0] and m["cpu_rate"] == 4.0 and m["card_rates"] == [1.0] and m["balanced"] == [20.0]
    assert card_balance_whole((10, 20.0, 8), [(10, 10.0, 1)], [40.0])[0] == [round(40.0 * 0.5 ** 0.5, 1)]
    assert card_balance_whole((10, 20.0, 8), [(10, 10.0, 1)], [20.5])[0] == [20.5], "within the dead band"
    assert card_balance_whole((10, 20.0, 8), [(10, 10.0, 1)], [95.0])[0] == [round(95.0 * 0.5 ** 0.5, 1)], \
        "at most a factor 2 a step, in the power"
    # a card that turns away a fifth of its trials' jobs takes more trials for the same jobs
    assert card_balance_whole((10, 20.0, 8), [(10, 10.0, 1)], [20.0], passed=[0.8])[1]["balanced"] == [25.0]
    # too few jobs on the CPU workers, or on every card: the stretch goes on
    assert card_balance_whole((9, 20.0, 8), [(10, 10.0, 1)], [20.0])[0] is None
    assert card_balance_whole((10, 20.0, 8), [(2, 10.0, 1)], [20.0])[0] is None
    # the cap, the floor, and two cards, each against all of the rates
    assert card_balance_whole((10, 100.0, 1), [(10, 1.0, 1)], [94.0])[0] == [95.0]
    assert card_balance_whole((10, 1.0, 8), [(10, 100.0, 1)], [2.5])[0] == [2.0]
    two, m2 = card_balance_whole((10, 20.0, 8), [(10, 10.0, 1), (10, 10.0, 1)], [50.0, 50.0])
    assert m2["balanced"] == [round(100 / 6, 2)] * 2 and two[0] == two[1] and sum(two) <= 95.0
    assert card_balance_whole((10, 20.0, 8), [(10, 10.0, 1), None], [20.0, 7.0])[0][1] == 7.0


def test_the_balance_of_whole_trials_takes_work_in_cost():
    """With a fourth number, the jobs measured, the first is the work in estimated cost, and the least jobs
    a stretch needs count the jobs, not the work."""
    # the CPU workers 8 x 40 / 80 s = 4 a second, the card 50 / 50 s = 1: a fifth of the work
    new, m = card_balance_whole((40.0, 80.0, 8, 40), [(50.0, 50.0, 1, 5)], [20.0])
    assert new == [20.0] and m["cpu_rate"] == 4.0 and m["card_rates"] == [1.0] and m["balanced"] == [20.0]
    assert card_balance_whole((40.0, 80.0, 8, 9), [(50.0, 50.0, 1, 5)], [20.0])[0] is None, "9 jobs"
    assert card_balance_whole((40.0, 80.0, 8, 40), [(50.0, 50.0, 1, 2)], [20.0])[0] is None, "2 on the card"


def test_the_share_of_whole_trials_settles_however_long_the_queues(tmp_path, monkeypatch):
    """The share settles at the capacities' point, from the cap and without overshoot, while the card's
    trials take 2000 s from dispatch and the CPU workers' 10 s, the queue a share at the cap builds.  The
    rule before followed those times and swung between its floor and its cap (a user's note of
    2026-11-29)."""
    import types
    red, space, obj, samp, cfg = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    pr.card_share, pr.card_adapt_every, pr.card_place = 95.0, 5, "whole"
    logs = []
    r = _runner(pr, space, obj, samp, cfg, str(tmp_path / "run"), logs)
    os.makedirs(r.run_dir, exist_ok=True)
    r.ia, r.history = 0, None
    t = {"cpu": [0, 0.0], "card": [0, 0.0]}

    def counts():
        return {"cards": [{"jobs": t["card"][0], "busy_s": t["card"][1], "workers": 1, "up": True,
                           "marked": t["card"][0], "refused": 0, "memory": 0}],
                "cpu": {"jobs": t["cpu"][0], "busy_s": t["cpu"][1], "workers": 8}}
    monkeypatch.setattr(r, "_card_counts", counts)
    r._card_win = counts()
    seen = []
    for _ in range(12):
        s = r._card_shares_now()[0] / 100.0
        on = int(round(50 * s))                  # 5 trials of 10 jobs: the card 1 s a job, a CPU worker 2 s
        t["card"][0] += on
        t["card"][1] += on * 1.0
        t["cpu"][0] += 50 - on
        t["cpu"][1] += (50 - on) * 2.0
        for k in range(5):
            where = 0 if k < 5 * s else -1
            r._card_adapt(0, types.SimpleNamespace(meta={"trial_card": where}, reduce_s=2000.0 if where == 0 else 10.0))
        seen.append(r._card_shares_now()[0])
    assert all(a >= b for a, b in zip(seen, seen[1:])) and min(seen) >= 19.0, seen
    assert abs(seen[-1] - 20.0) <= 1.5, seen
    lines = [json.loads(ln) for ln in open(os.path.join(r.run_dir, "card_shares.jsonl"))]
    assert lines and all(e["place"] == "whole" and e["balanced"][0] == pytest.approx(20.0, abs=1.5) for e in lines)
    assert lines[0]["cards"][0]["passed"] == 1.0 and lines[0]["cards"][0]["mean_s"] == 2000.0
    assert any(e["cpu"]["mean_s"] == 10.0 for e in lines), "the times from dispatch go on the record"
    said = [ln for ln in logs if "card: share of the trials" in ln]
    assert said[0].startswith("  card: share of the trials 95 % -> 67.2 % over the last 21 trials") and \
        said[0].endswith("jobs a minute at full load card 60, CPU workers 240"), said
    # at 95 % the CPU workers had too few jobs for a rate, so the first stretch ran on until they had 10


def test_the_cards_line_names_whole_trials():
    line = describe_card({"share": 50.0, "workers": 2, "ready": 2, "place": "whole", "rule": "trial",
                          "info": {"name": "Card A"}})
    assert line == "2 workers on Card A, 50 % of the search's trials, each wholly"
    assert "12 % of the search's injected draws" in describe_card({"share": 12.0, "workers": 3, "ready": 3,
                                                                    "info": {"name": "Card A"}})


def _runner(pr, space, obj, samp, cfg, d, logs=None):
    return Runner(pr, space, obj, samp, cfg, d, log=(logs.append if logs is not None else lambda s: None))


def test_a_run_saved_before_keeps_split_trials(tmp_path):
    """A run of whole trials says so in its checkpoint, and a resume keeps them (a new run puts its cards on
    the side since 2026-12-06, tests/test_card_side.py).  A checkpoint without the placement, a run saved before
    2026-11-29, keeps the split one, unless the reducer names one.  A change of placement starts the automatic
    share again, once."""
    red, space, obj, samp, cfg = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    pr.card_share, pr.card_adapt_every = 50.0, 25
    d = str(tmp_path / "run")
    r = _runner(pr, space, obj, samp, cfg, d)
    assert r._card_place() == "side", "a new run"
    pr.card_place = "whole"
    r.ia, r.history, r._card_shares = 0, None, [12.0]
    st = json.loads(r._serialize_checkpoint(r._checkpoint_snapshot(False)))
    assert st["card_place"] == "whole" and st["card_shares"] == [12.0]
    pr.card_place = None
    r2 = _runner(pr, space, obj, samp, cfg, d)
    r2._apply_checkpoint(st, same_frames=False)
    assert r2._card_place() == "whole" and r2._card_shares_now() == [12.0]
    old = {k: v for k, v in st.items() if k != "card_place"}
    r3 = _runner(pr, space, obj, samp, cfg, d)
    r3._apply_checkpoint(old, same_frames=False)
    assert r3._card_place() == "split", "a run saved before 2026-11-29"
    assert pr.card_place is None and pr.card_place_run == "split", "the reducer's own setting is left alone"
    assert r3._card_shares_now() == [12.0], "the same placement keeps the share"
    assert r3._card_trial_where("a1_e5", None) is None, "split trials go out as before"
    logs = []
    pr.card_place = "whole"
    r4 = _runner(pr, space, obj, samp, cfg, d, logs)
    r4._apply_checkpoint(old, same_frames=False)
    assert r4._card_place() == "whole", "asked"
    assert r4._card_shares_now() == [50.0], "a new placement starts the share again"
    assert any("the run's automatic share was of the injected draws, and now it is of the trials" in ln
               and "starts again at 50 %" in ln for ln in logs), logs
    assert r4._card_shares_now() == [50.0] and len([ln for ln in logs if "starts again" in ln]) == 1
    assert r4._card_trial_where("a1_e5", [50.0]) == (0 if card_trial_pick("a1_e5", [50.0]) == 0 else -1)
    pr.card_share = 0.0
    assert r4._card_trial_where("a1_e5", None) is None, "no card, nothing to place"


def test_the_command_line_keeps_a_runs_placement(tmp_path, monkeypatch):
    """``--gpu-place``: ``side`` for a new run (``whole`` from 2026-11-29 to 2026-12-06), ``split`` for a
    ``card.json`` written before 2026-11-29, a change recorded with the time, and the automatic share starting at
    50 % of the trials."""
    monkeypatch.setattr(cli, "_auto_card_share", lambda place="split": 50.0 if place in ("whole", "side") else 12.0)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def settle(run, extra=()):
        base = ["resume", "--root", str(tmp_path), "--run-dir", str(run)] + list(extra)
        a = cli._build_parser().parse_args(base)
        a._argv = base
        cli._card_for_run(a)
        return a

    new = tmp_path / "run_new"
    new.mkdir()
    a = settle(new)
    assert (a.gpu_place, a.gpu_share, a.gpu_adapt) == ("side", 50.0, 25)
    assert json.loads((new / "card.json").read_text())["place"] == "side"
    old = tmp_path / "run_old"
    old.mkdir()
    rec = old / "card.json"
    rec.write_text(json.dumps({"gpu_share": "auto", "gpu_workers": 3, "rule": "trial", "adapt_every": 25,
                               "history": []}))
    a = settle(old)
    assert (a.gpu_place, a.gpu_share) == ("split", 12.0)
    assert "place" not in json.loads(rec.read_text()), "nothing changed, nothing written"
    a = settle(old, ["--gpu-place", "whole"])
    assert (a.gpu_place, a.gpu_share) == ("whole", 50.0)
    d = json.loads(rec.read_text())
    assert d["place"] == "whole" and d["history"][-1]["previous"]["place"] == "split"
    assert settle(old).gpu_place == "whole", "kept from then on"
    red, *_ = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    cli._set_card(pr, a)
    assert pr.card_place == "whole" and pr.card_share == 50.0
    b = cli._build_parser().parse_args(["resume", "--root", str(tmp_path), "--run-dir", str(old)])
    cli._set_card(pr, b)
    assert pr.card_place is None, "a command that settles no card leaves the run's own"


def test_auto_starts_whole_trials_at_50(monkeypatch):
    import importlib.util
    from klip_tpe import parallel, reducer
    find = importlib.util.find_spec
    monkeypatch.setattr(parallel, "card_present", lambda: True)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object() if name == "cupy" else find(name, *a))
    monkeypatch.setattr(reducer, "_gpu_card_factory", lambda: object())
    assert cli._auto_card_share("whole") == cli.AUTO_TRIAL_SHARE == 50.0
    assert cli._auto_card_share("side") == 50.0, "the side's number only turns the card on"
    assert cli._auto_card_share("split") == cli._auto_card_share() == cli.AUTO_CARD_SHARE
    monkeypatch.setattr(parallel, "card_present", lambda: False)
    assert cli._auto_card_share("whole") == 0.0 and cli._auto_card_share("side") == 0.0


@pytest.mark.parametrize("n", [1, 3])
def test_a_whole_trials_calls_carry_one_cards_share(tmp_path, n):
    """The calls of a trial on card 1 of two carry all of card 1's share and the trial's every tag, its
    clean one first.  A trial on the CPU workers carries none."""
    red, space, obj, samp, cfg = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    pr.card_share, pr.card_device, pr.card_place = [40.0, 35.0], ["A", "B"], "whole"
    r = _runner(pr, space, obj, samp, cfg, str(tmp_path / "run"))
    r.ia = 0
    seen = []
    r._reduce = lambda cfg_, srcs, tag="", **kw: seen.append((tag, kw))
    cfg_ = space.decode(space.default_vector())
    draws = [[] for _ in range(n)]
    tags = {k: next(f"a1_e{e}" for e in range(1, 999) if card_trial_pick(f"a1_e{e}", [40.0, 35.0]) == k)
            for k in (1, None)}
    for fn in r._trial_calls(cfg_, draws, tags[1]):
        fn()
    group = [t for t, _ in seen]
    assert group[0].endswith("_clean") and len(group) == n + 1
    assert all(kw == {"card": True, "card_group": group, "card_shares": [0.0, 100.0]} for _, kw in seen), seen
    assert r._card_trial_card.pop(tags[1]) == 1
    seen.clear()
    for fn in r._trial_calls(cfg_, draws, tags[None]):
        fn()
    assert len(seen) == n + 1 and all(kw == {} for _, kw in seen), seen
    assert r._card_trial_card.pop(tags[None]) == -1


def test_the_share_of_whole_trials_weighs_the_jobs_by_their_cost(tmp_path):
    """The work is the jobs' estimated cost when nearly all have one, so a stretch that gave the card the
    heavy jobs and one that gave it the light ones measure the same capacities.  Counted, the jobs gave a
    balance of 2.4 % and then 71 %.  A NOMIC search's 25-trial stretches went 27, 39, 40, 14 and 47 % (a
    user's note of 2026-11-30).  The jobs turned away count by their cost too, and without enough costs
    the jobs are counted as before."""
    red, space, obj, samp, cfg = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    pr.card_share, pr.card_adapt_every, pr.card_place = 30.0, 25, "whole"
    logs = []
    r = _runner(pr, space, obj, samp, cfg, str(tmp_path / "run"), logs)
    os.makedirs(r.run_dir, exist_ok=True)
    r.ia, r.history = 0, None

    def counts(card, cpu, lost=0.0, cpu_costed=None):
        # (jobs, cost, seconds) on each side, the card at 1 s a unit of cost and a CPU worker at 2 s
        n_cost = cpu[0] if cpu_costed is None else cpu_costed
        return {"cards": [{"jobs": card[0], "busy_s": card[2], "workers": 1, "up": True, "marked": card[0],
                           "refused": 0, "memory": 0, "cost": card[1], "cost_busy_s": card[2],
                           "cost_jobs": card[0], "marked_cost": card[1] + lost, "lost_cost": lost}],
                "cpu": {"jobs": cpu[0], "busy_s": cpu[2], "workers": 8, "cost": cpu[1] * n_cost / max(cpu[0], 1),
                        "cost_busy_s": cpu[2] * n_cost / max(cpu[0], 1), "cost_jobs": n_cost}}

    def stretch(now, win):
        r._card_since = 25
        r._card_adapt_whole(0, now, win)
        return json.loads(open(os.path.join(r.run_dir, "card_shares.jsonl")).read().splitlines()[-1])

    zero = counts((0, 0.0, 0.0), (0, 0.0, 0.0))
    one = counts((5, 50.0, 50.0), (40, 40.0, 80.0))       # the card 5 heavy jobs, the CPU workers 40 light
    e = stretch(one, zero)
    assert e["units"] == "cost" and e["balanced"] == [20.0] and e["shares"] == [24.5]
    assert e["cpu"]["rate"] == 4.0 and e["cards"][0]["rate"] == 1.0 and e["cards"][0]["cost"] == 50.0
    assert e["cpu"]["jobs"] == 40 and e["cpu"]["cost_jobs"] == 40 and e["cards"][0]["passed"] == 1.0
    assert logs[-1] == ("  card: share of the trials 30 % -> 24.5 % over the last 25 trials, at full load the card "
                        "did 0.25 times the CPU workers' work, by the jobs' estimated cost"), logs[-1]
    two = counts((45, 90.0, 90.0), (50, 140.0, 280.0))    # then 40 light ones, and 10 heavy ones
    e = stretch(two, one)
    assert e["balanced"] == [20.0] and e["shares"] == [22.1], "the same capacities, whatever the mix"
    # half the work of the card's trials went back to the CPU workers: twice the trials for the same work
    three = counts((55, 100.0, 100.0), (60, 160.0, 320.0), lost=10.0)
    e = stretch(three, two)
    assert e["cards"][0]["passed"] == 0.5 and e["balanced"] == [40.0]
    # under nine in ten of the CPU workers' jobs with a cost: the jobs are counted
    four = counts((65, 110.0, 110.0), (80, 200.0, 360.0), lost=10.0, cpu_costed=70)
    e = stretch(four, three)
    assert e["units"] == "jobs" and logs[-1].endswith("jobs a minute at full load card 60, CPU workers 240"), logs[-1]


def test_trials_in_flight_take_the_share_of_a_new_placement(tmp_path):
    """A resume that changes the placement sends the trials in flight with the share of the moment, of the
    new kind.  They had kept their old shares, and a resume from split to whole read 24 % of the injected
    draws as 24 % of the trials (a user's note of 2026-11-30).  The same placement keeps them."""
    red, space, obj, samp, cfg = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    pr.card_share, pr.card_adapt_every = 50.0, 25
    d = str(tmp_path / "run")
    r = _runner(pr, space, obj, samp, cfg, d)
    r.ia, r.history, r._card_shares = 0, None, [24.0]
    st = json.loads(r._serialize_checkpoint(r._checkpoint_snapshot(False)))
    old = {k: v for k, v in st.items() if k != "card_place"}     # a split run, saved before 2026-11-29
    x = space.default_vector()
    flight = [{"phase": "tpe", "x": list(x), "tag": f"a1_e{k}", "draws": [[]], "rng_after": None,
               "card_shares": [24.0 if k % 2 else 21.9]} for k in (1, 2, 3)]

    def resumed(place, ckpt):
        logs = []
        pr.card_place = place
        q = _runner(pr, space, obj, samp, cfg, d, logs)
        q._apply_checkpoint(ckpt, same_frames=False)
        q._resumed, q.ia, q.history = True, 0, History(len(x))
        q._resume_pending = [dict(f) for f in flight]
        return q, q._resume_items(), logs

    q, items, logs = resumed("whole", old)
    assert q._card_place_moved() and [it["card_shares"] for it in items] == [None] * 3
    assert any("the 3 trial(s) in flight went out with shares of the injected draws, so they go out again with "
               "the share of the trials now" in ln for ln in logs), logs
    assert q._card_shares_now() == [50.0], "the share of the trials starts again"
    q, items, logs = resumed(None, old)
    assert not q._card_place_moved() and [it["card_shares"] for it in items] == [[24.0], [21.9], [24.0]]
    assert not any("in flight went out" in ln for ln in logs)


def test_the_cards_lines_give_the_share_a_resumed_run_left(tmp_path):
    """A resumed run's trials go out at the automatic share where it left it, and the pool's lines on the
    cards give that share.  They gave the share as set, 50 % of the trials on a NOMIC run left at 34.2 %
    (a user's note of 2026-11-30).  A share that starts again, at another placement, is the one as set."""
    red, space, obj, samp, cfg = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    pr.card_share, pr.card_adapt_every, pr.card_place = 50.0, 25, "whole"
    pr.card_factory = lambda r: object()
    d = str(tmp_path / "run")
    r = _runner(pr, space, obj, samp, cfg, d)
    r.ia, r.history, r._card_shares = 0, None, [34.2]
    st = json.loads(r._serialize_checkpoint(r._checkpoint_snapshot(False)))
    q = _runner(pr, space, obj, samp, cfg, d)
    q._apply_checkpoint(st, same_frames=False)
    q._resumed = True
    q._card_place_sync()
    assert pr.card_shares_run == [34.2] and list(pr._card_spec().shares) == [34.2]
    line = describe_card({"share": 34.2, "workers": 1, "ready": 1, "place": "whole", "info": {"name": "Card A"}})
    assert line == "1 worker on Card A, 34.2 % of the search's trials, each wholly"
    assert q._card_shares_now() == [34.2], "the trials go out at the same share"
    pr.card_place = "split"
    q2 = _runner(pr, space, obj, samp, cfg, d)
    q2._apply_checkpoint(st, same_frames=False)
    q2._resumed = True
    q2._card_place_sync()
    assert pr.card_shares_run is None and list(pr._card_spec().shares) == [50.0]
    fresh = _runner(pr, space, obj, samp, cfg, str(tmp_path / "new"))
    fresh._card_place_sync()
    assert pr.card_shares_run is None, "a new run starts at the share as set"


def test_a_stretch_that_leaves_the_cpu_workers_idle_takes_their_rate_at_full_load(tmp_path):
    """Workers mostly idle run each job alone on the cores, about 3 times as fast, so a stretch in which the card
    held the search up read the CPU workers at 3 times their rate at full load.  On a NOMIC search the balanced
    share fell to 22 % twice so (a user's note of 2026-11-30).  Such a stretch takes their rate from the last
    stretch that kept them busy at least 80 % of their worker-seconds, and the first ones take their own."""
    red, space, obj, samp, cfg = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    pr.card_share, pr.card_adapt_every, pr.card_place = 30.0, 25, "whole"
    logs = []
    r = _runner(pr, space, obj, samp, cfg, str(tmp_path / "run"), logs)
    os.makedirs(r.run_dir, exist_ok=True)
    r.ia, r.history = 0, None

    def counts(t, card, cpu, idle):
        # (jobs, cost, seconds) on each side, the CPU workers' idle worker-seconds, and the time
        return {"t": t, "cards": [{"jobs": card[0], "busy_s": card[2], "workers": 1, "up": True, "marked": card[0],
                                   "refused": 0, "memory": 0, "cost": card[1], "cost_busy_s": card[2],
                                   "cost_jobs": card[0], "marked_cost": card[1], "lost_cost": 0.0}],
                "cpu": {"jobs": cpu[0], "busy_s": cpu[2], "workers": 8, "cost": cpu[1], "cost_busy_s": cpu[2],
                        "cost_jobs": cpu[0], "idle_dry_s": idle}}

    def stretch(now, win):
        r._card_since = 25
        r._card_adapt_whole(0, now, win)
        return json.loads(open(os.path.join(r.run_dir, "card_shares.jsonl")).read().splitlines()[-1])

    zero = counts(0.0, (0, 0.0, 0.0), (0, 0.0, 0.0), 0.0)
    # 100 s, the CPU workers busy 95 % of their 800 worker-seconds at 2 s a unit of cost: 4 a second
    one = counts(100.0, (5, 50.0, 50.0), (40, 380.0, 760.0), 40.0)
    e = stretch(one, zero)
    assert e["cpu"]["load"] == 0.95 and not e["cpu"]["carried"] and e["cpu"]["rate"] == 4.0
    assert e["balanced"] == [20.0] and r._card_cpu_full == ("cost", 4.0)
    # 100 s more, the card holding the search up: the CPU workers busy 20 %, their jobs 3 times as fast
    two = counts(200.0, (10, 100.0, 100.0), (50, 620.0, 920.0), 680.0)
    e = stretch(two, one)
    assert e["cpu"]["load"] == 0.2 and e["cpu"]["carried"] and e["cpu"]["measured"] == 12.0
    assert e["cpu"]["rate"] == 4.0 and e["balanced"] == [20.0], "not 7.7 %"
    assert logs[-1].endswith("the CPU workers' rate from their last stretch at full load, this one keeping them "
                             "20 % busy"), logs[-1]
    assert r._card_cpu_full == ("cost", 4.0), "a stretch at light load keeps the rate at full load"
    # a runner that has measured no stretch at full load takes the stretch's own
    logs2 = []
    q = _runner(pr, space, obj, samp, cfg, str(tmp_path / "run"), logs2)
    q.ia, q.history = 0, None
    q._card_shares, q._card_since = [30.0], 25
    q._card_adapt_whole(0, two, one)
    assert q._card_cpu_full is None and logs2[-1].endswith("the CPU workers 20 % busy and no rate of theirs at full "
                                                           "load yet"), logs2[-1]


def test_the_kept_cpu_rate_starts_over_at_an_annulus_in_jobs_and_goes_on_in_cost(tmp_path):
    """An annulus' jobs differ in size from the last one's, so a rate in jobs starts over there, while the cost
    estimate scales with the job (a user's answer of 2026-12-01 to the GitHub agent's question)."""
    red, space, obj, samp, cfg = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    pr.card_share, pr.card_adapt_every, pr.card_place = 30.0, 25, "whole"
    r = _runner(pr, space, obj, samp, cfg, str(tmp_path / "run"), [])
    r._card_cpu_full = ("cost", 4.0)
    r._mark_card()
    assert r._card_cpu_full == ("cost", 4.0)
    r._card_cpu_full = ("jobs", 0.4)
    r._mark_card()
    assert r._card_cpu_full is None


def test_a_card_whose_share_must_come_down_steps_toward_the_cpu_workers():
    cpu = (100.0, 100.0, 8, 20)                       # the CPU workers: 8 a second
    card = (40.0, 10.0, 1, 10)                        # the card: 4 a second, balanced at 33.3 %
    new, m = card_balance_whole(cpu, [card], [20.0], cpu_rate=8.0)
    assert new[0] > 20.0 and m["stepped"] == [False]
    new, m = card_balance_whole(cpu, [card], [20.0], cpu_rate=8.0, step_down=[True])
    assert new == [15.0] and m["stepped"] == [True], "a step down, though the balance asks for more"
    new, m = card_balance_whole(cpu, [(4.0, 10.0, 1, 10)], [40.0], cpu_rate=8.0, step_down=[True])
    assert new == [28.3] and m["stepped"] == [True], "the balance's own move, where it is the larger"
    new, m = card_balance_whole(cpu, [card], [4.0], cpu_rate=8.0, step_down=[True])
    assert new == [2.0] and m["stepped"] == [True], "never under the floor"
    new, m = card_balance_whole(cpu, [card], [2.0], cpu_rate=8.0, step_down=[True])
    assert new == [2.0] and m["stepped"] == [False]


def test_a_card_kept_busy_beside_idle_cpu_workers_gives_them_trials(tmp_path):
    """On NOMIC's annulus 6 the card was 97 to 101 % busy, beside CPU workers 16 to 44 % busy whose rate was
    carried from a stretch on coarse bins, and it kept 64 to 73 % of the trials while it held the search up (a
    user's note of 2026-12-02).  Such a card's share steps toward the CPU workers until they are busy enough for
    their rate to be measured again."""
    red, space, obj, samp, cfg = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    pr.card_share, pr.card_adapt_every, pr.card_place = 30.0, 25, "whole"
    logs = []
    r = _runner(pr, space, obj, samp, cfg, str(tmp_path / "run"), logs)
    os.makedirs(r.run_dir, exist_ok=True)
    r.ia, r.history = 0, None

    def counts(t, card, cpu, idle):
        # (jobs, cost, seconds) on each side, the CPU workers' idle worker-seconds, and the time
        return {"t": t, "cards": [{"jobs": card[0], "busy_s": card[2], "workers": 1, "up": True, "marked": card[0],
                                   "refused": 0, "memory": 0, "cost": card[1], "cost_busy_s": card[2],
                                   "cost_jobs": card[0], "marked_cost": card[1], "lost_cost": 0.0}],
                "cpu": {"jobs": cpu[0], "busy_s": cpu[2], "workers": 8, "cost": cpu[1], "cost_busy_s": cpu[2],
                        "cost_jobs": cpu[0], "idle_dry_s": idle}}

    def stretch(now, win):
        r._card_since = 25
        r._card_adapt_whole(0, now, win)
        return json.loads(open(os.path.join(r.run_dir, "card_shares.jsonl")).read().splitlines()[-1])

    zero = counts(0.0, (0, 0.0, 0.0), (0, 0.0, 0.0), 0.0)
    one = counts(100.0, (5, 50.0, 50.0), (40, 380.0, 760.0), 40.0)       # full load: the CPU workers at 4
    e = stretch(one, zero)
    assert e["shares"] == [24.5] and e["span_s"] == 100.0 and e["cards"][0]["busy"] == 0.5
    assert not e["cards"][0]["stepped"]
    # the card busy all 100 s at 3.5 a second, the CPU workers 20 % busy: the balance on their carried rate asks
    # 46.7 %, and the share steps down instead
    two = counts(200.0, (15, 400.0, 150.0), (50, 460.0, 920.0), 680.0)
    e = stretch(two, one)
    assert e["cpu"]["carried"] and e["cpu"]["load"] == 0.2 and e["balanced"] == [46.67]
    assert e["cards"][0]["busy"] == 1.0 and e["cards"][0]["stepped"] and e["shares"] == [19.5]
    assert logs[-1].endswith("Busy the card 100 % of the stretch while the CPU workers had room, its share steps at "
                             "least 5 points toward them"), logs[-1]
    # once the CPU workers are busy again, the balance on their fresh rate takes over
    three = counts(300.0, (25, 750.0, 250.0), (90, 860.0, 1680.0), 720.0)
    e = stretch(three, two)
    assert e["cpu"]["load"] == 0.95 and not e["cpu"]["carried"] and not e["cards"][0]["stepped"]
    assert e["shares"][0] > 19.5


def test_auto_after_a_share_as_set_goes_on_from_that_share(tmp_path):
    """A resume at a share as set left the automatic share of the run's last re-balance in the checkpoint, and a
    later ``--gpu-share auto`` went back to it, 64.1 % on a NOMIC run kept at 20 % (a user's note of 2026-12-05).
    The checkpoint keeps the share in use and whether it is automatic, and the automatic share goes on from a
    share as set within its bounds.  A checkpoint saved before then holds no kind, and ``card.json`` gives the
    number the command line turned ``auto`` on from."""
    from klip_tpe.runner import _shares_within
    red, space, obj, samp, cfg = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    pr.card_factory, pr.card_place = (lambda r: object()), "whole"
    d = str(tmp_path / "run")

    def resumed(st):
        logs = []
        q = _runner(pr, space, obj, samp, cfg, d, logs)
        q._apply_checkpoint(st, same_frames=False)
        q._resumed = True
        q._card_place_sync()
        return q, logs

    # at a fixed 20 %, the state still holding the last automatic share
    pr.card_share, pr.card_adapt_every = 20.0, 0
    r = _runner(pr, space, obj, samp, cfg, d)
    r.ia, r.history, r._card_shares = 0, None, [64.1]
    st = json.loads(r._serialize_checkpoint(r._checkpoint_snapshot(False)))
    assert st["card_shares"] == [20.0] and st["card_shares_auto"] is False
    q, logs = resumed(st)
    assert q._card_shares_now() is None and pr.card_shares_run is None, "a share as set stays as set"
    # the resume that turns auto on goes on from 20 %
    pr.card_share, pr.card_adapt_every = 50.0, 25
    q, logs = resumed(st)
    assert pr.card_shares_run == [20.0] and list(pr._card_spec().shares) == [20.0]
    assert q._card_shares_now() == [20.0]
    assert any("share auto of the trials" in ln and "at 20 %, from the share as set the run has been at, re-balanced"
               in ln for ln in logs), logs
    st2 = json.loads(q._serialize_checkpoint(q._checkpoint_snapshot(False)))
    assert st2["card_shares"] == [20.0] and st2["card_shares_auto"] is True
    q2, logs2 = resumed(st2)
    assert q2._card_shares_now() == [20.0] and any("at 20 %, the automatic share where the run left it" in ln
                                                    for ln in logs2), logs2
    # a checkpoint saved before 2026-12-06: the stale automatic share, unless card.json gives the number
    old = {k: v for k, v in st.items() if k != "card_shares_auto"}
    old["card_shares"] = [64.1]
    q3, logs3 = resumed(old)
    assert q3._card_shares_now() == [64.1], "no record of the share as set"
    pr.card_shares_fixed_before = [20.0]
    q4, logs4 = resumed(old)
    assert pr.card_shares_run == [20.0] and q4._card_shares_now() == [20.0]
    assert any("at 20 %, from the share as set the run has been at (card.json)" in ln for ln in logs4), logs4
    pr.card_shares_fixed_before = None
    # within the automatic share's bounds, and nothing kept without a card
    pr.card_share, pr.card_adapt_every = 0.5, 0
    low = json.loads(r._serialize_checkpoint(r._checkpoint_snapshot(False)))
    assert low["card_shares"] == [0.5] and low["card_shares_auto"] is False
    pr.card_share, pr.card_adapt_every = 50.0, 25
    assert resumed(low)[0]._card_shares_now() == [2.0], "the floor, so the card's speed is measured"
    assert _shares_within([60.0, 60.0]) == [47.5, 47.5] and _shares_within([30.0, 120.0]) == [21.9, 73.1]
    pr.card_share, pr.card_adapt_every = 0.0, 0
    none = json.loads(r._serialize_checkpoint(r._checkpoint_snapshot(False)))
    assert "card_shares" not in none and "card_shares_auto" not in none, "no card, no share to go on from"


def test_a_checkpoint_before_the_first_trial_keeps_the_share_the_trials_go_out_at(tmp_path):
    """Under the automatic share, a checkpoint taken before a resumed process' first trial keeps the share the run
    goes on from, a share as set within the automatic share's bounds, not the checkpoint's as it stood (a note from
    the GitHub agent, 2026-12-06)."""
    red, space, obj, samp, cfg = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    pr.card_place = "whole"
    d = str(tmp_path / "run")
    pr.card_share, pr.card_adapt_every = 0.5, 0
    r = _runner(pr, space, obj, samp, cfg, d)
    r.ia, r.history = 0, None
    low = json.loads(r._serialize_checkpoint(r._checkpoint_snapshot(False)))
    assert low["card_shares"] == [0.5] and low["card_shares_auto"] is False
    pr.card_share, pr.card_adapt_every = 50.0, 25
    q = _runner(pr, space, obj, samp, cfg, d)
    q._apply_checkpoint(low, same_frames=False)
    assert q._card_shares_saved() == ([2.0], True), "before the first trial: the floor the trials go out at"
    assert q._card_shares_now() == [2.0] and q._card_shares_saved() == ([2.0], True)
    fresh = _runner(pr, space, obj, samp, cfg, str(tmp_path / "new"))
    assert fresh._card_shares_saved() == (None, True), "a new run starts at the share as set"


def test_turning_auto_on_in_a_run_at_a_number_gives_that_number(tmp_path, monkeypatch):
    """``card.json`` holds a run's share as set, so a command line that turns ``auto`` on passes it to the
    reducer (``card_shares_fixed_before``) for the automatic share to go on from, once."""
    monkeypatch.setattr(cli, "_auto_card_share", lambda place="split": 50.0 if place == "whole" else 12.0)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    run = tmp_path / "run"
    run.mkdir()
    (run / "card.json").write_text(json.dumps({"gpu_share": 20.0, "gpu_workers": 1, "rule": "trial",
                                               "place": "whole", "history": []}))

    def settle(extra=()):
        base = ["resume", "--root", str(tmp_path), "--run-dir", str(run)] + list(extra)
        a = cli._build_parser().parse_args(base)
        a._argv = base
        cli._card_for_run(a)
        return a

    red, *_ = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    a = settle()
    assert (a.gpu_share, a.gpu_adapt, a.gpu_share_before) == (20.0, 0, None), "the number kept"
    a = settle(["--gpu-share", "auto"])
    assert (a.gpu_share, a.gpu_adapt, a.gpu_share_before) == (50.0, 25, 20.0)
    cli._set_card(pr, a)
    assert pr.card_shares_fixed_before == [20.0] and pr.card_share == 50.0
    a = settle()
    assert a.gpu_share_before is None, "card.json says auto from then on"
    cli._set_card(pr, a)
    assert pr.card_shares_fixed_before is None
