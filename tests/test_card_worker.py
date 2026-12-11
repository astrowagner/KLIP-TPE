"""The card workers in the pool (PartitionedReducer.card_share, parallel.CardSpec).

Under the "split" placement (``card_place``, that of runs started before 2026-11-29, whose whole
trials are tested at this file's end and in tests/test_card_whole.py, and the cards' own lanes of the default
since 2026-12-06 at its end and in tests/test_card_side.py) a share of the search's injected draws goes to card worker
processes with their own queue, picked by a hash of the job's tag, so a run and its resumes send the
same jobs there.  Each trial sends the card the lowest-hash share of its jobs (the "trial" rule, since
2026-11-15), or each job goes by its own slot (the "job" rule, which a run started before keeps).  Here a stand-in card
runs the CPU reducer in those processes: its images are the CPU's to the bit, so a run with it
must give the CPU-only run's scores, and every draw's partitions on the card must be the ones the
rule picked.  When the card cannot start, fails jobs, or a worker dies, its jobs go back to the
CPU workers and the run goes on without it.  The card the workers use (``--gpu-device``) and the
rule stay with the run in ``card.json``, and each annulus' line gives the card's busy fraction.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
import types

import numpy as np
import pytest

from klip_tpe import RunConfig, Runner, ValidationConfig, cli
from klip_tpe.parallel import card_assign, card_balance, card_picks, card_slot, card_trial_pick, describe_card
from klip_tpe.reducer import PartitionedReducer

from conftest import build_synthetic_run

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="the card workers are forked")

SHARE = 50.0


class StandIn:
    """A card reducer that runs the CPU reducer (the same bits)."""

    fail_warm = False
    fail_every_job = False
    die_on_job = 0

    def __init__(self, r):
        self.r, self.n = r, 0

    @classmethod
    def from_cpu(cls, r):
        return cls(r)

    def warm(self):
        if self.fail_warm:
            raise RuntimeError("no card here")
        return {"name": "stand-in card", "driver": "0.0"}

    def supports(self, req):
        return req.stage == "reduce" and not req.fm_sources and not req.k_scan and not req.extras

    def reduce(self, req):
        self.n += 1
        if self.die_on_job and self.n >= self.die_on_job:
            os._exit(3)
        if self.fail_every_job:
            raise RuntimeError("card job failed")
        return self.r.reduce(req)


class NoWarm(StandIn):
    fail_warm = True


class Broken(StandIn):
    fail_every_job = True


class Dies(StandIn):
    die_on_job = 2


class OutOfMemoryError(Exception):
    """CuPy's name for it, which the worker recognizes without importing CuPy."""


class Seen(StandIn):
    """A stand-in card that reports the card its worker was given."""

    def warm(self):
        return {"name": "stand-in card", "driver": "0.0", "cvd": os.environ.get("CUDA_VISIBLE_DEVICES")}


class Hungry(StandIn):
    """A card whose workers are each held to a share of its memory, and on which the jobs in
    the lowest fifth of the card's slots need more than that share."""

    def limit_memory(self, workers, fraction=0.9):
        return int(fraction * 96e9 / workers)

    def after_job(self):
        pass

    def reduce(self, req):
        if card_slot(req.tag) < SHARE * 0.4:
            raise OutOfMemoryError("Out of memory allocating 22,155,776,512 bytes (allocated so far: 17 GB)")
        return self.r.reduce(req)


def _run(tmp_path, name, factory=None, share=SHARE, rule="trial", devices=None, adapt=0, place="split", n_iter=10):
    red, space, obj, samp, _ = build_synthetic_run()
    pr = PartitionedReducer(red.reducers, max_workers=4, pool="processes")
    if factory is not None:
        pr.card_share, pr.card_workers, pr.card_factory, pr.card_rule = share, 2, factory, rule
        pr.card_device, pr.card_adapt_every, pr.card_place = devices, adapt, place
    cfg = RunConfig(ann_edges=[8, 30], n_iter=[n_iter], n_init=4, seed=11, defaults={"k_klip": 5},
                    n_remeasure=2, batch=2, validation=ValidationConfig(n_top=1, n_valid=1))
    logs = []
    run_dir = str(tmp_path / name)
    try:
        Runner(pr, space, obj, samp, cfg, run_dir, log=logs.append).run()
    finally:
        pr.close()
    recs = [json.loads(ln) for ln in open(os.path.join(run_dir, "results.jsonl")) if ln.strip()]
    return recs, logs, run_dir


def _scores(recs):
    return [(r["annulus"], r["index"], r["score"], r["raw_score"]) for r in recs]


def _trial_jobs(r):
    """A record's draws' jobs, ``{(draw, partition): tag}``, as the runner tagged them."""
    draws = r["meta"].get("draw_card") or [[]] * int(r["meta"].get("draw_n") or 1)
    ev = r["phase"] if r["phase"] in ("seed", "reseed") else f"e{r['index'] + 1}"
    return draws, {(j, pid): f"a{r['annulus'] + 1}_{ev}_d{j + 1}_inj_{pid}"
                   for j in range(len(draws)) for pid in r["meta"]["selected"]}


def _picked(tags, rule):
    return card_picks(tags, SHARE) if rule == "trial" else {t for t in tags if card_slot(t) < SHARE}


def _cards_of(r):
    """Each draw's partitions on each card, ``{(draw, partition): card}``, from a record."""
    out = {}
    for j, got in enumerate(r["meta"].get("draw_card") or []):
        for pid in got:
            out[(j, pid)] = int((r["meta"].get("draw_card_index") or [{}] * (j + 1))[j].get(pid, 0))
    return out


@pytest.fixture(scope="module")
def cpu_only(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("card"), "cpu")


@pytest.mark.slow
@pytest.mark.parametrize("rule", ["trial", "job"])
def test_the_card_takes_the_share_its_rule_picks_and_changes_no_score(tmp_path, cpu_only, rule):
    recs, logs, run_dir = _run(tmp_path, "card", StandIn.from_cpu, rule=rule)
    assert _scores(recs) == _scores(cpu_only[0]), "the stand-in card gives the CPU's bits"
    on, off = 0, 0
    for r in recs:
        draws, jobs = _trial_jobs(r)
        picked = _picked(list(jobs.values()), rule)
        for (j, pid), tag in jobs.items():
            want = tag in picked
            assert (pid in draws[j]) == want, (tag, draws[j])
            on, off = on + want, off + (not want)
        if rule == "trial" and jobs:            # no trial sends the card more than its share, rounded up
            assert len(picked) <= math.ceil(SHARE * len(jobs) / 100.0)
    assert on and off
    assert any("card: 2 workers on stand-in card (driver 0.0), 50 % of the search's injected draws" in ln
               for ln in logs), logs
    setup = json.load(open(os.path.join(run_dir, "run_setup.json")))
    assert setup["reducer"]["card"] == {"share": SHARE, "workers": 2, "rule": rule, "place": "split"}
    card = json.load(open(os.path.join(run_dir, "final_results.json")))["card"]
    assert card["up"] and card["jobs"] == on and 0 < card["busy_fraction"] < 1 and card["rule"] == rule
    assert card["marked"] == on and card["refused"] == {}
    # the annulus' lines: the search's marked jobs, all reduced on the card, and how busy it was
    assert any(ln == f"  annulus 1: the card reduced {on} of the {on} jobs marked for it" for ln in logs), \
        [ln for ln in logs if "the card reduced" in ln]
    assert any(ln.startswith("  annulus 1: the card's 2 workers were busy ") and "% of the search's" in ln
               for ln in logs), [ln for ln in logs if "annulus 1: the card" in ln]
    (ann,) = card["annuli"]
    assert ann["annulus"] == 1 and ann["jobs"] == ann["marked"] == on and 0 < ann["busy_fraction"] < 1.2
    assert ann["search_s"] > 0 and not ann["since_resume"]
    done = json.load(open(os.path.join(run_dir, "annulus01", "annulus_done.json")))
    assert done["card"] == ann, "a resumed run reads the finished annuli' numbers from here"
    summary = open(os.path.join(run_dir, "bench_summary.txt")).read().splitlines()
    assert any(ln.startswith("# card: share 50 %") for ln in summary)
    assert any(ln.startswith(f"# card annulus 1: {on} jobs of {on} marked, busy ") for ln in summary), summary


@pytest.mark.slow
@pytest.mark.parametrize("kind,why", [(NoWarm, "it did not start (RuntimeError: no card here)"),
                                      (Broken, "3 jobs failed on it"),
                                      (Dies, "died")])
def test_without_the_card_the_run_goes_on_on_the_cpu(tmp_path, cpu_only, kind, why):
    recs, logs, run_dir = _run(tmp_path, kind.__name__, kind.from_cpu)
    assert _scores(recs) == _scores(cpu_only[0])
    assert any(ln.startswith("  card:") and why in ln and "goes on without it" in ln for ln in logs), logs
    card = json.load(open(os.path.join(run_dir, "final_results.json")))["card"]
    assert not card["up"] and why in card["why_down"]
    if kind is NoWarm:
        assert not any(r["meta"].get("card") or r["meta"].get("draw_card") for r in recs)


@pytest.mark.slow
def test_a_job_past_a_workers_memory_goes_to_the_cpu_and_the_card_stays(tmp_path, cpu_only, monkeypatch):
    """NEAR2's second s6 test run lost the card after three jobs ran out of memory in annulus 2.
    A job past its worker's share now goes to the CPU workers, named in the log, and the card
    stays in the run: the same jobs come back each time, and the scores are the CPU's.  Their
    estimated cost counts as lost to the card."""
    from klip_tpe.synthetic import SyntheticReducer
    monkeypatch.setattr(SyntheticReducer, "cost_estimate", lambda self, params, **kw: 2.0)
    recs, logs, run_dir = _run(tmp_path, "hungry", Hungry.from_cpu)
    assert _scores(recs) == _scores(cpu_only[0])
    assert any("each worker held to 43.2 GB of its memory" in ln for ln in logs), logs
    named = [ln for ln in logs if "needed more than its worker's share of the card's memory" in ln]
    assert named and all("_inj_" in ln and "OutOfMemoryError" in ln for ln in named), named
    assert not any("goes on without it" in ln for ln in logs)
    card = json.load(open(os.path.join(run_dir, "final_results.json")))["card"]
    assert card["up"] and card["memory"] > 0 and card["jobs"] > 0
    each = card["cards"][0]
    assert each["lost_cost"] == pytest.approx(2.0 * card["memory"])
    assert each["cost"] == pytest.approx(2.0 * card["jobs"])
    assert each["marked_cost"] == pytest.approx(2.0 * card["marked"])
    assert any("needed more than a worker's share of its memory" in ln and "the card reduced" in ln for ln in logs), \
        [ln for ln in logs if "the card reduced" in ln]
    for r in recs:                     # every job past the share was reduced on the CPU
        draws, jobs = _trial_jobs(r)
        picked = _picked(list(jobs.values()), "trial")
        for (j, pid), tag in jobs.items():
            assert (pid in draws[j]) == (tag in picked and card_slot(tag) >= SHARE * 0.4), tag


def test_the_card_reducer_runs_in_the_card_workers():
    """klip_tpe.gpu_reducer's reducer on its NumPy backend, in the card workers: built in the
    parent, warmed after the fork, every partition job of a marked draw on the card, and its
    images the CPU's to 1e-3 of the noise with the same NaN footprint."""
    from klip_tpe.gpu_reducer import GPUKLIPReducer
    from klip_tpe.injection import GaussianPSF
    from klip_tpe.metrics import Source
    from klip_tpe.reducer import Dataset, KLIPReducer
    from klip_tpe.space import Config

    def numpy_card(r):
        g = GPUKLIPReducer.from_cpu(r)
        g.backend_name = "numpy"
        return g

    def night(seed, n=40, ny=64):
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:ny, 0:ny]
        rr = np.hypot(xx - (ny - 1) / 2.0, yy - (ny - 1) / 2.0)
        halo = (3000.0 * np.exp(-rr / 6.0) + 40.0 * np.exp(-rr / 25.0)).astype(np.float32)
        speck = rng.normal(size=(ny, ny)).astype(np.float32) * 6.0
        cube = (halo[None] + speck[None] * np.linspace(0.8, 1.2, n)[:, None, None]
                + rng.normal(size=(n, ny, ny)).astype(np.float32) * 2.0)
        model = GaussianPSF(4.0, star_flux=2.0e5)
        return KLIPReducer(Dataset(cube, np.linspace(-60.0, 70.0, n), texp=float(n)), pxscale=0.05, lam_m=4e-6,
                           diam_m=8.0, injection_model=model, fallback_model=model, fwhm_px=4.0, outrad_cap=28.0,
                           defaults={"fast": False, "n_min_ref": 5, "comb_type": "nwadi"})

    def parts():
        return {f"n{i}": night(i) for i in (1, 2)}
    params = {"inrad": 6.0, "outrad": 18.0, "k_klip": 5, "bin": 2}
    cfg = Config(params=dict(params), per_partition={p: dict(params) for p in ("n1", "n2")},
                 selected=["n1", "n2"], x=np.zeros(0))
    srcs = [Source(0.6, 30.0, 0.05)]
    cpu = PartitionedReducer(parts(), max_workers=1).reduce_config(cfg, srcs, tag="a1_e1_d1_inj")
    pr = PartitionedReducer(parts(), max_workers=4, pool="processes")
    pr.card_share, pr.card_workers, pr.card_factory = 100.0, 1, numpy_card
    try:
        ev = pr.reduce_config(cfg, srcs, tag="a1_e1_d1_inj", card=True)
        clean = pr.reduce_config(cfg, None, tag="a1_e1_d1_clean")          # not marked: the CPU's
        summary = pr.card_summary()
    finally:
        pr.close()
    for pid in ("n1", "n2"):
        assert ev.meta[pid]["card"] is True and ev.meta[pid]["device"] == "gpu"
        assert not clean.meta[pid].get("card") and "device" not in clean.meta[pid]
    a, b = ev.stack, cpu.stack
    assert np.array_equal(np.isnan(a), np.isnan(b))
    noise = np.nanstd(b, axis=(1, 2))
    assert np.all(np.nanmax(np.abs(a - b), axis=(1, 2)) < 1e-3 * noise)
    assert summary["up"] and summary["jobs"] == 2 and summary["info"]["name"] == "numpy"


def test_no_share_no_card_workers(tmp_path):
    red, *_ = build_synthetic_run()
    pr = PartitionedReducer(red.reducers, max_workers=4, pool="processes")
    pr.card_share, pr.card_factory = 0.0, StandIn.from_cpu
    try:
        assert pr.start_workers() == "processes"
        assert pr._procs.card is None and pr._procs.card_procs == [] and pr.card_summary() is None
    finally:
        pr.close()


def test_the_slot_is_the_tag_s_and_spreads():
    assert card_slot("a1_e12_d3_inj_n1") == card_slot("a1_e12_d3_inj_n1")
    slots = [card_slot(f"a1_e{i}_d1_inj_n2") for i in range(1, 2001)]
    assert min(slots) >= 0 and max(slots) <= 99
    assert abs(np.mean(np.array(slots) < 30) - 0.30) < 0.04


def test_a_new_run_starts_one_card_worker_and_a_run_keeps_its_number(tmp_path, monkeypatch):
    """One worker by default since NOMIC's bench of 2026-11-28 (the card runs the workers' kernels in turns,
    and at bin 1 one worker was fastest).  A run's card.json keeps the number it has, and one recorded
    without it keeps the 3 every run had before."""
    from klip_tpe.parallel import CARD_WORKERS, CardSpec
    assert CARD_WORKERS == 1 and CardSpec({}, 50.0).workers == 1 and PartitionedReducer.card_workers == 1
    monkeypatch.setattr(cli, "_auto_card_share", lambda place="split": 30.0)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    run = tmp_path / "old"
    run.mkdir()
    (run / "card.json").write_text(json.dumps({"gpu_share": "auto", "rule": "trial", "adapt_every": 25, "history": []}))
    base = ["resume", "--root", str(tmp_path), "--run-dir", str(run)]
    a = cli._build_parser().parse_args(base)
    a._argv = base
    cli._card_for_run(a)
    assert a.gpu_workers == 3


def test_a_run_keeps_its_share(tmp_path, monkeypatch):
    """``auto`` is recorded as such, with its re-balance, and a resume takes it up again: adaptive
    where a card is, none where none is.  A number is kept wherever the run resumes."""
    monkeypatch.setattr(cli, "_auto_card_share", lambda place="split": 30.0)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    run = tmp_path / "run_x"
    run.mkdir()
    base = ["resume", "--root", str(tmp_path), "--run-dir", str(run)]

    def settle(extra):
        a = cli._build_parser().parse_args(base + extra)
        a._argv = base + extra
        cli._card_for_run(a)
        return a.gpu_share, a.gpu_workers, a.gpu_adapt

    rec = run / "card.json"
    assert settle([]) == (30.0, 1, 25) and rec.exists(), "auto and one worker, settled and recorded at the start"
    d = json.loads(rec.read_text())
    assert d["gpu_share"] == "auto" and d["adapt_every"] == 25 and d["rule"] == "trial" and d["gpu_workers"] == 1
    assert settle([]) == (30.0, 1, 25)
    monkeypatch.setattr(cli, "_auto_card_share", lambda place="split": 0.0)
    assert settle([]) == (0.0, 1, 25), "auto on a machine without a card: none"
    assert settle(["--gpu-share", "40", "--gpu-workers", "4"]) == (40.0, 4, 0), "a number stays as set"
    assert settle([]) == (40.0, 4, 0), "and is kept wherever the run resumes"
    assert settle(["--gpu-share", "auto", "--gpu-adapt-every", "10"]) == (0.0, 4, 10)
    d = json.loads(rec.read_text())
    assert [h["gpu_share"] for h in d["history"]] == ["auto", 40.0, "auto"] and d["adapt_every"] == 10
    with pytest.raises(SystemExit):
        settle(["--gpu-share", "140"])
    with pytest.raises(SystemExit):
        settle(["--gpu-share", "12,8"]), "two shares for one card"
    # no card on this machine and none asked: nothing recorded
    run2 = tmp_path / "run_y"
    run2.mkdir()
    a = cli._build_parser().parse_args(["resume", "--root", str(tmp_path), "--run-dir", str(run2)])
    a._argv = ["resume", "--root", str(tmp_path), "--run-dir", str(run2)]
    cli._card_for_run(a)
    assert a.gpu_share == 0.0 and not (run2 / "card.json").exists()
    # the settled values reach the reducer; a command that did not settle them gets no card
    red, *_ = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    a.gpu_share, a.gpu_workers, a.gpu_adapt = 25.0, 2, 25
    cli._set_card(pr, a)
    assert (pr.card_share, pr.card_workers, pr.card_adapt_every) == (25.0, 2, 25)
    b = cli._build_parser().parse_args(["resume", "--root", str(tmp_path), "--run-dir", str(run2)])
    cli._set_card(pr, b)
    assert pr.card_share == 0.0 and pr.card_adapt_every == 0


def test_a_trial_sends_the_card_its_share_lowest_hash_first():
    """The trial rule: the card's long-run share is the share asked, no trial sends it more than
    the share of its jobs rounded up, and the picks depend on the tags alone."""
    total, jobs, most = 0, 0, 0
    for e in range(1, 3001):
        tags = [f"a1_e{e}_d{j}_inj_n{p}" for j in (1, 2, 3) for p in range(1, 7)]
        got = card_picks(tags, 12.0)
        assert got == card_picks(list(reversed(tags)), 12.0) and got <= set(tags)
        ranked = sorted(tags, key=lambda t: (int.from_bytes(__import__("hashlib").sha1(t.encode()).digest()[:4],
                                                            "big"), t))
        assert got == set(ranked[:len(got)]), "the lowest hashes"
        total, jobs, most = total + len(got), jobs + len(tags), max(most, len(got))
    assert abs(total / jobs - 0.12) < 0.005 and most == math.ceil(0.12 * 18)
    # a trial of few jobs still sends the card its share over many trials
    few = sum(len(card_picks([f"a2_e{e}_d{j}_inj_n1" for j in (1, 2, 3)], 12.0)) for e in range(1, 6001))
    assert abs(few / 18000 - 0.12) < 0.01
    assert len(card_picks(["a", "b", "c"], 100.0)) == 3 and card_picks(["a", "b"], 0.0) == set()
    assert card_picks([], 50.0) == set()


def test_the_card_workers_use_the_card_named(monkeypatch):
    """``card_device`` reaches the card workers' CUDA_VISIBLE_DEVICES and no one else's, and the
    pool reports the card's warm-up to ``card_on_ready`` once, its line going to the log."""
    from klip_tpe.metrics import Source
    from klip_tpe.space import Config
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    red, *_ = build_synthetic_run()
    pr = PartitionedReducer(red.reducers, max_workers=4, pool="processes")
    seen = []
    pr.card_share, pr.card_workers, pr.card_factory = 100.0, 1, Seen.from_cpu
    pr.card_device, pr.card_on_ready = "GPU-1234", (lambda info: seen.append(info) or "  card: seen it")
    params = {"inrad": 8.0, "outrad": 30.0, "k_klip": 5, "bin": 12}
    parts = list(red.reducers)
    cfg = Config(params=dict(params), per_partition={p: dict(params) for p in parts}, selected=parts,
                 x=np.zeros(0))
    try:
        ev = pr.reduce_config(cfg, [Source(0.6, 30.0, 1e-3)], tag="a1_e1_d1_inj", card=True,
                              card_group=["a1_e1_d1_inj"])
        summary, notes = pr.card_summary(), pr.take_card_notes()
    finally:
        pr.close()
    assert all(ev.meta[str(p)].get("card") for p in parts), "share 100: every job on the card"
    assert summary["info"]["cvd"] == "GPU-1234" and summary["device"] == "GPU-1234"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0", "the parent's environment is left alone"
    assert len(seen) == 1 and seen[0]["name"] == "stand-in card" and "  card: seen it" in notes
    assert "on stand-in card (CUDA_VISIBLE_DEVICES=GPU-1234) (driver 0.0)" in describe_card(summary)


def test_a_run_keeps_its_rule_and_its_card(tmp_path, monkeypatch):
    """A run started before the trial rule keeps picking job by job until a resume names
    ``--gpu-share``.  The card ``CUDA_VISIBLE_DEVICES`` named is recorded and kept at a resume
    without it, and over another one in the environment, until ``--gpu-device`` names another."""
    monkeypatch.setattr(cli, "_auto_card_share", lambda place="split": 12.0)
    run = tmp_path / "run_old"
    run.mkdir()
    rec = run / "card.json"
    rec.write_text(json.dumps({"gpu_share": 30.0, "gpu_workers": 3, "history": []}))
    base = ["resume", "--root", str(tmp_path), "--run-dir", str(run)]

    def settle(extra, env=None, b=base):
        if env is None:
            monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        else:
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", env)
        a = cli._build_parser().parse_args(b + extra)
        a._argv = b + extra
        cli._card_for_run(a)
        return a

    a = settle([])
    assert (a.gpu_share, a.gpu_rule, a.gpu_device) == (30.0, "job", None)
    assert "rule" not in json.loads(rec.read_text()), "nothing changed, nothing written"
    a = settle([], env="1")
    assert (a.gpu_device, a.gpu_rule) == ("1", "job")
    d = json.loads(rec.read_text())
    assert d["gpu_device"] == "1" and d["rule"] == "job"
    assert settle([]).gpu_device == "1", "a resume without CUDA_VISIBLE_DEVICES keeps the card"
    assert settle([], env="0").gpu_device == "1", "the run's card over the environment's"
    a = settle(["--gpu-share", "30"])
    assert (a.gpu_share, a.gpu_rule, a.gpu_device) == (30.0, "trial", "1"), "naming the share takes the trial rule"
    a = settle(["--gpu-share", "12"])
    assert (a.gpu_share, a.gpu_rule, a.gpu_device) == (12.0, "trial", "1")
    a = settle(["--gpu-device", "GPU-abc"])
    assert a.gpu_device == "GPU-abc" and a.gpu_moved and json.loads(rec.read_text())["gpu_device"] == "GPU-abc"
    with pytest.raises(SystemExit):
        settle(["--gpu-device", "0,0"])
    hist = json.loads(rec.read_text())["history"]
    assert [h["gpu_device"] for h in hist] == ["1", "1", "1", "GPU-abc"] and hist[-1]["previous"]["gpu_device"] == "1"
    assert [h["rule"] for h in hist] == ["job", "trial", "trial", "trial"]
    # a new run takes the trial rule
    run2 = tmp_path / "run_new"
    run2.mkdir()
    b2 = ["resume", "--root", str(tmp_path), "--run-dir", str(run2)]
    a2 = settle([], b=b2)
    assert (a2.gpu_share, a2.gpu_rule) == (12.0, "trial")
    assert json.loads((run2 / "card.json").read_text())["rule"] == "trial"
    # the settled values reach the reducer, which records the card's name as it comes up
    red, *_ = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    cli._set_card(pr, a)
    assert (pr.card_share, pr.card_rule, pr.card_device) == (12.0, "trial", "GPU-abc")
    assert callable(pr.card_on_ready)
    assert pr.card_on_ready({"name": "Card A"}) is None, "the first card is recorded quietly"
    assert json.loads(rec.read_text())["gpu_name"] == "Card A"
    p = str(rec)
    line = cli._card_came_up(p, False, {"name": "Card B"})
    assert "this is Card B, but the run has been reducing on Card A" in line
    assert json.loads(rec.read_text())["gpu_name"] == "Card A", "a warning, not a new record"
    assert cli._card_came_up(p, True, {"name": "Card B"}) == "  card: now on Card B (it was Card A), recorded in card.json"
    assert cli._card_came_up(p, False, {"name": "Card B"}) is None
    settle(["--gpu-workers", "4"])
    assert json.loads(rec.read_text())["gpu_name"] == "Card B", "a rewrite keeps the card's name"
    assert cli._card_came_up(p, False, {"name": "numpy"}) is None


def test_auto_is_12_where_a_card_and_cupy_are(monkeypatch):
    import importlib.util
    from klip_tpe import parallel, reducer
    find = importlib.util.find_spec
    monkeypatch.setattr(parallel, "card_present", lambda: True)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object() if name == "cupy" else find(name, *a))
    monkeypatch.setattr(reducer, "_gpu_card_factory", lambda: object())
    assert cli._auto_card_share() == cli.AUTO_CARD_SHARE == 12.0
    monkeypatch.setattr(parallel, "card_present", lambda: False)
    assert cli._auto_card_share() == 0.0


def test_a_resumed_runs_summary_reads_the_finished_annuli(tmp_path):
    """The run's summary takes an annulus finished before a resume from its annulus_done.json."""
    r = Runner.__new__(Runner)
    r.run_dir, r._card_annuli = str(tmp_path), {1: {"annulus": 2, "jobs": 5, "marked": 5, "busy_fraction": 0.4,
                                                    "search_s": 60.0}}
    os.makedirs(tmp_path / "annulus01")
    rec = {"annulus": 1, "jobs": 7, "marked": 8, "busy_fraction": 0.5, "search_s": 90.0}
    (tmp_path / "annulus01" / "annulus_done.json").write_text(json.dumps({"annulus": 1, "card": rec}))
    got = r._card_per_annulus([types.SimpleNamespace(annulus=0), types.SimpleNamespace(annulus=1),
                               types.SimpleNamespace(annulus=2)])
    assert got == [rec, r._card_annuli[1]]


# ------------------------------------------------------------------ several cards, the automatic share

def test_cards_take_their_shares_in_hash_order():
    """Two cards: each its share over many trials, at most its share rounded up in a trial, no job
    twice, the first card's jobs those one card would take, and the second card's the next."""
    on = [0, 0]
    jobs = 0
    for e in range(1, 3001):
        tags = [f"a1_e{e}_d{j}_inj_n{p}" for j in (1, 2, 3) for p in range(1, 7)]
        got = card_assign(tags, [12.0, 8.0])
        first = {t for t, k in got.items() if k == 0}
        assert first == card_picks(tags, 12.0), "card 0 picks as one card would"
        ranked = sorted(tags, key=lambda t: (int.from_bytes(__import__("hashlib").sha1(t.encode()).digest()[:4],
                                                            "big"), t))
        assert set(got) == set(ranked[:len(got)]) and all(got[t] == 0 for t in ranked[:len(first)])
        for k, share in enumerate((12.0, 8.0)):
            n = sum(1 for v in got.values() if v == k)
            assert n <= math.ceil(share * len(tags) / 100.0)
            on[k] += n
        jobs += len(tags)
    assert abs(on[0] / jobs - 0.12) < 0.005 and abs(on[1] / jobs - 0.08) < 0.005
    assert card_assign(["a", "b"], [0.0, 100.0]) == {"a": 1, "b": 1}
    assert card_assign([], [50.0, 50.0]) == {}


def test_the_balance_moves_the_share_toward_both_finishing_together():
    """card_balance: the share at which each pool, at its measured rate, finishes its part of the
    stretch's jobs at the same time, approached by half the ratio a step, at most twice a step."""
    # CPU: 48 workers, 960 jobs at 50 s; card: 3 workers, 60 jobs at 2.5 s; 765 of the 1020 eligible
    cpu, card = (960, 960 * 50.0, 48), (60, 60 * 2.5, 3)
    new, m = card_balance(cpu, [card], 765, [12.0])
    assert m["cpu_rate"] == pytest.approx(0.96) and m["card_rates"][0] == pytest.approx(1.2)
    assert m["balanced"][0] == pytest.approx(100 * 1020 * 1.2 / (0.96 + 1.2) / 765)
    assert new == [17.0], "at most a factor 2 a step, half of it in the power: 12 x 2 ** 0.5"
    # near the balance it stays; below the floor it stops; together at most the cap
    near = round(m["balanced"][0], 1)
    assert card_balance(cpu, [card], 765, [near])[0] == [near]
    slow = (60, 60 * 400.0, 3)
    assert card_balance(cpu, [slow], 765, [2.5])[0] == [2.0]
    fast = (600, 600 * 0.05, 3)
    two, _ = card_balance(cpu, [fast, fast], 765, [80.0, 80.0])
    assert sum(two) <= 95.0 + 1e-9 and two[0] == two[1]
    # too few jobs, or a card out of the run, keep the shares
    assert card_balance((5, 250.0, 48), [card], 765, [12.0])[0] is None
    assert card_balance(cpu, [None], 765, [12.0])[0] is None
    assert card_balance(cpu, [card, None], 765, [12.0, 9.0])[0][1] == 9.0


def test_two_cards_each_take_their_jobs(monkeypatch):
    """Two stand-in cards, "A" and "B": each card's workers get their own CUDA_VISIBLE_DEVICES, each
    job goes to the card card_assign gives it, both come up in the log, and on_ready hears from each."""
    from klip_tpe.metrics import Source
    from klip_tpe.space import Config
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    red, *_ = build_synthetic_run()
    # the stand-in reducer estimates no cost, so give each job one, as this package's reducer does
    monkeypatch.setattr(type(next(iter(red.reducers.values()))), "cost_estimate", lambda self, params, **kw: 2.0)
    pr = PartitionedReducer(red.reducers, max_workers=4, pool="processes")
    heard = []
    pr.card_share, pr.card_workers, pr.card_factory = [40.0, 35.0], 1, Seen.from_cpu
    pr.card_device, pr.card_on_ready = ["A", "B"], (lambda info: heard.append(info["card_index"]))
    params = {"inrad": 8.0, "outrad": 30.0, "k_klip": 5, "bin": 12}
    parts = list(red.reducers)
    cfg = Config(params=dict(params), per_partition={p: dict(params) for p in parts}, selected=parts,
                 x=np.zeros(0))
    tags = [f"a1_e7_d{j}_inj" for j in (1, 2, 3)]
    try:
        evs = [pr.reduce_config(cfg, [Source(0.6, 30.0, 1e-3)], tag=t, card=True, card_group=tags) for t in tags]
        summary, notes = pr.card_summary(), pr.take_card_notes()
    finally:
        pr.close()
    want = card_assign([f"{t}_{p}" for t in tags for p in parts], [40.0, 35.0])
    for t, ev in zip(tags, evs):
        for p in parts:
            m = ev.meta[str(p)]
            k = want.get(f"{t}_{p}")
            assert bool(m.get("card")) == (k is not None) and (k is None or m["card_index"] == k), (t, p, m)
    assert [c["info"]["cvd"] for c in summary["cards"]] == ["A", "B"] and summary["devices"] == ["A", "B"]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    assert sorted(heard) == [0, 1]
    assert any(ln.startswith("  card 0: 1 worker on stand-in card (CUDA_VISIBLE_DEVICES=A)") for ln in notes), notes
    assert any(ln.startswith("  card 1: 1 worker on stand-in card (CUDA_VISIBLE_DEVICES=B)") for ln in notes), notes
    assert summary["cpu"]["jobs"] + summary["jobs"] == len(tags) * len(parts) and summary["cpu"]["busy_s"] > 0
    assert summary["eligible"] == len(tags) * len(parts) and summary["shares"] == [40.0, 35.0]
    # each job went out with its estimated cost, which each side sums over the jobs it reduced
    assert summary["cpu"]["cost_jobs"] == summary["cpu"]["jobs"]
    assert summary["cpu"]["cost"] == pytest.approx(2.0 * summary["cpu"]["jobs"])
    assert summary["cpu"]["cost_busy_s"] == pytest.approx(summary["cpu"]["busy_s"], abs=1e-3)
    assert [c["cost_jobs"] for c in summary["cards"]] == [c["jobs"] for c in summary["cards"]]
    assert all(c["cost"] == pytest.approx(2.0 * c["jobs"]) and c["marked_cost"] == pytest.approx(c["cost"])
               and c["lost_cost"] == 0.0 and c["cost_busy_s"] == pytest.approx(c["busy_s"], abs=1e-3)
               for c in summary["cards"])
    assert "card 0: " in describe_card(summary) and " and card 1: " in describe_card(summary)


@pytest.mark.slow
def test_the_automatic_share_moves_and_every_trial_keeps_its_own(tmp_path, cpu_only, monkeypatch):
    """The automatic share on two stand-in cards: the scores are the CPU's, each trial records the
    shares it went out with, and its jobs are on the cards those shares give, so a resume that
    takes them from the checkpoint picks the same.  Each change is logged and kept."""
    import klip_tpe.parallel as P
    real = P.card_balance

    def stepped(cpu, cards, eligible, shares, **kw):    # the real measurement, a step every time
        new, m = real(cpu, cards, eligible, shares, **kw)
        return (None if new is None else [max(2.0, round(s - 7.5, 1)) for s in shares]), m
    monkeypatch.setattr(P, "card_balance", stepped)
    recs, logs, run_dir = _run(tmp_path, "auto", StandIn.from_cpu, share=[40.0, 30.0], devices=["A", "B"], adapt=3)
    assert _scores(recs) == _scores(cpu_only[0])
    seen = set()
    for r in recs:
        shares = r["meta"].get("card_shares")
        assert shares and len(shares) == 2, r["meta"]
        seen.add(tuple(shares))
        draws, jobs = _trial_jobs(r)
        want = card_assign(list(jobs.values()), shares)
        got = _cards_of(r)
        for (j, pid), tag in jobs.items():
            assert got.get((j, pid)) == want.get(tag), (tag, shares, got)
    assert len(seen) > 1, "the share moved"
    lines = [json.loads(ln) for ln in open(os.path.join(run_dir, "card_shares.jsonl"))]
    assert lines and all(e["shares"] == [max(2.0, round(s - 7.5, 1)) for s in e["previous"]] for e in lines)
    assert any(ln.startswith("  card: share 40 / 30 % -> 32.5 / 22.5 % over the last") for ln in logs), \
        [ln for ln in logs if "card: share" in ln]
    st = json.load(open(os.path.join(run_dir, "checkpoint.json")))
    assert st["card_shares"] == lines[-1]["shares"]
    card = json.load(open(os.path.join(run_dir, "final_results.json")))["card"]
    assert card["annuli"][0]["shares_end"] == lines[-1]["shares"] and len(card["cards"]) == 2
    assert len(card["annuli"][0]["cards_busy_fraction"]) == 2
    assert any("card 0's 2 workers were busy" in ln and "card 1's 2 workers" in ln for ln in logs)


def test_the_checkpoint_keeps_the_automatic_share(tmp_path):
    """The automatic share and each trial in flight's shares go into the checkpoint and come back, under whole
    trials (the cards on the side have no share)."""
    red, space, obj, samp, cfg = build_synthetic_run()
    pr = PartitionedReducer(red.reducers)
    pr.card_share, pr.card_adapt_every, pr.card_place = 12.0, 25, "whole"
    r = Runner(pr, space, obj, samp, cfg, str(tmp_path / "run"), log=lambda s: None)
    assert r._card_shares_now() == [12.0]
    r._card_shares = [17.0]
    r.ia, r.history = 0, None
    x = space.default_vector()
    r._inflight = [{"phase": "tpe", "x": x, "tag": "a1_e1", "draws": [[]], "rng_after": r.rng.bit_generator.state,
                    "card_shares": [17.0]}]
    st = json.loads(r._serialize_checkpoint(r._checkpoint_snapshot(False)))
    assert st["card_shares"] == [17.0] and st["pending"][0]["card_shares"] == [17.0]
    r2 = Runner(pr, space, obj, samp, cfg, str(tmp_path / "run"), log=lambda s: None)
    r2._apply_checkpoint(st, same_frames=False)
    assert r2._card_shares_now() == [17.0]
    r2.history = __import__("klip_tpe").optimizers.History(space.ndim)
    r2._resume_pending, r2.ia = st["pending"], 0
    assert r2._take_resume_pending()[0]["card_shares"] == [17.0]
    pr.card_adapt_every = 0
    assert r2._card_shares_now() is None, "a fixed share: the trials carry none"


# ------------------------------------------------------------------ whole trials

@pytest.mark.slow
def test_whole_trials_go_to_one_place_and_change_no_score(tmp_path, cpu_only):
    """Under ``card_place="whole"`` each trial's reductions, its clean one included, all go to the card
    its tag picks or all to the CPU workers, the record says which, and the scores are the CPU's."""
    recs, logs, run_dir = _run(tmp_path, "whole", StandIn.from_cpu, place="whole")
    assert _scores(recs) == _scores(cpu_only[0]), "the stand-in card gives the CPU's bits"
    on, inj = 0, 0
    for r in recs:
        ev = r["phase"] if r["phase"] in ("seed", "reseed") else f"e{r['index'] + 1}"
        where = r["meta"].get("trial_card")
        if r["phase"] == "reseed":
            continue
        assert where == (0 if card_trial_pick(f"a{r['annulus'] + 1}_{ev}", [SHARE]) == 0 else -1), r["meta"]
        draws = r["meta"].get("draw_card") or [[]] * int(r["meta"].get("draw_n") or 1)
        for got in draws:
            assert sorted(got) == (sorted(r["meta"]["selected"]) if where == 0 else []), (where, got)
        if where == 0:
            on += 1
            inj += len(draws) * len(r["meta"]["selected"])
        # the trial's jobs where they ran, its clean ones apart (a user's note of 2026-12-05)
        lane = "card" if where == 0 else "cpu"
        job, clean = r["meta"]["job"], r["meta"]["job_clean"]
        assert list(job) == [lane] and job[lane]["jobs"] == len(draws) * len(r["meta"]["selected"]), job
        assert list(clean) == [lane] and clean[lane]["jobs"] == len(r["meta"]["selected"]), clean
        assert job[lane]["s"] > 0 and ("work_s" in job[lane]) == (lane == "cpu")
        assert "cost" not in job[lane], "the synthetic reducer gives no estimate"
    assert 0 < on < len(recs)
    card = json.load(open(os.path.join(run_dir, "final_results.json")))["card"]
    assert card["place"] == "whole" and card["jobs"] == card["marked"] and card["refused"] == {}
    assert card["jobs"] == inj + inj // 2, "each card trial's clean reductions, one a partition, went with it"
    assert any("2 workers on stand-in card (driver 0.0), 50 % of the search's trials, each wholly" in ln
               for ln in logs), logs
    assert json.load(open(os.path.join(run_dir, "checkpoint.json")))["card_place"] == "whole"


@pytest.mark.slow
def test_the_cards_lane_runs_its_trials_on_the_card(tmp_path):
    """Under ``card_place="side"`` the card has a lane of its own beside the CPU workers' (a user's note of
    2026-12-06): each of its trials goes wholly to it and each of theirs wholly to them, and the records, the
    pool's line on the card and the checkpoint say so.  ``tests/test_card_side.py`` tests the lanes' timing."""
    recs, logs, run_dir = _run(tmp_path, "side", StandIn.from_cpu, place="side", n_iter=16)
    search = [r for r in recs if r["phase"] not in ("seed", "reseed")]
    assert {r["meta"]["trial_card"] for r in search} == {-1, 0}
    assert all(0 < r["meta"]["asked_at"] <= r["index"] for r in search)
    for r in recs:
        where = r["meta"].get("trial_card", -1)
        draws = r["meta"].get("draw_card") or [[]] * int(r["meta"].get("draw_n") or 1)
        for got in draws:
            assert sorted(got) == (sorted(r["meta"]["selected"]) if where == 0 else []), (where, got)
        lane = "card" if where == 0 else "cpu"
        assert list(r["meta"]["job"]) == [lane] and list(r["meta"]["job_clean"]) == [lane], r["meta"]["job"]
    card = json.load(open(os.path.join(run_dir, "final_results.json")))["card"]
    # its lane's jobs, and those it took outside the search while it had a worker free (a user's note of 2026-12-08)
    free = sum(int(c.get("free_won") or 0) for c in card["cards"])
    assert card["place"] == "side" and card["jobs"] == card["marked"] + free and card["refused"] == {}
    assert any("2 workers on stand-in card (driver 0.0), a lane of the search's trials of its own, beside the CPU "
               "workers'" in ln for ln in logs), logs
    assert any(ln.startswith("[ann 1] lanes: the CPU workers keep 2 trials in flight and the card 2 queued")
               for ln in logs), logs
    assert json.load(open(os.path.join(run_dir, "checkpoint.json")))["card_place"] == "side"


@pytest.mark.slow
def test_each_record_gives_its_jobs_where_they_ran(cpu_only):
    """A record of a run on worker processes gives its injected reduction's jobs on the CPU workers, their
    seconds as the pool counts them and the seconds the workers timed reducing (``meta.job``), and its clean
    reduction's apart (``meta.job_clean``), so a card's cost model can be fitted trial by trial (a user's note
    of 2026-12-05).  The jobs' estimated cost joins them where the reducer gives one, as the next test's does."""
    recs = cpu_only[0]
    assert recs
    for r in recs:
        n_part = len(r["meta"]["selected"])
        job = r["meta"]["job"]["cpu"]
        assert list(r["meta"]["job"]) == ["cpu"] and job["jobs"] == int(r["meta"].get("draw_n") or 1) * n_part
        assert job["s"] > 0 and 0 < job["work_s"] <= job["s"] + 1e-4 * job["jobs"], job
        assert r["meta"]["job_clean"]["cpu"]["jobs"] == n_part


@pytest.mark.slow
def test_the_automatic_share_of_whole_trials_weighs_the_jobs_by_their_cost(tmp_path, monkeypatch):
    """Whole trials on a stand-in card under the automatic share: the pool sums the estimated cost each side
    reduced, the re-balances weigh the jobs by it, and each trial's jobs go where its shares say."""
    from klip_tpe.synthetic import SyntheticReducer
    monkeypatch.setattr(SyntheticReducer, "cost_estimate",
                        lambda self, params, **kw: 1.0 + 10.0 / max(float(params.get("bin") or 1), 1.0))
    recs, logs, run_dir = _run(tmp_path, "whole_auto", StandIn.from_cpu, place="whole", adapt=3, n_iter=24)
    lines = [json.loads(ln) for ln in open(os.path.join(run_dir, "card_shares.jsonl"))]
    assert lines and all(e["units"] == "cost" and e["place"] == "whole" for e in lines), lines
    e = lines[0]
    assert e["cpu"]["cost_jobs"] == e["cpu"]["jobs"] >= 10 and e["cards"][0]["cost_jobs"] == e["cards"][0]["jobs"] >= 3
    assert e["cpu"]["rate"] == pytest.approx(e["cpu"]["workers"] * e["cpu"]["cost"] / e["cpu"]["cost_busy_s"], rel=1e-3)
    assert any("times the CPU workers' work, by the jobs' estimated cost" in ln for ln in logs), \
        [ln for ln in logs if "card: share" in ln]
    for r in recs:
        if r["phase"] in ("seed", "reseed"):
            continue
        shares = r["meta"].get("card_shares")
        assert shares, r["meta"]
        assert r["meta"]["trial_card"] == (0 if card_trial_pick(f"a1_e{r['index'] + 1}", shares) == 0 else -1)
        lane = "card" if r["meta"]["trial_card"] == 0 else "cpu"
        assert r["meta"]["job"][lane]["cost"] >= r["meta"]["job"][lane]["jobs"] * 1.0 > 0, r["meta"]["job"]


# ---------------------------------------------------------------------------------------------------------
# a card with a worker free outside the search, the CPU workers backing up what it holds (a user's note of
# 2026-12-08: the final grid's 446 min with the card idle)
# ---------------------------------------------------------------------------------------------------------
class _Timed:
    """A partition reducer whose jobs take ``seconds`` more than its own, on whichever worker runs it."""

    def __init__(self, r, seconds):
        self.r, self.seconds = r, float(seconds)

    def reduce(self, req):
        import time as _t
        _t.sleep(self.seconds)
        return self.r.reduce(req)

    def __getattr__(self, name):
        return getattr(self.r, name)


class _TimedCard(StandIn):
    """A stand-in card whose jobs take ``seconds``, its images the CPU's."""

    seconds = 0.0

    def reduce(self, req):
        time.sleep(self.seconds)
        return super().reduce(req)


def _free_pool(card_s, cpu_s=0.25, n=2, broken=False):
    from klip_tpe.parallel import CardSpec, ProcessPool
    from klip_tpe.synthetic import make_synthetic_partitions
    reds = make_synthetic_partitions(["n1", "n2"], k_opts=[6, 12])
    card_cls = type("Card", (_TimedCard,), {"seconds": float(card_s), "fail_every_job": bool(broken)})
    spec = CardSpec({pid: card_cls(r) for pid, r in reds.items()}, 50.0, workers=1, place="side")
    pool = ProcessPool({pid: _Timed(r, cpu_s) for pid, r in reds.items()}, n, card=spec)
    deadline = time.time() + 30
    while pool.card_summary()["ready"] < 1 and time.time() < deadline:
        time.sleep(0.05)
    return reds, pool


def _free_jobs(k, free=True):
    from klip_tpe.reducer import ReductionRequest
    p = {"k_klip": 5, "bin": 12, "inrad": 8, "outrad": 30}
    return [(pid, ReductionRequest(dict(p, k_klip=5 + j), None, False, f"t{j}_{pid}", card_free=free))
            for j in range(k) for pid in ("n1", "n2")]



@pytest.mark.slow
@pytest.mark.parametrize("card_s,faster", [(0.05, True), (4.0, False)])
def test_a_free_card_takes_waiting_jobs_and_a_slow_one_is_backed_up(card_s, faster):
    """Jobs marked ``card_free`` wait for the CPU workers, and a card with a worker free takes one, so a fast card
    shortens them.  Once nothing waits, a CPU worker takes a backup copy of the job a card holds, so a slow card
    never makes them end later than the CPU workers alone, and each result says where it ran."""
    reds, pool = _free_pool(card_s)
    try:
        jobs = _free_jobs(6)                         # 12 jobs of 0.25 s on 2 CPU workers: 1.5 s alone
        t0 = time.time()
        out = pool.map(jobs)
        took = time.time() - t0
        for (pid, req), res in zip(jobs, out):
            assert np.array_equal(res.image, reds[pid].reduce(req).image, equal_nan=True), "the stand-in's bits"
        where = [res.meta["job"]["on"] for res in out]
        cs = pool.card_summary()
        assert cs["cards"][0]["free_jobs"] >= 1, "the card took a job while it had a worker free"
        if faster:
            assert where.count("card") >= 2 and took < 1.4, (where, took)
            assert cs["cards"][0]["free_won"] == where.count("card")
        else:
            assert took < 1.5 + 0.6, f"a card taking {card_s} s a job held the jobs {took:.2f} s"
            assert where.count("card") == 0 and cs["free"]["backups"] >= 1 and cs["free"]["backups_won"] >= 1
            assert any(res.meta["job"].get("backup") for res in out)
            deadline = time.time() + 3 * card_s       # the card's own copies come back late, and are dropped
            while pool._free_card and time.time() < deadline:
                time.sleep(0.05)
            cs = pool.card_summary()
            assert not pool._free_card and not pool._free and cs["cards"][0]["free_won"] == 0
            assert cs["cards"][0]["jobs"] == 0 and cs["cards"][0]["busy_s"] >= card_s, "its time counts, not its jobs"
        plain = pool.map(_free_jobs(2, free=False))   # jobs not marked stay with the CPU workers
        assert [res.meta["job"]["on"] for res in plain] == ["cpu"] * 4
    finally:
        pool.close()


@pytest.mark.slow
def test_a_free_job_the_card_fails_goes_to_the_cpu_workers():
    """A ``card_free`` job a card fails is reduced on the CPU workers, and after three failures the card is out."""
    reds, pool = _free_pool(0.0, cpu_s=0.1, broken=True)
    try:
        jobs = _free_jobs(6)
        out = pool.map(jobs)
        for (pid, req), res in zip(jobs, out):
            assert np.array_equal(res.image, reds[pid].reduce(req).image, equal_nan=True)
            assert res.meta["job"]["on"] == "cpu"
        cs = pool.card_summary()
        assert cs["cards"][0]["free_jobs"] >= 1 and cs["cards"][0]["free_won"] == 0
        assert not cs["up"] and "3 jobs failed on it" in (cs["why_down"] or ""), cs["why_down"]
        assert not pool._free and not pool._free_card and not pool._free_backup
    finally:
        pool.close()


class _Off(StandIn):
    """A stand-in card whose images differ from the CPU's by a little, as a real card's do: a fixed field of a
    thousandth of the image's scatter, which moves an S/N, as a scale would not."""

    def reduce(self, req):
        res = self.r.reduce(req)
        img = np.asarray(res.image, np.float32)
        sd = float(np.nanstd(img)) if np.isfinite(img).any() else 0.0
        res.image = img + np.float32(1e-3 * sd) * np.random.default_rng(12345).standard_normal(img.shape).astype(np.float32)
        return res


def _side_run(run_dir, factory, n_iter=10, repro_of=None, cpu_s=0.03):
    """A run with the card on the side, its CPU jobs ``cpu_s`` longer than the card's, so jobs wait for the CPU
    workers outside the search, or a reproduction of one."""
    red, space, obj, samp, _ = build_synthetic_run()
    pr = PartitionedReducer({pid: _Timed(r, cpu_s) for pid, r in red.reducers.items()}, max_workers=4,
                            pool="processes")
    pr.card_share, pr.card_workers, pr.card_place = SHARE, 2, "side"
    pr.card_factory = lambda r: factory(r.r if isinstance(r, _Timed) else r)
    from klip_tpe.final_grid import FinalGridConfig
    cfg = RunConfig(ann_edges=[8, 30], n_iter=[n_iter], n_init=4, seed=11, defaults={"k_klip": 5}, n_remeasure=2,
                    batch=2, validation=ValidationConfig(n_top=3, n_valid=3), candidates=False, verify=False,
                    param_verify=False, final_grid=FinalGridConfig(mode="on"))
    logs = []
    try:
        if repro_of is None:
            Runner(pr, space, obj, samp, cfg, run_dir, log=logs.append).run()
        else:
            Runner.reproduce(repro_of, run_dir, pr, obj, samp, log=logs.append).run()
    finally:
        pr.close()
    return logs


@pytest.mark.slow
def test_the_stages_after_the_search_use_a_free_card_and_reproduce(tmp_path):
    """With the card on the side, the validation and the stages after it send a job to the card while it has a
    worker free, the log and ``annulus_done.json`` say how many, and ``card_jobs.jsonl`` lists where each job ran.
    A card's images differ from the CPU's, and a reproduction sends each job listed on the card to it again, so
    every score and the winner come out as recorded.  The seed stays on the CPU workers."""
    src = str(tmp_path / "src")
    logs = _side_run(src, _Off.from_cpu)
    path = os.path.join(src, "card_jobs.jsonl")
    assert os.path.exists(path), [ln for ln in logs if "after its search" in ln or "final grid: the card" in ln]
    listed = [json.loads(ln) for ln in open(path)]
    # the search's trials go out on their lanes, and the seed on the CPU workers
    assert listed and not [e for e in listed if re.match(r"a\d+_(e\d+|seed)_", e["tag"])], listed
    assert all(re.fullmatch(r"[0-9a-f]{16}", e["key"]) and e["card"] in (0, -1) for e in listed), listed[:3]
    on_card = [e for e in listed if e["card"] == 0]
    assert on_card and len(on_card) < len(listed), "the jobs on the CPU workers are listed too, as card -1"
    assert any(e["tag"].startswith("fg_") or "_val" in e["tag"] for e in on_card), "a stage after the search"
    for what in ("annulus 1 after its search", "the final grid"):
        line = [ln for ln in logs if ln.startswith(f"  {what}: the card reduced")]
        assert len(line) == 1 and "of the jobs while it had a worker free, the CPU workers" in line[0], (what, line)
    done = json.load(open(os.path.join(src, "annulus01", "annulus_done.json")))
    assert set(done["card_after_search"]) >= {"cards", "taken", "backups", "backups_won", "cpu_jobs"}
    seed = [json.loads(ln) for ln in open(os.path.join(src, "results.jsonl")) if '"seed"' in ln][0]
    assert list(seed["meta"]["job"]) == ["cpu"] and list(seed["meta"]["job_clean"]) == ["cpu"]
    rep = str(tmp_path / "rep")
    _side_run(rep, _Off.from_cpu, repro_of=src)
    report = json.load(open(os.path.join(rep, "reproduce_report.json")))
    assert report["same"] and report["annuli"][0]["winner"]["same"], report


# ---------------------------------------------------------------------------------------------------------
# the paths of a backed-up card_free job, and card_jobs.jsonl after a resume without a free card (a review of
# 2026-12-09, whose check of the backup paths these tests follow)
# ---------------------------------------------------------------------------------------------------------
class _CpuTagged:
    """A CPU partition reducer whose jobs sleep ``seconds``, or a tag's own in ``hold``, and whose jobs of the
    tags in ``fail_once`` fail the first time a CPU worker runs them, a file in ``marks`` saying it did."""

    def __init__(self, r, seconds, fail_once=(), marks=None, hold=None):
        self.r, self.seconds, self.fail_once, self.marks = r, float(seconds), tuple(fail_once), marks
        self.hold = dict(hold or {})

    def reduce(self, req):
        time.sleep(self.hold.get(req.tag, self.seconds))
        if req.tag in self.fail_once:
            mark = os.path.join(self.marks, req.tag)
            if not os.path.exists(mark):
                open(mark, "w").close()
                raise RuntimeError(f"CPU job {req.tag} failed on purpose")
        return self.r.reduce(req)

    def __getattr__(self, name):
        return getattr(self.r, name)


class _CardPlanned(StandIn):
    """A stand-in card whose jobs sleep, then reduce, fail or end the worker, as ``plan`` gives for the card's
    CUDA_VISIBLE_DEVICES, or for None."""

    plan = {None: (0.0, "reduce")}

    def reduce(self, req):
        seconds, then = self.plan.get(os.environ.get("CUDA_VISIBLE_DEVICES"), self.plan[None])
        time.sleep(seconds)
        if then == "die":
            os._exit(3)
        if then == "fail":
            raise RuntimeError("card job failed on purpose")
        return self.r.reduce(req)


def _planned_pool(plan, cpu_s, n, marks, fail_once=(), hold=None, devices=None):
    from klip_tpe.parallel import CardSpec, ProcessPool
    from klip_tpe.synthetic import make_synthetic_partitions
    reds = make_synthetic_partitions(["n1"], k_opts=[6, 12])
    card = type("Card", (_CardPlanned,), {"plan": dict(plan)})
    shares = 50.0 if devices is None else [50.0] * len(devices)
    spec = CardSpec({pid: card(r) for pid, r in reds.items()}, shares, workers=1, place="side", device=devices)
    pool = ProcessPool({pid: _CpuTagged(r, cpu_s, fail_once, marks, hold) for pid, r in reds.items()}, n, card=spec)
    deadline = time.time() + 30
    while pool.card_summary()["ready"] < (1 if devices is None else len(devices)) and time.time() < deadline:
        time.sleep(0.05)
    return reds, pool


def _settled(pool, seconds=10.0):
    """Wait for the late copies, and return what is left in the pool's bookkeeping of the jobs."""
    deadline = time.time() + seconds
    while (pool._busy or any(c.out for c in pool._cards)) and time.time() < deadline:
        time.sleep(0.05)
    time.sleep(0.2)
    with pool._lock:
        left = {"_free": len(pool._free), "_free_card": len(pool._free_card), "_free_backup": len(pool._free_backup),
                "_free_nobackup": len(pool._free_nobackup), "_busy": pool._busy, "_futures": len(pool._futures),
                "_waiting": len(pool._waiting), "out": sum(len(c.out) for c in pool._cards)}
    return {k: v for k, v in left.items() if v}


@pytest.mark.slow
@pytest.mark.parametrize("case,card,fail_once,want", [
    ("A: the card wins, the backup's late result dropped", (0.75, "reduce"), (),
     dict(on="card", backup=False, backups=1, backups_won=0, free_won=1, cpu_jobs=3, errors=0)),
    ("B: the card fails while the backup runs, which settles it", (0.75, "fail"), (),
     dict(on="cpu", backup=True, backups=1, backups_won=1, free_won=0, cpu_jobs=3, errors=1)),
    ("C: the backup fails while the card holds it, which settles it", (1.5, "reduce"), ("t2_n1",),
     dict(on="card", backup=False, backups=1, backups_won=0, free_won=1, cpu_jobs=3, errors=0)),
    ("D: the backup fails, then the card, and the CPU workers reduce it again", (1.5, "fail"), ("t2_n1",),
     dict(on="cpu", backup=False, backups=1, backups_won=0, free_won=0, cpu_jobs=4, errors=1)),
])
def test_the_paths_of_a_backed_up_free_job(tmp_path, case, card, fail_once, want):
    """Three ``card_free`` jobs of 0.5 s on 2 CPU workers and a card of 1 worker: the CPU workers take the first
    two and the card the third, and once the first two are back a CPU worker takes its backup copy, which ends
    at 1.0 s.  Each path of the job (``case``) gives the reducer's bits, says where they came from, counts its
    copies, and leaves nothing in the pool's bookkeeping once the late copies are in."""
    from klip_tpe.reducer import ReductionRequest
    reds, pool = _planned_pool({None: card}, 0.5, 2, str(tmp_path), fail_once)
    try:
        p = {"k_klip": 5, "bin": 12, "inrad": 8, "outrad": 30}
        jobs = [("n1", ReductionRequest(dict(p, k_klip=5 + j), None, False, f"t{j}_n1", card_free=True))
                for j in range(3)]
        out = pool.map(jobs)
        left = _settled(pool)
        for (pid, req), res in zip(jobs, out):
            assert np.array_equal(res.image, reds[pid].reduce(req).image, equal_nan=True), (case, req.tag)
        assert [res.meta["job"]["on"] for res in out[:2]] == ["cpu", "cpu"], case
        job = out[2].meta["job"]
        assert job["on"] == want["on"] and bool(job.get("backup")) == want["backup"], (case, job)
        c = pool._cards[0]
        got = dict(backups=pool.free_backups, backups_won=pool.free_backups_won, free_won=c.free_won,
                   cpu_jobs=pool.cpu_jobs, errors=c.errors)
        assert got == {k: want[k] for k in got} and c.free_jobs == 1, (case, got)
        assert not left, (case, left)
    finally:
        pool.close()


@pytest.mark.slow
def test_a_job_whose_card_went_down_after_its_backup_failed_is_backed_up_again(tmp_path):
    """Card A holds a ``card_free`` job whose backup copy failed, and then goes down.  Card B takes the job, as
    the CPU worker is busy, and once the worker comes free it takes a backup copy again, which settles the job
    before card B's slow copy, the failed backup no longer counting against it."""
    from klip_tpe.reducer import ReductionRequest
    import threading
    plan = {None: (0.0, "reduce"), "A": (1.2, "die"), "B": (3.0, "reduce")}
    reds, pool = _planned_pool(plan, 0.2, 1, str(tmp_path), fail_once=("x_n1",),
                               hold={"hold1_n1": 0.6, "hold2_n1": 2.5}, devices=["A", "B"])
    p = {"k_klip": 5, "bin": 12, "inrad": 8, "outrad": 30}

    def job(tag, free):
        return ("n1", ReductionRequest(dict(p), None, False, tag, card_free=free))

    def holds():                                     # the CPU worker busy from 0 to 0.6 s and from 0.9 to 3.4 s
        pool.map([job("hold1_n1", False)])
        time.sleep(0.3)
        pool.map([job("hold2_n1", False)])
    try:
        t = threading.Thread(target=holds)
        t.start()
        time.sleep(0.1)
        # card A takes the job, and its backup runs from 0.6 to 0.8 s and fails.  Card A's worker ends at 1.3 s,
        # which the pool sees within a second, and card B takes the job at once, for 3 s.  The CPU worker is free
        # at 3.4 s
        out = pool.map([job("x_n1", True)])
        t.join()
        left = _settled(pool)
        assert np.array_equal(out[0].image, reds["n1"].reduce(job("x_n1", True)[1]).image, equal_nan=True)
        cs = pool.card_summary()
        assert not cs["cards"][0]["up"] and cs["cards"][1]["up"], cs["cards"]
        assert pool._cards[1].free_jobs == 1, "card B took the job card A held"
        assert out[0].meta["job"]["on"] == "cpu" and out[0].meta["job"].get("backup"), out[0].meta["job"]
        assert pool.free_backups == 2 and pool.free_backups_won == 1
        assert not left, left
    finally:
        pool.close()


def test_a_run_lists_where_its_jobs_ran_once_the_file_is_there(tmp_path):
    """A run whose directory has ``card_jobs.jsonl`` lists every reduction outside the search in it, without a
    free card, each job as the CPU's (-1), and none of the search's trials.  So a resume without a free card
    lists the CPU for each reduction it makes again, which overrides the card a line from before gave it, as a
    reproduction reads the last line of each (a review of 2026-12-09).  Without the file a run lists nothing."""
    from klip_tpe import CalibrationConfig

    def run(run_dir, lines=None):
        red, space, obj, samp, cfg = build_synthetic_run(ann_edges=[8, 20], n_iter=[5], n_init=3, batch=1,
                                                         param_verify=False,
                                                         calibration=CalibrationConfig(recal_budget=0),
                                                         validation=ValidationConfig(n_top=2, n_valid=2))
        os.makedirs(run_dir)
        if lines is not None:
            with open(os.path.join(run_dir, "card_jobs.jsonl"), "w") as f:
                f.writelines(json.dumps(e) + "\n" for e in lines)
        Runner(red, space, obj, samp, cfg, run_dir, log=lambda s: None).run()
        p = os.path.join(run_dir, "card_jobs.jsonl")
        return [json.loads(ln) for ln in open(p)] if os.path.exists(p) else None

    assert run(str(tmp_path / "none")) is None, "no file, no lines"
    listed = run(str(tmp_path / "empty"), [])
    assert listed and all(e["card"] == -1 for e in listed), listed[:3]
    assert not [e for e in listed if re.match(r"a\d+_e\d+_", e["tag"])], "the search's trials are not listed"
    assert {e["partition"] for e in listed} <= {"n1", "n2"} and any("_val" in e["tag"] for e in listed), listed
    # the same run after one with a free card, whose lines gave the card each of these jobs
    before = [dict(e, card=0) for e in listed]
    again = run(str(tmp_path / "resumed"), before)
    last = {}
    for e in again:                                  # the last line of each job counts, as for a reproduction
        last[(e["tag"], e["key"], e["partition"])] = e["card"]
    assert again[:len(before)] == before and set(last) == {(e["tag"], e["key"], e["partition"]) for e in before}
    assert set(last.values()) == {-1}, "each job the run reduced again is the CPU's"
