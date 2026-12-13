"""The main process' share of a pipelined search, a line per annulus.

From the NEAR2 note of 2026-11-16 on s7e.  Once the workers keep up, the main process sets a
pipelined search's pace: every trial waits for it to be scored, recorded and followed by the
next proposal.  The note asked for a line per annulus, beside the cards' lines, with the main
process' busy fraction and the trials' mean wait for it.  What must hold:

* each annulus of a pipelined search logs two lines, the busy share and the trials' wait, then
  the main thread's time per trial and its steps;
* ``annulus_done.json`` and ``final_results.json`` keep the numbers, and ``bench_summary.txt``
  has a ``# main`` line per annulus;
* a main thread that sets the pace reads busy and makes trials wait, and one that waits for the
  reductions reads idle with trials that do not wait;
* a search without trials in flight gets no line.
"""
from __future__ import annotations

import json
import os
import re
import time

import pytest

from conftest import build_synthetic_run
from klip_tpe import PartitionedReducer, ValidationConfig
from klip_tpe.runner import Runner


def _runner(tmp_path, logs, batch=3, n_iter=(9, 8), **over):
    kw = dict(ann_edges=[8, 20, 30], n_iter=list(n_iter), n_init=3, seed=5, save_fits=False, candidates=False,
              verify=False, param_verify=False, batch=batch, batch_mode="pipeline",
              validation=ValidationConfig(n_top=1, n_valid=1))
    kw.update(over)
    red, space, obj, samp, cfg = build_synthetic_run(**kw)
    red = PartitionedReducer(red.reducers, max_workers=4, pool="threads")
    return Runner(red, space, obj, samp, cfg, str(tmp_path / "run"), log=logs.append)


def _slow(r, reduce_s=0.0, main_s=0.0):
    """Make the reductions or the main thread's bookkeeping take at least so long."""
    if reduce_s:
        orig = r._reduce

        def slow_reduce(cfg_, sources, k_scan=False, tag="", **kw):
            time.sleep(reduce_s)
            return orig(cfg_, sources, k_scan=k_scan, tag=tag, **kw)
        r._reduce = slow_reduce
    if main_s:
        orig_b = r._eval_bookkeeping

        def slow_books(*a, **kw):
            time.sleep(main_s)
            return orig_b(*a, **kw)
        r._eval_bookkeeping = slow_books


def _numbers(r, ia):
    with open(os.path.join(r.run_dir, f"annulus{ia + 1:02d}", "annulus_done.json")) as f:
        return json.load(f).get("main")


def test_each_annulus_says_how_busy_the_main_process_was(tmp_path, monkeypatch):
    monkeypatch.setenv("KLIP_TPE_DATA", str(tmp_path / "home"))
    logs = []
    r = _runner(tmp_path, logs)
    _slow(r, reduce_s=0.02)
    r.run()
    busy = [s for s in logs if "the main process was busy" in s]
    steps = [s for s in logs if "the main process took" in s]
    assert len(busy) == 2 and len(steps) == 2, busy + steps
    for ia, (b, st) in enumerate(zip(busy, steps)):
        assert b.strip().startswith(f"annulus {ia + 1}:") and st.strip().startswith(f"annulus {ia + 1}:")
        assert re.search(r"busy \d+ % of the search's .+, and a trial waited [\d.]+ s for it on average", b), b
        assert re.search(r"took [\d.]+ s a trial, [\d.]+ s scoring, [\d.]+ s recording, [\d.]+ s proposing and "
                         r"[\d.]+ s on the files", st), st
        # the draws scored in the reduction threads, which the main thread's scoring leaves out (a user's note of
        # 2026-12-02)
        assert re.search(r", and its reduction threads [\d.]+ s scoring the trial's draws$", st), st
        m = _numbers(r, ia)
        assert m is not None and m["annulus"] == ia + 1
        # every search trial but the seed, and those a re-calibration threw away before they counted
        assert m["trials"] >= r.cfg.per_annulus(r.cfg.n_iter, ia) - 1
        assert 0.0 <= m["busy_fraction"] <= 1.0 and m["trial_wait_s"] >= 0.0 and m["search_s"] > 0
        assert set(m["step_s"]) == {"score", "record", "propose", "rest"}
        assert all(v >= -1e-6 for v in m["step_s"].values()) and not m["since_resume"]
        # the rest, split (NEAR2 note, 2026-11-17): the parts add up to it, a new best's images apart from the
        # trial's files (a user's note of 2026-12-02)
        assert set(m["rest_s"]) == {"checkpoint", "display", "stitch", "best", "files"}
        assert sum(m["rest_s"].values()) <= m["step_s"]["rest"] + 1e-3
        assert m["checkpoint"]["writes"] >= 0
        assert m["thread_score_s"] > 0.0
        # the proposing split: the model's share, and the main thread's own time computing (a user's note of
        # 2026-12-12)
        assert set(m["propose_s"]) == {"model", "cpu"} and 0.0 <= m["propose_s"]["model"] <= m["step_s"]["propose"]
        assert 0.0 <= m["propose_s"]["cpu"] <= m["step_s"]["propose"] + 1e-3
    # the cores the main process computed on, and the reduction threads' own compute while scoring, with no cap on
    # how many score at once (a user's note of 2026-12-12)
    scoring = [s for s in logs if "cores on average" in s]
    assert len(scoring) == 2 and all(re.search(r"annulus \d: over the search the main process computed on [\d.]+ "
                                               r"cores on average, and its reduction threads computed [\d.]+ s of "
                                               r"their [\d.]+ s a trial scoring the draws, with no cap on how many "
                                               r"score at once$", s) for s in scoring), scoring
    for ia in (0, 1):
        m = _numbers(r, ia)
        assert m["score_threads"] == 0 and m["thread_score_wait_s"] < 0.01 and m["process_cores"] > 0.0
        assert 0.0 <= m["thread_score_cpu_s"] <= m["thread_score_s"] + 1e-3
    proposing = [s for s in logs if "s proposing a trial," in s]
    assert len(proposing) == 2 and all(re.search(r"annulus \d: of its [\d.]+ s proposing a trial, [\d.]+ s went to "
                                                 r"the model's proposals, and the main thread ran [\d.]+ s of it, "
                                                 r"waiting the rest", s) for s in proposing), proposing
    split = [s for s in logs if "went to the checkpoint" in s]
    assert len(split) == 2 and all(re.search(r"of that, [\d.]+ s went to the checkpoint \(\d+ writes?.*\), [\d.]+ s to "
                                             r"the display, [\d.]+ s to the running stitch, [\d.]+ s to a new best's "
                                             r"images and KLIP-FM preview and [\d.]+ s to the trial's files and log "
                                             r"line", s) for s in split), split
    with open(os.path.join(r.run_dir, "final_results.json")) as f:
        fin = json.load(f)
    assert [m["annulus"] for m in fin["main"]] == [1, 2]
    with open(os.path.join(r.run_dir, "bench_summary.txt")) as f:
        summ = f.read()
    for ia in (1, 2):
        assert re.search(rf"# main annulus {ia}: busy \d+ % of the search's \d+ s, a trial waited [\d.]+ s for it, "
                         r"[\d.]+ s a trial \(score [\d.]+, record [\d.]+, propose [\d.]+, rest [\d.]+\)", summ), summ


@pytest.mark.parametrize("slow,busy_side", [("main", True), ("reduce", False)])
def test_who_sets_the_pace(tmp_path, monkeypatch, slow, busy_side):
    """A slow main thread with fast reductions is busy and makes the trials wait.  A fast one
    behind slow reductions waits for them, and a trial finds it free."""
    monkeypatch.setenv("KLIP_TPE_DATA", str(tmp_path / "home"))
    logs = []
    r = _runner(tmp_path, logs, n_iter=(10,), ann_edges=[8, 30])
    if slow == "main":
        _slow(r, main_s=0.15)
    else:
        _slow(r, reduce_s=0.25)
    r.run()
    m = _numbers(r, 0)
    if busy_side:
        assert m["busy_fraction"] > 0.8, m
        assert m["trial_wait_s"] > 0.1, "three trials in flight behind a 0.15 s main thread wait for it"
        assert m["step_s"]["rest"] >= 0.15
    else:
        assert m["busy_fraction"] < 0.6, m
        assert m["trial_wait_s"] < 0.05, m


def test_a_cap_on_the_threads_scoring_is_counted_and_set_on_resume(tmp_path, monkeypatch):
    """Under ``RunConfig.score_threads`` the annulus' lines give the reduction threads' wait for a scoring slot,
    and ``set_score_threads``, which ``klip-tpe resume --score-threads`` calls, changes the cap with a line in the
    log and keeps it in the configuration the checkpoint saves (a user's note of 2026-12-12)."""
    from klip_tpe.runner import RunConfig
    monkeypatch.setenv("KLIP_TPE_DATA", str(tmp_path / "home"))
    logs = []
    r = _runner(tmp_path, logs, n_iter=(9,), ann_edges=[8, 30], score_threads=1)
    _slow(r, reduce_s=0.02)
    r.run()
    line = [s for s in logs if "its reduction threads computed" in s]
    assert len(line) == 1 and re.search(r"scoring the draws, after waiting [\d.]+ s a trial for one of the 1 "
                                        r"scoring slots$", line[0]), line
    m = _numbers(r, 0)
    assert m["score_threads"] == 1 and m["thread_score_wait_s"] >= 0.0
    r.set_score_threads(4)
    assert r.cfg.score_threads == 4 and logs[-1] == ("  reduction threads scoring draws: at most 4 at once from now "
                                                     "on (it was at most 1 at once)")
    r.set_score_threads(0)
    assert logs[-1] == "  reduction threads scoring draws: no cap from now on (it was at most 4 at once)"
    r.set_score_threads(0)
    assert logs[-1] == "  reduction threads scoring draws: no cap, as the run has been using"
    r.cfg.score_threads = 3
    assert RunConfig.from_dict(r.cfg.to_dict()).score_threads == 3
    old = r.cfg.to_dict()
    old.pop("score_threads")
    assert RunConfig.from_dict(old).score_threads == 0, "a run saved before the cap resumes without one"


def test_the_cap_on_the_command_line(tmp_path):
    """``--score-threads`` reaches ``RunConfig.score_threads`` from ``near`` and ``generic``, and ``klip-tpe resume
    --score-threads`` changes a run's, which is otherwise kept.  A number below 0 is refused."""
    from klip_tpe import cli
    p = cli._build_parser()
    near = ["near", "--root", "data"]
    assert "score_threads" not in cli._protocol_config(p.parse_args(near))
    assert "score_threads" not in cli._protocol_config(p.parse_args(near + ["--score-threads", "0"]))
    assert cli._protocol_config(p.parse_args(near + ["--score-threads", "4"]))["score_threads"] == 4
    gen = ["generic", "--cube", "c.fits", "--score-threads", "2"]
    assert cli._protocol_config(p.parse_args(gen))["score_threads"] == 2
    res = ["resume", "--root", str(tmp_path), "--run-dir", str(tmp_path)]
    assert p.parse_args(res).score_threads is None, "a resume keeps the run's own"
    assert p.parse_args(res + ["--score-threads", "0"]).score_threads == 0
    for bad in ("-1", "two"):
        with pytest.raises(SystemExit):
            p.parse_args(near + ["--score-threads", bad])


def test_one_trial_at_a_time_gets_no_line(tmp_path, monkeypatch):
    monkeypatch.setenv("KLIP_TPE_DATA", str(tmp_path / "home"))
    logs = []
    r = _runner(tmp_path, logs, batch=1, n_iter=(6,), ann_edges=[8, 30])
    r.run()
    assert not [s for s in logs if "main process" in s]
    assert _numbers(r, 0) is None
    with open(os.path.join(r.run_dir, "final_results.json")) as f:
        assert "main" not in json.load(f)


# ---------------------------------------------------------------------------------------------------------
# what held a NOMIC search's main thread (a user's note of 2026-12-08): the running stitch every 10 trials with
# the best unchanged, a noise map of the whole frame for each panel the display then skipped, and two gzipped
# FITS files a trial at level 9
# ---------------------------------------------------------------------------------------------------------
def test_the_running_stitch_is_made_only_when_the_best_changed(tmp_path):
    """At its turn the running stitch is made when the finished annuli or the running best changed since the
    last one, and otherwise left as it was, with both counted for the annulus' lines."""
    logs = []
    r = _runner(tmp_path, logs)
    made = []
    r._running_stitch = lambda ia, at_end=False: made.append((ia, r._best_images.get("record")))
    r._main_acc = {"n": 0}
    rec1, rec2 = object(), object()
    img1, img2 = [1.0], [2.0]
    r._best_images = {"record": rec1, "clean": img1, "inj": img1}
    r._running_stitch_due(0)
    r._running_stitch_due(0)
    assert made == [(0, rec1)] and r._main_acc["stitch_made"] == 1 and r._main_acc["stitch_kept"] == 1
    r._best_images = {"record": rec2, "clean": img2, "inj": img2}       # a new best
    r._running_stitch_due(0)
    r._running_stitch_due(1)                                            # the next annulus
    r.results.append(None)                                              # an annulus finished
    r._running_stitch_due(1)
    assert len(made) == 4 and r._main_acc["stitch_made"] == 4 and r._main_acc["stitch_kept"] == 1
    r._best_images = {"record": rec2, "clean": [2.0], "inj": img2}      # equal, but another image
    r._running_stitch_due(1)
    assert len(made) == 5, "the images themselves, not their values, say whether it changed"


def test_a_running_stitch_that_failed_is_made_again_at_its_next_turn(tmp_path):
    """A running stitch that raised is logged as skipped and left unmade, so its next turn makes it, though the
    best stands (a review of 2026-12-09), and once made it is kept."""
    logs = []
    r = _runner(tmp_path, logs)
    tries = []

    def stitch(ia, at_end=False):
        tries.append(ia)
        if len(tries) == 1:
            raise OSError("disk full")
    r._running_stitch = stitch
    r._main_acc = {"n": 0}
    r._best_images = {"record": object(), "clean": [1.0], "inj": [1.0]}
    r._running_stitch_due(0)
    assert tries == [0] and "stitch_made" not in r._main_acc and getattr(r, "_stitch_made", None) is None
    assert any(s == "  running stitch skipped: OSError('disk full')" for s in logs), logs[-3:]
    r._running_stitch_due(0)
    r._running_stitch_due(0)
    assert tries == [0, 0] and r._main_acc["stitch_made"] == 1 and r._main_acc["stitch_kept"] == 1


def test_the_main_process_lines_count_the_running_stitches(tmp_path, monkeypatch):
    monkeypatch.setenv("KLIP_TPE_DATA", str(tmp_path / "home"))
    logs = []
    r = _runner(tmp_path, logs, n_iter=(12,), ann_edges=[8, 30], save_fits=True, stitch_every=2)
    r.run()
    split = [s for s in logs if "went to the checkpoint" in s]
    assert len(split) == 1, split
    m = re.search(r", the running stitch made (\d+) times? and left as it was (\d+) times?, the best unchanged$",
                  split[0])
    assert m, split[0]
    n_made, n_kept = int(m.group(1)), int(m.group(2))
    assert n_made >= 1 and n_made + n_kept >= 4
    assert _numbers(r, 0)["stitch"] == {"made": n_made, "kept": n_kept}


def test_the_eval_images_are_written_by_a_thread_of_their_own(tmp_path, monkeypatch):
    """Each trial's two crops go to a writer thread at gzip level 1, and are all on disk when the search ends."""
    import gzip
    import threading
    from astropy.io import fits
    monkeypatch.setenv("KLIP_TPE_DATA", str(tmp_path / "home"))
    logs = []
    r = _runner(tmp_path, logs, n_iter=(6,), ann_edges=[8, 30], save_eval_images=True)
    where, orig = [], gzip.compress

    def compress(data, **kw):
        where.append((threading.current_thread().name, kw.get("compresslevel")))
        return orig(data, **kw)
    monkeypatch.setattr(gzip, "compress", compress)
    r.run()
    d = os.path.join(r.run_dir, "annulus01", "evals")
    files = sorted(os.listdir(d))
    recs = [json.loads(ln) for ln in open(os.path.join(r.run_dir, "results.jsonl")) if ln.strip()]
    want = {f"eval{x['index'] + 1:04d}_{t}.fits.gz" for x in recs if x["annulus"] == 0 for t in ("inj", "clean")}
    assert want and want <= set(files) and not [f for f in files if f.endswith(".part")], files
    assert where and all(n.startswith("klip-evimg") and lvl == r.EVAL_IMAGES_GZIP == 1 for n, lvl in where), where
    with fits.open(os.path.join(d, "eval0002_inj.fits.gz")) as h:
        hd = h[0].header
        assert hd["EVAL"] == 2 and hd["ANNULUS"] == 1 and hd["IMGTYPE"] == "eval inj image crop"
        assert h[0].data.dtype.kind == "f" and h[0].data.ndim == 2 and hd["FULLNX"] >= h[0].data.shape[1]
