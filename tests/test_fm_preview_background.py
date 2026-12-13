"""The live KLIP-FM preview at each new best, made in the background during a search (A §9.3).

From a user's note of 2026-12-11.  In the outer annuli of a NOMIC run each new best held the search 5 to 13 min:
the preview's clean KLIP-FM reduction waited for the CPU workers behind the trials in flight while the main thread
scored no trial and handed out none, and the cards ran dry.  What must hold:

* during a search on worker processes the preview is made on a thread of its own, so trials go on being scored
  while it is made, at most one is made at a time, and a newer best's replaces one still waiting,
* the best takes its preview only while it stands, and the search's end waits for the best's,
* where the search's trials carry no clean image and the annulus has no validation, the products take the clean
  image of the final best's preview, as they did when the preview was made on the main thread,
* a serial reducer makes the preview on the main thread, as before, and ``klip-tpe resume`` can turn it off or on.
"""
from __future__ import annotations

import json
import os
import threading
import time

import numpy as np

from conftest import PARTS, build_synthetic_run
from klip_tpe import MawetPeakSNR, Objective, PartitionedReducer, ValidationConfig, cli
from klip_tpe.runner import Runner
from klip_tpe.synthetic import make_synthetic_partitions


class _Slow:
    """A partition reducer whose jobs take ``seconds`` more, so a search lasts long enough to watch."""

    def __init__(self, r, seconds):
        self.r, self.seconds = r, float(seconds)

    def reduce(self, req):
        time.sleep(self.seconds)
        return self.r.reduce(req)

    def __getattr__(self, name):
        return getattr(self.r, name)


def _runner(tmp_path, logs, clean=True, validate=True, n_iter=(16,), workers=4, slow=0.5, trial_s=0.0, gate=0,
            **over):
    """A pipelined search on threads whose reducer makes KLIP-FM images, its preview taking ``slow`` seconds more
    and each job ``trial_s``.  With ``gate``, a preview made in the background waits instead until ``gate`` more
    trials have entered the history since it started, or the search has ended, so a test does not race the search
    against a fixed time (a note from the GitHub agent, 2026-12-11: CI's Python 3.10 runner ended the search before
    the first preview of 0.5 s)."""
    kw = dict(ann_edges=[8, 30], n_iter=list(n_iter), n_init=3, seed=5, save_fits=True, candidates=False,
              verify=False, param_verify=False, batch=3, batch_mode="pipeline", fm_preview=True, fm_curve=False,
              stitch_every=0, validation=ValidationConfig(n_top=1, n_valid=1) if validate else
              ValidationConfig(n_top=0, n_valid=0))
    kw.update(over)
    _, space, _, samp, cfg = build_synthetic_run(**kw)
    reds = make_synthetic_partitions(PARTS, k_opts=[6, 12], fm=True)
    if trial_s:
        reds = {pid: _Slow(r, trial_s) for pid, r in reds.items()}
    pr = PartitionedReducer(reds, max_workers=workers, pool="threads")
    obj = Objective(MawetPeakSNR(pxscale=pr.pxscale, fwhm=pr.fwhm), clean_subtract=clean)
    r = Runner(pr, space, obj, samp, cfg, str(tmp_path / "run"), log=logs.append)
    seen = {"calls": [], "now": 0, "most": 0, "appended": [], "at_end": None}
    lock = threading.Lock()
    fm_pass, append, finish = r._fm_pass, r._append, r._fm_preview_finish

    def slow_fm(*a, **k):
        with lock:
            seen["now"] += 1
            seen["most"] = max(seen["most"], seen["now"])
        t0 = time.time()
        try:
            if gate and threading.current_thread().name == "klip-fm-preview":
                n0, deadline = len(seen["appended"]), t0 + 10.0
                while (len(seen["appended"]) < n0 + gate and getattr(r, "_in_search", False)
                       and time.time() < deadline):
                    time.sleep(0.002)
            else:
                time.sleep(slow)
            return fm_pass(*a, **k)
        finally:
            with lock:
                seen["now"] -= 1
                seen["calls"].append((t0, time.time(), threading.current_thread().name, a[3]))

    def timed_append(rec):
        seen["appended"].append(time.time())
        return append(rec)

    def timed_finish():
        finish()
        b = r._best_images
        seen["at_end"] = (b.get("record"), b.get("fm"), b.get("clean"),
                          None if r.history is None else r.history.best()[0])
    r._fm_pass, r._append, r._fm_preview_finish = slow_fm, timed_append, timed_finish
    r._seen = seen
    return r


def test_the_search_goes_on_while_a_new_bests_preview_is_made(tmp_path, monkeypatch):
    monkeypatch.setenv("KLIP_TPE_DATA", str(tmp_path / "home"))
    logs = []
    # each preview made in the background waits for two more trials, or the search's end, so trials go on being
    # scored while it is made unless the main thread waits for it
    r = _runner(tmp_path, logs, gate=2)
    r.run()
    seen = r._seen
    search = [c for c in seen["calls"] if c[2] == "klip-fm-preview"]
    assert search, "the previews during the search were made on their own thread"
    assert seen["most"] == 1, "no two previews at once"
    # a preview made while trials were coming in did not stop them
    last = max(seen["appended"])
    during = [c for c in search if c[1] < last]
    assert during and all(any(t0 < t < t1 for t in seen["appended"]) for t0, t1, _, _ in during), \
        "trials were scored while each preview of the search was made"
    # the search's end waited for the best's preview, which the best took
    rec, fm, _, bi = seen["at_end"]
    assert rec is not None and rec.index == bi and fm is not None and fm["fm_image"] is not None
    assert rec is not None and len(fm["sources"]) == len(rec.sources)
    assert not [ln for ln in logs if "preview failed" in ln]
    # the main process' line counts the new bests' images without the preview's wait
    done = json.load(open(os.path.join(r.run_dir, "annulus01", "annulus_done.json")))
    m = done["main"]
    assert m["rest_s"]["best"] < 0.5 / 4, m["rest_s"]
    # and the annulus' end says what the previews cost (a user's note of 2026-12-11)
    fp = done["fm_preview"]
    assert fp["made"] == len(search) and fp["asked"] >= fp["made"] >= fp["shown"] >= 1 and fp["failed"] == 0, fp
    assert fp["asked"] == fp["shown"] + fp["replaced"], fp
    # the times, to the millisecond, as long as the stand-in's own: a preview gated on two trials can last under
    # 0.05 s on a fast machine, which rounded to 0.1 s read as 0 (a note from the GitHub agent, 2026-12-12)
    assert fp["make_max_s"] >= fp["make_mean_s"] >= 0 and fp["lag_max_s"] >= fp["lag_mean_s"] >= 0, fp
    assert fp["make_max_s"] >= round(max(c[1] - c[0] for c in search), 3) and fp["end_wait_s"] >= 0, (fp, search)
    said = [ln for ln in logs if ln.startswith("  annulus 1: KLIP-FM previews in the background for ")]
    assert len(said) == 1 and f", {fp['made']} made and {fp['shown']} shown" in said[0], said


def test_a_newer_best_replaces_the_preview_waiting_and_a_replaced_one_is_dropped(tmp_path):
    logs = []
    r = _runner(tmp_path, logs)
    started = []
    r._fm_preview_start = (lambda f: (lambda job: (started.append(job["tag"]), f(job))))(r._fm_preview_start)
    r.ia = 0
    gate = threading.Event()
    r._fm_preview_make = lambda job: (gate.wait(5), {"fm_image": np.ones((4, 4)), "clean": np.zeros((4, 4))})[1]
    inj = [type("I", (), {"fm_image": None})() for _ in range(3)]
    recs = [object() for _ in range(3)]
    jobs = [{"rec": recs[k], "inj": inj[k], "clean": None, "tag": f"a1_e{k + 1}_fm"} for k in range(3)]
    r._best_images = {"record": recs[0], "clean": None}
    r._fm_preview_want(jobs[0])                       # made at once
    r._best_images = {"record": recs[1], "clean": None}
    r._fm_preview_want(jobs[1])                       # waits behind it
    r._best_images = {"record": recs[2], "clean": None}
    r._fm_preview_want(jobs[2])                       # and replaces the one waiting
    assert started == ["a1_e1_fm"] and r._fmp["next"] is jobs[2]
    gate.set()
    r._fm_preview_finish()
    assert started == ["a1_e1_fm", "a1_e3_fm"], "the replaced best's preview was never made"
    assert inj[0].fm_image is None, "a preview whose best was replaced is dropped"
    assert inj[2].fm_image is not None and r._best_images["fm"]["fm_image"] is inj[2].fm_image
    assert r._best_images["clean"] is not None, "a best without a clean image takes the preview's"
    assert r._fmp["busy"] is None and r._fmp["next"] is None
    # the annulus' line counts them: three asked for, two made, one shown, two replaced
    got = r._fm_preview_note(0)
    assert {k: got[k] for k in ("asked", "made", "shown", "failed", "replaced")} == \
        {"asked": 3, "made": 2, "shown": 1, "failed": 0, "replaced": 2}, got
    assert got["lag_max_s"] >= got["lag_mean_s"] >= 0 and got["end_wait_s"] >= 0
    assert logs[-1].startswith("  annulus 1: KLIP-FM previews in the background for 3 new bests, 2 made and 1 "
                               "shown, each shown 0s after its best on average and 0s at most, and the search's "
                               "end "), logs[-1]
    assert r._fm_preview_note(0) is None, "the counts start over"


def test_without_clean_images_or_validation_the_products_take_the_previews_clean_image(tmp_path, monkeypatch):
    """Where the trials carry no clean image and nothing validates, the annulus' clean product is the final best's
    preview's clean image (a note from the GitHub agent, 2026-12-11)."""
    monkeypatch.setenv("KLIP_TPE_DATA", str(tmp_path / "home"))
    logs = []
    r = _runner(tmp_path, logs, clean=False, validate=False, n_iter=(12,))
    assert not r._needs_clean()
    r.run()
    rec, fm, clean, bi = r._seen["at_end"]
    assert rec is not None and rec.index == bi and fm is not None and clean is fm["clean"]
    from astropy.io import fits
    path = os.path.join(r.run_dir, "annulus01", "best_clean.fits")
    assert os.path.exists(path), os.listdir(os.path.dirname(path))
    got = fits.getdata(path)
    assert np.allclose(got, fm["clean"], equal_nan=True, rtol=1e-6, atol=1e-6)


def test_a_serial_reducer_makes_the_preview_on_the_main_thread(tmp_path, monkeypatch):
    monkeypatch.setenv("KLIP_TPE_DATA", str(tmp_path / "home"))
    logs = []
    r = _runner(tmp_path, logs, workers=1, n_iter=(8,), slow=0.0)
    assert not r._parallel_reducer()
    r.run()
    assert r._seen["calls"] and all(c[2] == "MainThread" for c in r._seen["calls"])
    assert not [ln for ln in logs if "KLIP-FM previews in the background" in ln], "none made in the background"
    assert "fm_preview" not in json.load(open(os.path.join(r.run_dir, "annulus01", "annulus_done.json")))


def test_resume_can_turn_the_preview_off_or_on(tmp_path, monkeypatch):
    """``klip-tpe resume --no-fm-preview`` turns the preview off from then on, with a line, and the checkpoint keeps
    it.  Without the option a resume keeps the run's (a user's note of 2026-12-11)."""
    p = cli._build_parser()
    a = p.parse_args(["resume", "--root", str(tmp_path), "--run-dir", str(tmp_path)])
    assert a.fm_preview is None
    assert p.parse_args(["resume", "--root", str(tmp_path), "--no-fm-preview"]).fm_preview is False
    assert p.parse_args(["resume", "--root", str(tmp_path), "--fm-preview"]).fm_preview is True
    logs = []
    r = _runner(tmp_path, logs, n_iter=(4,))
    r.set_fm_preview(False)
    assert r.cfg.fm_preview is False and logs[-1] == ("  KLIP-FM preview at each new best: off from now on "
                                                      "(it was on)")
    r.set_fm_preview(False)
    assert logs[-1] == "  KLIP-FM preview at each new best: off, as the run has been using"
    r.ia, r.history = 0, None
    assert json.loads(r._serialize_checkpoint(r._checkpoint_snapshot(False)))["config"]["fm_preview"] is False
