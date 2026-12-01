"""An extend writes its run as ``run()`` does: under the run's lock, on the record, its heartbeat stamped.

``Runner.extend`` resumed the run and ran its annuli and final products itself, without the lock, the
registry entry or the heartbeat's thread that ``run()`` takes, so a second resume or extend of the same run
was not refused, and ``heartbeat.json`` changed only as a stage began, stale through a long final grid (a
user's note of 2026-12-01).  What must hold:

* an extend is refused while another process holds the run's lock, before it writes anything,
* while it works it holds the lock, is on the record with its pid, and the heartbeat's thread stamps,
* it ends with the lock free and the heartbeat ``finished``, or, after an exception, the stage it stopped in.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest

from klip_tpe import CalibrationConfig, Runner, ValidationConfig, registry
from klip_tpe.registry import RunLock
from klip_tpe.runner import RunCallback

from conftest import build_synthetic_run

QUIET = lambda *a, **k: None          # noqa: E731

_HOLD = textwrap.dedent("""
    import sys, time
    sys.path.insert(0, {code!r})
    from klip_tpe.registry import RunLock
    lk = RunLock({d!r})
    print("held" if lk.acquire() else "refused", flush=True)
    time.sleep(120)
""")


def _holder(d):
    """Hold the run's lock from another process, as a running resume would."""
    code = os.path.dirname(os.path.dirname(os.path.abspath(registry.__file__)))
    pr = subprocess.Popen([sys.executable, "-c", _HOLD.format(code=code, d=str(d))], stdout=subprocess.PIPE,
                          text=True)
    assert pr.stdout.readline().strip() == "held"
    return pr


def _small():
    return build_synthetic_run(ann_edges=[8, 30], n_iter=[5], n_init=2, param_verify=False, stitch_every=0,
                               calibration=CalibrationConfig(recal_budget=0),
                               validation=ValidationConfig(n_top=1, n_valid=1))


@pytest.fixture
def finished(tmp_path, monkeypatch):
    monkeypatch.setenv("KLIP_TPE_DATA", str(tmp_path / "home"))          # the run registry, the test's own
    d = tmp_path / "run_x"
    red, space, obj, samp, cfg = _small()
    Runner(red, space, obj, samp, cfg, str(d), log=QUIET).run()
    return d


class _Watch(RunCallback):
    """What a second writer, the record and the heartbeat see while the extend evaluates."""

    def __init__(self, d):
        self.d, self.seen = d, []

    def on_eval(self, runner, record, inj, clean, is_best):
        other = RunLock(self.d)                        # a second writer, from this process
        taken = other.acquire(wait=0.0)
        if taken:
            other.release()
        mine = [r for r in registry.records_for(str(self.d)) if r.get("pid") == os.getpid()]
        t = runner.hb._thread
        self.seen.append({"second_writer": taken, "registered": bool(mine),
                          "stamping": t is not None and t.is_alive()})


def test_an_extend_holds_the_lock_and_stamps_its_heartbeat(finished):
    d = finished
    before = registry.records_for(str(d))
    red, space, obj, samp, cfg = _small()
    watch = _Watch(d)
    r = Runner.extend(str(d), red, obj, samp, [8], log=QUIET, callbacks=[watch])
    assert len(r.results) == 1 and r.results[0].n_evaluations == 8
    assert len(watch.seen) == 3                                        # evaluations 6 to 8
    assert all(not s["second_writer"] for s in watch.seen), "a second writer was let in"
    assert all(s["registered"] and s["stamping"] for s in watch.seen)
    assert len(registry.records_for(str(d))) == len(before) + 1
    hb = json.load(open(d / "heartbeat.json"))
    assert hb["stage"] == "finished" and hb["pid"] == os.getpid()
    lk = RunLock(d)
    assert lk.acquire(wait=0.0), "the extend left the lock held"
    lk.release()
    assert r._lock is None


def test_an_extend_is_refused_while_another_holds_the_lock(finished):
    d = finished
    recs = (d / "results.jsonl").read_text()
    ck = (d / "checkpoint.json").read_bytes()
    pr = _holder(d)
    try:
        red, space, obj, samp, cfg = _small()
        with pytest.raises(RuntimeError, match="being written by another process"):
            Runner.extend(str(d), red, obj, samp, [8], log=QUIET)
    finally:
        pr.kill()
        pr.wait(timeout=30)
    assert (d / "results.jsonl").read_text() == recs and (d / "checkpoint.json").read_bytes() == ck


def test_an_extend_that_raises_frees_the_lock_and_keeps_its_stage(finished, monkeypatch):
    d = finished
    red, space, obj, samp, cfg = _small()

    def boom(self, *a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(Runner, "finish", boom)
    with pytest.raises(RuntimeError, match="boom"):
        Runner.extend(str(d), red, obj, samp, [7], log=QUIET)
    hb = json.load(open(d / "heartbeat.json"))
    assert hb["stage"] != "finished" and hb["pid"] == os.getpid()
    lk = RunLock(d)
    assert lk.acquire(wait=0.0)
    lk.release()
