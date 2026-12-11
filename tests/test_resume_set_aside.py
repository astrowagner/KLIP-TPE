"""A resume sets aside the records written after the checkpoint it starts from.

From a user's note of 2026-12-11.  A trial's record goes into ``results.jsonl`` as the trial enters the history, and the
checkpoint is taken after its bookkeeping, so a run stopped in between left a record the checkpoint did not count.
The resume ran that trial again and wrote its record a second time.  What must hold:

* the resume moves the records after the last one the checkpoint counts to ``results_superseded.jsonl`` (and
  ``results.txt``'s lines to ``results_superseded.txt``), with a line in the log, so ``results.jsonl`` holds each
  trial once,
* the last record the checkpoint counts is its last evaluation's, found in the file, since a resume before the fix
  left repeats that make the file longer than the checkpoint's count,
* lines after it that are not records of the checkpoint's annulus or a later one stay where they are,
* a command that reads a run without running it moves nothing.
"""
from __future__ import annotations

import json
import os

import pytest

from conftest import build_synthetic_run
from klip_tpe import CalibrationConfig, PartitionedReducer, ValidationConfig
from klip_tpe.runner import Runner


def _objs():
    red, space, obj, samp, cfg = build_synthetic_run(
        ann_edges=[8, 30], n_iter=[12], n_init=3, seed=5, save_fits=False, candidates=False, verify=False,
        param_verify=False, batch=3, batch_mode="pipeline", fm_preview=False, fm_curve=False,
        validation=ValidationConfig(n_top=1, n_valid=1), calibration=CalibrationConfig(recal_budget=0, forced=[1e-3]))
    return PartitionedReducer(red.reducers, max_workers=4, pool="threads"), space, obj, samp, cfg


def _records(d):
    return [json.loads(ln) for ln in open(os.path.join(d, "results.jsonl")) if ln.strip()]


def _stopped_run(d, at=7):
    """A run stopped after trial ``at`` entered the history and before its checkpoint was taken."""
    red, space, obj, samp, cfg = _objs()
    r = Runner(red, space, obj, samp, cfg, d, log=lambda s: None)
    take = r.checkpoint

    def checkpoint(final_annulus=False, routine=False):
        if routine and r.history is not None and len(r.history) == at:
            raise KeyboardInterrupt
        return take(final_annulus=final_annulus, routine=routine)
    r.checkpoint = checkpoint
    with pytest.raises(KeyboardInterrupt):
        r.run()
    return red, obj, samp


def test_a_resume_sets_aside_the_records_past_its_checkpoint(tmp_path):
    d = str(tmp_path / "run")
    red, obj, samp = _stopped_run(d)
    before = _records(d)
    st = json.load(open(os.path.join(d, "checkpoint.json")))
    assert len(before) == st["records_count"] + 1, "the stopped trial's record is past the checkpoint's count"
    logs = []
    r = Runner.resume(d, red, obj, samp, log=logs.append)
    r.run()
    said = [ln for ln in logs if "written after the checkpoint" in ln and "set aside in results_superseded.jsonl" in ln]
    assert len(said) == 1 and "annulus 1 eval 7" in said[0], said
    recs = [x for x in _records(d) if x["annulus"] == 0]
    keys = [(x["annulus"], x["index"]) for x in recs]
    assert len(keys) == len(set(keys)), "each trial once"
    gone = [json.loads(ln) for ln in open(os.path.join(d, "results_superseded.jsonl"))]
    assert [(x["annulus"], x["index"]) for x in gone] == [(0, 6)]
    assert gone[0]["x"] == recs[6]["x"] and gone[0]["score"] == recs[6]["score"], "the same trial, run again"
    txt = [ln for ln in open(os.path.join(d, "results.txt")) if not ln.startswith("#")]
    assert len(txt) == len(_records(d)) and len(open(os.path.join(d, "results_superseded.txt")).readlines()) == 1


def test_lines_of_an_earlier_annulus_stay(tmp_path):
    d = str(tmp_path / "run")
    red, obj, samp = _stopped_run(d)
    first = open(os.path.join(d, "results.jsonl")).readline()
    with open(os.path.join(d, "results.jsonl"), "a") as f:
        f.write(json.dumps(dict(json.loads(first), annulus=-1)) + "\n")
    n = len(open(os.path.join(d, "results.jsonl")).readlines())
    logs = []
    r = Runner.resume(d, red, obj, samp, log=logs.append)
    r._ckpt_ia = r.ia                                   # what the run's start reads
    r._resumed = True
    with r._live():
        pass
    assert len(open(os.path.join(d, "results.jsonl")).readlines()) == n
    assert any("not all of them records of annulus 1 or later, so they stay" in ln for ln in logs), logs
    assert not os.path.exists(os.path.join(d, "results_superseded.jsonl"))


def test_reading_a_run_moves_nothing(tmp_path):
    d = str(tmp_path / "run")
    red, obj, samp = _stopped_run(d)
    n = len(open(os.path.join(d, "results.jsonl")).readlines())
    Runner.resume(d, red, obj, samp, log=lambda s: None)       # as rescore, elect and rereduce read a run
    assert len(open(os.path.join(d, "results.jsonl")).readlines()) == n
    assert not os.path.exists(os.path.join(d, "results_superseded.jsonl"))


def test_a_repeat_an_earlier_resume_left_does_not_move_the_cut(tmp_path):
    """A resume before the fix that ran a trial again left its first record in the file, one line more than the
    checkpoint counts.  The cut still falls after the checkpoint's last evaluation, so only the stopped trial's
    record goes aside and every record of the history stays."""
    d = str(tmp_path / "run")
    red, obj, samp = _stopped_run(d)
    path = os.path.join(d, "results.jsonl")
    lines = open(path).readlines()
    st = json.load(open(os.path.join(d, "checkpoint.json")))
    n = st["records_count"]
    j = next(k for k, ln in enumerate(lines) if json.loads(ln)["annulus"] == 0 and json.loads(ln)["index"] == 3)
    stale = json.loads(lines[j])
    stale["x"] = [v * 0.5 for v in stale["x"]]               # another trial at that index, as under --batch auto
    lines.insert(j, json.dumps(stale) + "\n")
    open(path, "w").writelines(lines)
    tpath = os.path.join(d, "results.txt")
    tl = open(tpath).readlines()
    head = 1 if tl[0].startswith("#") else 0
    tl.insert(head + j, tl[head + j])
    open(tpath, "w").writelines(tl)
    assert len(lines) == n + 2
    logs = []
    r = Runner.resume(d, red, obj, samp, log=logs.append)
    r._ckpt_ia, r._resumed = r.ia, True                        # what the run's start reads
    with r._live():
        pass
    gone = [json.loads(ln) for ln in open(os.path.join(d, "results_superseded.jsonl"))]
    assert [(x["annulus"], x["index"]) for x in gone] == [(0, len(r.history))], gone    # the stopped trial's
    kept = open(path).readlines()
    assert len(kept) == n + 1 and kept[j] == json.dumps(stale) + "\n"
    assert len(open(tpath).readlines()) == head + n + 1
    assert len(open(os.path.join(d, "results_superseded.txt")).readlines()) == 1


def test_where_the_checkpoint_has_no_evaluation_its_count_marks_the_cut(tmp_path):
    """With no evaluation in the checkpoint's history the cut is its count, provided the line after it is the
    annulus' first evaluation, and the file stays as it is when that line is another."""
    red, space, obj, samp, cfg = _objs()
    logs = []
    r = Runner(red, space, obj, samp, cfg, str(tmp_path / "run"), log=logs.append)
    rec = lambda a, i: json.dumps({"annulus": a, "index": i, "x": [0.5]}) + "\n"      # noqa: E731
    r.records_count = 2
    assert r._records_counted([rec(0, 0), rec(0, 1), rec(1, 0), rec(1, 1)], 1, None) == 2
    assert r._records_counted([rec(0, 0), rec(0, 1)], 1, None) == 2
    assert r._records_counted([rec(0, 0), rec(0, 1), rec(1, 3)], 1, None) is None
    assert "the first not annulus 2's first evaluation, so they stay" in logs[-1]
    assert r._records_counted([rec(0, 0), rec(0, 1), rec(0, 2)], 0, (1, [0.5])) == 2
    assert r._records_counted([rec(0, 0), rec(0, 1), rec(0, 1), rec(0, 2)], 0, (1, [0.5])) == 3, "the last record"
    assert r._records_counted([rec(0, 0), rec(0, 5), rec(0, 6)], 0, (1, [0.5])) is None
    assert "the checkpoint's last evaluation, annulus 1 eval 2, is not among its last 2 line(s)" in logs[-1]
    n_logs = len(logs)
    assert r._records_counted([rec(0, 0)], 0, (1, [0.5])) is None and len(logs) == n_logs, \
        "a file shorter than the count, which the checkpoint's reading reports, moves nothing"
