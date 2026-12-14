"""One evaluation must enter the optimizer's history once.

``results.jsonl`` is append-only and nothing guarantees an index appears once: two processes
on the same run directory both append (the registry guard is best-effort and a stale entry
lets a second ``klip-tpe resume`` through), and a resume can re-log what it replayed.  On
rxj0534/p4 that produced 114 duplicated evaluations -- same ``x``, same ``score``, only
``wall_s`` differing, because both processes evaluated the same configuration and the later
one was competing for cores.

A duplicated point is not harmless: TPE fits a density to these points, so a repeat doubles
that configuration's weight.  What must NOT be collapsed is the calibration loop, which
legitimately re-runs indices 0..n at each trial contrast, leaving several segments that each
start at ``index == 0``.
"""
from __future__ import annotations

import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "dedup_results", os.path.join(HERE, "scripts", "dedup_results.py"))
dd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dd)


def _rec(ia, idx, score, contrast=1e-4, wall=10.0, x=(1.0, 2.0)):
    return json.dumps({"annulus": ia, "index": idx, "x": list(x), "score": score,
                       "phase": "tpe", "contrast": contrast, "wall_s": wall})


def test_calibration_segments_are_not_duplicates():
    """Four seed segments at four contrasts, each replaying indices 0..2: 12 records, all kept."""
    lines = []
    for c in (2.8e-4, 1.8e-4, 1.4e-4, 1.7e-4):
        for i in range(3):
            lines.append(_rec(0, i, 3.0 + i, contrast=c))
    out, st = dd.dedup(lines)
    assert st["dropped"] == 0, "the calibration loop must survive de-duplication"
    assert len(out) == 12
    assert len(dd.segments([json.loads(l) for l in lines])) == 4


def test_a_second_writer_is_collapsed_keeping_the_first():
    """The real shape: one segment, and a second process re-logging the same indices with a
    longer wall time."""
    lines = [_rec(0, 0, 5.0)]
    lines += [_rec(0, i, 10.0 + i, wall=20.0) for i in range(1, 6)]
    lines += [_rec(0, i, 10.0 + i, wall=99.0) for i in (3, 4, 5)]      # the second writer
    out, st = dd.dedup(lines)
    assert st["dropped"] == 3 and st["kept"] == 6
    walls = [json.loads(l)["wall_s"] for l in out if json.loads(l)["index"] in (3, 4, 5)]
    assert walls == [20.0, 20.0, 20.0], "keep the uncontended timing, i.e. the first record"
    assert [json.loads(l)["index"] for l in out] == [0, 1, 2, 3, 4, 5]


def test_annuli_do_not_collide():
    lines = [_rec(0, 0, 1.0), _rec(0, 1, 2.0), _rec(1, 0, 3.0), _rec(1, 1, 4.0)]
    out, st = dd.dedup(lines)
    assert st["dropped"] == 0, "annulus 1 index 0 is not a repeat of annulus 0 index 0"


def test_unparsable_lines_are_counted_and_kept():
    lines = [_rec(0, 0, 1.0), "{truncated", _rec(0, 1, 2.0), _rec(0, 1, 2.0)]
    out, st = dd.dedup(lines)
    assert st["unparsable"] == 1 and st["dropped"] == 1
    assert "{truncated" in out, "a half-written line is evidence, not garbage to discard"


def test_the_loader_drops_duplicates_at_read_time(tmp_path):
    """Belt and braces: even on a file nobody cleaned, the history must not double-count."""
    from klip_tpe.runner import Runner

    src = open(os.path.join(HERE, "klip_tpe", "runner.py")).read()
    i = src.index("def _load_history_jsonl")
    body = src[i:src.index("\n    def ", i + 1)]          # the method, to the next one
    assert "seen, uniq, ndup" in body, "the read-time guard has to stay"
    assert "uniq.append(r)" in body and "ndup += 1" in body

    class _Fake:
        space = type("S", (), {"ndim": 2})()
        cfg = type("C", (), {"contrast0": 1e-4})()
        def __init__(self, d): self.run_dir = d
        def log(self, m): self.logged = m
    f = _Fake(str(tmp_path))
    with open(os.path.join(str(tmp_path), "results.jsonl"), "w") as fh:
        fh.write(_rec(0, 0, 1.0) + "\n")
        for i in range(1, 4):
            fh.write(_rec(0, i, float(i)) + "\n")
        fh.write(_rec(0, 3, 3.0, wall=99.0) + "\n")          # the duplicate
    h, c = Runner._load_history_jsonl(f, 0)
    assert h is not None and len(h) == 4, f"expected 4 unique points, got {len(h)}"
    assert getattr(f, "logged", "").find("duplicated") > 0


def test_read_records_drops_repeats_but_keeps_calibration_segments(tmp_path):
    """bench.read_records feeds the paper's evaluation counts and running-best curves, so it
    has to make the same distinction the loader does."""
    from klip_tpe import bench

    p = tmp_path / "results.jsonl"
    lines = []
    for c in (2.8e-4, 1.7e-4):                      # two calibration segments
        for i in range(3):
            lines.append(_rec(0, i, 3.0 + i, contrast=c))
    lines += [_rec(0, i, 10.0 + i) for i in range(3, 8)]
    lines += [_rec(0, i, 10.0 + i, wall=99.0) for i in (5, 6, 7)]     # a second writer
    p.write_text("\n".join(lines) + "\n")

    last = bench.read_records(str(tmp_path))
    assert [r["index"] for r in last] == [0, 1, 2, 3, 4, 5, 6, 7], "repeats gone, order kept"
    assert [r["wall_s"] for r in last if r["index"] in (5, 6, 7)] == [10.0] * 3

    every = bench.read_records(str(tmp_path), last_segment=False)
    assert len(every) == 11, "both calibration segments survive when the caller wants them all"
    assert sum(1 for r in every if r["index"] == 0) == 2


def test_read_records_is_idempotent_on_a_clean_file(tmp_path):
    from klip_tpe import bench
    lines = [_rec(0, i, float(i)) for i in range(6)]
    (tmp_path / "results.jsonl").write_text("\n".join(lines) + "\n")
    assert len(bench.read_records(str(tmp_path))) == 6


def test_a_repeat_holding_another_trial_is_counted_apart(tmp_path, capsys):
    """A resume under ``--batch auto`` or the cards' lanes could log another trial at an index, whose later record
    is the one in the run's history.  The script and the loader count those repeats apart, by the trial's point,
    last draw and contrast, and still keep the first of each until the counts on real runs say otherwise (a note
    from the GitHub agent, 2026-12-11)."""
    from klip_tpe.runner import Runner

    lines = [_rec(0, i, 10.0 + i) for i in range(4)]
    lines.append(_rec(0, 2, 12.0, wall=99.0))                  # the same trial, other timings
    lines.append(_rec(0, 3, 9.0, x=(1.5, 2.5)))                # another trial at index 3
    out, st = dd.dedup(lines)
    assert st["dropped"] == 2 and st["differ"] == 1 and st["kept"] == 4, st
    assert [json.loads(ln)["x"] for ln in out] == [[1.0, 2.0]] * 4, "the first of each kept"
    with open(os.path.join(str(tmp_path), "results.jsonl"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    assert dd.main([str(tmp_path)]) == 0
    said = capsys.readouterr().out
    assert "2 duplicate(s) -> 4 kept, 1 of the duplicates another trial than the first record of their index" in said

    class _Fake:
        space = type("S", (), {"ndim": 2})()
        cfg = type("C", (), {"contrast0": 1e-4})()

        def __init__(self, d):
            self.run_dir, self.logged = d, []

        def log(self, m):
            self.logged.append(m)
    f = _Fake(str(tmp_path))
    h, _ = Runner._load_history_jsonl(f, 0)
    assert len(h) == 4 and list(h.X[3]) == [1.0, 2.0]
    assert f.logged == ["  results.jsonl: annulus 1 had 2 duplicated evaluation(s), the first of each kept (4 unique), "
                        "1 of them another trial than the first record of its index, as a resume under --batch auto "
                        "or the cards' lanes could log.  scripts/dedup_results.py rewrites the file itself."], f.logged


def test_a_resumes_repeat_of_index_0_is_a_repeat_not_a_segment(tmp_path):
    """A run stopped between its first record and the checkpoint after it, then resumed, logged its index 0 twice,
    the same trial.  That pair is a repeat within one history, not a re-calibration's restart, for the script, the
    loader, ``bench.read_records`` and the reproducer alike, while a restart at another contrast still starts a
    segment (a note from the GitHub agent, 2026-12-12)."""
    from klip_tpe import bench
    from klip_tpe.reproduce import _segments, count_repeats
    from klip_tpe.runner import Runner

    lines = [_rec(0, 0, 5.0), _rec(0, 0, 5.0, wall=99.0)] + [_rec(0, i, 10.0 + i) for i in (1, 2)]
    out, st = dd.dedup(lines)
    assert dd.segments([json.loads(ln) for ln in lines]) == [(0, 4)]
    assert st["dropped"] == 1 and st["differ"] == 0 and [json.loads(ln)["wall_s"] for ln in out] == [10.0] * 3, st
    recs = [json.loads(ln) for ln in lines]
    assert count_repeats(recs) == (1, 0) and [[r["index"] for r in h] for h in _segments(recs)] == [[0, 1, 2]]
    (tmp_path / "results.jsonl").write_text("\n".join(lines) + "\n")
    assert [r["index"] for r in bench.read_records(str(tmp_path), last_segment=False)] == [0, 1, 2]

    class _Fake:
        space = type("S", (), {"ndim": 2})()
        cfg = type("C", (), {"contrast0": 1e-4})()

        def __init__(self, d):
            self.run_dir, self.logged = d, []

        def log(self, m):
            self.logged.append(m)
    f = _Fake(str(tmp_path))
    h, _ = Runner._load_history_jsonl(f, 0)
    assert len(h) == 3 and f.logged and "had 1 duplicated evaluation(s), the first of each kept (3 unique)" \
        in f.logged[0], f.logged
    # a restart at another contrast, its seed the same point, still starts a segment
    lines = [_rec(0, 0, 5.0), _rec(0, 0, 4.0, contrast=2e-4)] + [_rec(0, i, 10.0 + i, contrast=2e-4) for i in (1, 2)]
    assert dd.segments([json.loads(ln) for ln in lines]) == [(0, 1), (1, 4)]
    assert dd.dedup(lines)[1]["dropped"] == 0
    assert [[r["index"] for r in h] for h in _segments([json.loads(ln) for ln in lines])] == [[0], [0, 1, 2]]


def test_the_scripts_rules_are_the_packages():
    """``scripts/dedup_results.py`` keeps its own copies of ``klip_tpe.reproduce.same_trial`` and ``starts_history``,
    so it runs without the package.  The copies must give the package's answers (a note from the GitHub agent,
    2026-12-12)."""
    from klip_tpe.reproduce import same_trial, starts_history

    base = {"annulus": 0, "index": 0, "x": [1.0, 2.0], "sources": [[0.5, 30.0, 1e-3]], "contrast": 1e-3,
            "score": 5.0, "wall_s": 1.0}
    others = [dict(base), dict(base, score=6.0, wall_s=9.0), dict(base, x=[1.0, 2.5]),
              dict(base, sources=[[0.5, 31.0, 1e-3]]), dict(base, contrast=2e-3), dict(base, index=1),
              dict(base, index=3, x=[0.0, 0.0])]
    for a in [base] + others:
        assert dd.starts_segment(None, a) == starts_history(None, a)
        for b in others:
            assert dd.same_trial(a, b) == same_trial(a, b), (a, b)
            assert dd.starts_segment(a, b) == starts_history(a, b), (a, b)

