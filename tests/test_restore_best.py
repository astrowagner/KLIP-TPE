"""A resume restores the best-so-far images by reducing the evaluation's last draw again.

An evaluation of several draws keeps its last draw's sources, so the re-reduction is that draw, and its
score is its own, not the evaluation's mean.  The line said "re-scored 17.459 vs logged 16.916" on a NOMIC
run, the third draw's own score against the mean of three (a user's note of 2026-11-30).  It names the draw
now and compares like with like.
"""
from __future__ import annotations

import types

import numpy as np

from klip_tpe import Runner
from klip_tpe.optimizers import History

from conftest import build_synthetic_run


def _runner(tmp_path, n_draws):
    red, space, obj, samp, cfg = build_synthetic_run()
    cfg.n_remeasure = n_draws
    logs = []
    r = Runner(red, space, obj, samp, cfg, str(tmp_path / "run"), log=logs.append)
    return r, space, logs


def _record(draws):
    """A record as the search makes it, the mean of ``draws`` on the last one's."""
    rec = types.SimpleNamespace(phase="tpe", raw_score=1.0, wall_s=3.0, sources=[(0.5, 30.0, 1e-3)], k_used=5,
                                score=float(np.mean(draws)), x=[0.0], meta={})
    if len(draws) > 1:
        rec.meta.update(draw_n=len(draws), draw_scores=list(draws))
    return rec


def test_the_flags_keep_the_last_draws_score(tmp_path):
    r, space, _ = _runner(tmp_path, 3)
    r.history = History(len(space.default_vector()))
    r._log_row = lambda rec: None
    r.cfg.write_setup_files = False
    rec = _record([16.0, 17.29, 17.4587])
    rec.x = list(space.default_vector())
    r._append(rec)
    assert r.history.flags[0]["draw_n"] == 3 and r.history.flags[0]["draw_last"] == 17.4587
    one = _record([12.0])
    one.x = list(space.default_vector())
    r._append(one)
    assert "draw_n" not in r.history.flags[1] and "draw_last" not in r.history.flags[1]


def _restore(tmp_path, n_draws, flags, got):
    r, space, logs = _runner(tmp_path, n_draws)
    x = space.default_vector()
    r.history = History(len(x))
    r.history.append(np.array(x), 16.916, dict({"phase": "tpe", "sources": [(0.5, 30.0, 1e-3)]}, **flags))
    seen = []

    def evaluate(x_, phase, contrast=None, sources=None, tag=""):
        seen.append(sources)
        rec = types.SimpleNamespace(score=got, wall_s=45.0, meta={}, index=None, k_used=None)
        return rec, types.SimpleNamespace(image=np.zeros((4, 4))), None
    r.evaluate = evaluate
    r._set_best_images = lambda rec, inj, clean, background=None: None
    r._restore_best_images(0)
    return logs, seen


def test_the_restore_names_the_draw_and_compares_like_with_like(tmp_path):
    logs, seen = _restore(tmp_path, 3, {"draw_n": 3, "draw_last": 17.4587}, 17.4587)
    assert seen and seen[0][0].rho == 0.5, "the last draw's sources"
    assert any(ln.startswith("[ann 1] resume: re-reducing draw 3 of 3 of the best-so-far eval 1 (score 16.916)")
               for ln in logs), logs
    assert ("[ann 1] resume: best images restored from draw 3 of 3, re-scored 17.459 against that draw's logged "
            "17.459 (the eval's logged score 16.916, the mean of its 3 draws, stands)  45s") in logs, logs


def test_a_checkpoint_without_the_draws_takes_the_runs_count(tmp_path):
    logs, _ = _restore(tmp_path, 3, {}, 17.4587)
    assert ("[ann 1] resume: best images restored from draw 3 of 3, re-scored 17.459 (the eval's logged score "
            "16.916, the mean of its 3 draws, stands)  45s") in logs, logs


def test_one_draw_compares_with_the_logged_score(tmp_path):
    logs, _ = _restore(tmp_path, 1, {}, 16.9)
    assert any(ln.startswith("[ann 1] resume: re-reducing the best-so-far eval 1") for ln in logs), logs
    assert ("[ann 1] resume: best images restored (re-scored 16.900 against the logged 16.916, which stands)  45s"
            in logs), logs
