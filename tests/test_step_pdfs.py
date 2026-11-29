"""The step PDFs never hold the run up.

From a user's note of 2026-11-28, on the card idling in the searches.  The run drew every step PDF due,
even while a panel was still being drawn.  On NOMIC's Procyon runs one took about 13 s to draw and one
came due every 5 s, so they queued up for the whole annulus, and each annulus' end waited for the queue:
15 min before the run gave up on the panel process, then up to 2 h on the render thread.  What must hold:

* a PDF due while a panel is still being drawn goes with the next panel drawn, named for its evaluation,
  in the panel process and on the render thread alike,
* the annulus' last evaluation gets its PDF whatever is being drawn,
* the run says so once, with a command that parses, and at the annulus' end how many were drawn,
* ``klip-tpe render --pdf-every N`` draws them all afterwards, one off the ``--every`` grid as a PDF alone.
"""
from __future__ import annotations

import os
import re

import pytest

from klip_tpe import CalibrationConfig, Runner, ValidationConfig
from klip_tpe import cli
from klip_tpe.display import LiveDisplay, render_steps
from klip_tpe.runner import RunCallback

from conftest import build_synthetic_run


def _pdfs(d, sub="annulus01"):
    p = os.path.join(d, sub)
    return sorted(f for f in os.listdir(p) if f.startswith("eval_") and f.endswith("_panel.pdf")) \
        if os.path.isdir(p) else []


class _Mark(RunCallback):
    """Keeps the evaluation the display is about to see, for the gate below."""

    def __init__(self, now):
        self.now = now

    def on_eval(self, runner, rec, inj, clean, is_best):
        self.now["i"] = rec.index


def _run(tmp_path, monkeypatch, busy, name="run", engine="thread"):
    """A nine-evaluation annulus whose panels are busy at the evaluations ``busy`` (counted from 0)."""
    monkeypatch.setenv("KLIP_TPE_PANELS", engine)
    monkeypatch.setenv("KLIP_TPE_DATA", str(tmp_path / "home"))
    d = str(tmp_path / name)
    red, space, obj, samp, cfg = build_synthetic_run(ann_edges=[8, 30], n_iter=9, n_init=3,
                                                     validation=ValidationConfig(n_top=1, n_valid=1),
                                                     calibration=CalibrationConfig(recal_budget=0, n_remeasure=1))
    disp = LiveDisplay(d, every=1, pdf_every=4, dpi=40, movie=False)
    now = {}
    room = LiveDisplay._render_room
    monkeypatch.setattr(LiveDisplay, "_render_room",
                        lambda self, grace=None: now.get("i") not in busy and room(self, grace))
    logs = []
    Runner(red, space, obj, samp, cfg, d, log=logs.append, callbacks=[_Mark(now), disp]).run()
    return d, disp, logs


@pytest.mark.slow
def test_a_pdf_due_while_a_panel_is_drawn_goes_with_the_next_one(tmp_path, monkeypatch):
    """Due at evaluations 4, 8 and 9 (the last).  Busy at 4 and 5: evaluation 6 carries it.  Busy at 8
    and at 9: the last is drawn anyway, with its own PDF."""
    d, disp, logs = _run(tmp_path, monkeypatch, busy={3, 4, 7, 8})
    assert _pdfs(d) == ["eval_0006_panel.pdf", "eval_0009_panel.pdf"], _pdfs(d)
    said = [s for s in logs if "goes with the next panel drawn" in s]
    assert len(said) == 1, logs
    m = re.search(r"klip-tpe (\S+) +--run-dir (\S+) +--pdf-every (\d+)", said[0])
    assert m, said
    a = cli._build_parser().parse_args([m.group(1), "--run-dir", m.group(2), "--pdf-every", m.group(3)])
    assert a.func is cli.cmd_render and a.run_dir == d and a.pdf_every == 4
    (done,) = [s for s in logs if "step PDFs drawn" in s]
    assert "annulus 1: 2 step PDFs drawn for the 3 due" in done and "--annulus 1" in done, done


@pytest.mark.slow
def test_the_panel_process_carries_a_pdf_too(tmp_path, monkeypatch):
    """The panel process, the production default, keeps the same books."""
    d, disp, logs = _run(tmp_path, monkeypatch, busy={3, 7}, engine="process")
    assert _pdfs(d) == ["eval_0005_panel.pdf", "eval_0009_panel.pdf"], _pdfs(d)
    assert disp._pp is None, "the run's end closes the process"
    assert not [s for s in logs if "failed in the panel process" in s], logs


def test_a_pdf_owed_is_not_kept_into_the_next_annulus(tmp_path):
    """An annulus' counts and its owed PDF go with it."""
    msgs = []
    disp = LiveDisplay(str(tmp_path), show=False, save_png=False, movie=False, log=msgs.append)
    disp._skip_pdf(None)
    disp._skip_pdf(None)
    disp._pdf_due_n = 5
    assert disp._pdf_owed
    disp._pdf_report(None, 2)
    assert not disp._pdf_owed and disp._pdf_due_n == disp._pdf_drawn_n == disp._pdf_skipped_n == 0
    assert len([m for m in msgs if "goes with the next panel drawn" in m]) == 1, msgs
    assert [m for m in msgs if "annulus 3: 0 step PDFs drawn for the 5 due" in m], msgs


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("pdfs") / "run")
    red, space, obj, samp, cfg = build_synthetic_run(ann_edges=[8, 30], n_iter=9, n_init=3,
                                                     validation=ValidationConfig(n_top=1, n_valid=1),
                                                     calibration=CalibrationConfig(recal_budget=0, n_remeasure=1))
    Runner(red, space, obj, samp, cfg, d, log=lambda s: None).run()
    return d


@pytest.mark.slow
def test_render_draws_the_step_pdfs_afterwards(finished, tmp_path):
    """The PDFs go to the output's annulus folders, and one off the ``every`` grid adds no PNG."""
    plain = render_steps(finished, every=3, dpi=40, out_dir=str(tmp_path / "plain"), movie=False)
    out = str(tmp_path / "with")
    paths = render_steps(finished, every=3, dpi=40, out_dir=out, movie=False, pdf_every=4)
    assert [os.path.basename(p) for p in paths] == [os.path.basename(p) for p in plain]
    assert _pdfs(out) == ["eval_0004_panel.pdf", "eval_0008_panel.pdf", "eval_0009_panel.pdf"], _pdfs(out)
    assert not _pdfs(finished), "the run's own annulus folder is left as it is"


@pytest.mark.slow
def test_the_render_command_takes_pdf_every(finished, tmp_path, capsys):
    out = str(tmp_path / "cli")
    a = cli._build_parser().parse_args(["render", "--run-dir", finished, "--every", "1000", "--pdf-every", "4",
                                        "--no-movie", "--dpi", "40", "--out", out])
    a.func(a)
    assert "wrote 3 step PDFs" in capsys.readouterr().out
    assert _pdfs(out) == ["eval_0004_panel.pdf", "eval_0008_panel.pdf", "eval_0009_panel.pdf"], _pdfs(out)
