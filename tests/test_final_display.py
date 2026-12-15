"""The run's last stages in the live display and in ``klip-tpe view`` (a user's note of 2026-12-14).

A NOMIC run's final grid took 6.5 h of its 27.8 h, and the window kept the last annulus' panel all that
time.  ``klip-tpe view --once`` said "NO RECENT WRITES -- the run may have stopped" of a run that was
going, since the final grid writes no evaluation and no panel.  What must hold:

* Each step of the final grid, each tile's calibration, each annulus' election, each held-out check, each
  wave of the curve and the stage's end, goes to the callbacks' ``on_final_grid`` and to
  ``final_grid/progress.json``.  The live display draws ``steps/final_grid.png`` from it, by the panel
  process or the render thread.
* Once ``final_results.json`` is written the display draws ``steps/final_results.png``, the final S/N map
  and the final contrast curve, and ``final_results.json`` keeps the run's time in all.
* ``heartbeat.json`` names the part of the run with its start (``phase``, ``phase_t0``), and
  ``stage_line`` gives it with the step, the final grid's progress included.
* ``klip-tpe view`` names the stage, takes a fresh heartbeat for a live run whatever else was written, and
  says the run may have stopped only when the heartbeat is stale and the run did not finish.
* The window shows the final grid's panel and then the finished run's, drawn from the run's files when the
  run wrote none, as a run without the display or from before this change.
"""
from __future__ import annotations

import json
import os
import time

import pytest
from conftest import build_synthetic_run

from klip_tpe import PartitionedReducer, viewer
from klip_tpe import final_display as FD
from klip_tpe.final_grid import PROGRESS, FinalGridConfig
from klip_tpe.heartbeat import Heartbeat, phase_of, read, stage_line
from klip_tpe.runner import CalibrationConfig, RunCallback, Runner, ValidationConfig


class _Steps(RunCallback):
    """Keep every state of the final grid the run hands its callbacks."""

    def __init__(self):
        self.states = []

    def on_final_grid(self, runner, state):
        self.states.append(state)


@pytest.fixture(scope="module", params=["thread", pytest.param("process", marks=pytest.mark.slow)])
def finished(request, tmp_path_factory):
    """A small run with the final grid, the live display and its two new panels, drawn on the render thread,
    and again by the panel process (slow, the GitHub agent's note of 2026-12-14)."""
    from klip_tpe.display import LiveDisplay
    base = tmp_path_factory.mktemp(f"final_display_{request.param}")
    mp = pytest.MonkeyPatch()
    mp.setenv("KLIP_TPE_PANELS", request.param)
    mp.setenv("KLIP_TPE_DATA", str(base / "home"))
    try:
        red, space, obj, samp, cfg = build_synthetic_run(
            ann_edges=[8, 20, 32], n_iter=[5], n_init=3, seed=11, param_verify=False, stitch_every=0,
            verify=False, write_setup_files=True, fm_curve=False, save_fits=True,
            validation=ValidationConfig(n_top=3, n_valid=1), calibration=CalibrationConfig(forced=[2e-3, 2e-3]),
            final_grid=FinalGridConfig(mode="on", n_pa=3))
        red = PartitionedReducer(red.reducers, max_workers=2, pool="threads")
        steps, lines = _Steps(), []
        run_dir = str(base / "run")
        disp = LiveDisplay(run_dir, every=1, pdf_every=0, movie=False, log=lines.append)
        Runner(red, space, obj, samp, cfg, run_dir, log=lines.append, callbacks=[steps, disp]).run()
        red.close()
    finally:
        mp.undo()
    return run_dir, steps.states, lines


def test_each_step_of_the_final_grid_reaches_the_display_and_progress_json(finished):
    run_dir, states, lines = finished
    steps = [s["step"] for s in states]
    assert steps[0] == "start" and steps[-1] == "done", steps
    assert steps.count("calibration") == 2, "one state per tile calibrated"
    assert steps.count("election") >= 2, "one state per annulus elected"
    first_curve = steps.index("curve")
    assert all(s in ("curve",) for s in steps[first_curve:-1]), steps
    # the states grow: reductions never fall, and the curve's points settle wave by wave
    red = [s["reductions"] for s in states]
    assert red == sorted(red) and red[-1] > 0
    waves = [s for s in states if s["step"] == "curve" and (s["curve"] or {}).get("points")]
    settled = [sum(x in ("converged", "accepted") for x in s["curve"]["points"]["status"]) for s in waves]
    assert settled == sorted(settled) and settled[-1] > 0
    done = states[-1]
    assert done["curve"]["final"]["r_as"] and len(done["annuli"]) == 2
    a = done["annuli"][0]
    assert a["annulus"] == 1 and a["tile_as"][0] < a["tile_as"][1] and a["contrast"] > 0
    assert set(a["winner"]) == {"run", "kind", "eval_index", "search_score", "validated_score"}
    # progress.json holds the last state, as JSON without NaN
    with open(os.path.join(run_dir, "final_grid", PROGRESS)) as f:
        text = f.read()
    assert "NaN" not in text and json.loads(text)["step"] == "done"
    assert json.loads(text)["sweeps"] == done["sweeps"]
    # the heartbeat named the election's sweep out of its number
    assert not [ln for ln in lines if "could not be recorded" in ln or "failed" in ln], lines[-5:]


def test_the_display_draws_the_final_grid_and_the_finished_run(finished):
    import matplotlib.pyplot as plt
    run_dir, _, _ = finished
    for name in (FD.FINAL_GRID_PNG, FD.FINAL_PNG):
        path = os.path.join(run_dir, name)
        assert os.path.exists(path), name
        img = plt.imread(path)
        assert img.shape[:2] == (990, 1850), (name, img.shape)
        assert not os.path.exists(path + ".part")
    with open(os.path.join(run_dir, "final_results.json")) as f:
        fr = json.load(f)
    assert fr["elapsed_s"] > 0, "the run's time in all, its resumes included"
    hb = read(run_dir)
    assert hb["stage"] == "finished" and hb["phase"] == "finished"
    # and the viewer shows the finished run's panel, the run's own
    kind, path, _ = viewer.newest_view(run_dir)
    assert (kind, os.path.basename(path)) == ("png", "final_results.png")


def test_the_heartbeat_keeps_the_part_of_the_run_and_its_start(tmp_path):
    hb = Heartbeat(str(tmp_path))
    hb.stage("annulus 1 eval 3/5 (tpe)", write=False)
    assert hb.snapshot()["phase"] == "search"
    hb.stage("final grid")
    t0 = hb.snapshot()["phase_t0"]
    time.sleep(0.02)
    hb.stage("final grid: sweep 1 of 2, annulus 2: 40 of 90 reductions (3 min)", write=False)
    st = hb.snapshot()
    assert st["phase"] == "final grid" and st["phase_t0"] == t0, "a step of the final grid keeps its start"
    hb.stage("final products: the final stitch")
    assert hb.snapshot()["phase"] == "final stitch and verify" and hb.snapshot()["phase_t0"] > t0
    hb.stop("finished")
    got = read(str(tmp_path))
    assert got["phase"] == "finished" and stage_line(got).startswith("finished ")
    assert [phase_of(s) for s in ("starting", "liveness pre-flight", "annulus 2 validation", "final grid",
                                  "final grid: the curve, wave 2: 9 position(s)", "final products", "finished")] \
        == ["starting", "starting", "search", "final grid", "final grid", "final stitch and verify", "finished"]


def test_the_stage_line_names_the_part_of_the_run_and_its_step():
    now = time.time()
    hb = {"stage": "final grid: sweep 1 of 2, annulus 5: 267 of 516 reductions (10 min)", "phase": "final grid",
          "phase_t0": now - 3 * 3600, "t": now, "age": 2.0}
    assert stage_line(hb) == "final grid (3.0h so far): sweep 1 of 2, annulus 5: 267 of 516 reductions (10 min)"
    assert stage_line({"stage": "annulus 3 eval 12/50 (tpe)", "t": now, "age": 1.0}) == \
        "search: annulus 3 eval 12/50 (tpe)"
    # a heartbeat written before the phase existed gives the step's own time
    old = {"stage": "final grid: sweep 1, annulus 5: 267 of 516 reductions (10 min)", "t": now, "age": 2.0,
           "stage_s": 40.0}
    assert stage_line(old) == "final grid: sweep 1, annulus 5: 267 of 516 reductions (10 min) (42s in this step)"
    assert stage_line(None) == ""


def _quiet_run(tmp_path, hb_age: float, stage: str = "final grid: sweep 1 of 2, annulus 5: 9 of 50 reductions "
                                                       "(1 min)", finished: bool = False):
    """A run directory whose results and panels are an hour old, with a heartbeat ``hb_age`` s old."""
    d = tmp_path / "run_quiet"
    (d / "steps").mkdir(parents=True)
    old = time.time() - 3600
    for name in ("results.jsonl", "steps/step0100.png"):
        p = d / name
        p.write_text(json.dumps({"annulus": 5}) + "\n" if name.endswith("jsonl") else "x")
        os.utime(p, (old, old))
    now = time.time()
    hb = {"pid": 1, "started": now - 7200, "stage": "finished" if finished else stage,
          "phase": "finished" if finished else phase_of(stage), "phase_t0": now - 3000, "stage_t0": now - 60,
          "t": now - hb_age}
    (d / "heartbeat.json").write_text(json.dumps(hb))
    if finished:
        (d / "final_results.json").write_text(json.dumps({"annuli": []}))
    return str(d)


def test_a_fresh_heartbeat_keeps_a_run_in_its_final_grid_alive(tmp_path):
    d = _quiet_run(tmp_path, hb_age=3.0)
    line = viewer.status_line(d, viewer.run_status(d))
    assert "final grid (50m so far): sweep 1 of 2, annulus 5: 9 of 50 reductions (1 min)" in line, line
    assert "may have stopped" not in line and "heartbeat 3s old" in line, line
    assert "eval 1 (annulus 6), the last 60.0m ago" in line, line


def test_a_stale_heartbeat_says_the_run_may_have_stopped_unless_it_finished(tmp_path):
    d = _quiet_run(tmp_path, hb_age=600.0)
    line = viewer.status_line(d, viewer.run_status(d))
    assert "HEARTBEAT STALE -- the run may have stopped" in line, line
    d2 = _quiet_run(tmp_path / "b", hb_age=600.0, finished=True)
    line = viewer.status_line(d2, viewer.run_status(d2))
    assert "may have stopped" not in line and "finished" in line, line
    # a run without a heartbeat keeps the old rule, its last write
    os.remove(os.path.join(d, "heartbeat.json"))
    line = viewer.status_line(d, viewer.run_status(d))
    assert "NO RECENT WRITES -- the run may have stopped" in line and "last write 60.0m" in line, line


def _state(step: str = "election") -> dict:
    """A final grid's state by hand: two annuli, the second's winner changed in sweep 1, the curve mid-wave."""
    fin = [{"run": "run_x", "kind": "winner", "eval_index": 4, "mean": 6.1, "n": 9, "gain": None, "se": None,
            "median_gain": None, "p_better": None, "n_paired": None, "current": True},
           {"run": "run_x", "kind": "validation", "eval_index": 11, "mean": 6.9, "n": 9, "gain": 0.8, "se": 0.2,
            "median_gain": 0.7, "p_better": 0.9, "n_paired": 9, "current": False},
           {"run": "run_x", "kind": "validation", "eval_index": 2, "mean": 5.0, "n": 9, "gain": -1.1, "se": 0.3,
            "median_gain": -1.0, "p_better": 0.1, "n_paired": 9, "current": False}]
    w = {"run": "run_x", "kind": "winner", "eval_index": 4, "search_score": 7.0, "validated_score": 6.5}
    row1 = {"annulus": 1, "sweep": 1, "before": w, "after": w, "changed": False, "n_points": 9, "reductions": 30,
            "finalists": [dict(fin[0]), dict(fin[2])]}
    row2 = {"annulus": 2, "sweep": 1, "before": w, "after": {"run": "run_x", "kind": "validation", "eval_index": 11},
            "changed": True, "n_points": 9, "reductions": 30, "finalists": fin}
    st = {"version": 1, "run": "run_x", "step": step, "label": "sweep 1 of 2, annulus 2: run_x validation eval 12 "
          "replaces run_x eval 5", "started": time.time() - 4000, "t": time.time(), "reductions": 321,
          "plan": {"election_sweep": 60, "curve_wave": 40}, "pxscale": 0.0179, "fwhm": 4.0, "sweeps_max": 2, "z": 2.0,
          "target": [5.0, 8.0], "cover_fwhm": 0.5,
          "annuli": [{"annulus": 1, "tile_as": [0.15, 0.36], "finalists": 2, "start": w, "winner": w,
                      "changed": False, "contrast": 2e-4, "converged": True,
                      "calibration": [{"contrast": 1e-4, "median_snr": 3.0, "n": 6},
                                      {"contrast": 2e-4, "median_snr": 6.2, "n": 6}],
                      "last_change": None, "held_out": None},
                     {"annulus": 2, "tile_as": [0.36, 0.57], "finalists": 3, "start": w,
                      "winner": {"run": "run_x", "kind": "validation", "eval_index": 11, "search_score": 6.9,
                                 "validated_score": 6.4}, "changed": True, "contrast": 6e-5, "converged": False,
                      "calibration": [{"contrast": 6e-5, "median_snr": 9.5, "n": 6}],
                      "last_change": {"sweep": 1, "gain": 0.8, "se": 0.2, "n": 9},
                      "held_out": {"gain": 0.6, "se": 0.25, "median_gain": 0.5, "p_better": 0.8, "n": 11}}],
          "sweeps": [[row1, row2]], "curve": None}
    if step in ("curve", "done"):
        st["curve"] = {"wave": 3, "target_snr": 5.0,
                       "points": {"r_as": [0.2, 0.2, 0.3, 0.45, 0.5], "annulus": [1, 1, 1, 2, 2],
                                  "status": ["converged", "active", "blocked", "accepted", "converged"],
                                  "c": [3e-4, 2e-4, 8e-4, 9e-5, 7e-5], "snr": [5.1, 3.0, 1.0, 5.4, 4.9]},
                       "seps": [{"r_as": 0.2, "annulus": 1, "median": 3e-4, "n": 1, "n_pos": 2, "n_blocked": 0}]}
    if step == "done":
        st["curve"]["final"] = {"r_as": [0.2, 0.3, 0.45, 0.5], "curve": [3e-4, None, 9e-5, 7e-5],
                                "p16": [2e-4, None, 8e-5, 6e-5], "p84": [4e-4, None, 1e-4, 8e-5],
                                "curve_settled": [3e-4, None, 9e-5, 7e-5], "n": [1, 0, 1, 1], "n_pos": [2, 1, 1, 1],
                                "n_blocked": [0, 1, 0, 0], "annulus": [1, 1, 2, 2]}
    return st


@pytest.mark.parametrize("step", ["start", "calibration", "election", "held_out", "curve", "done"])
def test_the_final_grids_panel_draws_every_step(tmp_path, step):
    st = _state(step)
    if step in ("start", "calibration"):
        st["sweeps"] = []
        for a in st["annuli"]:
            a.update(changed=False, held_out=None)
        if step == "start":
            for a in st["annuli"]:
                a.update(contrast=None, calibration=[])
    png = str(tmp_path / "steps" / "final_grid.png")
    fig = FD.render_final_grid(st, png)
    texts = " ".join(t.get_text() for t in fig.findobj(lambda o: hasattr(o, "get_text")))
    assert os.path.exists(png) and not os.path.exists(png + ".part")
    if step in ("election", "held_out", "curve", "done"):
        assert "(changed)" in texts and "+0.60±0.25 on 11" in texts, "the changed winner and its held-out check"
        assert "replaced it: validation eval 12" in texts
    if step == "curve":
        assert "wave 3: 3 of 5 points settled, 1 iterating, 1 blocked" in texts
    if step == "calibration":
        assert "the tiles' calibration" in texts


def test_the_progress_line_says_how_far_the_final_grid_is():
    line = FD.progress_line(_state("curve"))
    assert line == ("2 of 2 tiles calibrated  |  sweep 1 of 2: 2 of 2 annuli elected, annulus 2 changed its "
                    "winner  |  held out: annulus 2 +0.60±0.25  |  the curve: wave 3, 3 of 5 points settled"), line
    assert FD.progress_line(None) == ""


def test_the_window_shows_the_final_grid_and_then_the_finished_run(tmp_path):
    d = tmp_path / "run_y"
    (d / "steps").mkdir(parents=True)
    (d / "final_grid").mkdir()
    t0 = time.time() - 600
    (d / "steps" / "step0042.png").write_bytes(b"x")
    os.utime(d / "steps" / "step0042.png", (t0, t0))
    assert viewer.newest_view(str(d))[0] == "png"
    # a run that draws no panel of the final grid: the window draws it from progress.json
    (d / "final_grid" / PROGRESS).write_text(json.dumps(_state("curve")))
    kind, path, _ = viewer.newest_view(str(d))
    assert (kind, os.path.basename(path)) == ("final_grid", PROGRESS)
    img = viewer._view_image(str(d), viewer.newest_view(str(d)))
    assert img is not None and img.shape[:2] == (990, 1850)
    # a run that draws its own: the window shows it
    (d / "steps" / "final_grid.png").write_bytes(b"x")
    assert viewer.newest_view(str(d))[0] == "png"
    # finished: the finished run's panel, drawn from the products without the run's own, whatever is newer
    (d / "final_results.json").write_text(json.dumps({"annuli": [{"annulus": 0, "inrad": 8.0, "outrad": 20.0,
                                                                 "winner_index": 3, "winner_score": 6.2}]}))
    os.utime(d / "final_results.json", (t0 + 10, t0 + 10))
    assert viewer.newest_view(str(d))[0] == "final"
    img = viewer._view_image(str(d), viewer.newest_view(str(d)))
    assert img is not None and img.shape[:2] == (990, 1850)
    (d / "steps" / "final_results.png").write_bytes(b"x")
    assert os.path.basename(viewer.newest_view(str(d))[1]) == "final_results.png"
    # an extend of the finished run, its heartbeat fresh: its new panels again
    hb = Heartbeat(str(d))
    hb.stage("annulus 1 eval 3/9 (tpe)")
    (d / "steps" / "step0043.png").write_bytes(b"y")
    os.utime(d / "steps" / "step0043.png", (time.time() + 5, time.time() + 5))
    assert os.path.basename(viewer.newest_view(str(d))[1]) == "step0043.png"
    hb.stop("finished")
    assert os.path.basename(viewer.newest_view(str(d))[1]) == "final_results.png"


def test_view_once_prints_the_stage_and_the_final_grids_progress(tmp_path):
    d = _quiet_run(tmp_path, hb_age=2.0)
    os.makedirs(os.path.join(d, "final_grid"))
    with open(os.path.join(d, "final_grid", PROGRESS), "w") as f:
        json.dump(_state("held_out"), f)
    lines = []
    assert viewer.view(run_dir=d, once=True, log=lines.append) == 0
    assert any("final grid (50m so far)" in ln for ln in lines), lines
    assert any(ln.startswith("  final grid: 2 of 2 tiles calibrated  |  sweep 1 of 2") for ln in lines), lines


def test_the_finished_panel_draws_from_what_the_run_left(tmp_path):
    """A run without a final grid's curve or a stitch still gets its panel, which says what is missing."""
    d = tmp_path / "run_z"
    d.mkdir()
    (d / "final_results.json").write_text(json.dumps({"annuli": [
        {"annulus": 0, "inrad": 8.0, "outrad": 20.0, "winner_index": 3, "winner_score": 6.2,
         "grid_curve": {"r_as": [0.2, 0.3], "curve": [3e-4, 2e-4]}}], "elapsed_s": 5400.0}))
    st = FD.final_state(str(d), pxscale=0.0179)
    assert st["curve"] is None and st["curve_from"] == "annuli" and st["snr"] is None
    fig = FD.render_final_results(st, str(tmp_path / "final.png"))
    texts = " ".join(t.get_text() for t in fig.findobj(lambda o: hasattr(o, "get_text")))
    assert "no klip_stitched_snr.fits" in texts and "each annulus' own" in texts
    assert "1h 30m in all" in texts and "no final grid" in texts


def test_the_panel_process_draws_the_final_grids_panel(tmp_path):
    from klip_tpe.panels import _Worker
    got = []
    w = _Worker(got.append)
    w.handle({"op": "init", "run_dir": str(tmp_path), "dpi": 100})
    png = str(tmp_path / "steps" / "final_grid.png")
    w.handle({"op": "final_grid_panel", "id": 7, "st": _state("done"), "png": png, "title": "run_x", "box": None})
    assert got and got[0]["ok"] and got[0]["kind"] == "final_grid_panel" and got[0]["id"] == 7, got
    assert os.path.exists(png)
