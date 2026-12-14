"""A live window that cannot freeze, an attachable viewer for a running optimization.

The run's own window (``LiveDisplay(show=True)``) has its panels drawn elsewhere and only shows a
finished image, but the showing and the GUI's event loop still belong to the run's main thread, which
spends most of its time in NumPy and LAPACK.  On macOS the WindowServer marks a process that has not
serviced its events for a couple of seconds as unresponsive, stops drawing it and leaves the last
frame on screen, with a beachball on hover.  The run is fine and its panels keep being written to
``steps/stepNNNN.png``.  Only the window is stale.

``klip-tpe view --run-dir <dir>`` is a separate process whose main thread does nothing but pump the
event loop and show whichever panel is newest on disk.  It has no computation to block on, so it is
never starved.  It talks to the run only through files, so it can be attached, detached and restarted
around a run that is going, without touching it::

    klip-tpe view --run-dir runs/run_001          # attach to a running or finished run
    klip-tpe view --root /data/NEAR_py            # the newest run under <root>/comb/opt

It also reports what the run is doing, so a stuck run can be told from a stale window: the part of the
run and its step from ``heartbeat.json`` (:func:`klip_tpe.heartbeat.stage_line`), such as ``final grid
(2.3h so far): sweep 1 of 2, annulus 5: 267 of 516 reductions (10 min)``, the evaluation count and rate,
and the ages of the heartbeat and of the newest panel.  A fresh heartbeat proves the run alive whatever
else is written, and only a stale one says it may have stopped.  After the search the window shows the
final grid's panel as the stage goes, and the finished run's once ``final_results.json`` is written
(:mod:`klip_tpe.final_display`), drawn here from the run's files when the run wrote none (a user's note of
2026-12-14).
"""
from __future__ import annotations

import glob
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["find_run", "newest_panel", "newest_view", "run_status", "view"]

#: panels the viewer shows, newest first.  The calibration trials' clean and injected panels
#: count, since an annulus calibrates its contrast for minutes before the search draws its
#: first panel, and the window was black for all of it.  ``intro.png`` does not, being another size.
#: The final grid's panel and the finished run's follow the search (:mod:`klip_tpe.final_display`).
PANEL_GLOBS = ("steps/step*.png", "steps/calib_ann*_trial*.png", "annulus*/step_display_white.png",
               "annulus*/*_panel.png", "steps/final_grid.png", "steps/final_results.png")

#: seconds without a write after which a run with no heartbeat may have stopped
QUIET_FOR = 300.0


def find_run(run_dir: Optional[str] = None, root: Optional[str] = None) -> str:
    """Return the run directory to watch.

    It is ``run_dir`` when that is a directory, a run's bare name under ``<root>/comb/opt``, or the newest
    run under ``root`` (the current directory without it) for None, ``last`` or ``latest``.

    Parameters
    ----------
    run_dir : str or None, default None
        The run's directory, its name, ``last`` or ``latest``.
    root : str or None, default None
        Where to look for runs, as ``comb/opt/run_*``, ``runs/run_*`` and ``run_*``.

    Returns
    -------
    run_dir : str
        The run's directory, absolute.

    Raises
    ------
    SystemExit
        If no run directory is found.
    """
    if run_dir and run_dir not in ("last", "latest") and os.path.isdir(run_dir):
        return os.path.abspath(run_dir)
    cands: List[str] = []
    for base in ([root] if root else []) + ([os.getcwd()] if not root else []):
        if not base:
            continue
        for pat in ("comb/opt/run_*", "runs/run_*", "run_*"):
            cands += [d for d in glob.glob(os.path.join(base, pat)) if os.path.isdir(d)]
    if run_dir and run_dir not in ("last", "latest") and root:
        p = os.path.join(root, "comb", "opt", run_dir)
        if os.path.isdir(p):
            return os.path.abspath(p)
    if not cands:
        raise SystemExit(f"no run directory found (run_dir={run_dir!r}, root={root!r})")
    return os.path.abspath(max(cands, key=os.path.getmtime))


def newest_panel(run_dir: str) -> Optional[Tuple[str, float]]:
    """Return a run's most recently written panel.

    Parameters
    ----------
    run_dir : str
        The run's directory.

    Returns
    -------
    newest : tuple of (str, float) or None
        The panel's path and modification time, None when there is none yet.
    """
    best: Optional[Tuple[str, float]] = None
    for pat in PANEL_GLOBS:
        for p in glob.glob(os.path.join(run_dir, pat)):
            try:
                m = os.path.getmtime(p)
            except OSError:
                continue
            if best is None or m > best[1]:
                best = (p, m)
    return best


def newest_view(run_dir: str) -> Optional[Tuple[str, str, float]]:
    """Return what the window shows: the newest panel, or a panel to draw from the run's files.

    Once the run has finished, ``final_results.json`` written and the heartbeat saying so or stale, the
    finished run's panel, ``steps/final_results.png`` or else drawn from the products, whatever came after
    it.  An ``extend`` of a finished run, whose heartbeat is fresh, shows its new panels.  Before, the newest
    panel, or the final grid's drawn from ``final_grid/progress.json`` when that is newer and the run draws
    no panel of its own for it.

    Parameters
    ----------
    run_dir : str
        The run's directory.

    Returns
    -------
    view : tuple of (str, str, float) or None
        ``("png", path, mtime)`` for a panel on disk, ``("final_grid", path, mtime)`` or ``("final", path,
        mtime)`` for one drawn from the file at ``path``, None when there is nothing to show yet.
    """
    from .final_display import FINAL_GRID_PNG, FINAL_PNG, PROGRESS_JSON
    from .heartbeat import phase_of
    from .heartbeat import read as hb_read
    fin = os.path.join(run_dir, "final_results.json")
    hb = hb_read(run_dir) if os.path.exists(fin) else None
    if os.path.exists(fin) and (hb is None or not hb.get("fresh")
                                or str(hb.get("phase") or phase_of(hb.get("stage"))) == "finished"):
        own = os.path.join(run_dir, FINAL_PNG)
        for kind, path in (("png", own), ("final", fin)):
            try:
                return kind, path, os.path.getmtime(path)
            except OSError:
                continue
    best = newest_panel(run_dir)
    view_: Optional[Tuple[str, str, float]] = ("png", best[0], best[1]) if best else None
    prog = os.path.join(run_dir, PROGRESS_JSON)
    if not os.path.exists(os.path.join(run_dir, FINAL_GRID_PNG)):
        try:
            m = os.path.getmtime(prog)
            if view_ is None or m > view_[2]:
                view_ = ("final_grid", prog, m)
        except OSError:
            pass
    return view_


def run_status(run_dir: str, prev: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return what a run is doing, from its files alone.

    Parameters
    ----------
    run_dir : str
        The run's directory.
    prev : dict or None, default None
        An earlier status, for the rate.

    Returns
    -------
    status : dict
        ``t``, ``n_eval`` (the lines of ``results.jsonl``), ``annulus`` (counted from 0, from its last
        line), ``results_age`` and ``panel_age`` (seconds since each was written), ``rate`` (evaluations a
        minute since ``prev``), ``stage`` (:func:`klip_tpe.heartbeat.stage_line`), ``phase``,
        ``heartbeat_age``, ``finished`` (the heartbeat says so, or ``final_results.json`` is there with no
        fresh heartbeat) and ``alive``: a fresh heartbeat (:data:`klip_tpe.heartbeat.FRESH_FOR`), and
        without a heartbeat a write of either file in the last :data:`QUIET_FOR` s.  None where unknown.
    """
    from .heartbeat import phase_of, stage_line
    from .heartbeat import read as hb_read
    now = time.time()
    out: Dict[str, Any] = {"t": now, "n_eval": None, "annulus": None, "results_age": None,
                           "panel_age": None, "rate": None, "alive": None, "stage": "", "phase": None,
                           "heartbeat_age": None, "finished": False}
    res = os.path.join(run_dir, "results.jsonl")
    if os.path.exists(res):
        out["results_age"] = now - os.path.getmtime(res)
        try:                                    # count without reading the whole file twice
            with open(res, "rb") as f:
                n = sum(1 for _ in f)
            out["n_eval"] = n
            if prev and prev.get("n_eval") is not None and now > prev["t"]:
                dn, dt = n - prev["n_eval"], now - prev["t"]
                if dt > 0:
                    out["rate"] = 60.0 * dn / dt
        except OSError:
            pass
        try:
            with open(res, "rb") as f:          # the last line: which annulus we are in
                f.seek(0, os.SEEK_END)
                back = min(8192, f.tell())
                f.seek(-back, os.SEEK_END)
                last = f.read().splitlines()
            for line in reversed(last):
                try:
                    out["annulus"] = json.loads(line).get("annulus")
                    break
                except Exception:
                    continue
        except OSError:
            pass
    p = newest_panel(run_dir)
    if p:
        out["panel_age"] = now - p[1]
    hb = hb_read(run_dir)
    done_file = os.path.exists(os.path.join(run_dir, "final_results.json"))
    if hb is not None:
        # the heartbeat is stamped every few seconds by a thread of the run, whatever the run writes
        # otherwise: hours of the final grid write no results and no panels (a user's note of 2026-12-14)
        out["stage"] = stage_line(hb)
        out["phase"] = str(hb.get("phase") or phase_of(hb.get("stage")))
        out["heartbeat_age"] = hb.get("age")
        out["finished"] = out["phase"] == "finished" or (done_file and not hb.get("fresh"))
        out["alive"] = bool(hb.get("fresh"))
        return out
    out["finished"] = done_file
    # without a heartbeat, a write in the last QUIET_FOR s.  The panel cadence is much slower than the
    # evaluation cadence, so results.jsonl is the honest signal
    ages = [a for a in (out["results_age"], out["panel_age"]) if a is not None]
    out["alive"] = (min(ages) < QUIET_FOR) if ages else None
    return out


def _fmt_age(s: Optional[float]) -> str:
    """Return an age as a short text.

    Parameters
    ----------
    s : float or None
        The age, in seconds.

    Returns
    -------
    text : str
        Such as ``42s``, ``3.5m`` or ``2.1h``, and ``--`` for None.
    """
    if s is None:
        return "--"
    if s < 90:
        return f"{s:.0f}s"
    if s < 5400:
        return f"{s / 60:.1f}m"
    return f"{s / 3600:.1f}h"


def status_line(run_dir: str, st: Dict[str, Any]) -> str:
    """Return the status line the viewer shows under the panel.

    Parameters
    ----------
    run_dir : str
        The run's directory, whose name leads the line.
    st : dict
        The run's status (:func:`run_status`).

    Returns
    -------
    line : str
        The run, what it is doing (:func:`klip_tpe.heartbeat.stage_line`), its evaluation count and
        annulus, the rate during the search, the ages of the last evaluation, the heartbeat and the newest
        panel, and a warning when the heartbeat is stale, or without a heartbeat when nothing was written
        in the last :data:`QUIET_FOR` s.
    """
    bits = [os.path.basename(run_dir)]
    if st.get("stage"):
        bits.append(str(st["stage"]))
    if st.get("n_eval") is not None:
        a = st.get("annulus")
        bits.append(f"eval {st['n_eval']}" + (f" (annulus {a + 1})" if a is not None else "")
                    + (f", the last {_fmt_age(st.get('results_age'))} ago" if st.get("phase") not in (None, "search")
                       else ""))
    if st.get("rate") and st.get("phase") in (None, "search"):
        bits.append(f"{st['rate']:.1f} eval/min")
    if st.get("heartbeat_age") is not None:
        bits.append(f"heartbeat {_fmt_age(st.get('heartbeat_age'))} old")
    else:
        bits.append(f"last write {_fmt_age(st.get('results_age'))}")
    bits.append(f"panel {_fmt_age(st.get('panel_age'))} old")
    if st.get("alive") is False and not st.get("finished"):
        bits.append("HEARTBEAT STALE -- the run may have stopped" if st.get("heartbeat_age") is not None
                    else "NO RECENT WRITES -- the run may have stopped")
    return "   |   ".join(bits)


def _view_image(run_dir: str, what: Optional[Tuple[str, str, float]], log=print):
    """Return the image the window shows for :func:`newest_view`'s answer.

    Parameters
    ----------
    run_dir : str
        The run's directory.
    what : tuple of (str, str, float) or None
        The view, as :func:`newest_view` returns it.
    log : callable, default print
        Function that takes a line, for a panel that could not be drawn.

    Returns
    -------
    image : ndarray or None
        The PNG read, or the panel drawn from the run's files (:func:`klip_tpe.final_display.viewer_image`),
        None for nothing or a PNG caught half-written.
    """
    if what is None:
        return None
    kind, path, _ = what
    try:
        if kind == "png":
            import matplotlib.pyplot as plt
            return plt.imread(path)
        from .final_display import viewer_image
        return viewer_image(run_dir, kind)
    except Exception as exc:                    # noqa: BLE001 - the window keeps what it shows
        if kind != "png":
            log(f"klip-tpe view: the {'final grid' if kind == 'final_grid' else 'finished run'}'s panel could "
                f"not be drawn from the run's files ({exc!r})")
        return None


def view(run_dir: Optional[str] = None, root: Optional[str] = None, interval: float = 1.0,
         scale: float = 1.0, once: bool = False, log=print) -> int:
    """Watch a run and show whichever panel is newest, until the window closes.

    The call owns the main thread and does nothing but serve the GUI and swap in a new image, so the
    window stays responsive whatever the run is doing.

    Parameters
    ----------
    run_dir : str or None, default None
        The run's directory or name, as :func:`find_run` takes it.
    root : str or None, default None
        Where to look for runs, as :func:`find_run` takes it.
    interval : float, default 1.0
        Seconds between two looks at the run's files.
    scale : float, default 1.0
        The panel's scale on screen, lowered to fit the screen.
    once : bool, default False
        Whether to print the status once and return, without a window.
    log : callable, default print
        Function that takes a line.

    Returns
    -------
    status : int
        0, once the window is closed or the user interrupts.

    Raises
    ------
    SystemExit
        If no run directory is found.
    """
    d = find_run(run_dir, root)
    log(f"klip-tpe view: watching {d}")
    import matplotlib
    if not once:
        from .winsize import prefer_x11_on_wayland
        note = prefer_x11_on_wayland()               # before the toolkit starts (see winsize)
        if note:
            log(f"klip-tpe view: {note}")
        import sys
        matplotlib.rcParams["toolbar"] = "None"
        import matplotlib.pyplot as plt
        # pyplot first: without it matplotlib.use only records the name, so the first
        # candidate always "worked", MacOSX included on Linux, and the window then failed
        if os.environ.get("KLIP_TPE_BACKEND"):
            cands = [os.environ["KLIP_TPE_BACKEND"]]
        elif sys.platform == "darwin":
            cands = ["MacOSX", "QtAgg", "TkAgg"]
        else:
            cands = ["QtAgg", "TkAgg", "GTK3Agg"]
        for cand in cands:
            try:
                matplotlib.use(cand, force=True)
                plt.close(plt.figure())                  # loads the toolkit: fails here if it is missing
                break
            except Exception:
                continue
    matplotlib.rcParams["toolbar"] = "None"
    import matplotlib.pyplot as plt

    from .final_display import progress_line, read_progress
    cur = newest_view(d)
    if cur is None:
        log(f"no panel PNG under {d} yet (looked for {', '.join(PANEL_GLOBS)}); waiting...")
    st = run_status(d)
    log("  " + status_line(d, st))
    fgl = progress_line(read_progress(d))
    if fgl:
        log("  final grid: " + fgl)
    if once:
        return 0

    img = _view_image(d, cur, log)
    h, w = (img.shape[0], img.shape[1]) if img is not None else (990, 1850)
    # hidden, fitted to the screen and fixed before it first appears, like the live window
    from .winsize import keep_window_size, open_panel_window, panel_box, show_panel
    plt.ion()
    fig, info = open_panel_window((w, h), scale, 100.0, f"klip-tpe view -- {os.path.basename(d)}")
    if info["scale"] < info["asked"] - 1e-3:
        log(f"klip-tpe view: the {w} x {h} panel is shown at {info['scale']:.2f} to fit the screen")
    if info.get("note"):
        log(f"klip-tpe view: {info['note']}")
    box = show_panel(fig, img, (w, h)) if img is not None else None
    txt = fig.text(0.005, 0.004, "", color="#9adcff", fontsize=7, family="monospace", va="bottom")

    shown = (cur[1], cur[2]) if (cur and img is not None) else None
    prev = st
    last_status = 0.0
    try:
        while plt.fignum_exists(fig.number):
            p = newest_view(d)
            if p and (shown is None or p[1] != shown[0] or p[2] > shown[1]):
                new = _view_image(d, p, log)
                if new is not None:
                    img = new
                    box = show_panel(fig, img, (w, h))
                if new is not None or p[0] != "png":
                    shown = (p[1], p[2])        # a half-written PNG is read again next tick, a failed drawing is not
            now = time.time()
            if now - last_status > 2.0:
                prev = run_status(d, prev if now - prev["t"] > 10 else None) if prev else run_status(d)
                txt.set_text(status_line(d, prev))
                last_status = now
            fig.canvas.draw_idle()
            # NOT plt.pause().  On macOS it raises and focuses the window on every call, so a
            # one-second refresh takes the foreground once a second and the terminal running
            # the optimizer underneath is unusable -- which defeats the point of watching from
            # a second shell.  draw_idle + flush_events services the same event loop and
            # leaves the stacking order alone; it is the idiom LiveDisplay's own live window
            # already uses, for the same reason.  The sleep is chopped up so the window stays
            # responsive between refreshes rather than ignoring clicks for `interval` seconds.
            t_end = time.time() + interval
            while plt.fignum_exists(fig.number):
                fig.canvas.flush_events()
                note = keep_window_size(fig)
                if note:
                    log(f"klip-tpe view: {note}")
                if img is not None and box is not None and tuple(panel_box(fig, (w, h))) != tuple(box):
                    box = show_panel(fig, img, (w, h))      # the window's pixels changed
                    fig.canvas.draw_idle()
                left = t_end - time.time()
                if left <= 0:
                    break
                time.sleep(min(left, 0.05))
    except KeyboardInterrupt:
        log("\nklip-tpe view: interrupted")
    finally:
        try:
            plt.close(fig)
        except Exception:
            pass
    return 0
