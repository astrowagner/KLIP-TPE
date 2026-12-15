"""The run's last stages in the live display and in ``klip-tpe view``: the final-image grid and the finished run.

A run's search ends with its last annulus, and the final-image grid then takes hours more (6.5 h of a
27.8 h NOMIC run in a user's note of 2026-12-14).  The window showed the last annulus' panel for all of
it, as if the run had finished.  Two panels of the live panel's size (1850 x 990 pixels, on black) now
follow the search.

* **The final grid**, ``steps/final_grid.png``, drawn after each step of the stage from its state
  (:meth:`klip_tpe.final_grid.FinalGrid.snapshot`, ``final_grid/progress.json``).  The header names the
  step just done and the time and reductions so far.  On the left, one line per annulus gives its
  tile, the contrast the election reads at, its finalists, each sweep's outcome, the held-out check and
  the winner, a changed winner in amber.  Below it the finalists of the annulus last elected, each with
  its mean paired gain in S/N over the winner going in and its standard error, the ones past ``z``
  standard errors in green.  Before the first election the tiles' calibration takes its place.  On the
  right the contrast curve as its waves land: every point of the curve's grid at the contrast it
  settled at, or at the last one tried while it iterates, the median of each separation's settled
  points, and once the curve is read its median with the 16-84 % band.  It is the curve of one injected
  source per reduction, each point stepped to S/N 5 (a user's rule of 2026-10-30).
* **The finished run**, ``steps/final_results.png``, drawn once ``final_results.json`` is written: the
  final S/N map (``klip_stitched_snr.fits``) with the tiles' edges and its highest and lowest pixels, the
  final contrast curve, and one line per annulus on its winner.

The run's display draws them (:meth:`klip_tpe.display.LiveDisplay.on_final_grid` and ``on_finish``), the
final grid's in the panel process.  ``klip-tpe view`` shows them as the newest panels, and draws them itself
from the run's files when the run wrote none, as a run without the display or from before 2026-12-14 does
(:func:`viewer_image`).
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "FINAL_GRID_PNG",
    "FINAL_PNG",
    "final_state",
    "progress_line",
    "read_progress",
    "render_final_grid",
    "render_final_results",
    "viewer_image",
]

#: the final grid's panel, in the run directory
FINAL_GRID_PNG = os.path.join("steps", "final_grid.png")
#: the finished run's panel, in the run directory
FINAL_PNG = os.path.join("steps", "final_results.png")
#: the final grid's state, in the run directory (:data:`klip_tpe.final_grid.PROGRESS`)
PROGRESS_JSON = os.path.join("final_grid", "progress.json")

#: what each step of the final grid is called in the header
STEP_NAMES = {"start": "starting", "calibration": "the tiles' contrasts", "election": "the election",
              "held_out": "the held-out check", "curve": "the curve", "done": "done"}

#: the colors on black: a settled point, a point still iterating, a blocked one, a changed winner or the
#: election's contrast, and a finalist past ``z`` standard errors
SETTLED = "#9ecae1"
ITERATING = "#8c8c8c"
BLOCKED = "#D55E00"
AMBER = "#E69F00"
PASSES = "#3fd05a"
DIM = "#9a9a9a"


# ----------------------------------------------------------------------------- reading
def _load_json(path: str) -> Optional[Any]:
    """Return a JSON file's contents, None when it is missing or unreadable.

    Parameters
    ----------
    path : str
        The file.

    Returns
    -------
    data : object or None
        The contents.
    """
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def read_progress(run_dir: str) -> Optional[Dict[str, Any]]:
    """Return a run's final-grid state, from ``final_grid/progress.json``.

    Parameters
    ----------
    run_dir : str
        The run's directory.

    Returns
    -------
    state : dict or None
        The state (:meth:`klip_tpe.final_grid.FinalGrid.snapshot`), None without a readable file.
    """
    st = _load_json(os.path.join(run_dir, PROGRESS_JSON))
    return st if isinstance(st, dict) and st.get("annuli") is not None else None


def _fits(path: str) -> Optional[np.ndarray]:
    """Return a FITS file's image as floats, None when it is missing or unreadable.

    Parameters
    ----------
    path : str
        The file.

    Returns
    -------
    image : ndarray or None
        The image.
    """
    try:
        from astropy.io import fits
        with fits.open(path, memmap=False) as h:
            d = h[0].data
        return None if d is None else np.asarray(d, float)
    except Exception:                                    # noqa: BLE001 - a missing product draws without it
        return None


def _edges(path: str) -> Optional[List[float]]:
    """Return the tiles' edges a stitch's FITS header lists (``EDGES``), in pixels.

    Parameters
    ----------
    path : str
        The stitch's FITS file.

    Returns
    -------
    edges : list of float or None
        The edges, None without them.
    """
    try:
        from astropy.io import fits
        txt = str(fits.getheader(path).get("EDGES", "") or "")
        edges = [float(v) for v in txt.split(",") if v.strip()]
    except Exception:                                    # noqa: BLE001 - drawn without the edges
        return None
    return edges if len(edges) >= 2 else None


def final_state(run_dir: str, pxscale: Optional[float] = None, fwhm: Optional[float] = None,
                title: Optional[str] = None) -> Dict[str, Any]:
    """Return what the finished run's panel draws, from the run's files alone.

    Parameters
    ----------
    run_dir : str
        The run's directory.
    pxscale : float or None, default None
        Plate scale in arcsec per pixel.  None takes ``run_setup.json``'s, and without it the S/N map is
        drawn in pixels.
    fwhm : float or None, default None
        The FWHM in pixels.  None takes ``run_setup.json``'s.
    title : str or None, default None
        The run's name on the panel.  None takes the directory's.

    Returns
    -------
    state : dict
        ``title``, ``pxscale``, ``fwhm``, ``final`` (``final_results.json``), ``snr`` (the final S/N map or
        None), ``edges`` (the tiles' edges in pixels or None), ``curve`` (the final grid's ``curve.json``
        or None), ``curve_from`` ("final grid", "annuli" or None, where the curve came from),
        ``annuli_curves`` (each annulus' own curve, for a run without the final grid's), ``finished`` (the
        time ``final_results.json`` was written, whose ``elapsed_s`` gives the run's time in all since
        2026-12-14) and ``n_eval`` (the records in ``results.jsonl``).
    """
    setup = _load_json(os.path.join(run_dir, "run_setup.json")) or {}
    if pxscale is None and isinstance(setup.get("pxscale"), (int, float)):
        pxscale = float(setup["pxscale"])
    if fwhm is None and isinstance(setup.get("fwhm_px"), (int, float)):
        fwhm = float(setup["fwhm_px"])
    final = _load_json(os.path.join(run_dir, "final_results.json")) or {}
    snr = _fits(os.path.join(run_dir, "klip_stitched_snr.fits"))
    edges = _edges(os.path.join(run_dir, "klip_stitched.fits"))
    curve = _load_json(os.path.join(run_dir, "final_grid", "curve.json"))
    ann_curves = []
    for a in final.get("annuli") or []:
        cc = a.get("grid_curve") or a.get("contrast_curve")
        if isinstance(cc, dict) and cc.get("r_as"):
            ann_curves.append({"annulus": int(a.get("annulus", 0)) + 1, "r_as": cc.get("r_as"),
                               "curve": cc.get("curve")})
    try:
        done_t = os.path.getmtime(os.path.join(run_dir, "final_results.json"))
    except OSError:
        done_t = None
    try:
        with open(os.path.join(run_dir, "results.jsonl"), "rb") as f:
            n_eval: Optional[int] = sum(1 for _ in f)
    except OSError:
        n_eval = None
    return {"title": title or os.path.basename(os.path.abspath(run_dir)), "pxscale": pxscale, "fwhm": fwhm,
            "final": final, "snr": snr if snr is not None and snr.ndim == 2 else None, "edges": edges,
            "curve": curve if isinstance(curve, dict) and curve.get("r_as") else None,
            "curve_from": "final grid" if isinstance(curve, dict) and curve.get("r_as") else
            ("annuli" if ann_curves else None), "annuli_curves": ann_curves, "finished": done_t,
            "n_eval": n_eval}


# ----------------------------------------------------------------------------- small helpers
def _num(v: Any) -> np.ndarray:
    """Return a list as floats, None as NaN.

    Parameters
    ----------
    v : sequence or None
        The values.

    Returns
    -------
    values : ndarray
        The floats.
    """
    return np.array([np.nan if x is None else x for x in (v or [])], float)


def _pm(gain: Any, se: Any) -> str:
    """Return a gain and its standard error as ``+0.29\u00b10.13``, ``--`` without a gain.

    Parameters
    ----------
    gain, se : float or None
        The gain and its standard error.

    Returns
    -------
    text : str
        The text.
    """
    if gain is None or not np.isfinite(float(gain)):
        return "--"
    return f"{float(gain):+.2f}" + (f"\u00b1{float(se):.2f}" if se is not None and np.isfinite(float(se)) else "")


def _ev1(i: Any) -> str:
    """Return an evaluation counted from 0 as the logs count it, from 1.

    Parameters
    ----------
    i : int or None
        The evaluation, counted from 0.

    Returns
    -------
    text : str
        The evaluation from 1, ``-`` for None.
    """
    return "-" if i is None else str(int(i) + 1)


def _who(e: Optional[Dict[str, Any]], run: str) -> str:
    """Name a finalist briefly: its kind and evaluation, and its run when it is another run's.

    Parameters
    ----------
    e : dict or None
        The finalist's ``run``, ``kind`` and ``eval_index``.
    run : str
        The run the panel is of.

    Returns
    -------
    text : str
        Such as ``validation eval 12`` or ``run_b validation eval 12``.
    """
    if not e:
        return "--"
    own = str(e.get("run")) == str(run)
    return ("" if own else f"{e.get('run')} ") + f"{e.get('kind')} eval {_ev1(e.get('eval_index'))}"


def _panel(fig, dpi: float):
    """Return a figure of the live panel's size on an Agg canvas, cleared when one is given.

    Parameters
    ----------
    fig : matplotlib.figure.Figure or None
        A figure to draw on again, of any size, None for a new one.
    dpi : float
        The figure's resolution, at which it is 1850 x 990 pixels.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure, empty.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from .display import panel_size
    if fig is None:
        fig = Figure(figsize=panel_size(dpi), dpi=dpi)
        FigureCanvasAgg(fig)
    else:
        fig.clf()
        fig.set_size_inches(*panel_size(fig.dpi))
    fig.patch.set_facecolor("black")
    return fig


def _save(fig, path: Optional[str]) -> None:
    """Write a figure as a PNG beside its place and move it there, so a viewer never reads half of one.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure.
    path : str or None
        Where the PNG goes, None for nowhere.

    Returns
    -------
    path : file
        The PNG, replaced whole.
    """
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    part = path + ".part"
    fig.savefig(part, format="png", dpi=fig.dpi, facecolor="black")
    os.replace(part, path)


def _header(fig, title: str, what: str, line2: str, right: Sequence[str], color2: str = AMBER) -> None:
    """Write a panel's header: the run and the panel, a line under it, and lines on the right.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The panel.
    title : str
        The run's name.
    what : str
        What the panel shows.
    line2 : str
        The line under the title.
    right : sequence of str
        Lines at the top right.
    color2 : str, default AMBER
        The color of the line under the title.
    """
    fig.text(0.012, 0.968, f"{title}  --  {what}", fontsize=13, fontweight="bold", va="top", color="white")
    fig.text(0.012, 0.928, line2, fontsize=9.5, va="top", color=color2)
    for k, s in enumerate(right):
        fig.text(0.988, 0.968 - 0.03 * k, s, fontsize=9, va="top", ha="right", color="white" if k == 0 else DIM)


# ----------------------------------------------------------------------------- the final grid's panel
def _sweep_cell(row: Optional[Dict[str, Any]], run: str) -> str:
    """Return one annulus' outcome in one sweep, for the table.

    Parameters
    ----------
    row : dict or None
        The annulus' row of the sweep (:meth:`klip_tpe.final_grid.FinalGrid._elect_annulus`), None when
        the sweep has not reached it.
    run : str
        The run the panel is of.

    Returns
    -------
    text : str
        ``stays`` with the best challenger's gain, or the new winner with its gain, ``-`` for none.
    """
    if not row:
        return "-"
    fins = [x for x in row.get("finalists") or [] if not x.get("current")]
    if row.get("changed"):
        a = row.get("after") or {}
        x = next((f for f in fins if (f.get("run"), f.get("eval_index")) == (a.get("run"), a.get("eval_index"))), {})
        other = "" if str(a.get("run")) == str(run) else f"{a.get('run')} "
        return f"{other}eval {_ev1(a.get('eval_index'))}, {_pm(x.get('gain'), x.get('se'))}"
    ok = [x for x in fins if x.get("gain") is not None]
    if not ok:
        return "stays"
    b = max(ok, key=lambda x: float(x["gain"]))
    return f"stays, best {_pm(b.get('gain'), b.get('se'))}"


def _table(ax, st: Dict[str, Any]) -> None:
    """Draw the election's table, one line per annulus.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes without a frame, to write in.
    st : dict
        The stage's state.
    """
    ax.set_axis_off()
    run = str(st.get("run") or "")
    n_sw = max(int(st.get("sweeps_max") or 0), len(st.get("sweeps") or []), 1)
    rows = {}
    for s, sweep in enumerate(st.get("sweeps") or []):
        for row in sweep:
            rows[(s, int(row["annulus"]))] = row
    head = (f"{'ann':>3}  {'tile (arcsec)':<13} {'contrast':>9} {'fin':>4}  "
            + "".join(f"{'sweep ' + str(s + 1):<24}" for s in range(n_sw)) + f"{'held out':<20} winner")
    lines: List[Tuple[str, str]] = [(head, DIM)]
    for a in st.get("annuli") or []:
        k = int(a["annulus"])
        t0, t1 = (a.get("tile_as") or [np.nan, np.nan])[:2]
        c = a.get("contrast")
        ctext = ("--" if c is None else f"{float(c):.2e}") + ("" if a.get("converged") in (True, None) else "?")
        ho = a.get("held_out") or {}
        hold = f"{_pm(ho.get('gain'), ho.get('se'))} on {ho.get('n')}" if ho else "-"
        win = _who(a.get("winner"), run) + ("  (changed)" if a.get("changed") else "")
        txt = (f"{k:>3}  {float(t0):5.2f}-{float(t1):<7.2f} {ctext:>9} {int(a.get('finalists') or 0):>4}  "
               + "".join(f"{_sweep_cell(rows.get((s, k)), run)[:23]:<24}" for s in range(n_sw))
               + f"{hold[:19]:<20} {win}")
        lines.append((txt, AMBER if a.get("changed") else "white"))
    # a fixed pitch in pixels, so a few annuli do not spread over the whole box
    h_px = max(ax.get_position().height * ax.figure.bbox.height, 1.0)
    pitch = min(16.0 / h_px, 0.92 / max(len(lines), 1))
    y = 1.0
    for txt, col in lines:
        ax.text(0.0, y, txt, transform=ax.transAxes, fontsize=7.6, family="monospace", va="top", color=col)
        y -= pitch
    ax.text(0.0, y - 0.3 * pitch, f"contrast: the tile's, at which the election reads its points (? = not "
                                  f"calibrated to S/N {_target_text(st)}).\nsweep: the winner stays, with the best "
                                  f"challenger's mean paired gain in S/N, or the finalist past {_zt(st)} standard "
                                  f"errors that replaced it.", transform=ax.transAxes, fontsize=6.6, va="top",
            color=DIM, linespacing=1.4)


def _target_text(st: Dict[str, Any]) -> str:
    """Return the calibration's target range of S/N as text.

    Parameters
    ----------
    st : dict
        The stage's state.

    Returns
    -------
    text : str
        Such as ``5-8``.
    """
    t = st.get("target") or [5.0, 8.0]
    return f"{float(t[0]):g}-{float(t[1]):g}"


def _zt(st: Dict[str, Any]) -> str:
    """Return the election's ``z`` as text.

    Parameters
    ----------
    st : dict
        The stage's state.

    Returns
    -------
    text : str
        Such as ``2``.
    """
    return f"{float(st.get('z') or 2.0):g}"


def _forest(ax, st: Dict[str, Any]) -> None:
    """Draw the finalists of the annulus last elected, each one's mean paired gain over the winner going in.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes.
    st : dict
        The stage's state, with a sweep's row at least.
    """
    run = str(st.get("run") or "")
    z = float(st.get("z") or 2.0)
    row = [r for sweep in st.get("sweeps") or [] for r in sweep][-1]
    # each finalist with its gain, the winner going in at 0 (the state itself is left as it is: the run's
    # callbacks share it)
    gains = [(0.0 if x.get("current") else (float(x["gain"]) if x.get("gain") is not None else np.nan), x)
             for x in row.get("finalists") or []]
    gains = sorted(gains, key=lambda gx: (-np.inf if not np.isfinite(gx[0]) else gx[0]))[-24:]
    fins = [x for _, x in gains]
    after = row.get("after") or {}
    ys = np.arange(len(fins))
    for y, (g, x) in zip(ys, gains):
        se = x.get("se")
        se = float(se) if se is not None and np.isfinite(float(se)) else np.nan
        cur = bool(x.get("current"))
        elected = (x.get("run"), x.get("eval_index")) == (after.get("run"), after.get("eval_index"))
        passes = (not cur and np.isfinite(g) and np.isfinite(se) and g > 0 and g > z * se
                  and int(x.get("n_paired") or 0) >= 2)
        col = "white" if cur else (PASSES if passes else DIM)
        if np.isfinite(g):
            if np.isfinite(se) and not cur:
                ax.errorbar([g], [y], xerr=[[se], [se]], fmt="none", ecolor=col, elinewidth=1.0, capsize=2.0)
            ax.plot([g], [y], "o", ms=5.5 if elected else 4.0, color=col, mfc=col if (cur or passes) else "none",
                    mew=1.0)
            if elected:
                ax.plot([g], [y], "o", ms=10, mfc="none", mec=AMBER if row.get("changed") else "white", mew=1.0)
        else:
            ax.text(0.0, y, "  no paired points", fontsize=6.5, va="center", color=DIM)
    ax.axvline(0.0, color="white", ls=":", lw=0.8)
    ax.set_yticks(ys)
    ax.set_yticklabels([("winner going in: " if x.get("current") else "") + _who(x, run) for x in fins], fontsize=6.5)
    ax.set_ylim(-0.7, len(fins) - 0.3)
    ax.set_xlabel("Mean Paired Gain Over the Winner Going In (S/N)")
    what = ("Replaced It: " + _who(after, run)) if row.get("changed") else "the Winner Stays"
    ax.set_title(f"Sweep {row.get('sweep')}, Annulus {row.get('annulus')}: {len(row.get('finalists') or [])} "
                 f"Finalists on {row.get('n_points')} Points, {what}", fontsize=8.5, color="white")
    ax.text(0.99, 0.02, f"green: past {z:g} standard errors", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6.5, color=PASSES)


def _calibration(ax, st: Dict[str, Any]) -> None:
    """Draw each tile's calibration, the starting winners' median S/N at each contrast tried.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes.
    st : dict
        The stage's state.
    """
    lo, hi = (st.get("target") or [5.0, 8.0])[:2]
    ax.axhspan(float(lo), float(hi), color=AMBER, alpha=0.18, lw=0)
    any_pt = False
    for a in st.get("annuli") or []:
        h = a.get("calibration") or []
        c = _num([x.get("contrast") for x in h])
        m = _num([x.get("median_snr") for x in h])
        ok = np.isfinite(c) & np.isfinite(m) & (c > 0)
        if ok.any():
            ax.plot(c[ok], m[ok], "-o", ms=3.5, lw=0.9, color="white")
            ax.text(c[ok][-1], m[ok][-1], f"  tile {a['annulus']}", fontsize=6.8, va="center", color="white")
            any_pt = True
    if any_pt:
        ax.set_xscale("log")
        ax.margins(x=0.18)
    else:
        ax.text(0.5, 0.5, "the starting winners' clean images first", transform=ax.transAxes, ha="center",
                va="center", fontsize=8, color=DIM)
    ax.set_xlabel("Contrast")
    ax.set_ylabel("Median S/N on the Tile's Calibration Points")
    ax.set_title(f"The Tiles' Calibration: The Contrast at Which the Starting Winners Read S/N {lo:g}-{hi:g}",
                 fontsize=8.5, color="white")


def _curve(ax, st: Dict[str, Any]) -> str:
    """Draw the curve as its waves land, over the tiles and the contrasts the election read at.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes.
    st : dict
        The stage's state.

    Returns
    -------
    note : str
        A line on the curve's progress, for under the axes.
    """
    ann = st.get("annuli") or []
    cv = st.get("curve") or {}
    ys: List[float] = []
    for k, a in enumerate(ann):
        t0, t1 = (a.get("tile_as") or [np.nan, np.nan])[:2]
        if np.isfinite(float(t0)):
            ax.axvline(float(t0), color="#555555", ls=":", lw=0.8)
        if k == len(ann) - 1 and np.isfinite(float(t1)):
            ax.axvline(float(t1), color="#555555", ls=":", lw=0.8)
        c = a.get("contrast")
        if c is not None and np.isfinite(float(c)) and float(c) > 0:
            ax.plot([t0, t1], [c, c], color=AMBER, lw=1.6, alpha=0.8,
                    label="the election's contrast, each tile" if k == 0 else None)
            ys.append(float(c))
    pts = cv.get("points") or {}
    r, c = _num(pts.get("r_as")), _num(pts.get("c"))
    status = list(pts.get("status") or [])
    note = "the curve begins after the election and the held-out check"
    if r.size and len(status) == r.size:
        stt = np.array(status)
        done = np.isin(stt, ("converged", "accepted")) & np.isfinite(c) & (c > 0)
        it = (stt == "active") & np.isfinite(c) & (c > 0)
        bl = (stt == "blocked") & np.isfinite(c) & (c > 0)
        if it.any():
            ax.plot(r[it], c[it], "o", ms=4.0, mfc="none", mec=ITERATING, mew=0.8, label="iterating, last contrast tried")
        if done.any():
            ax.plot(r[done], c[done], "o", ms=3.5, color=SETTLED, mec="none", label="settled at S/N 5")
        if bl.any():
            ax.plot(r[bl], c[bl], "^", ms=5.0, color=BLOCKED, mec="none", label="blocked, last contrast tried")
        ys += list(c[np.isfinite(c) & (c > 0)])
        n_it, n_done, n_bl = int((stt == "active").sum()), int(done.sum()), int(bl.sum())
        note = (f"wave {cv.get('wave')}: {n_done} of {r.size} points settled, {n_it} iterating, {n_bl} blocked"
                if n_it else f"{n_done} of {r.size} points settled, {n_bl} blocked")
    fin = cv.get("final") or {}
    seps = cv.get("seps") or []
    if fin.get("r_as"):
        fr, fc = _num(fin.get("r_as")), _num(fin.get("curve"))
        lo, hi = _num(fin.get("p16")), _num(fin.get("p84"))
        band = np.isfinite(lo) & np.isfinite(hi) & (lo > 0) & (hi > 0)
        if band.sum() >= 2:
            ax.fill_between(fr[band], lo[band], hi[band], color="white", alpha=0.16, lw=0, label="16-84 % over PA")
        ok = np.isfinite(fc) & (fc > 0)
        ax.plot(fr[ok], fc[ok], "-o", ms=3.5, lw=1.5, color="white", label="median over PA")
        ys += list(fc[ok])
    elif seps:
        sr, sm = _num([x.get("r_as") for x in seps]), _num([x.get("median") for x in seps])
        ok = np.isfinite(sr) & np.isfinite(sm) & (sm > 0)
        if ok.any():
            ax.plot(sr[ok], sm[ok], "-", lw=1.2, color="white", label="median of the settled points so far")
    if ys:
        ax.set_yscale("log")
        lo_y, hi_y = min(ys), max(ys)
        ax.set_ylim(lo_y / 1.6, hi_y * 2.2)
    else:
        ax.text(0.5, 0.5, "the tiles' contrasts come first", transform=ax.transAxes, ha="center", va="center",
                fontsize=8, color=DIM)
    edges = [float((a.get("tile_as") or [np.nan])[0]) for a in ann] + (
        [float((ann[-1].get("tile_as") or [np.nan, np.nan])[1])] if ann else [])
    edges = [e for e in edges if np.isfinite(e)]
    if len(edges) >= 2:
        span = edges[-1] - edges[0]
        ax.set_xlim(edges[0] - 0.03 * span, edges[-1] + 0.03 * span)
        for a in ann:
            t0, t1 = (a.get("tile_as") or [np.nan, np.nan])[:2]
            ax.text(0.5 * (float(t0) + float(t1)), 0.985, str(a["annulus"]), transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7, color=DIM)
    ax.set_xlabel('Separation (arcsec)')
    ax.set_ylabel("Contrast at S/N 5")
    ax.set_title("The Final Grid's Contrast Curve: One Injected Source per Reduction, Each Point Stepped to S/N 5",
                 fontsize=8.5, color="white")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper right", fontsize=6.8, frameon=False, bbox_to_anchor=(1.0, 0.95))
    return note


def render_final_grid(st: Dict[str, Any], path: Optional[str] = None, fig=None, title: Optional[str] = None,
                      dpi: float = 100.0):
    """Draw the final grid's panel from its state.

    Parameters
    ----------
    st : dict
        The stage's state (:meth:`klip_tpe.final_grid.FinalGrid.snapshot`, ``final_grid/progress.json``).
    path : str or None, default None
        Where the PNG goes, written beside it first and moved into place, None for nowhere.
    fig : matplotlib.figure.Figure or None, default None
        A figure to draw on again, None for a new one.
    title : str or None, default None
        The run's name, None for the state's.
    dpi : float, default 100.0
        The new figure's resolution.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The panel.
    path : file
        The PNG, where ``path`` names it.
    """
    from .display import _fmt_clock, _fmt_dur, _rc
    with _rc(idl=True, dark=True):
        fig = _panel(fig, dpi)
        step = str(st.get("step") or "")
        t, t0 = st.get("t"), st.get("started")
        right = []
        if isinstance(t, (int, float)) and isinstance(t0, (int, float)):
            right.append(f"began {_fmt_clock(float(t0))}, " + (f"took {_fmt_dur(float(t) - float(t0))}"
                         if step == "done" else f"{_fmt_dur(float(t) - float(t0))} so far, at "
                         f"{_fmt_clock(float(t))}"))
        pl = st.get("plan") or {}
        right.append(f"{int(st.get('reductions') or 0)} reductions"
                     + (f" (at most {pl['election_sweep']} a sweep, {pl['curve_wave']} a wave of the curve)"
                        if pl.get("election_sweep") is not None and pl.get("curve_wave") is not None else ""))
        if step == "done":
            right.append("next: the final stitch and verify")
        label = str(st.get("label") or "")
        _header(fig, title or str(st.get("run") or ""), "Final-Image Grid",
                label if step in ("held_out", "curve") else f"{STEP_NAMES.get(step, step)}: {label}", right)
        _table(fig.add_axes((0.035, 0.60, 0.46, 0.27)), st)
        # the lower plot starts under the table's last line and its note
        n_lines = len(st.get("annuli") or []) + 3
        top = max(0.54, min(0.72, 0.87 - n_lines * 16.0 / float(fig.bbox.height) * fig.dpi / 100.0 - 0.065))
        lower = fig.add_axes((0.20, 0.08, 0.29, top - 0.08))
        if any(st.get("sweeps") or []) and any(len(s) for s in st.get("sweeps") or []):
            _forest(lower, st)
        else:
            _calibration(lower, st)
        cax = fig.add_axes((0.56, 0.12, 0.42, 0.72))
        note = _curve(cax, st)
        fig.text(0.56, 0.045, note, fontsize=8.5, color="white")
        _save(fig, path)
    return fig


# ----------------------------------------------------------------------------- the finished run's panel
def _snr_cell(ax, st: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Draw the final S/N map with its color bar, its tiles' edges and its highest and lowest pixels within them.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes of the map, which give the color bar its room.
    st : dict
        The finished run's state (:func:`final_state`).

    Returns
    -------
    lines : list of tuple of 2 str
        The highest and lowest pixels, each line and the color of its circle, for the text.
    """
    import matplotlib.patches as mpatches

    from .display import SNR_RANGE
    snr = st.get("snr")
    ax.set_title("Final S/N Map (klip_stitched_snr.fits)", fontsize=9, color="white")
    if snr is None:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.5, 0.5, "no klip_stitched_snr.fits", transform=ax.transAxes, ha="center", va="center",
                color=DIM, fontsize=8)
        return []
    px = st.get("pxscale")
    scale = float(px) if px else 1.0
    unit = "arcsec" if px else "pixels"
    ny, nx = snr.shape
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    edges = st.get("edges") or []
    fw = float(st.get("fwhm") or 0.0)
    rmax = (max(edges) + 1.5 * fw) if edges else min(cx, cy)
    rmax = min(rmax, min(cx, cy))
    r0 = int(max(np.floor(cy - rmax), 0)), int(min(np.ceil(cy + rmax), ny - 1))
    c0 = int(max(np.floor(cx - rmax), 0)), int(min(np.ceil(cx + rmax), nx - 1))
    sub = snr[r0[0]:r0[1] + 1, c0[0]:c0[1] + 1]
    ext = [(c0[0] - 0.5 - cx) * scale, (c0[1] + 0.5 - cx) * scale, (r0[0] - 0.5 - cy) * scale,
           (r0[1] + 0.5 - cy) * scale]
    im = ax.imshow(sub, origin="lower", extent=ext, cmap="inferno", vmin=SNR_RANGE[0], vmax=SNR_RANGE[1],
                   interpolation="nearest")
    ax.set_facecolor("#111111")
    ax.set_aspect("equal")
    ax.set_xlabel(unit)
    ax.set_ylabel(unit)
    for e in edges:
        ax.add_patch(mpatches.Circle((0, 0), float(e) * scale, fill=False, ec="white", lw=0.6, ls=":", alpha=0.7))
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("S/N", color="white")
    out: List[Tuple[str, str]] = []
    yy, xx = np.indices(snr.shape)
    rr = np.hypot(yy - cy, xx - cx)
    inside = np.isfinite(snr) & (rr >= (min(edges) if edges else 0.0)) & (rr <= (max(edges) if edges else rmax))
    if inside.any():
        for which, fn, col in (("highest", np.nanargmax, "cyan"), ("lowest", np.nanargmin, "#ff6bd6")):
            v = np.where(inside, snr, np.nan)
            k = int(fn(v))
            y, x = divmod(k, snr.shape[1])
            dx, dy = (x - cx) * scale, (y - cy) * scale
            r_ = float(np.hypot(dx, dy))
            ax.add_patch(mpatches.Circle((dx, dy), max(fw, 2.0) * scale, fill=False, ec=col, lw=1.0))
            txt = (f"{which} pixel within the tiles: S/N {float(snr[y, x]):+.2f} at {r_:.3f} "
                   f"{'arcsec' if px else 'px'} (circled)")
            out.append((txt, col))
    return out


def _final_curve(ax, st: Dict[str, Any]) -> None:
    """Draw the final contrast curve: the final grid's, or each annulus' own for a run without one.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes.
    st : dict
        The finished run's state (:func:`final_state`).
    """
    cv = st.get("curve")
    ys: List[float] = []
    if cv:
        pos = [p for p in cv.get("positions") or [] if p.get("status") in ("converged", "accepted", "blocked")]
        sr = _num([p.get("rho_as") for p in pos if p.get("status") != "blocked"])
        sc = _num([p.get("contrast") for p in pos if p.get("status") != "blocked"])
        ok = np.isfinite(sr) & np.isfinite(sc) & (sc > 0)
        if ok.any():
            ax.plot(sr[ok], sc[ok], "o", ms=3.0, color=SETTLED, mec="none", alpha=0.75, label="each point, settled")
            ys += list(sc[ok])
        blk = [p for p in pos if p.get("status") == "blocked" and p.get("trials")]
        if blk:
            br = _num([p.get("rho_as") for p in blk])
            bc = _num([max(float(t[0]) for t in p["trials"]) for p in blk])
            ax.plot(br, bc, "^", ms=5.0, color=BLOCKED, mec="none", label="blocked, highest contrast tried")
            ys += list(bc[np.isfinite(bc) & (bc > 0)])
        r, c = _num(cv.get("r_as")), _num(cv.get("curve"))
        lo, hi = _num(cv.get("p16")), _num(cv.get("p84"))
        band = np.isfinite(lo) & np.isfinite(hi) & (lo > 0) & (hi > 0)
        if band.sum() >= 2:
            ax.fill_between(r[band], lo[band], hi[band], color="white", alpha=0.16, lw=0, label="16-84 % over PA")
        good = np.isfinite(r) & np.isfinite(c) & (c > 0)
        ax.plot(r[good], c[good], "-o", ms=3.5, lw=1.6, color="white", label="median over PA")
        ys += list(c[good])
        ax.set_title("Final Contrast Curve, the Final Grid's: One Injected Source per Reduction, Stepped to S/N 5",
                     fontsize=9, color="white")
    else:
        for k, a in enumerate(st.get("annuli_curves") or []):
            r, c = _num(a.get("r_as")), _num(a.get("curve"))
            good = np.isfinite(r) & np.isfinite(c) & (c > 0)
            if good.any():
                ax.plot(r[good], c[good], "-o", ms=3.0, lw=1.2, color="white",
                        label="each annulus' own curve" if k == 0 else None)
                ys += list(c[good])
        ax.set_title("Contrast Curve, Each Annulus' Own (No Final Grid's)", fontsize=9, color="white")
    edges = st.get("edges") or []
    px = st.get("pxscale")
    if px:
        for e in edges:
            ax.axvline(float(e) * float(px), color="#555555", ls=":", lw=0.8)
    if ys:
        ax.set_yscale("log")
        ax.set_ylim(min(ys) / 1.6, max(ys) * 2.2)
        ax.legend(loc="upper right", fontsize=7, frameon=False)
    else:
        ax.text(0.5, 0.5, "no contrast curve in the run's files", transform=ax.transAxes, ha="center", va="center",
                color=DIM, fontsize=8)
    ax.set_xlabel("Separation (arcsec)")
    ax.set_ylabel("Contrast at S/N 5")


def _annulus_lines(st: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Return one line per annulus on its winner, and whether the final grid changed it.

    Parameters
    ----------
    st : dict
        The finished run's state (:func:`final_state`).

    Returns
    -------
    lines : list of tuple of 2 str
        Each line and its color, amber for a winner the final grid changed.
    """
    out: List[Tuple[str, str]] = []
    px = st.get("pxscale")
    for a in (st.get("final") or {}).get("annuli") or []:
        k = int(a.get("annulus", 0)) + 1
        zone = (f"{float(a['inrad']) * float(px):.2f}-{float(a['outrad']) * float(px):.2f} arcsec" if px and
                a.get("inrad") is not None and a.get("outrad") is not None else "")
        fg = a.get("final_grid") or {}
        sc = a.get("winner_score")
        what = (f"winner eval {_ev1(fg.get('eval_index'))} from the final grid, held out "
                f"{_pm((fg.get('held_out') or {}).get('gain'), (fg.get('held_out') or {}).get('se'))}"
                if fg.get("changed") else
                f"winner eval {_ev1(a.get('winner_index'))}, validated S/N "
                f"{'--' if sc is None else f'{float(sc):.2f}'}" + (", kept by the final grid" if fg else ""))
        out.append((f"annulus {k}" + (f" ({zone})" if zone else "") + f": {what}", AMBER if fg.get("changed") else
                    "white"))
    return out


def render_final_results(st: Dict[str, Any], path: Optional[str] = None, fig=None, dpi: float = 100.0):
    """Draw the finished run's panel: the final S/N map, the final contrast curve and the annuli's winners.

    Parameters
    ----------
    st : dict
        The finished run's state (:func:`final_state`).
    path : str or None, default None
        Where the PNG goes, written beside it first and moved into place, None for nowhere.
    fig : matplotlib.figure.Figure or None, default None
        A figure to draw on again, None for a new one.
    dpi : float, default 100.0
        The new figure's resolution.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The panel.
    path : file
        The PNG, where ``path`` names it.
    """
    from .display import _fmt_clock, _fmt_dur, _rc
    with _rc(idl=True, dark=True):
        fig = _panel(fig, dpi)
        final = st.get("final") or {}
        ann = final.get("annuli") or []
        changed = [int(a.get("annulus", 0)) + 1 for a in ann if (a.get("final_grid") or {}).get("changed")]
        if not any(a.get("final_grid") for a in ann):
            line2 = "no final grid: each annulus keeps its validated winner"
        elif changed:
            line2 = ("the final grid changed the winner of annul" + ("us " if len(changed) == 1 else "i ")
                     + ", ".join(str(k) for k in changed))
        else:
            line2 = "the final grid kept every annulus' validated winner"
        right = []
        t1, el = st.get("finished"), final.get("elapsed_s")
        if isinstance(t1, (int, float)):
            right.append(f"finished {_fmt_clock(float(t1))}"
                         + (f", {_fmt_dur(float(el))} in all" if isinstance(el, (int, float)) else ""))
        right.append(f"{len(ann)} annuli" + (f", {st['n_eval']} evaluations" if st.get("n_eval") else ""))
        _header(fig, str(st.get("title") or ""), "Run Complete", line2, right)
        ax = fig.add_axes((0.035, 0.20, 0.40, 0.66))
        peaks = _snr_cell(ax, st)
        _final_curve(fig.add_axes((0.535, 0.20, 0.445, 0.66)), st)
        y = 0.115
        for txt, col in peaks:
            fig.text(0.035, y, txt, fontsize=8, color=col)
            y -= 0.025
        y = 0.115
        lines = _annulus_lines(st)
        for txt, col in lines[:5]:
            fig.text(0.535, y, txt, fontsize=7.6, color=col, family="monospace")
            y -= 0.022
        if len(lines) > 5:
            for k, (txt, col) in enumerate(lines[5:10]):
                fig.text(0.535 + 0.225, 0.115 - 0.022 * k, txt, fontsize=7.6, color=col, family="monospace")
        _save(fig, path)
    return fig


# ----------------------------------------------------------------------------- the viewer
def progress_line(st: Optional[Dict[str, Any]]) -> str:
    """Return the final grid's progress as one line, for ``klip-tpe view --once``.

    Parameters
    ----------
    st : dict or None
        The stage's state (:func:`read_progress`).

    Returns
    -------
    line : str
        Such as ``6 of 6 tiles calibrated  |  sweep 1 of 2: 4 of 6 annuli elected, annulus 2 changed its
        winner  |  the curve not begun``, empty without a state.
    """
    if not st:
        return ""
    ann = st.get("annuli") or []
    n = len(ann)
    bits = [f"{sum(1 for a in ann if a.get('contrast') is not None)} of {n} tiles calibrated"]
    sweeps = st.get("sweeps") or []
    if sweeps:
        rows = sweeps[-1]
        ch = [int(a["annulus"]) for a in ann if a.get("changed")]
        bits.append(f"sweep {len(sweeps)} of {int(st.get('sweeps_max') or len(sweeps))}: {len(rows)} of {n} annuli "
                    f"elected" + (", annul" + ("us " if len(ch) == 1 else "i ") + ", ".join(str(k) for k in ch)
                                  + (" changed its winner" if len(ch) == 1 else " changed their winners")
                                  if ch else ", no winner changed" + ("" if str(st.get("step")) == "done"
                                                                     else " so far")))
    held = [f"annulus {a['annulus']} {_pm((a.get('held_out') or {}).get('gain'), (a.get('held_out') or {}).get('se'))}"
            for a in ann if a.get("held_out")]
    if held:
        bits.append("held out: " + ", ".join(held))
    cv = st.get("curve") or {}
    pts = cv.get("points") or {}
    if pts.get("status"):
        stt = list(pts["status"])
        done = sum(x in ("converged", "accepted") for x in stt)
        bits.append(f"the curve: wave {cv.get('wave')}, {done} of {len(stt)} points settled")
    elif str(st.get("step")) != "done":
        bits.append("the curve not begun")
    if str(st.get("step")) == "done":
        bits.append("done: " + str(st.get("label") or ""))
    return "  |  ".join(bits)


def viewer_image(run_dir: str, kind: str) -> Optional[np.ndarray]:
    """Draw a panel from a run's files for ``klip-tpe view``, without writing anything.

    Parameters
    ----------
    run_dir : str
        The run's directory.
    kind : {"final_grid", "final"}
        The final grid's panel, from ``final_grid/progress.json``, or the finished run's, from the
        products.

    Returns
    -------
    image : ndarray or None
        The panel as RGBA pixels, None when the run's files do not hold it.
    """
    if kind == "final_grid":
        st = read_progress(run_dir)
        if st is None:
            return None
        fig = render_final_grid(st, title=os.path.basename(os.path.abspath(run_dir)))
    elif kind == "final":
        if not os.path.exists(os.path.join(run_dir, "final_results.json")):
            return None
        fig = render_final_results(final_state(run_dir))
    else:
        raise ValueError(f"unknown panel {kind!r}")
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()
