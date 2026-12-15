"""Live and post-hoc display layer -- the matplotlib rebuild of the IDL panels
(``near2m_show``, ``near2m_savepanels``, ``near2m_corner``, ``near2m_pnlandscapes`` /
``pnkde`` / ``pnwalk``, ``near2m_parhist_page``, ``near2m_edf``, ``near2m_nightmap`` /
``npanel`` / ``nnpanel`` / ``nspanel``, ``near2m_kpanel`` / ``kklip_book``,
``near2m_snrhist``, ``near2m_cpanel``, ``near2m_calshow``, the validation display,
``near2m_intro_frame`` and ``near2m_makegif``).

Two entry points share every renderer:

* :class:`LiveDisplay` -- a :class:`~klip_tpe.runner.RunCallback` that draws the step
  panel during a run (``run_dir/steps/stepNNNN.png``), the calibration / validation
  panels, the per-annulus books (``annulusNN/*.pdf``) and, at the end, the
  progress movie (``opt_steps.gif`` / ``.mp4``).
* the ``plot_*`` / ``render_*`` functions -- the same panels rebuilt from a finished
  run directory (``results.jsonl``, ``checkpoint.json`` / ``run_setup.json``,
  ``annulusNN/{winner,validation,calibration}.json``, ``best_*.fits``).

Both paths first normalize the history into an :class:`AnnulusData` so that the
panel code never sees a runner or a file.

Labeling conventions (brief section 8.5-8.6): the search score is an upward-biased
quantity (best of many noisy draws) and is always labeled as such; only the
validated winner (raw metric on fresh injections) is marked as the result; and the
S/N *maps* are a display diagnostic with a different noise convention from the
score -- every map carries that caption.  Nothing here ever raises out of a callback.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import matplotlib
import matplotlib.cm
import matplotlib.lines
import matplotlib.patches
import matplotlib.ticker
from matplotlib import colors as mcolors
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

from .metrics import radprof, source_xy, star_center
from .plots import (PHASE_COLORS, PHASE_ORDER, VALID_LABEL, _annulus_records, _bins_for,
                    _config, _locked_rc, _metric_name, _space, load_run)
from .runner import RunCallback
from .winsize import (keep_window_size, open_panel_window, panel_box, prefer_x11_on_wayland,
                      screen_copy, show_panel)

__all__ = ["AnnulusData", "LiveDisplay", "annulus_from_run", "render_step", "render_steps",
           "render_calibration", "render_validation", "render_corner", "render_landscapes",
           "render_parhist_book", "render_edf", "render_nightmap", "render_kbook", "render_intro",
           "plot_annulus_books", "plot_calibration"]

# ----------------------------------------------------------------------------
# style
# ----------------------------------------------------------------------------
SCORE_CMAP = "viridis"          # score-coloured points (IDL cmap_plots)
PANEL_PX = (1850, 990)          # live panel size in pixels = the IDL window (window, 2, xsize=1850, ysize=990)


def _fills(img, box) -> bool:
    """True when ``img`` fills ``box`` (w, h) at its own aspect: one side equal, the other
    no larger.  ``img`` is an image or a ``(w, h)`` size."""
    w, h = (img[0], img[1]) if isinstance(img, tuple) else (np.shape(img)[1], np.shape(img)[0])
    return (w == box[0] and h <= box[1]) or (h == box[1] and w <= box[0])


def panel_size(dpi: float) -> Tuple[float, float]:
    """Figure size in inches that renders to exactly ``PANEL_PX`` at ``dpi``."""
    return (PANEL_PX[0] / float(dpi), PANEL_PX[1] / float(dpi))
SNR_RANGE = (-3.0, 8.0)         # S/N map stretch (IDL: fixed -3..8)
SNR_CAPTION = "S/N map for display -- not the score"
RANDOM_PHASES = ("seed", "warmup", "random", "explore", "grid")
BEST_COLOR = "#000000"
VALID_COLOR = "#D55E00"
KNOWN_COLOR = "#FF2D95"         # real companions the objective was told about (never scored).
#: Magenta on purpose: SRC_COLOR is a spring green and VALID_COLOR a vermillion, and on
#: inferno (black -> purple -> orange -> yellow) a cyan reads as a dimmer green.  A known
#: companion must never be mistaken for an injection, so it gets the one hue nothing else uses.
CUR_COLOR = "#7f7f7f"
FINAL_COLOR = "#CC79A7"         # validation's final round (medians on common draws)
SRC_COLOR = "#00e5a0"

#: column-header abbreviations of the per-partition config table (step panel text block)
COL_ABBREV = {"bin": "bin", "n_ang": "nang", "filter": "filt", "angsep": "asep", "anglemax": "amax",
              "corr_thresh": "corr", "noise_max": "noise", "coronoise_max": "coro", "k_klip": "k", "k": "k",
              "zone_in": "zin", "zone_out": "zout", "post_hp": "hp2"}
#: target width (characters) of the text block; wider config tables wrap into column blocks
TEXT_WIDTH = 72


def _abbrev(name: str) -> str:
    """Short column/label name.  The searched reference library's counts are
    ``nkeep_<group>``; a bare six-character cut used to turn ``nkeep_altroll`` and
    ``nkeep_psfref`` into the same ``nkeep_``, so the importance bars, the config table and
    the ``k=v`` lines could not say which pool they meant.  They read ``nkalt`` / ``nkref``
    (the IDL's own ``nkalt``), and any other group ``nk<first four letters>``."""
    if name in COL_ABBREV:
        return COL_ABBREV[name]
    if name.startswith("nkeep_"):
        grp = name[len("nkeep_"):]
        return {"altroll": "nkalt", "psfref": "nkref"}.get(grp, "nk" + grp[:4])
    return name[:6]


def _abbrev_unique(names: Sequence[str]) -> List[str]:
    """:func:`_abbrev` for a set of names shown together, with any collision resolved by
    falling back to the full names of the colliding entries -- two parameters must never
    share a label, whatever a future space calls them."""
    short = [_abbrev(n) for n in names]
    seen: Dict[str, int] = {}
    for s in short:
        seen[s] = seen.get(s, 0) + 1
    return [n if seen[s] > 1 else s for n, s in zip(names, short)]


def _fm_wait_note(runner) -> Optional[str]:
    """Return the KLIP-FM cell's note while the runner makes a new best's preview in the background.

    Parameters
    ----------
    runner : Runner
        The runner, whose ``_fmp`` holds the preview being made and the one waiting
        (:meth:`klip_tpe.runner.Runner._fm_preview_want`).

    Returns
    -------
    note : str or None
        The note, None with no preview being made.
    """
    st = getattr(runner, "_fmp", None)
    if isinstance(st, dict) and (st.get("busy") is not None or st.get("next") is not None):
        return "(being made for the new best)"
    return None


def _fm_unavailable_note(desc: Optional[Dict[str, Any]]) -> Optional[str]:
    """The KLIP-FM cell's text when the reducer cannot forward-model at all, from its
    ``describe()`` dict (as saved in ``run_setup.json``); None when a model will appear.

    The cell used to read "(after 1st best)" whenever the image was missing, which on a
    pyKLIP / VIP / spaceKLIP run means for ever: KLIP-FM exists only in the built-in engine,
    so the promised model never arrives and the placeholder is still there on the finished
    panel."""
    if not isinstance(desc, dict) or desc.get("supports_fm", True):
        return None
    parts = desc.get("partitions") or {}
    backs = sorted({str(v.get("backend") or v.get("name")) for v in parts.values()
                    if isinstance(v, dict)} - {"None"}) if isinstance(parts, dict) else []
    who = "/".join(backs) or str(desc.get("name") or "this")
    return f"no KLIP-FM with the\n{who} backend\n(built-in engine only)"


_RC = {"axes.spines.top": True, "axes.spines.right": True, "axes.grid": False,
       "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "grid.alpha": 0.22,
       "grid.linewidth": 0.5, "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
       "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
       "axes.titlepad": 3, "axes.labelpad": 2, "xtick.major.pad": 2, "ytick.major.pad": 2,
       # Every color _RC_DARK touches is pinned light here, so the package style is a
       # complete theme rather than a patch on whatever is in rcParams (a user's own dark
       # matplotlibrc included).  That is not what keeps the two threads apart, though: the
       # live panel renders on a worker thread inside _rc(idl=True, dark=True) while the
       # main thread writes books inside _rc(), and rc_context mutates the one
       # process-global rcParams dict.  Pinning alone fixed one direction (books coming out
       # black-on-black with the panel's savefig.facecolor, corner.pdf and parhist.pdf at
       # random) and left the other: panels drawn while a book was open took its white
       # faces and black text.  _rc() therefore holds plots._RC_LOCK for its whole extent,
       # so only one theme is ever in force.
       "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
       "text.color": "black", "axes.labelcolor": "black", "axes.edgecolor": "black",
       "xtick.color": "black", "ytick.color": "black", "grid.color": "#b0b0b0",
       # TrueType (Type 42) font embedding in the PDFs, not the default Type 3.  Type 3
       # embedding builds a 256-entry cp1252 width table and asks FreeType for the five
       # undefined cp1252 slots, which decode to U+FFFE; matplotlib silences the resulting
       # "Glyph 65534 missing" warning with a warnings.catch_warnings() -- which is
       # process-global, and the reducer's own catch_warnings() on the main thread restores
       # ITS snapshot of the filters while the panel thread is still inside matplotlib's,
       # so the warning leaked out of live runs at random (twice per tutorial notebook).
       # Type 42 never asks for those slots, and the text in the PDFs is real, selectable
       # text besides.
       "pdf.fonttype": 42}


_RC_IDL = {"axes.spines.top": True, "axes.spines.right": True, "axes.grid": False, "legend.frameon": False,
           "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 6.5,
           "ytick.labelsize": 6.5, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
           "ytick.right": True}
_RC_DARK = {"figure.facecolor": "black", "axes.facecolor": "black", "savefig.facecolor": "black",
            "text.color": "white", "axes.labelcolor": "white", "axes.edgecolor": "white",
            "xtick.color": "white", "ytick.color": "white", "grid.color": "#888888"}


def _rc(idl: bool = False, dark: bool = False):
    """Matplotlib rc context: the package style, or the IDL live-window look (boxed
    axes, inward ticks; ``dark`` = black background like the IDL X window).  Entered
    under the package's rc lock (see ``_RC`` above), so a context on another thread
    waits for this one to close instead of restyling it mid-figure."""
    rc = dict(_RC)
    if idl:
        rc.update(_RC_IDL)
    if dark:
        rc.update(_RC_DARK)
    return _locked_rc(rc)


def _fg() -> str:
    """Foreground color of the active rc (white on the dark live panel, else black)."""
    return matplotlib.rcParams.get("text.color", "black")


def _is_dark() -> bool:
    return mcolors.to_rgb(matplotlib.rcParams.get("figure.facecolor", "white")) == (0.0, 0.0, 0.0)


def _grey(light: str = "#cccccc", dark: str = "#5a5a5a") -> str:
    return dark if _is_dark() else light


def _in_notebook() -> bool:
    """True inside a Jupyter kernel (ZMQ shell), False in a terminal / plain IPython."""
    try:
        from IPython import get_ipython
        ip = get_ipython()
        return ip is not None and type(ip).__name__ == "ZMQInteractiveShell"
    except Exception:
        return False


def _fmt_clock(t: float) -> str:
    """Local wall-clock time of ``t`` (epoch s): ``HH:MM`` today, ``Mon HH:MM`` within a
    week, else ``Sep 14 HH:MM``."""
    lt = time.localtime(t)
    now = time.localtime()
    if lt.tm_yday == now.tm_yday and lt.tm_year == now.tm_year:
        return time.strftime("%H:%M", lt)
    if t - time.time() < 6 * 86400:
        return time.strftime("%a %H:%M", lt)
    return time.strftime("%b %d %H:%M", lt)


def _fmt_dur(s: float) -> str:
    """Duration with explicit units so it cannot be read as a clock time: ``2d 07h 33m``,
    ``7h 33m``, ``33m 20s``."""
    if not np.isfinite(s) or s < 0:
        return "--"
    s = int(round(s))
    d, h, m, sec = s // 86400, (s % 86400) // 3600, (s % 3600) // 60, s % 60
    if d:
        return f"{d}d {h:02d}h {m:02d}m"
    if h:
        return f"{h}h {m:02d}m"
    return f"{m}m {sec:02d}s"


def _fmt_hms(s: float) -> str:
    if not np.isfinite(s) or s < 0:
        return "--"
    s = int(round(s))
    return f"{s // 3600:d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def _fnum(v, nd=2) -> str:
    return "--" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


#: words title case leaves lowercase, unless they come first or right after a colon
TITLE_MINOR = frozenset(("a", "an", "the", "and", "or", "of", "at", "in", "on", "per", "to", "vs", "by", "for",
                         "with", "from"))
#: the search score's axis title, as :data:`klip_tpe.plots.SEARCH_LABEL` in title case
SEARCH_TITLE = "Search Score (Upward-Biased)"


def _title_word(s: Any) -> str:
    """Return a word with its first letter raised, as a title shows a label held in a variable.

    ``str.title`` and ``str.capitalize`` change other letters too: ``"grid's".title()`` gives
    ``"Grid'S"`` and ``"S/N".capitalize()`` gives ``"S/n"``.

    Parameters
    ----------
    s : object
        The word, or a label such as the partitions' name ("night" by default).

    Returns
    -------
    word : str
        The same text, its first letter in upper case.
    """
    s = str(s)
    return s[:1].upper() + s[1:]


def _title_case(s: Any) -> str:
    """Return a label of several words in title case, as the display's titles are written.

    Each word, and each part of a hyphenated word, gets its first letter raised, except the words of
    :data:`TITLE_MINOR` where they neither come first nor follow a colon.

    Parameters
    ----------
    s : object
        The label, such as a validation trial's name or a subset's.

    Returns
    -------
    title : str
        The label in title case.
    """
    out, first = [], True
    for w in str(s).split(" "):
        if w and (first or w.lower() not in TITLE_MINOR):
            w = "-".join(_title_word(part) for part in w.split("-"))
        out.append(w)
        if w:
            first = w.endswith(":")
    return " ".join(out)


def _is_random_phase(p: str) -> bool:
    return p in RANDOM_PHASES


def _phase_color(p: str) -> str:
    return PHASE_COLORS.get(p, "#333333")


# ----------------------------------------------------------------------------
# normalized history
# ----------------------------------------------------------------------------
@dataclass
class ParamInfo:
    name: str
    base: str
    lo: float
    hi: float
    kind: str
    partition: Optional[str]
    role: str
    grid: Optional[List[float]] = None
    choices: Optional[List[Any]] = None


@dataclass
class AnnulusData:
    """Everything the panels need for one annulus, independent of live/post-hoc."""

    run_name: str
    annulus: int
    nann: int
    inrad: float
    outrad: float
    pxscale: float
    fwhm: float
    params: List[ParamInfo]
    partitions: List[str]
    X: np.ndarray                       # (n, ndim)
    y: np.ndarray                       # (n,) nan = failed
    phases: List[str]
    k_used: List[Any]                   # scalar / dict / None per eval
    selected: List[List[str]]
    part_snr: List[Dict[str, Optional[float]]]
    sources: List[List[Tuple[float, float, float]]]
    per_source: List[List[Optional[float]]]
    raw_per_source: List[List[Optional[float]]]
    clean_per_source: List[Optional[List[Optional[float]]]]
    raw: np.ndarray
    wall: np.ndarray
    contrast: np.ndarray
    configs: List[Dict[str, Any]]
    n_init: int
    n_iter: int
    gamma: float
    metric_name: str
    search_mode: str
    winner: Optional[Dict[str, Any]] = None        # winner.json-like
    validation: Optional[List[Dict[str, Any]]] = None
    calibration: Optional[Dict[str, Any]] = None
    angle_convention: str = "pa"
    seed_default: bool = True
    partition_label: str = "night"      # what the partitions ARE, for the panel titles
    #: real companions the objective was told about, ``[(rho_arcsec, pa_deg), ...]``.  They
    #: are kept out of the noise rings and never scored, so the panel is the only place they
    #: appear -- circled on every image, with their measured S/N on the clean reductions.
    known: List[Tuple[float, float]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    # -- basics -------------------------------------------------------------
    @property
    def n(self) -> int:
        return int(self.X.shape[0])

    @property
    def ndim(self) -> int:
        return len(self.params)

    @property
    def valid(self) -> np.ndarray:
        return np.isfinite(self.y)

    @property
    def replicated(self) -> bool:
        """Has some reduction parameter a slot of its own per partition?  A partition's
        selection flag (role ``"selection"``) does not make the reduction parameters
        per-partition.  Counted, it had a run with global bin, filter, angsep, corr and k print
        each of them once per partition, and its corner cycle through the partitions' subsets
        of one landscape (MWC 758 ALES session, 2026-10-31 and 2026-11-02)."""
        r = self.__dict__.get("_replicated")
        if r is None:
            r = self.__dict__["_replicated"] = any(p.partition is not None and p.role == "reduction"
                                                   for p in self.params)
        return r

    @property
    def partitioned(self) -> bool:
        """Has any parameter a partition, a selection flag included (what ``replicated`` meant
        before 2026-11-02)?  The k panels show the k each partition used whenever it is."""
        r = self.__dict__.get("_partitioned")
        if r is None:
            r = self.__dict__["_partitioned"] = any(p.partition is not None for p in self.params)
        return r

    @property
    def multi(self) -> bool:
        return len(self.partitions) > 1

    def best(self) -> Tuple[int, float]:
        v = self.valid
        if not v.any():
            return -1, np.nan
        yy = np.where(v, self.y, -np.inf)
        i = int(np.argmax(yy))
        return i, float(yy[i])

    def running_best(self) -> np.ndarray:
        out = np.full(self.n, np.nan)
        b = np.nan
        for i, s in enumerate(self.y):
            if np.isfinite(s):
                b = s if not np.isfinite(b) else max(b, s)
            out[i] = b
        return out

    def top_mask(self) -> np.ndarray:
        """The TPE 'good' set: top ``gamma`` fraction of the valid scores."""
        m = np.zeros(self.n, bool)
        idx = np.flatnonzero(self.valid)
        if idx.size == 0:
            return m
        ng = max(int(round(self.gamma * idx.size)), 1)
        order = idx[np.argsort(-self.y[idx], kind="stable")]
        m[order[:ng]] = True
        return m

    def is_random(self) -> np.ndarray:
        return np.array([_is_random_phase(p) for p in self.phases], bool)

    # -- parameter structure ---------------------------------------------------
    @property
    def bases(self) -> List[str]:
        out = self.__dict__.get("_bases")
        if out is None:
            out = []
            for p in self.params:
                if p.role == "reduction" and p.base not in out:
                    out.append(p.base)
            self.__dict__["_bases"] = out
        return out

    def dims_of_base(self, base: str) -> List[int]:
        by = self.__dict__.get("_dims_of_base")
        if by is None:
            by = self.__dict__["_dims_of_base"] = {}
            for i, p in enumerate(self.params):
                if p.role == "reduction":
                    by.setdefault(p.base, []).append(i)
        return by.get(base, [])

    def dim_for(self, base: str, pid: Optional[str]) -> Optional[int]:
        """Dimension of ``base`` for partition ``pid`` (falls back to the global slot).

        Cached on first use.  The panels ask for this once per (evaluation, partition,
        base): on a six-night NEAR run past 7000 evaluations that is ~310,000 calls, and
        each one used to rescan the whole parameter list -- a full second of every render,
        growing with the run.  ``params`` never changes after construction, so the answer
        is built once.  The lookup order is preserved exactly: the first slot matching
        ``pid`` wins, otherwise the last global slot for that base.
        """
        cache = self.__dict__.get("_dim_cache")
        if cache is None:
            cache, glob = {}, {}
            for i, p in enumerate(self.params):
                if p.role != "reduction":
                    continue
                if p.partition is None:
                    glob[p.base] = i                    # last global slot wins, as before
                else:
                    cache.setdefault((p.base, p.partition), i)   # first match wins, as before
            self.__dict__["_dim_cache"] = cache
            self.__dict__["_dim_global"] = glob
        d = cache.get((base, pid))
        return self.__dict__["_dim_global"].get(base) if d is None else d

    def has_k(self) -> bool:
        return "k_klip" in self.bases or any(k is not None for k in self.k_used)

    def k_scalar(self, i: int) -> float:
        """Representative k of eval ``i`` (median over its selected partitions)."""
        if "k_klip" in self.bases:
            vals = []
            for pid in (self.selected[i] if self.replicated else [None]):
                d = self.dim_for("k_klip", pid)
                if d is not None:
                    vals.append(self.X[i, d])
            if vals:
                return float(np.median(vals))
        k = self.k_used[i]
        if isinstance(k, dict):
            v = [float(x) for x in k.values() if x is not None]
            return float(np.median(v)) if v else np.nan
        return np.nan if k is None else float(k)

    def k_partition(self, i: int, pid: str) -> float:
        d = self.dim_for("k_klip", pid) if "k_klip" in self.bases else None
        if d is not None and self.params[d].partition == pid:
            return float(self.X[i, d])
        k = self.k_used[i]
        if isinstance(k, dict):
            v = k.get(str(pid))
            return np.nan if v is None else float(v)
        if d is not None:
            return float(self.X[i, d])
        return np.nan if k is None else float(k)

    def k_hi(self) -> float:
        ks = [self.k_scalar(i) for i in range(self.n)]
        ks = [k for k in ks if np.isfinite(k)]
        d = self.dims_of_base("k_klip")
        if d:
            return float(self.params[d[0]].hi)
        return float(max(ks)) if ks else 30.0

    def inclusion(self) -> np.ndarray:
        """(n, npart) boolean inclusion matrix.

        The selection is turned into a set once per evaluation rather than a fresh list
        per cell: the inner comprehension was rebuilt ``n x npartitions`` times per render.
        """
        cols = [str(pid) for pid in self.partitions]
        m = np.zeros((self.n, len(cols)), bool)
        for i, sel in enumerate(self.selected):
            chosen = {str(s) for s in sel}
            for j, pid in enumerate(cols):
                m[i, j] = pid in chosen
        return m

    def part_snr_matrix(self) -> np.ndarray:
        out = np.full((self.n, len(self.partitions)), np.nan)
        for i, d in enumerate(self.part_snr):
            for j, pid in enumerate(self.partitions):
                v = (d or {}).get(str(pid))
                out[i, j] = np.nan if v is None else float(v)
        return out

    # -- corner matrices --------------------------------------------------------
    def corner(self, partition: Optional[str] = None) -> Dict[str, Any]:
        """Rows for a corner plot.

        ``partition=None`` -> per-base view: one row per (eval, selected partition) with
        the partition's slot values (global dims repeated); ``partition=pid`` -> that
        partition's block (evals in which it was included).  A ``k_klip*`` column is
        appended when k is not a searched base but was recorded.
        """
        bases = [b for b in self.bases]
        names, lo, hi, kinds = [], [], [], []
        for b in bases:
            p = self.params[self.dims_of_base(b)[0]]
            names.append(b)
            lo.append(p.lo)
            hi.append(p.hi)
            kinds.append(p.kind)
        add_k = ("k_klip" not in bases) and any(k is not None for k in self.k_used)
        if add_k:
            names.append("k_klip*")
            lo.append(1.0)
            hi.append(self.k_hi())
            kinds.append("int")
        rows, ys, ev, pids = [], [], [], []
        for i in range(self.n):
            if not np.isfinite(self.y[i]):
                continue
            if partition is None:
                parts = [str(s) for s in self.selected[i]] if self.replicated else [None]
            else:
                if str(partition) not in [str(s) for s in self.selected[i]]:
                    continue
                parts = [str(partition)]
            for pid in parts:
                row = []
                for b in bases:
                    d = self.dim_for(b, pid)
                    row.append(np.nan if d is None else self.X[i, d])
                if add_k:
                    row.append(self.k_partition(i, pid) if pid is not None else self.k_scalar(i))
                rows.append(row)
                ys.append(self.y[i])
                ev.append(i)
                pids.append(pid)
        Xc = np.array(rows, float).reshape(len(rows), len(names))
        return {"names": names, "lo": np.array(lo, float), "hi": np.array(hi, float), "kinds": kinds,
                "X": Xc, "y": np.array(ys, float), "eval": np.array(ev, int), "pid": pids}

    def eval_point(self, i: int, cs: Dict[str, Any], pid: Optional[str] = None) -> Optional[np.ndarray]:
        """Corner coordinates of eval ``i`` (first matching row)."""
        if i < 0 or i >= self.n:
            return None
        for r, (e, p) in enumerate(zip(cs["eval"], cs["pid"])):
            if e == i and (pid is None or p == pid):
                return cs["X"][r]
        return None

    # -- text ------------------------------------------------------------------
    def config_lines(self, i: int, label: str, max_width: int = TEXT_WIDTH) -> List[str]:
        """Compact configuration summary of eval ``i``: representative per-base values
        and, for replicated spaces, a per-partition table with abbreviated headers
        (:data:`COL_ABBREV`).  Tables wider than ``max_width`` characters are wrapped
        into several column blocks (the partition column repeated)."""
        if i < 0 or i >= self.n:
            return [f"{label}: --"]
        cfg = self.configs[i] or {}
        params = cfg.get("params", {})
        per = cfg.get("per_partition", {})
        sel = [str(s) for s in cfg.get("selected", self.selected[i])]
        rep_bases = [b for b in self.bases if any(p.partition is not None for p in self.params if p.base == b)]
        glob = [b for b in self.bases if b not in rep_bases]
        lines = [label]
        if glob:
            lines.append("  " + "  ".join(f"{ab}={_fmtval(params.get(b), 4)}"
                                          for b, ab in zip(glob, _abbrev_unique(glob))))
        if rep_bases and per:
            cols = rep_bases + ([] if "k_klip" in rep_bases or not isinstance(self.k_used[i], dict) else ["k"])
            w = max(4, max(len(str(p)) for p in self.partitions)) if self.partitions else 4
            # cell text per (partition, column), then column widths from the content
            table: Dict[str, List[str]] = {}
            for pid in self.partitions:
                d = per.get(str(pid), {})
                row = []
                for c in cols:
                    if c == "k":
                        row.append(_fmtval(self.k_used[i].get(str(pid)), 4))
                    else:
                        row.append(_fmtval(d.get(c, params.get(c)), 4))
                table[str(pid)] = row
            heads = _abbrev_unique(cols)
            widths = [max(len(h), max((len(table[str(p)][k]) for p in self.partitions), default=1))
                      for k, h in enumerate(heads)]
            # wrap the columns into blocks that fit max_width: "  part " + cols + "  in"
            blocks: List[List[int]] = [[]]
            used = 2 + w + 4
            for k, cw in enumerate(widths):
                if blocks[-1] and used + cw + 1 > max_width:
                    blocks.append([])
                    used = 2 + w + 4
                blocks[-1].append(k)
                used += cw + 1
            for bk, blk in enumerate(blocks):
                lines.append("  " + "part".ljust(w) + " " + " ".join(heads[k].rjust(widths[k]) for k in blk)
                             + ("  in" if bk == 0 else ""))
                for pid in self.partitions:
                    row = table[str(pid)]
                    lines.append("  " + str(pid).ljust(w) + " " + " ".join(row[k].rjust(widths[k]) for k in blk)
                                 + (("   *" if str(pid) in sel else "   -") if bk == 0 else ""))
        elif not glob:
            items = list(params.items())[:8]
            lines.append("  " + "  ".join(f"{ab}={_fmtval(v, 4)}"
                                          for (k, v), ab in zip(items, _abbrev_unique([k for k, _ in items]))))
        return lines


def _fmtval(v, sig: int = 6) -> str:
    """Compact value text (``sig`` significant digits for non-integral floats)."""
    if v is None:
        return "--"
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "--"
        return f"{v:.{sig}g}" if abs(v - round(v)) > 1e-9 else str(int(round(v)))
    return str(v)


# ----------------------------------------------------------------------------
# builders
# ----------------------------------------------------------------------------
def _params_from_space(space: Dict[str, Any]) -> List[ParamInfo]:
    out = []
    for p in space.get("params", []):
        out.append(ParamInfo(name=p["name"], base=p.get("base") or p["name"], lo=float(p["lo"]), hi=float(p["hi"]),
                             kind=p.get("kind", "float"),
                             partition=None if p.get("partition") is None else str(p["partition"]),
                             role=p.get("role", "reduction"), grid=p.get("grid"), choices=p.get("choices")))
    return out


def _per_annulus(val, ia: int) -> int:
    if isinstance(val, (list, tuple)):
        return int(val[min(ia, len(val) - 1)])
    return int(val)


def _cfg_zones(cfg: Dict[str, Any]) -> Optional[List[Tuple[float, float]]]:
    """A saved run's zones by center when it has annuli beside its edges (``ann_extra``, as
    :attr:`klip_tpe.runner.RunConfig.zones` orders them), else None."""
    extra = (cfg or {}).get("ann_extra") or []
    if not extra:
        return None
    e = [float(v) for v in (cfg.get("ann_edges") or [])]
    zs = [(e[i], e[i + 1]) for i in range(len(e) - 1)] + [(float(z[0]), float(z[1])) for z in extra]
    return sorted(zs, key=lambda z: (0.5 * (z[0] + z[1]), z[0]))


def annulus_from_records(records: Sequence[Dict[str, Any]], space: Dict[str, Any], cfg: Dict[str, Any],
                         ia: int, pxscale: float, fwhm: float, metric_name: str = "metric",
                         run_name: str = "", winner: Optional[Dict[str, Any]] = None,
                         validation: Optional[List[Dict[str, Any]]] = None,
                         calibration: Optional[Dict[str, Any]] = None,
                         angle_convention: str = "pa",
                         partition_label: str = "night",
                         known: Sequence[Tuple[float, float]] = (),
                         pixel_mask: Optional[np.ndarray] = None,
                         rules: Optional[Dict[str, Any]] = None) -> AnnulusData:
    """Normalize ``results.jsonl``-style records (one annulus, one restart segment).
    ``pixel_mask``: the run's, which the S/N maps leave out of their noise
    (``extra['pixel_mask']``).  ``rules``: the run's noise-ring rules
    (:func:`~klip_tpe.metrics.ring_rules`, ``extra['rules']``), which the known companions'
    S/N and the verify pages measure with."""
    params = _params_from_space(space)
    ndim = len(params)
    recs = list(records)
    n = len(recs)
    X = np.array([r.get("x", []) for r in recs], float).reshape(n, ndim) if n else np.zeros((0, ndim))
    y = np.array([np.nan if r.get("score") is None else float(r["score"]) for r in recs], float)
    raw = np.array([np.nan if r.get("raw_score") is None else float(r["raw_score"]) for r in recs], float)
    parts = [str(p) for p in space.get("partitions", [])]
    if not parts:
        seen: List[str] = []
        for r in recs:
            for s in (r.get("meta", {}).get("selected") or r.get("config", {}).get("selected") or []):
                if str(s) not in seen:
                    seen.append(str(s))
        parts = seen
    for r in recs:                                   # EvalRecord.meta carries the reducer's convention
        ac = (r.get("meta") or {}).get("angle_convention")
        if ac:
            angle_convention = str(ac)
            break
    edges = cfg.get("ann_edges", [])
    inrad = float(edges[ia]) if len(edges) > ia + 1 else 0.0
    outrad = float(edges[ia + 1]) if len(edges) > ia + 1 else (float(edges[0]) if edges else 0.0)
    nann = max(len(edges) - 1, 1)
    zs = _cfg_zones(cfg)
    if zs:                                    # overlapping annuli (RunConfig.ann_extra), numbered by center
        inrad, outrad = zs[min(ia, len(zs) - 1)]
        nann = len(zs)
    return AnnulusData(
        run_name=run_name, annulus=ia, nann=nann, inrad=inrad, outrad=outrad, pxscale=float(pxscale),
        fwhm=float(fwhm), params=params, partitions=parts, X=X, y=y,
        phases=[str(r.get("phase", "?")) for r in recs],
        k_used=[r.get("k_used") for r in recs],
        selected=[[str(s) for s in (r.get("meta", {}).get("selected") or r.get("config", {}).get("selected") or parts)]
                  for r in recs],
        part_snr=[dict(r.get("partition_snr") or {}) for r in recs],
        sources=[[tuple(s) for s in (r.get("sources") or [])] for r in recs],
        per_source=[list(r.get("per_source") or []) for r in recs],
        raw_per_source=[list(r.get("raw_per_source") or []) for r in recs],
        clean_per_source=[r.get("clean_per_source") for r in recs],
        raw=raw, wall=np.array([float(r.get("wall_s", 0.0) or 0.0) for r in recs]),
        contrast=np.array([float(r.get("contrast", np.nan) or np.nan) for r in recs]),
        configs=[dict(r.get("config") or {}) for r in recs],
        n_init=_per_annulus(cfg.get("n_init", 0), ia), n_iter=_per_annulus(cfg.get("n_iter", n), ia),
        gamma=float(cfg.get("gamma", 0.25)), metric_name=metric_name, search_mode=str(cfg.get("search_mode", "?")),
        winner=winner, validation=validation, calibration=calibration, angle_convention=angle_convention,
        seed_default=bool(cfg.get("seed_default", True)), partition_label=str(partition_label or "night"),
        known=[(float(k[0]), float(k[1])) for k in (known or ()) if k is not None and len(k) >= 2],
        # Per-eval remeasurement record under RunConfig.n_remeasure > 1: the panel has to say
        # that its score is a mean of n and how far the draws sat apart, or the number beside
        # a single displayed image reads as that image's measurement.
        extra={"draws": [{k: (r.get("meta") or {}).get(k)
                          for k in ("draw_scores", "draw_raw_scores", "draw_n", "draw_sd", "draw_spread",
                                    "draw_failed", "score_unfloored")}
                         for r in recs],
               # dispatch until the last reduction was back (EvalRecord.reduce_s, NaN in older runs)
               "reduce": np.array([np.nan if r.get("reduce_s") is None else float(r["reduce_s"]) for r in recs]),
               "pixel_mask": None if pixel_mask is None else np.asarray(pixel_mask, bool),
               "rules": rules})


def annulus_from_run(run_dir: str, ia: int, run: Optional[Dict[str, Any]] = None,
                     upto: Optional[int] = None) -> AnnulusData:
    """Post-hoc :class:`AnnulusData` of annulus ``ia`` from a run directory (last
    restart segment; ``upto`` truncates to the first ``upto`` evaluations)."""
    run = run or load_run(run_dir)
    recs = _annulus_records(run, ia)
    if upto is not None:
        recs = recs[:upto]
    setup = run.get("setup") or run.get("checkpoint") or {}
    px = float(setup.get("pxscale", 1.0))
    fw = float(setup.get("fwhm_px", 4.0))
    calib = None
    cpath = os.path.join(run_dir, f"annulus{ia + 1:02d}", "calibration.json")
    if os.path.exists(cpath):
        with open(cpath) as f:
            calib = json.load(f)
    ac = str(setup.get("angle_convention") or (setup.get("reducer") or {}).get("angle_convention") or "pa")
    # a run that keeps the measures of before 2026-11-01 drew its maps without the mask
    pm = None if _run_verify_idl(setup) else _run_pixel_mask(run_dir)
    return annulus_from_records(recs, _space(run), _config(run), ia, px, fw, _metric_name(run),
                                os.path.basename(os.path.abspath(run_dir)), run["winners"].get(ia),
                                run["validation"].get(ia), calib, ac,
                                str(setup.get("partition_label") or "night"),
                                ((setup.get("sampler") or {}).get("known")
                                 or ((setup.get("objective") or {}).get("metric") or {}).get("known")
                                 or ()),
                                pm, _run_rules(setup, pm))


def _run_pixel_mask(run_dir: str) -> Optional[np.ndarray]:
    """The pixel mask a run left out of its noise: ``pixel_mask.fits`` (written since
    2026-11-01) or the ALES script's ``disk_mask.fits``, else None."""
    for name in ("pixel_mask.fits", "disk_mask.fits"):
        path = os.path.join(run_dir, name)
        if os.path.exists(path):
            try:
                from astropy.io import fits
                return np.asarray(fits.getdata(path)).astype(bool)
            except Exception:                     # noqa: BLE001 - the maps do without it
                return None
    return None


def _run_verify_idl(setup: Dict[str, Any]) -> bool:
    """Does the run keep the measures of before 2026-11-01 (``RunConfig.verify_snr``, ``"idl"``
    for a run saved before then)?"""
    cfg = setup.get("config") or {}
    if not isinstance(cfg, dict) or not cfg:
        return False
    return str(cfg.get("verify_snr", "idl") or "idl").lower() == "idl"


def _run_rules(setup: Dict[str, Any], pixel_mask: Optional[np.ndarray] = None) -> Optional[Dict[str, Any]]:
    """The noise-ring rules a run measured with (:func:`~klip_tpe.metrics.ring_rules`), from the
    metric its setup saved, with its pixel mask.  None for a metric without rings.  A measured
    matched-filter kernel is not saved, so the Gaussian of the metric's FWHM stands in for it.
    A run that keeps the measures of before 2026-11-01 gets
    :data:`~klip_tpe.metrics.VERIFY_IDL`."""
    from .metrics import RING_RULE_KEYS, VERIFY_IDL, gaussian_kernel
    if _run_verify_idl(setup):
        return dict(VERIFY_IDL)
    m = (setup.get("objective") or {}).get("metric") or {}
    if not isinstance(m, dict) or "excl_fwhm" not in m:
        return None
    # a saved None is a rule too: declip_nsig None keeps the spikes
    out: Dict[str, Any] = {k: m[k] for k in RING_RULE_KEYS if k in m and k not in ("pixel_mask", "coverage_mask")
                           and (m[k] is not None or k == "declip_nsig")}
    if m.get("mf_fwhm"):
        fw = float(m["mf_fwhm"])
        out["kernel_at"] = lambda rho, fw=fw: gaussian_kernel(fw)
    if m.get("flatten"):
        out["flatten"] = True
    if pixel_mask is not None:
        out["pixel_mask"] = np.asarray(pixel_mask, bool)
    return out


def _runner_pixel_mask(runner) -> Optional[np.ndarray]:
    """The pixel mask the runner's products leave out (``Runner._pixel_mask``), else the metric's."""
    f = getattr(runner, "_pixel_mask", None)
    try:
        return f() if callable(f) else getattr(getattr(runner.objective, "metric", None), "pixel_mask", None)
    except Exception:                             # noqa: BLE001 - the panels do without it
        return None


def _runner_rules(runner) -> Optional[Dict[str, Any]]:
    """The runner's noise-ring rules (``Runner._ring_rules``), None when it has none."""
    f = getattr(runner, "_ring_rules", None)
    try:
        return f() if callable(f) else None
    except Exception:                             # noqa: BLE001 - the panels do without them
        return None


def _record_dict(rec) -> Dict[str, Any]:
    return json.loads(rec.to_json())


def _runner_known(runner) -> List[Tuple[float, float]]:
    """Real companions this run was told about, from whichever component carries them.

    The objective's metric keeps them out of its noise rings and the sampler keeps
    injections away from them; either is authoritative, so take the first that has any.
    """
    for obj in (getattr(runner, "objective", None), getattr(runner, "sampler", None)):
        for holder in (getattr(obj, "metric", None), obj):
            k = getattr(holder, "known", None)
            if k:
                try:
                    return [(float(a), float(b)) for a, b in k]
                except Exception:
                    continue
    return []


def runner_recipe(runner) -> Dict[str, Any]:
    """Return what :func:`annulus_from_records` takes from a runner, besides the records.

    Parameters
    ----------
    runner : Runner
        The runner.

    Returns
    -------
    recipe : dict
        The keywords of :func:`annulus_from_records` but ``records``, for the runner's annulus.
    """
    ia = runner.ia
    try:
        d = runner.objective.describe()
        mname = d["metric"]["name"] + (" (clean-subtracted)" if d.get("clean_subtract") else "")
    except Exception:
        mname = "metric"
    winner = None
    if len(runner.results) > ia and runner.results[ia] is not None:
        winner = runner.results[ia].to_dict()
    return {"space": runner.space.to_dict(), "cfg": runner.cfg.to_dict(), "ia": ia, "pxscale": runner.pxscale,
            "fwhm": runner.fwhm, "metric_name": mname, "run_name": os.path.basename(os.path.abspath(runner.run_dir)),
            "winner": winner, "validation": None if winner is None else winner.get("validation_table"),
            "calibration": getattr(runner, "_display_calib", None),
            "angle_convention": getattr(runner.reducer, "angle_convention",
                                        getattr(runner.objective.metric, "angle_convention", "pa")),
            "partition_label": getattr(runner.reducer, "partition_label", "night"),
            "known": _runner_known(runner), "pixel_mask": _runner_pixel_mask(runner), "rules": _runner_rules(runner)}


def annulus_from_runner(runner, records: Sequence[Dict[str, Any]]) -> AnnulusData:
    """Return the live data of a runner's annulus.

    Parameters
    ----------
    runner : Runner
        The runner.
    records : sequence of dict
        The annulus' record dicts so far.

    Returns
    -------
    ad : AnnulusData
        The data (:func:`annulus_from_records` with :func:`runner_recipe`).
    """
    return annulus_from_records(records, **runner_recipe(runner))


# ----------------------------------------------------------------------------
# image helpers
# ----------------------------------------------------------------------------
def _robust_sigma(img: np.ndarray) -> float:
    v = img[np.isfinite(img)]
    if v.size < 10:
        return 1.0
    med = np.median(v)
    s = 1.4826 * np.median(np.abs(v - med))
    if not np.isfinite(s) or s <= 0:
        s = float(np.std(v)) or 1.0
    return float(s)


def _per_tile_sigma(img: Optional[np.ndarray], edges: Optional[Sequence[float]]) -> Optional[np.ndarray]:
    """Return a stitched image in units of each tile's own robust sigma, for the stitched cells.

    A stitch puts together annuli whose noise differs severalfold, so one sigma for the whole image
    shows the noisier tiles' speckles as detections.  On NEAR2 (2026-11-15) the inner tiles were 2.5
    times noisier than the outer, and a speckle read 4.6 sigma on the stretch and 1.7 on the S/N map.
    Each tile here is divided by its own sigma, as an annulus' cell is by its image's.

    Parameters
    ----------
    img : ndarray, shape (ny, nx) or None
        The stitched image.
    edges : sequence of float or None
        Radii of the tiles' edges, in pixels, from the innermost tile's inner edge to the outermost's
        outer edge (a stitch's ``EDGES`` header).  Pixels inside the first edge go with the first tile,
        and pixels past the last edge with the last.

    Returns
    -------
    scaled : ndarray, shape (ny, nx) or None
        The image over each tile's sigma, the image itself without two edges, None without an image.
    """
    if img is None or edges is None or len(edges) < 2 or np.ndim(img) != 2:
        return img
    im = np.asarray(img, float)
    e = np.asarray(sorted(float(v) for v in edges), float)
    cx, cy = star_center(im.shape)
    yy, xx = np.indices(im.shape)
    rr = np.hypot(xx - cx, yy - cy)
    tile = np.clip(np.searchsorted(e, rr, side="right") - 1, 0, len(e) - 2)
    whole = _robust_sigma(im)
    out = np.full(im.shape, np.nan)
    for k in range(len(e) - 1):
        m = tile == k
        v = im[m]
        s = _robust_sigma(v) if np.isfinite(v).sum() >= 10 else whole
        out[m] = v / s
    return out


#: how the stitched image cells are scaled: "radial", the noise put on one power law in radius
#: (:func:`_radial_gain`, the default since 2026-11-23), "tile", each tile over its own robust sigma
#: (:func:`_per_tile_sigma`), or "one", one stretch for the whole stitch
STITCH_SCALES = ("radial", "tile", "one")
#: the scaling the stitched cells take when a frame names none: ``KLIP_TPE_STITCH_SCALE``, "radial"
#: without it, set for a run by ``LiveDisplay(stitch_scale=)`` and ``render_steps(stitch_scale=)``
STITCH_SCALE = (os.environ.get("KLIP_TPE_STITCH_SCALE", "").strip().lower() or "radial")
if STITCH_SCALE not in STITCH_SCALES:
    STITCH_SCALE = "radial"


def check_stitch_scale(scale: Optional[str]) -> Optional[str]:
    """Return a stitched cells' scaling in lower case, after checking it.

    Parameters
    ----------
    scale : str or None
        One of :data:`STITCH_SCALES`, or None.

    Returns
    -------
    scale : str or None
        The scaling, None for None.

    Raises
    ------
    ValueError
        If ``scale`` is not one of :data:`STITCH_SCALES`.
    """
    if scale is None:
        return None
    v = str(scale).strip().lower()
    if v not in STITCH_SCALES:
        raise ValueError(f"stitch_scale {scale!r}: one of {', '.join(STITCH_SCALES)}")
    return v


def _radial_gain(img: np.ndarray, edges: Sequence[float], fwhm: float, known_xy: Sequence[Tuple[float, float]] = (),
                 ring: float = 2.0, smooth: int = 5) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Return the gain that puts a stitch's noise on one power law in radius, for the stitched cells.

    The stitch's robust scatter is measured in rings ``ring`` px wide, the known companions left out
    within 1.5 FWHM.  Within each tile the ring scatters are smoothed by a running median of ``smooth``
    rings that never crosses the tile's edges, so the jumps between tiles stay sharp.  One power law
    in radius is fitted to all the smoothed scatters in log-log, and the gain at a pixel is the power
    law at its radius over the smoothed scatter there, interpolated within the pixel's own tile.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        The stitch, with the star at ``((nx-1)/2, (ny-1)/2)``.
    edges : sequence of float
        Radii of the tiles' edges, in pixels (the stitch's ``EDGES`` header).  Pixels inside the first
        edge go with the first tile, and pixels past the last edge with the last.
    fwhm : float
        FWHM of the PSF, in pixels, for the companions' keep-outs.
    known_xy : sequence of tuple of 2 floats, default ()
        The known companions' ``(x, y)`` pixels.
    ring : float, default 2.0
        Width of the rings, in pixels.
    smooth : int, default 5
        Length of the running median over each tile's rings, in rings.

    Returns
    -------
    gain : ndarray, shape (ny, nx), or None
        The gain, NaN where the stitch is.  None when fewer than two rings hold a scatter.
    profile : dict
        ``r`` (the rings' middles, in pixels), ``scatter`` (their smoothed scatter, in the image's units),
        ``tile`` (each ring's tile), and ``amp`` and ``index`` of the power law,
        ``scatter = amp * r ** index``.

    Notes
    -----
    It follows a user's note of 2026-11-22.  Each tile over its own sigma leaves the noise falling
    within each tile and rising again past each edge, a sawtooth, and one stretch for the whole stitch
    shows each annulus' own level.  On that stitch the displayed noise just outside each inner edge over
    just inside it went from 0.91 to 1.40 with the tiles' sigmas, and from 0.52 to 1.76 with one stretch,
    to 0.93 to 0.98 with this gain, where the power law gives 0.90 to 0.96.
    """
    from scipy.ndimage import median_filter
    im = np.asarray(img, float)
    e = np.asarray(sorted(float(v) for v in edges), float)
    cx, cy = star_center(im.shape)
    yy, xx = np.indices(im.shape)
    rr = np.hypot(xx - cx, yy - cy)
    keep = np.isfinite(im)
    for kx, ky in known_xy:
        keep &= np.hypot(xx - float(kx), yy - float(ky)) > 1.5 * float(fwhm)
    rs, ss, ts = [], [], []
    for t, (a, b) in enumerate(zip(e[:-1], e[1:])):
        r0 = np.arange(a, b, float(ring))
        if r0.size == 0:
            continue
        sc = np.array([_robust_sigma(im[keep & (rr >= r) & (rr < min(r + ring, b))])
                       if (keep & (rr >= r) & (rr < min(r + ring, b))).sum() >= 10 else np.nan for r in r0])
        ok = np.isfinite(sc)
        if not ok.any():
            continue
        sc = np.interp(np.arange(sc.size), np.flatnonzero(ok), sc[ok])     # a ring too small takes its neighbors'
        rs.append(np.minimum(r0 + ring / 2.0, b))
        ss.append(median_filter(sc, size=int(smooth), mode="nearest"))
        ts.append(np.full(r0.size, t))
    if not rs:
        return None, {}
    r, sc, tl = np.concatenate(rs), np.concatenate(ss), np.concatenate(ts)
    good = np.isfinite(sc) & (sc > 0)
    if good.sum() < 2:
        return None, {}
    index, lamp = np.polyfit(np.log(r[good]), np.log(sc[good]), 1)
    tile = np.clip(np.searchsorted(e, rr, side="right") - 1, 0, len(e) - 2)
    gain = np.full(im.shape, np.nan)
    for t in range(len(e) - 1):
        m = (tile == t) & np.isfinite(im)
        sel = (tl == t) & good
        if not m.any() or not sel.any():
            continue
        gain[m] = np.exp(lamp + index * np.log(np.maximum(rr[m], 1.0))) / np.interp(rr[m], r[sel], sc[sel])
    return gain, {"r": r, "scatter": sc, "tile": tl, "amp": float(np.exp(lamp)), "index": float(index)}


def _stitch_cells(clean: Optional[np.ndarray], inj: Optional[np.ndarray], edges: Optional[Sequence[float]],
                  scale: Optional[str], ad: "AnnulusData"):
    """Return the stitched image cells' two images, their stretch and the colorbar's label.

    Parameters
    ----------
    clean : ndarray or None
        The stitch.
    inj : ndarray or None
        The injected stitch.
    edges : sequence of float or None
        Radii of the stitch's tile edges, in pixels.  None draws both images on one stretch, as for
        annulus 1's best images.
    scale : {"radial", "tile", "one"} or None
        How the cells are scaled (:data:`STITCH_SCALES`).  None takes :data:`STITCH_SCALE`.
    ad : AnnulusData
        The annulus' data, for the FWHM, the plate scale and the known companions.

    Returns
    -------
    clean : ndarray or None
        The stitch as drawn.
    inj : ndarray or None
        The injected stitch as drawn.
    kw : dict
        ``{"vrange": (-1.0, 5.0)}`` when the images come in units of sigma, else empty.
    label : str
        The colorbar's label.

    Raises
    ------
    ValueError
        If ``scale`` is not one of :data:`STITCH_SCALES`.
    """
    scale = check_stitch_scale(scale) or STITCH_SCALE
    one = (clean, inj, {}, "KLIP Image Stretch (sigma)")
    if not edges or len(edges) < 2 or scale == "one":
        return one
    if scale == "tile":
        return (_per_tile_sigma(clean, edges), _per_tile_sigma(inj, edges), {"vrange": (-1.0, 5.0)},
                "KLIP Image Stretch (Each Annulus' sigma)")
    if clean is None or np.ndim(clean) != 2:
        return one
    kxy: List[Tuple[float, float]] = []
    if getattr(ad, "known", None):
        cx, cy = star_center(np.shape(clean))
        kx, ky = source_xy([float(k[0]) for k in ad.known], [float(k[1]) for k in ad.known], ad.pxscale, cx, cy,
                           ad.angle_convention)
        kxy = list(zip(np.atleast_1d(kx).tolist(), np.atleast_1d(ky).tolist()))
    gain, _ = _radial_gain(clean, edges, float(ad.fwhm), kxy)
    if gain is None:
        return (_per_tile_sigma(clean, edges), _per_tile_sigma(inj, edges), {"vrange": (-1.0, 5.0)},
                "KLIP Image Stretch (Each Annulus' sigma)")
    prod = np.asarray(clean, float) * gain
    s = _robust_sigma(prod)
    out_inj = None if inj is None or np.shape(inj) != np.shape(clean) else np.asarray(inj, float) * gain / s
    return prod / s, out_inj, {"vrange": (-1.0, 5.0)}, "KLIP Image Stretch (sigma, the Stitch Radially Scaled)"


def _header_edges(path: str) -> Optional[List[float]]:
    """Return the tiles' edges a stitch's FITS header lists (``EDGES``), in pixels.

    Parameters
    ----------
    path : str
        The stitch's FITS file.

    Returns
    -------
    edges : list of float or None
        The edges, None when the file or the card is missing or unreadable.
    """
    try:
        from astropy.io import fits
        txt = str(fits.getheader(path).get("EDGES", "") or "")
        edges = [float(v) for v in txt.split(",") if v.strip()]
    except Exception:
        return None
    return edges if len(edges) >= 2 else None


def _crop_extent(img: np.ndarray, pxscale: float, rmax_px: float) -> Tuple[np.ndarray, List[float]]:
    ny, nx = img.shape
    cx, cy = star_center(img.shape)
    r = int(min(math.ceil(rmax_px), math.floor(min(cx, cy))))
    x0, x1 = int(round(cx - r)), int(round(cx + r))
    y0, y1 = int(round(cy - r)), int(round(cy + r))
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, nx - 1), min(y1, ny - 1)
    sub = img[y0:y1 + 1, x0:x1 + 1]
    ext = [(x0 - 0.5 - cx) * pxscale, (x1 + 0.5 - cx) * pxscale, (y0 - 0.5 - cy) * pxscale, (y1 + 0.5 - cy) * pxscale]
    return sub, ext


def _src_arcsec(sources, angle_convention="pa") -> Tuple[np.ndarray, np.ndarray]:
    if not sources:
        return np.zeros(0), np.zeros(0)
    rho = np.array([s[0] for s in sources], float)
    th = np.array([s[1] for s in sources], float)
    x, y = source_xy(rho, th, 1.0, 0.0, 0.0, angle_convention)
    return x, y


#: measured S/N of the known companions, cached per image so the several cells of one panel
#: pay for it once.  Each entry keeps a reference to the array it was measured on, which is
#: what makes ``id(img)`` a sound key: an array that is still referenced cannot be freed, so
#: its address cannot be handed to a different array while the entry is live.  Without that
#: reference the cache silently answered for a *previous* image that had been collected and
#: whose address had been reused -- a wrong S/N printed on a panel (never a score, since the
#: objective does not read this).  Small, because one panel needs only the last few.
_KNOWN_SNR_CACHE: "Dict[Any, Tuple[Any, Any]]" = {}
_KNOWN_SNR_CACHE_MAX = 8


def known_snr(ad: AnnulusData, img) -> Optional[List[float]]:
    """S/N of each known companion in ``img``, or None when there is nothing to measure.

    The objective never scores these -- that is what makes them an honest check -- so this
    is the only place the number is produced.  Measured on a clean (un-injected) reduction,
    with the other known sources excluded from the noise ring exactly as the metric does, and
    with the run's ring rules (``extra['rules']``: its matched filter, despike, band and pixel
    mask) when the panel has them.
    """
    known = getattr(ad, "known", None)
    if not known or img is None or np.ndim(img) != 2:
        return None
    ex = ad.extra if isinstance(ad.extra, dict) else {}
    try:
        from .metrics import RING_RULE_KEYS, MawetPeakSNR, _digest
        r = ex.get("rules") or {}
        pm = r.get("pixel_mask", ex.get("pixel_mask"))
        pm = pm if (pm is not None and np.shape(pm) == np.shape(img)) else None
        kw = {k: v for k, v in r.items() if k in RING_RULE_KEYS and k not in ("pixel_mask", "coverage_mask")}
        # the metric's kernel, which it takes at the companions' median separation
        ka = r.get("kernel_at")
        kmed = ka(float(np.nanmedian([float(k[0]) for k in known]))) if callable(ka) else None
        kmed = None if kmed is None else np.asarray(kmed, float)
        # the rules enter the key by value, never by reference: a rule set holds the metric, and
        # through its kernel the reducer and its frames, which the cache must not keep alive
        sig = (tuple(sorted((k, repr(v)) for k, v in kw.items())), bool(r.get("flatten", False)),
               None if pm is None else _digest(np.asarray(pm, bool)),
               None if kmed is None else _digest(kmed))
    except Exception:
        return None
    key = (id(img), float(ad.fwhm), float(ad.pxscale), tuple(map(tuple, known)), sig)
    hit = _KNOWN_SNR_CACHE.get(key)
    if hit is not None and hit[0] is img:
        return hit[1]
    try:
        m = MawetPeakSNR(pxscale=ad.pxscale, fwhm=ad.fwhm, known=list(known), pixel_mask=pm,
                         kernel_fn=None if kmed is None else (lambda rho, k=kmed: k),
                         flatten=bool(r.get("flatten", False)), **kw)
        out = [float(v) for v in m.per_source(np.asarray(img, float), None,
                                              [float(k[0]) for k in known],
                                              [float(k[1]) for k in known])]
    except Exception:
        return None
    if len(_KNOWN_SNR_CACHE) >= _KNOWN_SNR_CACHE_MAX:
        _KNOWN_SNR_CACHE.clear()                   # also releases the arrays it was holding
    _KNOWN_SNR_CACHE[key] = (img, out)             # the reference is load-bearing: see above
    return out


def draw_image(ax, img: Optional[np.ndarray], ad: AnnulusData, title: str, cmap: str = "inferno",
               sources=None, labels=None, snr: bool = False, note: Optional[str] = None,
               flatten: bool = False, vrange: Optional[Tuple[float, float]] = None, edges: bool = False,
               scale: str = "linear", known_labels=None):
    """One image cell: robust ``-1..5 sigma`` stretch of the image (or a fixed
    ``-3..8`` stretch for S/N maps), arcsec axes centered on the star, injected
    sources circled (0.9 FWHM) and labeled with their per-source metric value.

    ``flatten=False`` by default, matching the metrics: the panel shows the image the
    run actually scored.  The robust stretch is measured on whatever it is handed, so
    an unflattened panel is dominated by the stellar halo at small separations -- that
    is the honest picture, not a display fault.  Pass ``flatten=True`` for the old
    :func:`radprof` stretch."""
    ax.set_title(title)
    ax.grid(False)
    if img is None or np.ndim(img) != 2 or img.shape[0] < 4 or not np.isfinite(img).any():
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.5, 0.5, note or "collecting...", ha="center", va="center", transform=ax.transAxes,
                fontsize=8, color="#666666")
        return
    im = radprof(img) if (flatten and not snr) else np.asarray(img, float)
    rmax = ad.outrad + 1.5 * ad.fwhm if ad.outrad > 0 else min(img.shape) / 2
    sub, ext = _crop_extent(im, ad.pxscale, rmax)
    if snr:
        vmin, vmax = SNR_RANGE
    elif vrange is not None:
        vmin, vmax = vrange
    else:
        s = _robust_sigma(sub)
        vmin, vmax = -1.0 * s, 5.0 * s
    if scale in ("log", "symlog"):
        # log stretch over 3 decades below the peak (PSF models / KLIP-FM responses): symlog
        # keeps the negative self-subtraction lobes of a forward model visible
        peak = float(np.nanmax(np.abs(sub))) if np.isfinite(sub).any() else 1.0
        peak = peak if peak > 0 else 1.0
        if scale == "log":
            norm = mcolors.LogNorm(vmin=peak * 1e-3, vmax=peak)
            ax.imshow(np.where(sub > 0, sub, np.nan), origin="lower", extent=ext, cmap=cmap, norm=norm, interpolation="nearest")
        else:
            norm = mcolors.SymLogNorm(linthresh=peak * 0.1, vmin=-peak, vmax=peak, base=10)
            ax.imshow(sub, origin="lower", extent=ext, cmap=cmap, norm=norm, interpolation="nearest")
    else:
        ax.imshow(sub, origin="lower", extent=ext, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_facecolor("#111111")
    ax.set_xlabel("arcsec")
    ax.set_ylabel("arcsec")
    ax.set_aspect("equal")
    if edges:                                   # annulus edges (off by default: the IDL panels show none)
        for r in (ad.inrad, ad.outrad):
            if r > 0:
                ax.add_patch(matplotlib.patches.Circle((0, 0), r * ad.pxscale, fill=False, ec="white", lw=0.5, ls=":", alpha=0.6))
    rad = 0.9 * ad.fwhm * ad.pxscale
    if sources:
        xs, ys = _src_arcsec(sources, ad.angle_convention)
        for q, (x, y) in enumerate(zip(xs, ys)):
            ax.add_patch(matplotlib.patches.Circle((x, y), rad, fill=False, ec=SRC_COLOR, lw=1.1))
            if labels is not None and q < len(labels) and labels[q] is not None:
                lab = labels[q] if isinstance(labels[q], str) else (f"{labels[q]:.1f}" if np.isfinite(labels[q]) else None)
                if lab:
                    ax.text(x + 1.2 * rad, y, lab, color=SRC_COLOR, fontsize=7, va="center")
    # A known companion is never injected and never scored, so it appears in no other list.
    # Circle it on every image -- in its own color, so it cannot be read as an injection --
    # and label it with its measured S/N where the caller has one (the clean reductions).
    for q, k in enumerate(getattr(ad, "known", None) or []):
        kx, ky = _src_arcsec([(float(k[0]), float(k[1]), 0.0)], ad.angle_convention)
        ax.add_patch(matplotlib.patches.Circle((kx[0], ky[0]), 1.15 * rad, fill=False,
                                               ec=KNOWN_COLOR, lw=1.3, ls="--"))
        v = known_labels[q] if (known_labels is not None and q < len(known_labels)) else None
        lab = v if isinstance(v, str) else (f"{v:.1f}" if v is not None and np.isfinite(v) else None)
        if lab:
            ax.text(kx[0] + 1.4 * rad, ky[0], lab, color=KNOWN_COLOR, fontsize=7,
                    va="center", fontweight="bold")
    if note:
        ax.text(0.02, 0.02, note, transform=ax.transAxes, fontsize=6.5, color="white", va="bottom")
    if snr and getattr(img, "snr_note", ""):
        # the radii whose noise came from a band widened past the pixel mask
        ax.text(0.98, 0.02, img.snr_note, transform=ax.transAxes, fontsize=5.5, color="white", va="bottom",
                ha="right")
    if snr and not getattr(ax, "_no_caption", False):
        ax.text(0.5, -0.30, SNR_CAPTION, transform=ax.transAxes, fontsize=6.5, ha="center", color="#555555")


def _fm_range(img: Optional[np.ndarray]) -> Optional[Tuple[float, float]]:
    """Linear ``0 .. max`` stretch for the (noiseless) KLIP-FM response images."""
    if img is None or not np.isfinite(img).any():
        return None
    hi = float(np.nanmax(img))
    return (0.0, hi) if hi > 0 else None


class _NotedMap(np.ndarray):
    """An S/N map that carries a line for its panel (``snr_note``): where the noise band was
    widened past the pixel mask (:func:`klip_tpe.products.snr_map`)."""

    snr_note = ""


def _snr_map(img: Optional[np.ndarray], ad: AnnulusData, sources=None,
             flatten: bool = False, noise: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    if img is None or np.ndim(img) != 2 or img.shape[0] < 8:
        return None
    if noise is not None and np.shape(noise) != np.shape(img):
        noise = None
    from .products import snr_map, snr_widened_note
    try:
        ex = []
        if sources:
            cx, cy = star_center(img.shape)
            rho = [s[0] for s in sources]
            th = [s[1] for s in sources]
            xs, ys = source_xy(rho, th, ad.pxscale, cx, cy, ad.angle_convention)
            ex = list(zip(xs, ys))
        # the run's pixel mask, left out of the noise as every ring of the run leaves it out
        info: Dict[str, Any] = {}
        m = snr_map(radprof(img) if flatten else img, ad.fwhm, exclude_xy=ex,
                    pixel_mask=(ad.extra or {}).get("pixel_mask") if isinstance(ad.extra, dict) else None, info=info,
                    noise=noise)
        note = snr_widened_note(info, ad.pxscale, short=True)
        if note:
            m = m.view(_NotedMap)
            m.snr_note = note
        return m
    except Exception:
        return None


# ----------------------------------------------------------------------------
# panel primitives
# ----------------------------------------------------------------------------
def panel_trace(ax, ad: AnnulusData, current: Optional[int] = None, compact: bool = True):
    """near2m_show convergence trace: score vs evaluation colored by phase, running
    best (search), seeded default level, validated winner if known, failed as x."""
    n = ad.n
    ax.set_title(f"Search Score vs Evaluation  [{ad.metric_name}]", loc="left")
    if n == 0:
        ax.text(0.5, 0.5, "collecting...", ha="center", va="center", transform=ax.transAxes)
        return
    ev = np.arange(1, n + 1)
    y = ad.y
    fin = y[np.isfinite(y)]
    # the bottom from the scores alone, 0 in a floored run, with the draws' bars cut there
    lo = min(float(fin.min()), 0.0) if fin.size else None
    # Under the points, when n_remeasure > 1: the min-to-max span of the draws the trial's
    # score is the mean of.  Without it a panel shows a mean as if it were a measurement,
    # and on this objective the draws span ~1.4 in S/N against a useful range of ~6.
    dlo, dhi = np.inf, -np.inf
    try:
        from .plots import draw_ranges
        _dw = (ad.extra or {}).get("draws") or []
        _ds = [(d or {}).get("draw_scores") if isinstance(d, dict) else None
               for d in (_dw + [None] * max(0, n - len(_dw)))][:n]
        # _phase_color, not the marker facecolor: random phases draw open markers, so the
        # edge is the color the eye reads for them.
        if draw_ranges(ax, ev, _ds, colors=[_phase_color(p) for p in ad.phases], floor=lo):
            flat = [float(v) for d in _ds for v in (d or []) if v is not None and np.isfinite(v)]
            dlo, dhi = (min(flat), max(flat)) if flat else (np.inf, -np.inf)
    except Exception:
        pass
    for p in PHASE_ORDER + sorted(set(ad.phases) - set(PHASE_ORDER)):
        m = np.array([q == p for q in ad.phases]) & np.isfinite(y)
        if not m.any():
            continue
        rnd = _is_random_phase(p)
        ax.scatter(ev[m], y[m], s=30 if p == "seed" else 13, marker="*" if p == "seed" else "o",
                   facecolor="none" if (rnd and p != "seed") else _phase_color(p), edgecolor=_phase_color(p),
                   lw=0.9, label=p, zorder=3, clip_on=False)
    fail = ~np.isfinite(y)
    if fail.any():
        y0 = float(np.nanmin(fin)) if fin.size else 0.0
        ax.scatter(ev[fail], np.full(fail.sum(), y0), marker="x", color="#d62728", s=16, label="failed", zorder=3)
    rb = ad.running_best()
    ax.step(ev, rb, where="post", color="#444444", lw=1.0, label="running best (search)")
    if ad.seed_default and n >= 1 and ad.phases[0] == "seed" and np.isfinite(y[0]):
        ax.axhline(y[0], color="#000000", ls=":", lw=0.8, label="seeded default")
    bi, bs = ad.best()
    if bi >= 0:
        ax.scatter([bi + 1], [bs], s=90, marker="o", facecolor="none", edgecolor="#009E73", lw=1.6, zorder=4)
    if current is not None and 0 <= current < n and np.isfinite(y[current]):
        ax.scatter([current + 1], [y[current]], s=70, marker="s", facecolor="none", edgecolor=CUR_COLOR, lw=1.2, zorder=4)
    w = ad.winner
    if w is not None and w.get("validated"):
        ws, wi = float(w["winner_score"]), int(w["winner_index"]) + 1
        ax.axhline(ws, color=VALID_COLOR, ls="--", lw=1.0)
        ax.scatter([wi], [ws], marker="D", s=44, facecolor="none", edgecolor=VALID_COLOR, lw=1.4, zorder=5,
                   label=f"validated winner {ws:.2f}")
    if ad.n_init and n > ad.n_init:
        ax.axvline(ad.n_init + 0.5, color="#999999", ls="--", lw=0.7)
    ax.set_xlim(0.5, max(n, 1) + 0.5)                # IDL: xrange=[0.5, nev+0.5] -- grows with the evals done
    if fin.size:
        hi = float(fin.max())
        top = hi + 0.15 * (hi - lo + 1e-9)
        if np.isfinite(dhi):            # the bars' tops stay in
            top = max(top, dhi + 0.02 * (dhi - lo + 1e-9))
        ax.set_ylim(lo, top)
        if dlo < lo:
            from matplotlib.lines import Line2D
            ax.add_line(Line2D([], [], marker="v", ls="none", ms=4, color="#8a8a8a", label="draw below the axis"))
    ax.set_xlabel("Evaluation")
    ax.set_ylabel(SEARCH_TITLE if not compact else "Score (Upward-Biased)")
    ax.legend(loc="lower right", ncol=3 if compact else 4, handletextpad=0.2, columnspacing=0.8)


def panel_score_hist(ax, ad: AnnulusData):
    """near2m_snrhist: score distribution per phase group (random / guided / local) as
    fractions with Gaussian fits and means."""
    ax.set_title("Score Distribution by Phase", loc="left")
    v = ad.valid
    if v.sum() < 2:
        ax.text(0.5, 0.5, "collecting...", ha="center", va="center", transform=ax.transAxes)
        return
    y = ad.y[v]
    ph = np.array(ad.phases)[v]
    rnd = np.array([_is_random_phase(p) for p in ph])
    groups = [("warm-up/explore", rnd, "#999999"), ("local", (ph == "local") & ~rnd, PHASE_COLORS["local"]),
              ("guided", ~rnd & (ph != "local"), PHASE_COLORS["tpe"])]
    lo, hi = float(y.min()), float(y.max())
    if hi <= lo:
        hi = lo + 1.0
    edges = np.linspace(lo, hi, 13)
    bw = edges[1] - edges[0]
    k = 0
    present = [g for g in groups if g[1].any()]
    for name, m, col in present:
        h, _ = np.histogram(y[m], bins=edges)
        frac = h / max(m.sum(), 1)
        off = (k - (len(present) - 1) / 2) * bw * 0.28
        ax.bar(0.5 * (edges[1:] + edges[:-1]) + off, frac, width=bw * 0.26, color=col, alpha=0.85,
               label=f"{name} (n={int(m.sum())})")
        mu = float(np.mean(y[m]))
        ax.axvline(mu, color=col, ls="--", lw=0.8)
        if m.sum() >= 3:
            sd = float(np.std(y[m], ddof=1))
            if sd > 0:
                xg = np.linspace(lo, hi, 120)
                ax.plot(xg, bw / (sd * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((xg - mu) / sd) ** 2), color=col, lw=1.0)
        k += 1
    ax.set_xlabel(SEARCH_TITLE)
    ax.set_ylabel("Fraction of Evals")
    ax.legend(loc="upper left")


def panel_marginals(fig, spec, ad: AnnulusData, current: Optional[int] = None, ncol: int = 3):
    """Per-parameter marginal histograms (grouped by base, per-partition slots pooled):
    all evaluations vs the top-gamma set, current (dashed) and best (solid) marked."""
    bases = ad.bases
    add_k = "k_klip" not in bases and any(k is not None for k in ad.k_used)
    items = list(bases) + (["k_klip*"] if add_k else [])
    nb = len(items)
    if nb == 0:
        ax = fig.add_subplot(spec)
        ax.text(0.5, 0.5, "no reduction parameters", ha="center", va="center", transform=ax.transAxes)
        return
    ncol = min(ncol, nb)
    nrow = int(math.ceil(nb / ncol))
    sub = GridSpecFromSubplotSpec(nrow + 1, ncol, subplot_spec=spec, hspace=0.7, wspace=0.25,
                                  height_ratios=[0.08] + [1.0] * nrow)
    top = ad.top_mask()
    bi, _ = ad.best()
    for k, base in enumerate(items):
        ax = fig.add_subplot(sub[1 + k // ncol, k % ncol])
        if base == "k_klip*":
            vals_all = np.array([ad.k_scalar(i) for i in range(ad.n)])
            vals_top = vals_all[top]
            cur = [ad.k_scalar(current)] if current is not None else []
            best = [ad.k_scalar(bi)] if bi >= 0 else []
            hi = ad.k_hi()
            bins = np.arange(0.5, hi + 1.5, max(1.0, round(hi / 15)))
            p0 = None
        else:
            dims = ad.dims_of_base(base)
            p0 = ad.params[dims[0]]
            bins = _bins_for({"grid": p0.grid, "lo": p0.lo, "hi": p0.hi, "kind": p0.kind})
            if len(bins) > 40:
                bins = np.linspace(p0.lo, p0.hi, 21)
            vals_all = ad.X[:, dims].ravel() if ad.n else np.zeros(0)
            vals_top = ad.X[top][:, dims].ravel() if ad.n else np.zeros(0)
            cur = list(ad.X[current, dims]) if current is not None and 0 <= current < ad.n else []
            best = list(ad.X[bi, dims]) if bi >= 0 else []
        vals_all = vals_all[np.isfinite(vals_all)]
        vals_top = vals_top[np.isfinite(vals_top)]
        if vals_all.size:
            ax.hist(vals_all, bins=bins, color="#d0d0d0", density=True)
        if vals_top.size:
            ax.hist(vals_top, bins=bins, color=PHASE_COLORS["tpe"], alpha=0.65, density=True)
        for v in best:
            ax.axvline(v, color=BEST_COLOR, lw=1.2)
        for v in cur:
            ax.axvline(v, color=CUR_COLOR, lw=1.0, ls="--")
        npart = len(dims) if base != "k_klip*" else 0
        ax.set_title(base + (f" (x{npart})" if npart > 1 else ""), fontsize=7.5)
        ax.set_yticks([])
        ax.tick_params(labelsize=6)
        if p0 is not None and p0.choices:
            ax.set_xticks(range(len(p0.choices)))
            ax.set_xticklabels([str(c) for c in p0.choices], rotation=30, fontsize=6)
    pos = spec.get_position(fig)
    fig.text(pos.x0, pos.y1, f"marginals: all evals (gray) vs top {ad.gamma:.0%} by search score (blue); "
             "best solid, current dashed", fontsize=7.5, va="top")


def panel_k(ax, ad: AnnulusData, current: Optional[int] = None):
    """near2m_kpanel: search score vs k_klip (per partition when k is per-partition),
    the running best marked; 'k not searched' when the space has no k."""
    ax.set_title("Score vs k_klip", loc="left")
    if not ad.has_k():
        ax.text(0.5, 0.5, "k_klip not searched\n(single k, no scan)", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        return
    v = ad.valid
    if not v.any():
        ax.text(0.5, 0.5, "collecting...", ha="center", va="center", transform=ax.transAxes)
        return
    rnd = ad.is_random()
    per_part = ad.partitioned and ("k_klip" in ad.bases or any(isinstance(k, dict) for k in ad.k_used))
    cmap = matplotlib.colormaps.get_cmap("tab10")
    if per_part and ad.partitions:
        inc = ad.inclusion()
        for j, pid in enumerate(ad.partitions):
            ks = np.array([ad.k_partition(i, pid) for i in range(ad.n)])
            m = v & inc[:, j] & np.isfinite(ks)
            if not m.any():
                continue
            jit = (j - (len(ad.partitions) - 1) / 2) * 0.12
            ax.scatter(ks[m & ~rnd] + jit, ad.y[m & ~rnd], s=12, color=cmap(j % 10), label=f"{pid}", zorder=3)
            ax.scatter(ks[m & rnd] + jit, ad.y[m & rnd], s=12, facecolor="none", edgecolor=cmap(j % 10), lw=0.8, zorder=3)
        ax.legend(loc="best", title="Partition", ncol=2, handletextpad=0.1)
    else:
        ks = np.array([ad.k_scalar(i) for i in range(ad.n)])
        m = v & np.isfinite(ks)
        ax.scatter(ks[m & ~rnd], ad.y[m & ~rnd], s=12, color=PHASE_COLORS["tpe"], label="guided", zorder=3)
        ax.scatter(ks[m & rnd], ad.y[m & rnd], s=12, facecolor="none", edgecolor="#999999", lw=0.8, label="random", zorder=3)
        ax.legend(loc="lower right")
    bi, bs = ad.best()
    if bi >= 0:
        kb = ad.k_scalar(bi)
        if np.isfinite(kb):
            ax.scatter([kb], [bs], s=90, marker="o", facecolor="none", edgecolor="#009E73", lw=1.6, zorder=4)
    if current is not None and 0 <= current < ad.n and np.isfinite(ad.y[current]):
        kc = ad.k_scalar(current)
        if np.isfinite(kc):
            ax.scatter([kc], [ad.y[current]], s=70, marker="s", facecolor="none", edgecolor=CUR_COLOR, lw=1.2, zorder=4)
    ax.set_xlabel("k_klip (# PCs)" + ("  [Median Over Selected Partitions]"
                                     if not per_part and any(isinstance(k, dict) for k in ad.k_used) else ""))
    ax.set_ylabel("Search Score")
    ax.set_xlim(0.5, ad.k_hi() + 0.5)


def _evtick(n: int) -> int:
    """IDL ``near2m_evtick``: a 1/2/5 x 10^k tick interval giving ~6 ticks over ``n`` evals."""
    if n <= 1:
        return 1
    raw = n / 6.0
    mag = 10.0 ** np.floor(np.log10(max(raw, 1e-9)))
    f = raw / mag
    nice = 1.0 if f < 1.5 else (2.0 if f < 3.5 else (5.0 if f < 7.5 else 10.0))
    return max(int(nice * mag), 1)


def panel_inclusion(ax, ad: AnnulusData, colorbar: bool = True):
    """near2m_nspanel / nightmap top: inclusion matrix eval x partition, cells colored
    by the eval's search score (failed = hatched)."""
    ax.set_title("Partition Inclusion (Color = Search Score)", loc="left")
    ax.grid(False)
    if not ad.multi:
        ax.text(0.5, 0.5, "single partition -- selection not searched", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        return
    inc = ad.inclusion()
    n, npart = inc.shape
    fin = ad.y[np.isfinite(ad.y)]
    vmin, vmax = (float(fin.min()), float(fin.max())) if fin.size else (0.0, 1.0)
    if vmax <= vmin:
        vmax = vmin + 1.0
    img = np.full((npart, n), np.nan)
    for i in range(n):
        for j in range(npart):
            if inc[i, j]:
                img[j, i] = ad.y[i] if np.isfinite(ad.y[i]) else vmin
    cm = matplotlib.colormaps.get_cmap(SCORE_CMAP).copy()
    cm.set_bad(_grey("#f2f2f2", "#000000"))
    im = ax.imshow(img, aspect="auto", origin="lower", cmap=cm, vmin=vmin, vmax=vmax,
                   extent=[0.5, n + 0.5, 0.5, npart + 0.5], interpolation="nearest")
    for i in range(n):
        if not np.isfinite(ad.y[i]):
            ax.axvspan(i + 0.5, i + 1.5, color="#d62728", alpha=0.25, lw=0)
    if ad.n_init and n > ad.n_init:
        ax.axvline(ad.n_init + 0.5, color=_fg(), ls="--", lw=0.8)
    ax.set_yticks(range(1, npart + 1))
    ax.set_yticklabels(ad.partitions)
    ax.set_xlabel("Evaluation")
    # IDL near2m_nspanel: xrange=[0.5, nev+0.5] with near2m_evtick(nev) -- the axis grows with the
    # evaluations done in THIS annulus (so it starts over at each new annulus)
    ax.set_xlim(0.5, max(n, 1) + 0.5)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(_evtick(n)))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    if colorbar:
        ax.figure.colorbar(im, ax=ax, pad=0.01, fraction=0.05).set_label("Search Score", fontsize=7)


def panel_partition_snr(ax, ad: AnnulusData):
    """Each partition's raw S/N (score of its own image) at the evals that included it,
    with the combined raw score for reference."""
    ax.set_title("Per-Partition Raw S/N of Included Partitions", loc="left")
    if not ad.multi:
        panel_score_hist(ax, ad)
        return
    n = ad.n
    ev = np.arange(1, n + 1)
    ax.plot(ev, ad.raw, color="#444444", lw=1.0, alpha=0.6, label="combined (raw)")
    M = ad.part_snr_matrix()
    inc = ad.inclusion()
    cmap = matplotlib.colormaps.get_cmap("tab10")
    for j, pid in enumerate(ad.partitions):
        v = np.where(inc[:, j], M[:, j], np.nan)
        if np.isfinite(v).any():
            ax.plot(ev, v, "o-", ms=2.5, lw=0.7, color=cmap(j % 10), label=str(pid))
    if not np.isfinite(M).any():
        # runs made since 2026-10-25 score the combined image only (EvalRecord.partition_snr)
        ax.text(0.5, 0.5, "per-partition S/N not computed", ha="center", va="center", transform=ax.transAxes,
                fontsize=7, color="#666666")
    ax.set_xlabel("Evaluation")
    ax.set_ylabel("Raw S/N")
    ax.set_xlim(0.5, max(n, 1) + 0.5)
    ax.legend(loc="lower right", ncol=3, handletextpad=0.2, columnspacing=0.6)


def panel_importance_live(ax, ad: AnnulusData, cs: Optional[Dict[str, Any]] = None):
    """IDL ``mwcm_pimppanel`` (single-night optimizer, in place of the night-inclusion
    panel): horizontal bars of |corr(parameter, S/N)| over the finite evaluations,
    strongest first, value printed at the bar end."""
    ax.set_title("Parameter Importance", fontsize=7.5)
    ax.grid(False)
    cs = cs or ad.corner(None)
    y = np.asarray(cs["y"], float)
    X = np.asarray(cs["X"], float)
    names = list(cs["names"])
    g = np.isfinite(y)
    if X.ndim != 2 or X.shape[1] == 0 or g.sum() < 3:
        ax.text(0.5, 0.5, "accumulating samples...", ha="center", va="center", transform=ax.transAxes, fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
        return
    imp = np.zeros(X.shape[1])
    for d in range(X.shape[1]):
        xv = X[g, d]
        if np.std(xv) > 0 and np.std(y[g]) > 0:
            imp[d] = abs(np.corrcoef(xv, y[g])[0, 1])
    imp[~np.isfinite(imp)] = 0.0
    order = np.argsort(-imp)
    nd = len(order)
    imax = max(float(imp.max()), 0.05)
    for row, d in enumerate(order):
        yb = nd - row
        ax.barh(yb, imp[d], height=0.7, color="#1e90ff")
        ax.text(imp[d] + imax * 0.02, yb, f"{imp[d]:.2f}", va="center", fontsize=6)
    ax.set_yticks(range(1, nd + 1))
    labels = _abbrev_unique(names)                                          # short, and never two alike
    ax.set_yticklabels([labels[d] for d in order[::-1]], fontsize=7)        # the cell is narrow
    ax.set_xlim(0, imax * 1.18)
    ax.set_ylim(0.25, nd + 0.75)
    ax.set_xlabel("|corr| with S/N")


def _partition_tick_labels(names: Sequence[str]) -> Tuple[List[str], str]:
    """Tick labels for a row of partitions: the names without the prefix they all share up to
    a separator (``n2_g00 ... n2_g19`` -> ``g00 ... g19``, prefix ``n2_``), or the full names
    (prefix ``""``) when that would leave an empty or a repeated label."""
    names = [str(n) for n in names]
    if len(names) < 2:
        return names, ""
    pre = os.path.commonprefix(names)
    cut = max(pre.rfind(c) for c in "_-.:/") + 1
    short = [n[cut:] for n in names]
    if cut == 0 or not all(short) or len(set(short)) < len(short):
        return names, ""
    return short, pre[:cut]


def panel_partition_effect(ax, ad: AnnulusData):
    """near2m_npanel: per partition, the scores of evals that included it (dark) vs
    excluded it (gray) with group means.

    Past 300 valid evaluations the points are drawn small and translucent and the means
    outlined, so that the means stay visible on the clouds.  The tick labels drop the prefix
    all partitions share (named in the axis label) and stand on end past 10 partitions:
    20 wavelength groups' full names ran into each other."""
    ax.set_title("Partition Effect (Dark = Included, Gray = Excluded)", loc="left")
    v = ad.valid
    if not ad.multi or not v.any():
        ax.text(0.5, 0.5, "n/a", ha="center", va="center", transform=ax.transAxes)
        return
    from matplotlib import patheffects
    halo = [patheffects.withStroke(linewidth=4.0, foreground=_grey("#ffffff", "#000000"))]
    inc = ad.inclusion()
    rng = np.random.default_rng(0)
    dense = int(v.sum()) > 300
    for j, pid in enumerate(ad.partitions):
        for m, col, off in ((inc[:, j] & v, _fg(), -0.18), (~inc[:, j] & v, "#9a9a9a", 0.18)):
            if m.any():
                ax.scatter(j + 1 + off + rng.uniform(-0.08, 0.08, m.sum()), ad.y[m], s=3 if dense else 9,
                           color=col, alpha=0.25 if dense else 1.0, zorder=3, rasterized=dense)
                mu = float(np.mean(ad.y[m]))
                ax.plot([j + 1 + off - 0.14, j + 1 + off + 0.14], [mu, mu], color=col, lw=2.2, zorder=4,
                        path_effects=halo if dense else None)
    labels, prefix = _partition_tick_labels(ad.partitions)
    ax.set_xticks(range(1, len(ad.partitions) + 1))
    if len(labels) > 10:
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
    else:
        ax.set_xticklabels(labels)
    ax.set_xlim(0.4, len(ad.partitions) + 0.6)
    ax.set_xlabel(f"Partition ({prefix}\u2026)" if prefix else "Partition")
    ax.set_ylabel("Search Score")


def panel_partition_count(ax, ad: AnnulusData):
    """near2m_nnpanel: score vs number of included partitions."""
    ax.set_title("Score vs # Partitions Included", loc="left")
    v = ad.valid
    if not ad.multi or not v.any():
        ax.text(0.5, 0.5, "n/a", ha="center", va="center", transform=ax.transAxes)
        return
    cnt = ad.inclusion().sum(1)
    rnd = ad.is_random()
    jit = 0.05 * ((np.arange(ad.n) % 7) - 3)
    m = v & rnd
    ax.scatter(cnt[m] + jit[m], ad.y[m], s=12, facecolor="none", edgecolor="#999999", label="random")
    m = v & ~rnd
    ax.scatter(cnt[m] + jit[m], ad.y[m], s=12, color=PHASE_COLORS["tpe"], label="guided")
    ax.set_xticks(range(1, len(ad.partitions) + 1))
    ax.set_xlabel("# Partitions")
    ax.set_ylabel("Search Score")
    ax.legend(loc="best")


FM_COLOR = "#0072B2"


def panel_contrast(ax, curves: Sequence[Tuple[str, Dict[str, Any], Dict[str, Any]]], contrast: float,
                   title: Optional[str] = None, placeholder: Optional[str] = None):
    """near2m_cpanel: ``curves`` = ``[(label, curve_dict, style)]`` with ``curve_dict``
    holding ``r_as, curve[, sample_r, sample_c]``; dotted line = injection contrast.
    KLIP-FM cross-check curves (label containing ``KLIP-FM``) are drawn as markers +
    line so the two calibrations can be told apart; the title says when both are shown.
    ``placeholder`` (e.g. why the live preview could not be built) replaces the
    generic waiting text when there is nothing to draw."""
    has_fm = any("KLIP-FM" in lab for lab, cc, _ in curves if cc)
    if title is None:
        title = "5-Sigma Contrast (Injection-Calibrated" + (" vs KLIP-FM)" if has_fm else ")")
    ax.set_title(title, loc="left")
    any_c = False
    for lab, cc, st in curves:
        if not cc:
            continue
        r = np.array([np.nan if v is None else v for v in cc.get("r_as", [])], float)
        c = np.array([np.nan if v is None else v for v in cc.get("curve", [])], float)
        if r.size and np.isfinite(c).any() and (c[np.isfinite(c)] > 0).any():
            st2 = dict(st)
            if "KLIP-FM" in lab:
                st2.setdefault("marker", "o")
                st2.setdefault("ms", 3)
            ax.plot(r, np.where(c > 0, c, np.nan), label=lab, **st2)
            any_c = True
        sr = np.array([np.nan if v is None else v for v in cc.get("sample_r", [])], float)
        sc = np.array([np.nan if v is None else v for v in cc.get("sample_c", [])], float)
        if sr.size and np.isfinite(sc).any():
            ax.scatter(sr, sc, s=9, color=st.get("color", "#333333"), alpha=0.6)
    if any_c:
        ax.set_yscale("log")
        if np.isfinite(contrast) and contrast > 0:
            ax.axhline(contrast, color="#777777", ls=":", lw=0.8, label="injection contrast")
        ax.legend(loc="upper right")
    else:
        msg = "after first best / validation..."
        if placeholder:
            msg = f"no preview yet:\n{placeholder}\n\n(validated curve after the annulus)"
        ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, fontsize=7.5, color="#555555",
                wrap=True)
    ax.set_xlabel("Separation (arcsec)")
    ax.set_ylabel("5-Sigma Contrast")


def panel_text(ax, lines: Sequence[str], fontsize: float = 7.2, family: str = "monospace", fit: bool = True,
               min_fontsize: float = 4.8, linespacing: float = 1.25):
    """Monospace text block anchored top-left.  With ``fit`` the font is shrunk (down to
    ``min_fontsize``) so that the longest line fits the axes width and all lines fit
    its height -- so a wide per-partition config table is never clipped."""
    ax.set_axis_off()
    lines = list(lines)
    if fit and lines:
        try:
            fig = ax.figure
            bb = ax.get_position()
            w_pt = bb.width * fig.get_figwidth() * 72.0
            h_pt = bb.height * fig.get_figheight() * 72.0
            ncols = max(len(l) for l in lines)
            fs_w = w_pt / (0.62 * max(ncols, 1))            # DejaVu Sans Mono advance ~0.602 em
            fs_h = h_pt / (linespacing * 1.02 * len(lines))
            fontsize = float(np.clip(min(fontsize, fs_w, fs_h), min_fontsize, fontsize))
        except Exception:
            pass
    ax.text(0.0, 1.0, "\n".join(lines), transform=ax.transAxes, va="top", ha="left", fontsize=fontsize,
            family=family, linespacing=linespacing)


# ----------------------------------------------------------------------------
# corner / landscapes
# ----------------------------------------------------------------------------
def _widen_flat(lo, hi):
    """Bounds with the pinned dimensions given a sliver of width.

    A searched dimension can arrive with ``lo == hi`` -- a partition the guard has fixed, a
    parameter whose range collapsed for this annulus -- and matplotlib warns on identical
    axis limits for every such cell of every panel.  On the 38-D beta Pic landscape that is
    thousands of "Attempting to set identical low and high xlims" lines in the stage log,
    which buries anything real.  Widening rather than silencing keeps the warning available
    for the cases it was meant for, and the cell still draws with its one value centered.
    """
    lo = np.asarray(lo, float).copy()
    hi = np.asarray(hi, float).copy()
    flat = ~(hi > lo)
    if flat.any():
        mid = 0.5 * (lo[flat] + hi[flat])
        pad = np.maximum(np.abs(mid) * 1e-3, 1e-6)
        lo[flat], hi[flat] = mid - pad, mid + pad
    return lo, hi


def _score_norm(y: np.ndarray, crange=None):
    fin = y[np.isfinite(y)]
    if crange is not None:
        lo, hi = crange
    elif fin.size >= 5:
        s = np.sort(fin)
        lo, hi = float(s[0]), float(max(s[int(0.97 * (s.size - 1))], s[-2]))
    elif fin.size:
        lo, hi = float(fin.min()), float(fin.max())
    else:
        lo, hi = 0.0, 1.0
    if hi <= lo:
        hi = lo + 1.0
    return mcolors.Normalize(lo, hi)


def _marg_hist(ax, vals, y, lo, hi, norm, cmap, best=None, cur=None, horizontal=False, nb=12):
    """near2m_marghist: histogram whose bars are colored by the median score in the bin."""
    g = np.isfinite(vals) & np.isfinite(y)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    if g.sum() < 2 or hi <= lo:
        return
    edges = np.linspace(lo, hi, nb + 1)
    idx = np.clip(np.floor((vals[g] - lo) / (edges[1] - edges[0])).astype(int), 0, nb - 1)
    cnt = np.bincount(idx, minlength=nb)
    for k in range(nb):
        if cnt[k] == 0:
            continue
        col = cmap(norm(np.median(y[g][idx == k])))
        if horizontal:
            ax.barh(0.5 * (edges[k] + edges[k + 1]), cnt[k], height=edges[k + 1] - edges[k], color=col, lw=0)
        else:
            ax.bar(0.5 * (edges[k] + edges[k + 1]), cnt[k], width=edges[k + 1] - edges[k], color=col, lw=0)
    for v, col, ls in ((best, _fg(), "-"), (cur, CUR_COLOR, "--")):
        if v is not None and np.isfinite(v):
            (ax.axhline if horizontal else ax.axvline)(v, color=col, ls=ls, lw=1.0)
    if horizontal:
        ax.set_ylim(lo, hi)
    else:
        ax.set_xlim(lo, hi)


#: markers per corner cell in the *live* step panel (the post-hoc books draw every point).
#: A cell this size saturates around here, so beyond it the extra markers are drawing time
#: spent on pixels that are already covered.
CORNER_MAX_POINTS = 6000


def _corner_subsample(y: np.ndarray, top: np.ndarray, max_points: Optional[int]) -> Optional[np.ndarray]:
    """Which rows to draw when there are more than a corner cell can show.

    A cell two inches across saturates long before 40,000 markers -- and a six-partition
    run past 7000 evaluations hands it exactly that, once per pair of parameters, on every
    live frame.  Past saturation the extra markers cost drawing time and add nothing a
    reader can see.  Every top-gamma point is kept, since those carry the result; the faint
    background is thinned with a fixed seed so the picture does not shimmer between frames.

    The two populations are thinned *separately and in proportion*, because they say
    different things: the faint gray cloud is where the search has been -- the warm-up
    trials and everything the optimizer tried and rejected -- and the colored top-gamma
    set is where it settled.  Spending the whole budget on whichever is larger loses one of
    them completely: a six-night run past 7000 evaluations has ~12,000 top-gamma rows on
    its own, so an elite-first rule silently drew no gray points at all and the panel
    stopped showing the exploration.  Each population also has a floor, so a small one is
    never squeezed out by a large one, and the sample is drawn with a fixed seed so the
    picture does not shimmer between frames.

    Returns ``None`` when everything fits, so the post-hoc books draw every point.
    """
    n = int(len(y))
    if not max_points or n <= int(max_points):
        return None
    max_points = int(max_points)
    rng = np.random.default_rng(0)
    elite, rest = np.flatnonzero(top), np.flatnonzero(~top)
    if elite.size == 0 or rest.size == 0:               # only one population to thin
        only = elite if rest.size == 0 else rest
        return np.sort(rng.choice(only, max_points, replace=False))

    # proportional split, but neither population may fall below a quarter of the budget
    floor = max(int(0.25 * max_points), 1)
    k_top = int(round(max_points * elite.size / n))
    k_top = min(max(k_top, floor), max_points - floor)
    k_top, k_rest = min(k_top, elite.size), min(max_points - k_top, rest.size)
    k_top = min(k_top + (max_points - k_top - k_rest), elite.size)   # give back any slack

    keep_top = elite if k_top >= elite.size else rng.choice(elite, k_top, replace=False)
    keep_rest = rest if k_rest >= rest.size else rng.choice(rest, k_rest, replace=False)
    best = int(np.nanargmax(y)) if np.isfinite(y).any() else None
    out = np.concatenate([keep_top, keep_rest] + ([[best]] if best is not None else []))
    return np.unique(out.astype(int))


def draw_corner(fig, cs: Dict[str, Any], ad: AnnulusData, title: str, rect=(0.06, 0.06, 0.90, 0.82),
                warm: Optional[np.ndarray] = None, best_pt: Optional[np.ndarray] = None,
                cur_pt: Optional[np.ndarray] = None, cands: Sequence[Tuple[np.ndarray, bool]] = (),
                top_mask: Optional[np.ndarray] = None, crange=None, compact: bool = False,
                max_points: Optional[int] = None):
    """near2m_corner: lower-triangle pairwise scatter, diagonal marginal histograms colored
    by the median score per bin, best (square), current (dashed cross-hairs), validation
    candidates (triangles, winner = star) and a score colorbar.

    Every point is colored by its score; the marker is filled for a guided evaluation and
    open for a warm-up one.  Color therefore means one thing throughout and the fill means
    another, rather than color standing in for the top-gamma cut -- which during warm-up
    left a few arbitrary points colored among gray ones that were no different in kind.
    ``top_mask`` is still used to decide what survives thinning on a long run.

    Returns the cells' axes by ``(row, column)``, empty while collecting."""
    names, lo, hi, X, y = cs["names"], cs["lo"], cs["hi"], cs["X"], cs["y"]
    lo, hi = _widen_flat(lo, hi)
    d = len(names)
    if X.shape[0] < 1 or d == 0:
        fig.text(0.5, 0.5, "collecting...", ha="center", va="center")
        return {}
    norm = _score_norm(y, crange)
    cmap = matplotlib.colormaps.get_cmap(SCORE_CMAP)
    warm = np.zeros(len(y), bool) if warm is None else warm
    top = np.ones(len(y), bool) if top_mask is None else top_mask
    keep = _corner_subsample(y, top, max_points)
    if keep is not None:                 # color scale stays that of the full sample
        X, y, top, warm = X[keep], y[keep], top[keep], warm[keep]
    x0, y0, w, h = rect
    gs = GridSpec(d, d, left=x0, bottom=y0, right=x0 + w, top=y0 + h, wspace=0.08, hspace=0.08, figure=fig)
    ms = float(np.clip(np.sqrt(80.0 / max(len(y), 1)), 0.3, 1.0))
    cells: Dict[Tuple[int, int], Any] = {}
    for i in range(d):          # row (y param)
        for j in range(d):      # col (x param)
            if j > i:
                continue
            ax = fig.add_subplot(gs[i, j])
            cells[(i, j)] = ax
            if i == j:
                bi_v = None if best_pt is None else best_pt[i]
                cu_v = None if cur_pt is None else cur_pt[i]
                # the bottom-row marginal is rotated so it shares that row's y axis (IDL corner)
                _marg_hist(ax, X[:, i], y, lo[i], hi[i], norm, cmap, bi_v, cu_v, horizontal=(i == d - 1))
            else:
                ax.grid(False)
                # One channel per thing.  Color is the score, for every point; fill is the
                # phase -- filled = guided, open = warm-up.  The older scheme spent color
                # on the top-gamma cut, so during warm-up (when every point is random) the
                # only colored markers were the handful above an arbitrary quantile and
                # everything else went gray, which read as "these few were special" when
                # nothing had guided them.  The colormap already shows which scores are
                # good, and continuously; the gamma cut needs no second encoding.
                m = ~warm
                if m.any():
                    ax.scatter(X[m, j], X[m, i], s=14 * ms, c=y[m], cmap=cmap, norm=norm,
                               lw=0, zorder=3)
                if warm.any():
                    ax.scatter(X[warm, j], X[warm, i], s=14 * ms, facecolor="none",
                               edgecolor=cmap(norm(y[warm])), lw=0.6, zorder=2)
                if cur_pt is not None and np.isfinite(cur_pt[j]) and np.isfinite(cur_pt[i]):
                    ax.axvline(cur_pt[j], color=CUR_COLOR, ls="--", lw=0.7)
                    ax.axhline(cur_pt[i], color=CUR_COLOR, ls="--", lw=0.7)
                if best_pt is not None and np.isfinite(best_pt[j]) and np.isfinite(best_pt[i]):
                    ax.scatter([best_pt[j]], [best_pt[i]], s=60, marker="s", facecolor="none", edgecolor=_fg(), lw=1.3, zorder=5)
                for cp, is_win in cands:
                    if cp is None:
                        continue
                    ax.scatter([cp[j]], [cp[i]], s=90 if is_win else 45, marker="*" if is_win else "^",
                               facecolor="none", edgecolor=VALID_COLOR, lw=1.2, zorder=6)
                ax.set_xlim(lo[j], hi[j])
                ax.set_ylim(lo[i], hi[i])
            ax.tick_params(labelsize=5.5 if compact else 6)
            if compact:
                # without each cell's top label, that at the cell's far edge, a cell's last
                # label and the next cell's first ran into each other
                ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, prune="upper"))
                ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, prune="upper"))
            lab = (lambda nm: COL_ABBREV.get(nm, nm)) if compact else (lambda nm: nm)
            lfs = 6.5 if compact else 7.5
            if i < d - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(lab(names[j]), fontsize=lfs)
            if j > 0 or i == j:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(lab(names[i]), fontsize=lfs)
            if i == j:
                ax.set_ylabel("")
                if i == d - 1:                 # rotated: values on y (shared with the row), counts on x
                    ax.set_ylim(lo[i], hi[i])
                    ax.set_xticks([]); ax.set_xticklabels([])
                    ax.set_xlabel(lab(names[i]), fontsize=lfs)
                else:
                    ax.set_xlim(lo[i], hi[i])
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    if compact:      # IDL live panel: title over a centered colorbar, no legend line
        cax = fig.add_axes([x0 + 0.22 * w, y0 + h + 0.022, 0.56 * w, 0.011])
        fig.colorbar(sm, cax=cax, orientation="horizontal")
        cax.tick_params(labelsize=6, pad=1)
        fig.text(x0 + 0.5 * w, y0 + h + 0.040, title, fontsize=7.5, ha="center", va="bottom")
        return cells
    cax = fig.add_axes([x0 + 0.30 * w, y0 + h + 0.028, 0.70 * w, 0.012])
    fig.colorbar(sm, cax=cax, orientation="horizontal")
    cax.tick_params(labelsize=6, pad=1)
    fig.text(x0 + 0.29 * w, y0 + h + 0.034, "search score\n(upward-biased)", fontsize=6.5, ha="right", va="center")
    fig.text(x0, y0 + h + 0.085, title, fontsize=9, va="bottom")
    leg = (f"metric: {ad.metric_name}.  color = search score, filled = guided, hollow = warm-up;  square = best,\n"
           "dashed = current, triangle = validation candidate, star = validated winner")
    fig.text(x0, y0 + h + 0.052, leg, fontsize=6.5, va="bottom", color=_grey("#444444", "#bbbbbb"))
    return cells


def _nw_bandwidth(v, lo, hi, ng=24):
    """Kernel width for one axis of :func:`_nw_grid`.

    ``span/8`` is right for a search that samples an axis densely, and blanks the figure
    for one that does not.  A grid run with two values per axis puts its samples a full
    span apart -- eight bandwidths -- where the Gaussian weight is ``exp(-32)``, so every
    cell failed the support test except a few hard against the panel edge and the
    landscape rendered as one mark on black.  Widening to half the typical spacing
    between the values an axis actually took keeps dense searches exactly as they were
    (their spacing is far below ``span/8``) and makes a coarse design legible instead of
    invisible.
    """
    span = float(hi - lo)
    base = span / 8.0
    u = np.unique(np.asarray(v, float)[np.isfinite(v)])
    if u.size >= 2:
        base = max(base, 0.5 * float(np.median(np.diff(u))))
    return max(base, span / max(ng, 1), 1e-6)


def _nw_grid(x, y, v, xlo, xhi, ylo, yhi, ng=24):
    """near2m_nwgrid: Nadaraya-Watson kernel average of ``v`` on an ``ng x ng`` grid."""
    gx = xlo + (xhi - xlo) * (np.arange(ng) + 0.5) / ng
    gy = ylo + (yhi - ylo) * (np.arange(ng) + 0.5) / ng
    hx = _nw_bandwidth(x, xlo, xhi, ng)
    hy = _nw_bandwidth(y, ylo, yhi, ng)
    wx = np.exp(-0.5 * ((x[None, :] - gx[:, None]) / hx) ** 2)      # (ng, n)
    wy = np.exp(-0.5 * ((y[None, :] - gy[:, None]) / hy) ** 2)
    W = wy[:, None, :] * wx[None, :, :]                              # (ngy, ngx, n)
    sw = W.sum(-1)
    out = (W * v[None, None, :]).sum(-1) / np.where(sw > 0, sw, np.nan)
    out[sw <= 0.5] = np.nan
    return out


def draw_kde_corner(fig, cs: Dict[str, Any], title: str, rect=(0.06, 0.06, 0.90, 0.84),
                    best_pt: Optional[np.ndarray] = None):
    """near2m_kdecorner: kernel-smoothed score landscape per parameter pair."""
    names, lo, hi, X, y = cs["names"], cs["lo"], cs["hi"], cs["X"], cs["y"]
    lo, hi = _widen_flat(lo, hi)
    d = len(names)
    g = np.isfinite(y)
    if g.sum() < 6 or d < 2:
        fig.text(0.5, 0.5, "collecting... (needs >= 6 evals and >= 2 parameters)", ha="center", va="center")
        return
    x0, y0, w, h = rect
    gs = GridSpec(d - 1, d - 1, left=x0, bottom=y0, right=x0 + w, top=y0 + h, wspace=0.08, hspace=0.08, figure=fig)
    grids = {}
    for i in range(1, d):
        for j in range(i):
            grids[(i, j)] = _nw_grid(X[g, j], X[g, i], y[g], lo[j], hi[j], lo[i], hi[i])
    allv = np.concatenate([v[np.isfinite(v)] for v in grids.values()]) if grids else np.zeros(0)
    vmin, vmax = (float(allv.min()), float(allv.max())) if allv.size else (0.0, 1.0)
    if vmax <= vmin:
        vmax = vmin + 1
    cm = matplotlib.colormaps.get_cmap(SCORE_CMAP).copy()
    cm.set_bad("#111111")
    im = None
    for (i, j), grid in grids.items():
        ax = fig.add_subplot(gs[i - 1, j])
        ax.grid(False)
        im = ax.imshow(grid, origin="lower", extent=[lo[j], hi[j], lo[i], hi[i]], aspect="auto", cmap=cm,
                       vmin=vmin, vmax=vmax, interpolation="nearest")
        # The design itself, so a coarse one reads as "four configurations were tried"
        # rather than as an empty panel.  Marker area tracks how many evaluations landed
        # on each position: a grid run stacks hundreds of evaluations on one node.
        ux, iu = np.unique(np.column_stack([X[g, j], X[g, i]]), axis=0, return_inverse=True)
        if ux.shape[0] <= 400:
            mult = np.bincount(iu, minlength=ux.shape[0]).astype(float)
            s = 3.0 + 9.0 * np.sqrt(mult / max(mult.max(), 1.0))
            ax.scatter(ux[:, 0], ux[:, 1], s=s, facecolor="none", edgecolor="white", lw=0.45, alpha=0.75)
        if best_pt is not None and np.isfinite(best_pt[j]) and np.isfinite(best_pt[i]):
            ax.scatter([best_pt[j]], [best_pt[i]], s=60, marker="s", facecolor="none", edgecolor="white", lw=1.3)
        ax.set_xlim(lo[j], hi[j])
        ax.set_ylim(lo[i], hi[i])
        ax.tick_params(labelsize=6)
        if i < d - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel(names[j], fontsize=7.5)
        if j > 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(names[i], fontsize=7.5)
    if im is not None:
        cax = fig.add_axes([x0 + 0.45 * w, y0 + h + 0.035, 0.55 * w, 0.014])
        fig.colorbar(im, cax=cax, orientation="horizontal").set_label("Kernel-Averaged Search Score", fontsize=7)
        cax.tick_params(labelsize=6)
    fig.text(x0, y0 + h + 0.06, title, fontsize=9, va="bottom")
    fig.text(x0, y0 + h + 0.015,
             "black = unsupported; circles = evaluated (area ~ count); square = best",
             fontsize=6.0, color="#444444")


def draw_walk(fig, cs: Dict[str, Any], ad: AnnulusData, title: str, rect=(0.07, 0.06, 0.90, 0.86)):
    """near2m_pnwalk: chronological parameter walk per pair, random segments gray and
    guided segments in the TPE color; the running-best path overlaid in orange."""
    names, lo, hi, X = cs["names"], cs["lo"], cs["hi"], cs["X"]
    lo, hi = _widen_flat(lo, hi)          # pinned dimensions: no "identical xlims" warnings
    ev = cs["eval"]
    d = len(names)
    if X.shape[0] < 2 or d < 2:
        fig.text(0.5, 0.5, "collecting...", ha="center", va="center")
        return
    # one row per eval (first partition row) for the walk
    first = np.array([k for k in range(len(ev)) if k == 0 or ev[k] != ev[k - 1]], int)
    Xw, evw = X[first], ev[first]
    rnd = np.array([_is_random_phase(ad.phases[e]) for e in evw])
    yb = ad.running_best()
    imp = np.array([np.isfinite(ad.y[e]) and ad.y[e] >= yb[e] and (e == 0 or not np.isfinite(yb[e - 1]) or ad.y[e] > yb[e - 1])
                    for e in evw])
    seg_colors = ["#bbbbbb" if r else PHASE_COLORS["tpe"] for r in rnd[1:]]
    x0, y0, w, h = rect
    gs = GridSpec(d - 1, d - 1, left=x0, bottom=y0, right=x0 + w, top=y0 + h, wspace=0.08, hspace=0.08, figure=fig)
    for i in range(1, d):
        for j in range(i):
            ax = fig.add_subplot(gs[i - 1, j])
            ax.grid(False)
            # one collection of the walk's segments, in order, instead of one line per step:
            # a 5,000-evaluation annulus made 180,000 artists per partition page, and the
            # book took minutes on the run's main thread at the end of the annulus
            if len(evw) > 1:
                seg = np.stack([Xw[:-1][:, [j, i]], Xw[1:][:, [j, i]]], axis=1)
                ax.add_collection(LineCollection(seg, colors=seg_colors, linewidths=0.9, alpha=0.8))
            if imp.sum() >= 2:
                ax.plot(Xw[imp, j], Xw[imp, i], "o-", color=PHASE_COLORS["local"], ms=3, lw=1.2)
            ax.scatter([Xw[-1, j]], [Xw[-1, i]], s=30, marker="s", facecolor="none", edgecolor="black", lw=1.0)
            ax.set_xlim(lo[j], hi[j])
            ax.set_ylim(lo[i], hi[i])
            ax.tick_params(labelsize=6)
            if i < d - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(names[j], fontsize=7.5)
            if j > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(names[i], fontsize=7.5)
    fig.text(x0, y0 + h + 0.03, title, fontsize=9, va="bottom")
    fig.text(x0, y0 + h + 0.005, "gray = random step, blue = guided step, orange = running-best path, square = last eval",
             fontsize=6.5, color="#444444")


def _best_pt(ad: AnnulusData, cs: Dict[str, Any], pid: Optional[str] = None) -> Optional[np.ndarray]:
    """Best eval's coordinates; when the overall best did not include ``pid``, the best
    row of this partition's own view."""
    bi, _ = ad.best()
    p = ad.eval_point(bi, cs, pid)
    if p is None and len(cs["y"]) and np.isfinite(cs["y"]).any():
        p = cs["X"][int(np.nanargmax(cs["y"]))]
    return p


def _cands(ad: AnnulusData, cs: Dict[str, Any], pid: Optional[str] = None):
    out = []
    if not ad.validation:
        return out
    win_idx = None
    if ad.winner is not None and ad.winner.get("validated"):
        win_idx = int(ad.winner["winner_index"])
    for row in ad.validation:
        e = int(row.get("eval_index", -1))
        out.append((ad.eval_point(e, cs, pid), e == win_idx))
    return out


def render_corner(ad: AnnulusData, out_pdf: str, current: Optional[int] = None) -> str:
    """Multi-page corner book: page 1 = per-base corner (per-partition slots pooled);
    then one page per partition with its own block (near2m_corner / pnlandscapes)."""
    with _rc(), PdfPages(out_pdf) as pdf:
        pages = [(None, "Per-Base View (Per-Partition Slots Pooled)")]
        if ad.replicated:
            pages += [(pid, f"Partition {pid}") for pid in ad.partitions]
        for pid, lab in pages:
            cs = ad.corner(pid)
            fig = Figure(figsize=(8.0, 9.0))
            FigureCanvasAgg(fig)
            top_rows = np.zeros(len(cs["y"]), bool)
            tm = ad.top_mask()
            for r, e in enumerate(cs["eval"]):
                top_rows[r] = tm[e]
            warm = np.array([_is_random_phase(ad.phases[e]) for e in cs["eval"]], bool)
            ttl = f"{ad.run_name}  Annulus {ad.annulus + 1}: Search-Score Landscape -- {lab}"
            draw_corner(fig, cs, ad, ttl, warm=warm, best_pt=_best_pt(ad, cs, pid),
                        cur_pt=None if current is None else ad.eval_point(current, cs, pid),
                        cands=_cands(ad, cs, pid), top_mask=top_rows)
            pdf.savefig(fig)
    return out_pdf


def render_landscapes(ad: AnnulusData, out_pdf: str) -> str:
    """Per-partition landscape book: kernel-smoothed score landscape and the parameter
    walk for each partition (or the whole space when not replicated)."""
    with _rc(), PdfPages(out_pdf) as pdf:
        pages = [(pid, f"Partition {pid}") for pid in ad.partitions] if ad.replicated else [(None, "All Parameters")]
        for pid, lab in pages:
            cs = ad.corner(pid)
            for kind in ("kde", "walk"):
                fig = Figure(figsize=(8.0, 9.0))
                FigureCanvasAgg(fig)
                if kind == "kde":
                    draw_kde_corner(fig, cs, f"{ad.run_name} Annulus {ad.annulus + 1}: Kernel-Smoothed Landscape -- {lab}",
                                    best_pt=_best_pt(ad, cs, pid))
                else:
                    draw_walk(fig, cs, ad, f"{ad.run_name} Annulus {ad.annulus + 1}: Parameter Walk -- {lab}")
                pdf.savefig(fig)
    return out_pdf


# ----------------------------------------------------------------------------
# parameter-histogram book, EDF, nightmap, k-book
# ----------------------------------------------------------------------------
def _parhist_blocks(d: int) -> Tuple[int, int]:
    """Column blocks (each a history / distribution / score triplet) and rows per block
    for ``d`` parameters.  One row per parameter stacked in a single block makes a page
    taller than it is wide as soon as d > 4 -- a nine-parameter annulus came out 8 x 18
    inches, which is unreadable once it is scaled to a journal text width.  Two or three
    blocks side by side keep the page close to landscape."""
    nblk = 1 if d <= 4 else (2 if d <= 10 else 3)
    return nblk, int(np.ceil(d / nblk))


def parhist_figsize(d: int) -> Tuple[float, float]:
    """Page size for :func:`_parhist_page` -- landscape-ish, so the book is legible at
    one column or one text width rather than a strip eighteen inches tall."""
    nblk, nrow = _parhist_blocks(max(d, 1))
    return 4.35 * nblk + 0.5, max(3.6, 1.50 * nrow + 0.85)


def _parhist_page(fig, ad: AnnulusData, cs: Dict[str, Any], title: str, current: Optional[int] = None):
    """near2m_parhist_page: one row per parameter -- history (value vs eval), distribution,
    score vs value; best value red, current dashed gray.  Parameters run down a block and
    then into the next block to the right, so the page stays roughly landscape."""
    names, lo, hi, X, y, ev = cs["names"], cs["lo"], cs["hi"], cs["X"], cs["y"], cs["eval"]
    lo, hi = _widen_flat(lo, hi)          # pinned dimensions: no "identical xlims" warnings
    d = len(names)
    if d == 0 or X.shape[0] == 0:
        fig.text(0.5, 0.5, "collecting...", ha="center", va="center")
        return
    nblk, nrow = _parhist_blocks(d)
    outer = GridSpec(1, nblk, left=0.055, right=0.985, bottom=0.055, top=0.905, wspace=0.30, figure=fig)
    inner = [GridSpecFromSubplotSpec(nrow, 3, subplot_spec=outer[0, b], hspace=0.68, wspace=0.42)
             for b in range(nblk)]
    bp = _best_pt(ad, cs, None if not cs["pid"] or cs["pid"][0] is None else cs["pid"][0])
    cp = None if current is None else ad.eval_point(current, cs)
    rnd = np.array([_is_random_phase(ad.phases[e]) for e in ev])
    fig.text(0.008, 0.978, title, fontsize=9)
    fig.text(0.008, 0.952, "red = best value, dashed = current; open gray = warm-up, filled = guided", fontsize=7.5)
    for k in range(d):
        gs, r = inner[k // nrow], k % nrow
        v = X[:, k]
        a1 = fig.add_subplot(gs[r, 0])
        a1.scatter(ev[rnd] + 1, v[rnd], s=8, facecolor="none", edgecolor="#999999", lw=0.7)
        a1.scatter(ev[~rnd] + 1, v[~rnd], s=8, color="#333333")
        a1.set_ylim(lo[k], hi[k])
        a1.set_xlim(0.5, ad.n + 0.5)
        a1.set_ylabel(names[k])
        a1.set_xlabel("Evaluation")
        a2 = fig.add_subplot(gs[r, 1])
        g = np.isfinite(v)
        if g.sum() >= 2:
            a2.hist(v[g], bins=np.linspace(lo[k], hi[k], 13), color="#555555")
        a2.set_xlim(lo[k], hi[k])
        a2.set_xlabel(names[k])
        a2.set_ylabel("N Evals")
        a3 = fig.add_subplot(gs[r, 2])
        a3.scatter(v[rnd], y[rnd], s=8, facecolor="none", edgecolor="#999999", lw=0.7)
        a3.scatter(v[~rnd], y[~rnd], s=8, color=PHASE_COLORS["tpe"])
        a3.set_xlim(lo[k], hi[k])
        a3.set_xlabel(names[k])
        a3.set_ylabel("Search Score")
        for ax_, hv in ((a1, "h"), (a2, "v"), (a3, "v")):
            if bp is not None and np.isfinite(bp[k]):
                (ax_.axhline if hv == "h" else ax_.axvline)(bp[k], color="#d62728", lw=1.1)
            if cp is not None and np.isfinite(cp[k]):
                (ax_.axhline if hv == "h" else ax_.axvline)(cp[k], color=CUR_COLOR, lw=0.9, ls="--")
        if r == 0:
            a1.set_title("History")
            a2.set_title("Distribution")
            a3.set_title("Score vs Value")


def render_parhist_book(ad: AnnulusData, out_pdf: str, current: Optional[int] = None) -> str:
    with _rc(), PdfPages(out_pdf) as pdf:
        pages = [(pid, f"Partition {pid}") for pid in ad.partitions] if ad.replicated else [(None, "All Parameters")]
        for pid, lab in pages:
            cs = ad.corner(pid)
            fig = Figure(figsize=parhist_figsize(len(cs["names"])))
            FigureCanvasAgg(fig)
            _parhist_page(fig, ad, cs, f"{ad.run_name} Annulus {ad.annulus + 1}: Parameter Histories -- {lab}", current)
            pdf.savefig(fig)
    return out_pdf


def draw_edf(ax, ad: AnnulusData):
    """near2m_edf: empirical CDF of the search score, warm-up vs guided, winner marked."""
    v = ad.valid
    rnd = ad.is_random()
    for lab, m, col in (("random / warm-up", v & rnd, "#999999"), ("guided", v & ~rnd, PHASE_COLORS["tpe"]),
                        ("all", v, "#000000")):
        if m.sum() < 1:
            continue
        s = np.sort(ad.y[m])
        ax.step(s, np.arange(1, s.size + 1) / s.size, where="post", color=col, lw=1.4 if lab != "all" else 0.8,
                ls="-" if lab != "all" else ":", label=f"{lab} (n={s.size})")
    if ad.winner is not None:
        ws = float(ad.winner["winner_score"])
        ax.axvline(ws, color=VALID_COLOR if ad.winner.get("validated") else "#444444", ls="--", lw=1.0,
                   label=("validated winner" if ad.winner.get("validated") else "winner (search score, NOT validated)") + f" {ws:.2f}")
    ax.set_xlabel(f"{SEARCH_TITLE}  [{ad.metric_name}]")
    ax.set_ylabel("Cumulative Fraction of Evaluations")
    ax.set_title(f"{ad.run_name} Annulus {ad.annulus + 1}: Objective EDF", loc="left")
    ax.legend(loc="lower right")


def render_edf(ad: AnnulusData, out: str) -> str:
    with _rc():
        fig = Figure(figsize=(6.5, 4.4))
        FigureCanvasAgg(fig)
        draw_edf(fig.add_subplot(111), ad)
        fig.savefig(out, bbox_inches="tight")
    return out


def _fit_suptitle(fig, run_name: str, what: str, fontsize: float = 9.0, min_fontsize: float = 5.5,
                  width: float = 0.98):
    """``fig.suptitle`` of ``"<run name> <what>"`` that fits the figure's width: on one line
    when it fits at ``fontsize``, else the run name over ``what``, both smaller until the
    wider line fits (down to ``min_fontsize``).  A run name is one long token, and a centered
    one-line title wider than the figure lost both its ends.  Needs a canvas on ``fig``."""
    renderer = fig.canvas.get_renderer()
    limit = width * fig.bbox.width
    t = fig.suptitle(f"{run_name} {what}".strip(), fontsize=fontsize)
    if t.get_window_extent(renderer).width <= limit or not run_name:
        return t
    t.set_text(f"{run_name}\n{what}")
    fs = float(fontsize)
    while fs > min_fontsize and t.get_window_extent(renderer).width > limit:
        fs = max(float(min_fontsize), fs - 0.5)
        t.set_fontsize(fs)
    return t


def render_nightmap(ad: AnnulusData, out: str) -> str:
    """near2m_nightmap: inclusion matrix + partition effect + score vs # partitions.

    Up to 10 partitions (nights, epochs) the two lower panels share a row, as in the IDL.
    With more (an integral-field spectrograph's wavelength groups: 20 for ALES, 40 with two
    nights) each panel has a row of the full width and the inclusion matrix grows with the
    number of partitions; side by side, the partition effect of 20 groups was unreadable."""
    npart = len(ad.partitions)
    wide = npart > 10
    heights, gap, foot = [max(2.6, 0.13 * npart), 2.3, 1.9], 0.85, 0.65     # inches, for the wide layout
    with _rc():
        fig = Figure(figsize=(8.0, sum(heights) + 2 * gap + foot + 0.9) if wide else (8.0, 7.0))
        FigureCanvasAgg(fig)
        t = _fit_suptitle(fig, ad.run_name, f"Annulus {ad.annulus + 1}: Partition Inclusion History")
        H = fig.bbox.height
        top = min(0.93, 0.98 - (t.get_window_extent(fig.canvas.get_renderer()).height + 0.3 * fig.dpi) / H)
        if wide:
            gs = GridSpec(3, 1, figure=fig, height_ratios=heights, hspace=gap / np.mean(heights), left=0.09,
                          right=0.97, top=top, bottom=foot * fig.dpi / H)
            ax0 = fig.add_subplot(gs[0])
            panel_inclusion(ax0, ad)
            ax0.tick_params(axis="y", labelsize=7 if npart <= 24 else 6)
            panel_partition_effect(fig.add_subplot(gs[1]), ad)
            panel_partition_count(fig.add_subplot(gs[2]), ad)
        else:
            gs = GridSpec(2, 2, figure=fig, height_ratios=[1.1, 1], hspace=0.45, wspace=0.3, left=0.09, right=0.97,
                          top=top, bottom=0.08)
            panel_inclusion(fig.add_subplot(gs[0, :]), ad)
            panel_partition_effect(fig.add_subplot(gs[1, 0]), ad)
            panel_partition_count(fig.add_subplot(gs[1, 1]), ad)
        fig.savefig(out)
    return out


def render_kbook(ad: AnnulusData, out_pdf: str) -> str:
    """k-klip book (near2m_kklip_book without scans): page 1 score vs k (per partition),
    page 2 the k history per partition colored by phase."""
    with _rc(), PdfPages(out_pdf) as pdf:
        fig = Figure(figsize=(7.0, 5.0))
        FigureCanvasAgg(fig)
        panel_k(fig.add_subplot(111), ad)
        fig.suptitle(f"{ad.run_name} Annulus {ad.annulus + 1}: Score vs k_klip", fontsize=9)
        pdf.savefig(fig)
        if ad.has_k():
            fig = Figure(figsize=(7.0, 5.0))
            FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)
            ev = np.arange(1, ad.n + 1)
            cmap = matplotlib.colormaps.get_cmap("tab10")
            parts = ad.partitions if (ad.partitioned and ad.partitions) else [None]
            for j, pid in enumerate(parts):
                ks = np.array([ad.k_partition(i, pid) if pid is not None else ad.k_scalar(i) for i in range(ad.n)])
                if pid is not None:
                    ks = np.where(ad.inclusion()[:, j], ks, np.nan)
                ax.plot(ev, ks, "o-", ms=3, lw=0.8, color=cmap(j % 10), label=str(pid) if pid is not None else "k")
            bi, _ = ad.best()
            if bi >= 0:
                ax.axvline(bi + 1, color="#009E73", lw=1.0, ls="--", label="best eval")
            if ad.n_init and ad.n > ad.n_init:
                ax.axvline(ad.n_init + 0.5, color="#999999", ls=":", lw=0.8)
            ax.set_xlabel("Evaluation")
            ax.set_ylabel("k_klip")
            ax.legend(loc="best", ncol=3)
            ax.set_title(f"{ad.run_name} Annulus {ad.annulus + 1}: k History per Partition", loc="left")
            pdf.savefig(fig)
    return out_pdf


# ----------------------------------------------------------------------------
# calibration / validation / intro
# ----------------------------------------------------------------------------
def render_calibration(ad: AnnulusData, info: Dict[str, Any], out: str, clean: Optional[np.ndarray] = None,
                       inj: Optional[np.ndarray] = None, sources=None, per_source=None, clean_per_source=None,
                       cmap: str = "inferno", target=(4.0, 6.0)) -> str:
    """near2m_calshow: default-config clean / injected images with the sources marked,
    the k-scan curve (chosen k marked) and the contrast-trial table."""
    with _rc():
        fig = Figure(figsize=(12.0, 4.8))
        FigureCanvasAgg(fig)
        gs = GridSpec(2, 4, figure=fig, width_ratios=[1.2, 1.2, 1, 1.1], left=0.05, right=0.98, top=0.86, bottom=0.12,
                      wspace=0.35, hspace=0.6)
        note = None if inj is not None else "no images (seed eval not run)"
        draw_image(fig.add_subplot(gs[:, 0]), clean, ad, "Default Config -- Clean (No Injection)", cmap,
                   sources=sources, labels=clean_per_source, note=note)
        draw_image(fig.add_subplot(gs[:, 1]), inj, ad, "Default Config -- Injected (Per-Source Metric)", cmap,
                   sources=sources, labels=per_source, note=note)
        ax = fig.add_subplot(gs[0, 2:])
        ks = info.get("kscan")
        if ks:
            kv = np.array([np.nan if v is None else v for v in ks], float)
            kk = np.arange(1, kv.size + 1)
            ax.plot(kk, kv, "o-", ms=3, lw=1.0, color=PHASE_COLORS["tpe"])
            kd = info.get("k_default")
            if kd:
                ax.axvline(kd, color=VALID_COLOR, ls="--", lw=1.0, label=f"chosen k = {kd}")
                ax.legend(loc="lower right")
            ax.set_xlabel("k_klip")
            ax.set_ylabel("Raw Score")
            ax.set_title("k-Scan of the Default Config", loc="left")
        else:
            ax.text(0.5, 0.5, "no k-scan (k fixed or scan disabled)", ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
        ax = fig.add_subplot(gs[1, 2:])
        trials = info.get("trials", [])
        lines = ["trial   contrast    median S/N   values"]
        for t, tr in enumerate(trials):
            vals = ", ".join(_fnum(None if v is None else float(v)) for v in tr.get("values", []))
            lines.append(f"{t + 1:>5d}   {tr.get('contrast', np.nan):.3e}   {_fnum(tr.get('snr')):>8s}     [{vals}]")
        lines.append("")
        lines.append(f"target window {target[0]:.1f} - {target[1]:.1f}   forced = {info.get('forced', 0) or 0:g}")
        lines.append(f"final contrast {info.get('contrast', np.nan):.3e}   median S/N {_fnum(info.get('snr'))}")
        panel_text(ax, lines, fontsize=7.5)
        ax.set_title("Contrast-Targeting Trials", loc="left")
        fig.suptitle(f"{ad.run_name}: Injection-Contrast Calibration -- Annulus {ad.annulus + 1}/{ad.nann}  "
                     f"[{ad.inrad:.1f}, {ad.outrad:.1f}] px   Metric: {ad.metric_name}", fontsize=10)
        fig.savefig(out)
    return out


def render_validation(ad: AnnulusData, table: List[Dict[str, Any]], out: str, inj: Optional[np.ndarray] = None,
                      clean: Optional[np.ndarray] = None, sources=None, cmap: str = "inferno",
                      winner_eval: Optional[int] = None, per_source=None, fm: Optional[np.ndarray] = None,
                      fresh: Optional[Tuple[float, float, int]] = None,
                      final: Optional[Dict[str, Any]] = None) -> str:
    """Validation panel: per candidate the search score (hollow) vs the validated
    median (filled) with the trial spread; committed winner thumbnails (the injected
    one labeled with the committed trial's raw per-source S/N) and, when the KLIP-FM
    cross-check ran, the forward-model response image.  ``fresh = (median, election median,
    n)``: the winner's median on ``n`` fresh draws, its validated score, drawn as a star.
    ``final``: the final round's record (``AnnulusResult.final_round``), its medians on
    common draws drawn as diamonds."""
    with _rc():
        fig = Figure(figsize=(12.0, 5.6))
        FigureCanvasAgg(fig)
        gs = GridSpec(1, 4, figure=fig, width_ratios=[1.6, 1.2, 1, 1], left=0.05, right=0.98, top=0.86, bottom=0.14, wspace=0.35)
        ax = fig.add_subplot(gs[0, 0])
        if not table:
            ax.text(0.5, 0.5, "no validation (n_valid = 0)", ha="center", va="center", transform=ax.transAxes)
        for ci, row in enumerate(table):
            s = row.get("search_score")
            v = row.get("validated_score")
            tr = np.array([np.nan if t is None else t for t in row.get("trials", [])], float)
            e = int(row.get("eval_index", -1))
            is_win = winner_eval is not None and e == winner_eval
            ax.scatter([ci], [s], s=50, facecolor="none", edgecolor=PHASE_COLORS["tpe"], lw=1.3, zorder=3,
                       label="search score (upward-biased)" if ci == 0 else None)
            if np.isfinite(tr).any():
                ax.scatter(np.full(tr.size, ci) + 0.12, tr, s=10, color="#999999", zorder=2,
                           label="validation trials (raw metric)" if ci == 0 else None)
            if v is not None and np.isfinite(v):
                ax.scatter([ci], [v], s=80 if is_win else 50, color=VALID_COLOR, edgecolor="black" if is_win else "none",
                           lw=1.2, zorder=4, label=VALID_LABEL if ci == 0 else None)
                ax.annotate("", xy=(ci, v), xytext=(ci, s), arrowprops=dict(arrowstyle="->", color="#777777", lw=0.7))
            else:
                ax.scatter([ci], [s], marker="x", color="#d62728", s=40, zorder=5)
            if is_win and fresh is not None and fresh[0] is not None and np.isfinite(fresh[0]):
                ax.scatter([ci - 0.12], [fresh[0]], marker="*", s=140, color=VALID_COLOR, edgecolor="black", lw=0.8,
                           zorder=6, label=f"winner on {int(fresh[2])} fresh draws")
        f_rows = [r for r in ((final or {}).get("rows") or []) if r.get("final_score") is not None]
        for j, fr in enumerate(f_rows):
            ax.scatter([int(fr["candidate"]) - 0.24], [float(fr["final_score"])], marker="D", s=34, color=FINAL_COLOR,
                       edgecolor="black" if int(fr["candidate"]) == int(final.get("winner_candidate", -1)) else "none",
                       lw=0.9, zorder=5,
                       label=f"final round: median on {int(final.get('n_draws', 0))} common draws" if j == 0 else None)
        ax.set_xticks(range(len(table)))
        ax.set_xticklabels([f"cand {c + 1}\neval {int(r.get('eval_index', -1)) + 1}"
                            + ("\n(winner)" if winner_eval is not None and int(r.get("eval_index", -1)) == winner_eval else "")
                            for c, r in enumerate(table)])
        ax.set_xlim(-0.6, max(len(table) - 1, 0) + 0.6)
        ax.set_ylabel(f"Score  [{ad.metric_name}]")
        ax.set_title("Search vs Validated Score per Candidate", loc="left")
        ax.legend(loc="best")
        ax2 = fig.add_subplot(gs[0, 1])
        lines = ["cand  eval   search   valid    trials"]
        for ci, row in enumerate(table):
            tr = ", ".join(_fnum(None if t is None else float(t), 1) for t in row.get("trials", []))
            lines.append(f"{ci + 1:>4d}  {int(row.get('eval_index', -1)) + 1:>4d}   {_fnum(row.get('search_score')):>6s}   "
                         f"{_fnum(row.get('validated_score')):>6s}   [{tr}]")
        lines.append("")
        if f_rows:
            lines.append("winner = argmax median on the final round's")
            lines.append("common draws.  The search maximum is optimistic.")
            lines.append(f"final round: the best {len(f_rows)} on {int(final.get('n_draws', 0))} common draws,")
            lines.append(f"cand {int(final.get('winner_candidate', -1)) + 1} elected"
                         + ("" if int(final.get("winner_candidate", -1)) == int(final.get("first_round_winner", -1))
                            else f" (first round: cand {int(final.get('first_round_winner', -1)) + 1})"))
        else:
            lines.append("winner = argmax validated median; the search")
            lines.append("maximum is optimistic (best of noisy draws).")
        if fresh is not None and fresh[0] is not None and np.isfinite(fresh[0]):
            lines.append(f"winner on {int(fresh[2])} fresh draws: {_fnum(fresh[0])}")
            lines.append(f"(elected at {_fnum(fresh[1])}, the largest of the")
            lines.append("medians, so high on its own draws)")
        panel_text(ax2, lines, fontsize=7)
        draw_image(fig.add_subplot(gs[0, 2]), inj, ad, "Winner: Committed Injected Trial (Raw S/N)", cmap,
                   sources=sources, labels=per_source, note=None if inj is not None else "no committed image")
        if fm is not None:
            sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 3], hspace=0.5)
            draw_image(fig.add_subplot(sub[0]), clean, ad, "Winner: Clean Reduction", cmap,
                       note=None if clean is not None else "no clean image")
            draw_image(fig.add_subplot(sub[1]), fm, ad, "Winner: KLIP-FM Response (Test Spiral)", cmap,
                       flatten=False, vrange=_fm_range(fm))
        else:
            draw_image(fig.add_subplot(gs[0, 3]), clean, ad, "Winner: Clean Reduction", cmap,
                       note=None if clean is not None else "no clean image")
        fig.suptitle(f"{ad.run_name}: Validation -- Annulus {ad.annulus + 1}/{ad.nann}", fontsize=10)
        fig.savefig(out)
    return out


def render_intro(setup: Dict[str, Any], out: str, size=(16.0, 10.0), dpi: int = 110) -> str:
    """Title card (the calm replacement of near2m_intro_frame): run setup summary."""
    cfg = setup.get("config", {}) or {}
    space = setup.get("space", {}) or {}
    with _rc():
        fig = Figure(figsize=size, dpi=dpi, facecolor="#101418")
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        ax.set_axis_off()
        name = os.path.basename(os.path.abspath(setup.get("run_dir", "run")))
        ax.text(0.5, 0.80, "KLIP-TPE", ha="center", va="center", fontsize=44, color="#e8e8e8", weight="bold")
        ax.text(0.5, 0.70, f"{name}", ha="center", va="center", fontsize=20, color="#9ecae1")
        edges = cfg.get("ann_edges", [])
        red = setup.get("reducer", {}) or {}
        parts = space.get("partitions", [])
        zs = _cfg_zones(cfg)
        lines = [
            f"annuli: {max(len(edges) - 1, 1)}   edges (px): {', '.join(f'{e:g}' for e in edges)}" if not zs else
            f"annuli: {len(zs)}   edges (px): {', '.join(f'{e:g}' for e in edges)}   and "
            + ", ".join(f"{a:g}-{b:g}" for a, b in (cfg.get("ann_extra") or [])),
            f"search: {cfg.get('search_mode', '?')}   n_iter {cfg.get('n_iter')}   n_init {cfg.get('n_init')}   gamma {cfg.get('gamma')}",
            f"reducer: {red.get('name', '?')}   partitions: {', '.join(parts) if parts else 'single'}   selection: {space.get('selection')}",
            f"searched: {', '.join(sorted({(p.get('base') or p['name']) for p in space.get('params', [])}))}",
            f"metric: {(setup.get('objective', {}) or {}).get('metric', {}).get('name', '?')}"
            f"{'  (clean-subtracted)' if (setup.get('objective', {}) or {}).get('clean_subtract') else ''}",
            f"seed {cfg.get('seed')}   {_dt.datetime.now().strftime('%Y-%m-%d %H:%M')}",
        ]
        ax.text(0.5, 0.45, "\n".join(lines), ha="center", va="center", fontsize=14, color="#d0d0d0",
                family="monospace", linespacing=1.7)
        ax.text(0.5, 0.12, "search scores shown in the movie are upward-biased; the validated winner is marked at the end of each annulus",
                ha="center", va="center", fontsize=11, color="#f0a35e")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        fig.savefig(out, facecolor=fig.get_facecolor())
    return out


# ----------------------------------------------------------------------------
# the step panel
# ----------------------------------------------------------------------------
@dataclass
class StepImages:
    """Images and labels of one step panel.

    Attributes
    ----------
    cur_clean : ndarray or None, default None
        The current evaluation's clean reduction.
    cur_inj : ndarray or None, default None
        The current evaluation's injected reduction.
    best_inj : ndarray or None, default None
        The best evaluation's injected reduction, or on an annulus' last frame the winner's committed
        trial.
    best_clean : ndarray or None, default None
        The best evaluation's clean reduction.
    best_index : int, default -1
        Index of the best evaluation, -1 for the history's best.
    best_sources : list of tuple of 3 floats or None, default None
        Sources injected into ``best_inj``, ``(rho, theta, contrast)``, when they are not the ones the
        history holds at ``best_index``, such as the validation trial's fresh draw.
    best_labels : list or None, default None
        Values of ``best_sources``, each circle's label.
    best_trial : str or None, default None
        Name of the trial ``best_inj`` shows when ``best_sources`` are not the history's, such as
        "validation trial", which the best cells' titles then carry.
    note : str or None, default None
        Note written in every image cell.
    fm_image : ndarray or None, default None
        The KLIP-FM response, the preview at the best or the winner's cross-check.
    fm_unavailable : str or None, default None
        Why ``fm_image`` stays empty for the whole run, such as a backend without KLIP-FM.
    fm_sources : list of tuple of 3 floats or None, default None
        Sources of ``fm_image``.
    fm_label : str, default "KLIP-FM response"
        Title of the KLIP-FM cell.
    cur_label : str or None, default None
        Title of the current cells in place of "Ann i/n  Eval e/N".
    stitch_clean : ndarray or None, default None
        The stitch in the stitched cells, the running stitch over more than one annulus.  None shows the
        best images, as annulus 1 does.
    stitch_inj : ndarray or None, default None
        The injected stitch.
    stitch_sources : list of tuple of 3 floats or None, default None
        Sources of ``stitch_inj``.
    stitch_edges : list of float or None, default None
        Radii of the stitch's tile edges, in pixels (its ``EDGES`` header), by which the stitched
        cells are scaled (``stitch_scale``).  None stretches by one sigma.
    stitch_scale : {"radial", "tile", "one"} or None, default None
        How the stitched image cells are scaled (:func:`_stitch_cells`): the noise put on one power
        law in radius, each tile over its own sigma, or one stretch.  None takes
        :data:`STITCH_SCALE`.  The S/N cells are the stitch's own in every case.
    stitch_label : str, default "Stitched Best"
        Name of the stitched cells, "Final Stitch" on the run's last frame.
    inj_model : ndarray or None, default None
        The injected-PSF model of the best evaluation's sources, the IDL predecessor's ``disp_injmdl``.
    inj_model_note : str or None, default None
        What the injected-PSF cell says without a model.
    cur_override : dict or None, default None
        ``sources``, ``per_source``, ``raw_per_source``, ``clean_per_source``, ``score`` and ``raw`` of a
        validation trial shown in the current cells.
    cur_noise : ndarray or None, default None
        The current images' expected noise, which their S/N maps take (``RunConfig.snr_noise``).
    best_noise : ndarray or None, default None
        The best images' expected noise.
    stitch_noise : ndarray or None, default None
        The stitch's expected noise.
    """
    cur_clean: Optional[np.ndarray] = None
    cur_inj: Optional[np.ndarray] = None
    best_inj: Optional[np.ndarray] = None
    best_clean: Optional[np.ndarray] = None
    best_index: int = -1
    #: sources that were injected into ``best_inj``, when they are NOT the ones the history
    #: holds at ``best_index``.  The best cells used to circle ``ad.sources[best_index]``
    #: while the image came from a different bookkeeping path, and the two part company
    #: whenever the picture is the winner's *committed* trial: validation re-scores the
    #: elected config on FRESH injections, so ``annulus01/best_inj.fits`` carries the
    #: validation positions while the history at that index carries the search ones.  On the
    #: annulus-done frame -- the one that stays on screen and is what a notebook shows at the
    #: end -- that drew every circle rotated by the azimuth step between the two draws
    #: (19.5 deg, ~5 px at 0.4"), which reads as a placement bug and is not one.  Pass the
    #: image's own sources here and the cells circle what is actually in the picture.
    best_sources: Optional[List[Tuple[float, float, float]]] = None
    best_labels: Optional[List[Any]] = None        # per-source values that go with best_sources
    #: what the best cells' picture is when ``best_sources`` are not the history's at
    #: ``best_index`` (the annulus-done frame: ``"validation trial"``).  The S/N cell's title
    #: then gives the statistic of the values circled in the picture, under this name, and
    #: not that evaluation's search score: the README run's finished frame (2026-11-10) read
    #: "Best mean S/N orig 12.12 / corr 11.41" over two sources circled 10.0 and 10.5.
    best_trial: Optional[str] = None
    note: Optional[str] = None
    fm_image: Optional[np.ndarray] = None          # KLIP-FM response (preview at the best, or the winner's cross-check)
    #: why ``fm_image`` will stay empty for the WHOLE run (a backend with no KLIP-FM), so the
    #: cell can say so instead of promising a model "(after 1st best)" that never comes
    fm_unavailable: Optional[str] = None
    fm_sources: Optional[List[Tuple[float, float, float]]] = None
    fm_label: str = "KLIP-FM Response"
    cur_label: Optional[str] = None                # title prefix of the current cells (default "Eval N")
    stitch_clean: Optional[np.ndarray] = None      # running stitch (multi-annulus); None = the best images (annulus 1)
    stitch_inj: Optional[np.ndarray] = None
    stitch_sources: Optional[List[Tuple[float, float, float]]] = None
    #: radii of the stitch's tile edges (px, its ``EDGES`` header): the stitched cells show each
    #: tile at its own robust sigma (:func:`_per_tile_sigma`); None stretches by one sigma
    stitch_edges: Optional[List[float]] = None
    #: how the stitched image cells are scaled (:func:`_stitch_cells`); None takes STITCH_SCALE
    stitch_scale: Optional[str] = None
    #: what the stitched cells are called: "Stitched Best" (the running stitch, the IDL
    #: predecessor's name) or "Final Stitch" (the run's last frame, :meth:`LiveDisplay.on_finish`)
    stitch_label: str = "Stitched Best"
    inj_model: Optional[np.ndarray] = None         # injected-PSF model image of the best eval (IDL disp_injmdl)
    inj_model_note: Optional[str] = None           # what the injected-PSF cell says without one
    cur_override: Optional[Dict[str, Any]] = None  # validation trials: sources / per_source / raw_per_source /
    cur_noise: Optional[np.ndarray] = None         # expected noise of the current images (S/N maps)
    best_noise: Optional[np.ndarray] = None        # of the best images
    stitch_noise: Optional[np.ndarray] = None      # of the stitch
                                                   # clean_per_source / score / raw of the current cells


def _live_curve_info(clean: Optional[np.ndarray], ad: AnnulusData, i: int) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Per-eval 5-sigma contrast preview from this eval's sources.

    Returns ``(curve, reason)``: the curve dict (``r_as, curve, sample_r, sample_c``)
    or ``None`` with a one-line reason for the panel.  Like the IDL preview it needs
    only **two** positive per-source values: :func:`products.contrast_curve` fits a
    smooth ``K(r)`` for >= 3 samples, so with 2 the throughput is taken as the median
    ``K`` of the samples (``throughput_fit``'s own rule for < 3 points).

    Real companions (``ad.known``) are kept out of the noise rings, as in the run's own
    curve.  Without that, HD 95086 b put a spike in tutorial 02's preview at 0.62", about
    1.7 times the limit beside it, where the validated curve, which leaves it out, has none."""
    if i < 0 or i >= ad.n:
        return None, "no evaluation yet"
    if clean is None or np.ndim(clean) != 2:
        return None, "no clean image for this eval"
    src = ad.sources[i]
    ps = ad.per_source[i]
    if len(src) < 2:
        return None, f"{len(src)} injected source{'s' if len(src) != 1 else ''} (need >= 2)"
    if len(ps) != len(src):
        return None, f"per-source values missing ({len(ps)} of {len(src)})"
    s = np.array([np.nan if v is None else float(v) for v in ps], float)
    npos = int(np.sum(np.isfinite(s) & (s > 0)))
    if npos < 2:
        return None, f"{npos} of {len(src)} per-source values positive (need >= 2)"
    from .products import contrast_curve, noise_profile
    try:
        r = np.array([float(x[0]) for x in src])
        c = float(ad.contrast[i])
        if not np.isfinite(c) or c <= 0:
            return None, f"injection contrast not positive ({c:g})"
        rin, rout = max(ad.inrad, ad.fwhm), max(ad.outrad, ad.inrad + 2 * ad.fwhm)
        known = [tuple(k) for k in (getattr(ad, "known", None) or ())]
        pm = (ad.extra or {}).get("pixel_mask") if isinstance(ad.extra, dict) else None
        cc = contrast_curve(clean, r, s, c, ad.fwhm, ad.pxscale, rin, rout, known=known, pixel_mask=pm)
        curve = np.asarray(cc.get("curve"), float)
        if not np.isfinite(curve).any():
            # 2 positive samples: median-K throughput instead of the polynomial fit
            g = np.isfinite(r) & np.isfinite(s) & (s > 0)
            sig, rprof = noise_profile(clean, ad.fwhm, rin, rout, known=known, pxscale=ad.pxscale, pixel_mask=pm)
            ok = np.isfinite(sig)
            if ok.sum() < 2:
                return None, "noise profile undefined in this annulus"
            sig_at = np.interp(r[g] / ad.pxscale, rprof[ok], sig[ok])
            K = s[g] * sig_at / c
            K = K[np.isfinite(K) & (K > 0)]
            if K.size < 1:
                return None, "throughput samples not positive"
            cc["curve"] = 5.0 * sig / max(float(np.median(K)), 1e-12)
            cc["K_samples"] = K
            cc["fit"] = "median K (2 samples)"
        out = {k: (np.asarray(v, float).tolist() if not isinstance(v, str) else v) for k, v in cc.items()}
        return out, None
    except Exception as exc:
        return None, f"contrast preview failed: {type(exc).__name__}: {str(exc)[:60]}"


def _live_curve(clean: Optional[np.ndarray], ad: AnnulusData, i: int) -> Optional[Dict[str, Any]]:
    """Per-eval 5-sigma contrast preview (see :func:`_live_curve_info`); ``None`` when
    it cannot be built."""
    return _live_curve_info(clean, ad, i)[0]


def render_step_classic(ad: AnnulusData, i: int, images: StepImages, out_png: Optional[str] = None,
                out_pdf: Optional[str] = None, curves: Sequence[Tuple[str, Dict[str, Any], Dict[str, Any]]] = (),
                elapsed_s: float = np.nan, eta_s: float = np.nan, cmap: str = "inferno", dpi: int = 110,
                fig: Optional[Figure] = None, step_label: str = "", contrast_note: Optional[str] = None,
                timing: Optional[Dict[str, Any]] = None) -> Figure:
    """Draw the earlier klip-tpe live panel, ``style="classic"`` of :func:`render_step`.

    Parameters
    ----------
    ad : AnnulusData
        The annulus.
    i : int
        Index of the current evaluation.
    images : StepImages
        The images and labels.  ``cur_label`` renames the current cells, such as "last eval N" on the
        annulus-done frame.
    out_png : str or None, default None
        PNG to write.
    out_pdf : str or None, default None
        PDF to write.
    curves : sequence of tuple, default ()
        Contrast curves, as ``(label, curve, plot keywords)``.
    elapsed_s : float, default nan
        The run's elapsed time, in seconds.
    eta_s : float, default nan
        Time left for this annulus, in seconds.
    cmap : str, default "inferno"
        Color map of the images.
    dpi : int, default 110
        Resolution.
    fig : Figure or None, default None
        Figure to draw into.  None makes one.
    step_label : str, default ""
        The header line.
    contrast_note : str or None, default None
        What the contrast panel says when no curve can be drawn, such as why the preview is missing.
    timing : dict or None, default None
        ``avg``, ``last``, ``every`` and ``flight`` from the live display.

    Returns
    -------
    fig : Figure
        The figure.
    """
    with _rc():
        if fig is None:
            fig = Figure(figsize=(17.0, 10.5), dpi=dpi)
            FigureCanvasAgg(fig)
        else:
            fig.clf()
        gs = GridSpec(3, 5, figure=fig, width_ratios=[1, 1, 1, 1, 1.6], height_ratios=[1.15, 1.0, 1.0],
                      left=0.035, right=0.99, top=0.93, bottom=0.06, hspace=0.55, wspace=0.32)
        bi = images.best_index if images.best_index >= 0 else ad.best()[0]
        cur_src = ad.sources[i] if 0 <= i < ad.n else []
        cur_ps = ad.per_source[i] if 0 <= i < ad.n else []
        cur_cps = ad.clean_per_source[i] if 0 <= i < ad.n else None
        best_src = ad.sources[bi] if 0 <= bi < ad.n else []
        best_ps = ad.per_source[bi] if 0 <= bi < ad.n else []
        y_i = ad.y[i] if 0 <= i < ad.n else np.nan
        y_b = ad.y[bi] if 0 <= bi < ad.n else np.nan
        b_who = f"Best (Eval {bi + 1})"
        if images.best_sources is not None:        # the image's own injections; see StepImages
            other = not _same_sources(images.best_sources, best_src)
            best_src = list(images.best_sources)
            best_ps = list(images.best_labels or [])
            if other and images.best_trial:        # another trial's picture, with its own values
                b_who = f"Best (Eval {bi + 1}, {_title_case(images.best_trial)})"
                y_b = _label_stat(best_ps)
        note = images.note
        cl = images.cur_label or f"Eval {i + 1}"
        # row 1: images.  A known companion is measured on the CLEAN reductions -- the ones
        # with no injected sources anywhere near it -- so those two cells carry its S/N and
        # the injected cells only circle it.
        k_cur = known_snr(ad, images.cur_clean)
        k_best = known_snr(ad, images.best_clean)
        draw_image(fig.add_subplot(gs[0, 0]), images.cur_clean, ad, f"{cl}: Clean (No Injection)", cmap,
                   sources=cur_src, labels=cur_cps, note=note, known_labels=k_cur)
        d_i = _eval_draws(ad, i) if 0 <= i < ad.n else None
        d_b = _eval_draws(ad, bi) if (0 <= bi < ad.n and images.best_sources is None) else None
        mean_i = f" (Mean of {d_i[0]} Draws, Last Shown)" if d_i else ""
        mean_b = f" (Mean of {d_b[0]} Draws, Last Shown)" if d_b else ""
        draw_image(fig.add_subplot(gs[0, 1]), images.cur_inj, ad,
                   f"{cl}: Injected  Score {_fnum(y_i)}{mean_i}", cmap, sources=cur_src, labels=cur_ps, note=note)
        draw_image(fig.add_subplot(gs[0, 2]), images.best_inj, ad,
                   f"{b_who}: Injected  Score {_fnum(y_b)}{mean_b}", cmap, sources=best_src, labels=best_ps,
                   note=note)
        draw_image(fig.add_subplot(gs[0, 3]), images.best_clean, ad, f"Best (Eval {bi + 1}): Clean", cmap,
                   note=note, known_labels=k_best)
        # row 2: S/N maps + trace
        draw_image(fig.add_subplot(gs[1, 0]), _snr_map(images.cur_inj, ad, cur_src, noise=images.cur_noise), ad,
                   f"{cl}: S/N Map (Injected)", cmap, sources=cur_src, snr=True, note=note)
        draw_image(fig.add_subplot(gs[1, 1]), _snr_map(images.best_inj, ad, best_src, noise=images.best_noise), ad,
                   "Best: S/N Map (Injected)", cmap, sources=best_src, snr=True, note=note)
        panel_trace(fig.add_subplot(gs[1, 2:4]), ad, current=i)
        # row 3
        panel_marginals(fig, gs[2, 0:2], ad, current=i)
        panel_k(fig.add_subplot(gs[2, 2]), ad, current=i)
        sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[2, 3], hspace=0.7)
        panel_inclusion(fig.add_subplot(sub[0]), ad, colorbar=False)
        panel_partition_snr(fig.add_subplot(sub[1]), ad)
        panel_contrast(fig.add_subplot(gs[2, 4]), curves, float(ad.contrast[i]) if 0 <= i < ad.n else np.nan,
                       placeholder=contrast_note)
        # text column (+ the KLIP-FM thumbnail below it when an FM image exists)
        fm_ok = images.fm_image is not None and np.ndim(images.fm_image) == 2 and np.isfinite(images.fm_image).any()
        if fm_ok:
            sub_t = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0:2, 4], height_ratios=[1.8, 1.0], hspace=0.2)
            ax_t = fig.add_subplot(sub_t[0])
            draw_image(fig.add_subplot(sub_t[1]), images.fm_image, ad, images.fm_label, cmap,
                       sources=images.fm_sources, flatten=False, vrange=_fm_range(images.fm_image))
        else:
            ax_t = fig.add_subplot(gs[0:2, 4])
        panel_text(ax_t, _step_text(ad, i, bi, elapsed_s, eta_s, timing))
        ttl = (f"{ad.run_name}   Annulus {ad.annulus + 1}/{ad.nann}  [{ad.inrad:.1f}, {ad.outrad:.1f}] px "
               f"({ad.inrad * ad.pxscale:.2f}-{ad.outrad * ad.pxscale:.2f}\")   Eval {i + 1}/{ad.n_iter}   {step_label}")
        fig.suptitle(ttl, fontsize=11, x=0.035, ha="left")
        fig.text(0.99, 0.965, f"metric: {ad.metric_name}  --  scores are SEARCH scores (upward-biased); validated = raw metric on fresh injections",
                 ha="right", fontsize=7.5, color="#555555")
        if out_png:
            os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
            fig.savefig(out_png, dpi=dpi)
        if out_pdf:
            os.makedirs(os.path.dirname(os.path.abspath(out_pdf)), exist_ok=True)
            fig.savefig(out_pdf)
    return fig


# ----------------------------------------------------------------------------
# IDL-layout live panel (near2m_show)
# ----------------------------------------------------------------------------
def _box(fig, x0, y0, x1, y1):
    return fig.add_axes([x0, y0, x1 - x0, y1 - y0])


def _sq_box(fig, x0, y0, x1, y1):
    """Axes of the largest square (in figure inches) centered in the box (IDL keep_aspect)."""
    fw, fh = fig.get_figwidth(), fig.get_figheight()
    w_in, h_in = (x1 - x0) * fw, (y1 - y0) * fh
    side = min(w_in, h_in)
    w, h = side / fw, side / fh
    return fig.add_axes([x0 + ((x1 - x0) - w) / 2, y0 + ((y1 - y0) - h) / 2, w, h])


def _lbl(v, raw=None) -> Optional[str]:
    """IDL ``near2m_srclbl``: ``raw/corr`` when the pre-subtraction value is known."""
    if v is None or not np.isfinite(v):
        return None
    if raw is not None and np.isfinite(raw):
        return f"{raw:.1f}/{v:.1f}"
    return f"{v:.1f}"


def _eval_draws(ad, k: int) -> Optional[Tuple[int, Optional[float], Optional[float]]]:
    """Evaluation ``k``'s draws when its score is the mean of more than one
    (``RunConfig.n_remeasure``): ``(n, raw, score)``, the count and the last draw's own raw and
    corrected scores.  The panel's images and per-source labels are the last draw's.  None for
    an evaluation of one draw."""
    ex = ad.extra if isinstance(getattr(ad, "extra", None), dict) else {}
    dws = ex.get("draws") or []
    if not 0 <= k < len(dws) or not isinstance(dws[k], dict):
        return None
    ds = list(dws[k].get("draw_scores") or [])
    if len(ds) < 2:
        return None
    dr = list(dws[k].get("draw_raw_scores") or [])
    raw = dr[-1] if len(dr) == len(ds) else None
    return len(ds), (None if raw is None else float(raw)), (None if ds[-1] is None else float(ds[-1]))


def _snr_title(who: str, raw: float, y: float, nsrc: int, draws) -> str:
    """A S/N cell's title.  A draw's score is the median of its sources' values (the mean of
    two), and an evaluation of several draws (:func:`_eval_draws`) scores the mean of its
    draws' scores, so the title says which, the values on a second line.  The images are the
    last draw's, which :func:`_draw_caption` names in the cell."""
    stat = ("Mean" if nsrc == 2 else "Median") if nsrc > 1 else ""
    both = np.isfinite(raw) and np.isfinite(y)
    if draws is None:
        head = f"{who} {stat} S/N" if stat else f"{who} S/N"
        if both:
            return f"{head}  orig {raw:.2f} / corr {y:.2f}"
        return f"{head} = {y:.2f}" if np.isfinite(y) else f"{who} SNR"
    head = f"{who} S/N, Mean of {draws[0]} Draws" + (f"' {stat}s" if stat else "")
    if both:
        return f"{head}\norig {raw:.2f} / corr {y:.2f}"
    return f"{head}\n{y:.2f}" if np.isfinite(y) else head


def _draw_caption(draws) -> Optional[str]:
    """``shown: draw 3 of 3, 2.8/1.5``: which draw the cell's image and labels are, and its own
    score (raw/corr, as the labels), for an evaluation of several draws."""
    if draws is None:
        return None
    n, raw, y = draws
    lab = _lbl(y, raw) if y is not None else None
    return f"shown: draw {n} of {n}" + (f", {lab}" if lab else "")


def _sma(y: np.ndarray, m: np.ndarray, w: int) -> np.ndarray:
    """Trailing mean of the last ``w`` finite values of ``y`` within mask ``m`` (IDL SMA)."""
    out = np.full(y.size, np.nan)
    for i in range(y.size):
        v = y[:i + 1][m[:i + 1] & np.isfinite(y[:i + 1])]
        if v.size:
            out[i] = v[-w:].mean()
    return out


def _below_note(ax, color) -> None:
    """One note on a convergence panel whose draw bars are cut at its bottom: the triangle
    that marks each of them (:func:`klip_tpe.plots.draw_ranges`) and what it means."""
    ax.scatter([0.015], [0.93], marker="v", s=9, color=color, lw=0, transform=ax.transAxes, clip_on=False, zorder=6)
    ax.text(0.028, 0.93, "draw below the axis", transform=ax.transAxes, fontsize=5.5, color=color, va="center",
            ha="left", zorder=6, bbox=dict(boxstyle="square,pad=0.15", fc=ax.get_facecolor(), ec="none", alpha=0.7))


def panel_convergence_idl(ax, ad: AnnulusData, current: Optional[int] = None):
    """IDL convergence panel: gray hollow = warm-up/explore, TPE / local filled, running
    best (fg), SMA20/SMA50 of the guided evals, SMA20 of the random ones, best circled."""
    n = ad.n
    y = ad.y
    ev = np.arange(n)
    ph = np.array(ad.phases) if n else np.array([], str)
    rnd = np.array([_is_random_phase(p) for p in ph], bool)
    loc = (ph == "local") & ~rnd
    tpe = ~rnd & ~loc
    cm = matplotlib.colormaps.get_cmap(SCORE_CMAP)
    c_tpe, c_loc, c_s20, c_s50 = cm(0.35), cm(0.55), cm(0.80), cm(0.97)
    fg = _fg()
    n_bars, dlo, dhi = 0, np.inf, -np.inf
    if n:
        fin = y[np.isfinite(y)]
        # The bottom comes from the scores alone, 0 in a floored run (Kevin Wagner,
        # 2026-11-01: one low draw squashed the scores), and the draws' bars are cut there.
        lo = min(float(fin.min()), 0.0) if fin.size else 0.0
        # Under the points when n_remeasure > 1: the min-to-max span of the draws each
        # trial's score is the mean of.  This panel is the one render_step draws -- panel_trace
        # belongs to render_step_classic -- so the bars have to be added here too or the live
        # window and the step PDFs show a mean with no indication of what it is a mean of.
        try:
            from .plots import draw_ranges
            _dw = list((ad.extra or {}).get("draws") or [])
            _ds = [(d or {}).get("draw_scores") if isinstance(d, dict) else None
                   for d in (_dw + [None] * max(0, n - len(_dw)))][:n]
            _cols = [("#9a9a9a" if r else (c_loc if l else c_tpe)) for r, l in zip(rnd, loc)]
            n_bars = draw_ranges(ax, ev, _ds, colors=_cols, label="", floor=lo)
            flat = [float(v) for d in _ds for v in (d or []) if v is not None and np.isfinite(v)]
            if flat:
                dlo, dhi = min(flat), max(flat)
        except Exception:
            n_bars = 0
        sma20, sma50, smag = _sma(y, ~rnd, 20), _sma(y, ~rnd, 50), _sma(y, rnd, 20)
        g = np.isfinite(sma20)
        slope = np.nan
        if g.sum() >= 2:
            idx = np.where(g)[0][-20:]
            slope = np.polyfit(ev[idx], sma20[idx], 1)[0]
        sstr = "n/a" if not np.isfinite(slope) else f"{slope:+.3f}"
        ax.set_title(f"TPE Convergence  (SMA20 Slope {sstr}/eval)  [{ad.metric_name}]", fontsize=7.5)
        # unclipped: a floored trial sits on the bottom edge
        if rnd.any():
            ax.scatter(ev[rnd], y[rnd], s=12, facecolor="none", edgecolor="#9a9a9a", lw=0.7, clip_on=False)
        if tpe.any():
            ax.scatter(ev[tpe], y[tpe], s=12, color=c_tpe, lw=0, clip_on=False)
        if loc.any():
            ax.scatter(ev[loc], y[loc], s=12, color=c_loc, lw=0, clip_on=False)
        ax.plot(ev, ad.running_best(), color=fg, lw=1.6)
        ax.plot(ev, smag, color="#777777", lw=1.4, ls="--")
        ax.plot(ev, sma20, color=c_s20, lw=1.4)
        ax.plot(ev, sma50, color=c_s50, lw=1.4, ls="--")
        bi, bs = ad.best()
        if bi >= 0:
            ax.scatter([bi], [bs], s=110, facecolor="none", edgecolor="#00d000", lw=1.6, zorder=5)
        if current is not None and 0 <= current < n and np.isfinite(y[current]):
            ax.scatter([current], [y[current]], s=60, marker="s", facecolor="none", edgecolor=CUR_COLOR, lw=1.0, zorder=5)
        hi = float(fin.max()) * 1.1 if fin.size else 1.0
        if n_bars:                      # the bars' tops stay in
            hi = max(hi, float(dhi) * 1.02)
        if hi <= lo:
            hi = lo + 1.0
        ax.set_ylim(lo, hi)
        if n_bars and dlo < lo:
            _below_note(ax, fg)
        if ad.n_init and n > ad.n_init:
            ax.axvline(ad.n_init - 0.5, color="#777777", ls=":", lw=0.7)
    else:
        ax.set_title("TPE Convergence", fontsize=7.5)
        lo, hi = 0.0, 1.0
    ax.set_xlim(-0.5, max(n - 1, 0) + 0.5 if n < 2 else n - 0.5)
    ax.set_xlabel("Evaluation")
    nsrc = len(ad.sources[-1]) if (n and ad.sources and ad.sources[-1]) else 0
    ax.set_ylabel(f"{'Mean' if nsrc == 2 else 'Median'} S/N")
    # color-coded flowing legend (IDL): one word per series
    x = 0.01
    series = [("warm-up/explore ", "#9a9a9a"), ("TPE ", c_tpe), ("local ", c_loc), ("SMA20 ", c_s20),
              ("SMA50 ", c_s50), ("random SMA20", "#9a9a9a")]
    if n_bars:
        nd = max((len(d.get("draw_scores") or []) for d in ((ad.extra or {}).get("draws") or [])
                  if isinstance(d, dict)), default=0)
        series.append((f"  | bars: min-max of {nd}" if nd else "  | bars: draw min-max", "#8a8a8a"))
    for txt, col in series:
        t = ax.text(x, 0.02, txt, transform=ax.transAxes, color=col, fontsize=6.3, va="bottom")
        try:
            ax.figure.canvas.draw()
            bb = t.get_window_extent().transformed(ax.transAxes.inverted())
            x = bb.x1
        except Exception:
            x += 0.16
    return (lo, hi)


def panel_snrhist_h(ax, ad: AnnulusData, yr):
    """IDL ``near2m_snrhist_h``: rotated marginal score histogram sharing the convergence
    panel's y-range; gray = random, color = TPE / local, Gaussian fits."""
    ax.set_title("S/N Dist", fontsize=7.5)
    v = ad.valid
    ax.set_ylim(*yr)
    ax.set_yticklabels([])
    ax.set_xlabel("Fraction of Evals")
    if v.sum() < 2:
        return
    y = ad.y[v]
    ph = np.array(ad.phases)[v]
    rnd = np.array([_is_random_phase(p) for p in ph])
    cm = matplotlib.colormaps.get_cmap(SCORE_CMAP)
    groups = [("random", rnd, "#9a9a9a"), ("local", (ph == "local") & ~rnd, cm(0.55)), ("TPE", ~rnd & (ph != "local"), cm(0.35))]
    edges = np.linspace(yr[0], yr[1], 17)
    bw = edges[1] - edges[0]
    fmax = 0.0
    for name, m, col in groups:
        if not m.any():
            continue
        h, _ = np.histogram(y[m], bins=edges)
        frac = h / max(m.sum(), 1)
        fmax = max(fmax, float(frac.max()))
        ax.barh(0.5 * (edges[1:] + edges[:-1]), frac, height=bw * 0.9, color=col, alpha=0.75 if name == "random" else 0.9, lw=0)
        if m.sum() >= 3:
            mu, sd = float(np.mean(y[m])), float(np.std(y[m], ddof=1))
            if sd > 0:
                yg = np.linspace(yr[0], yr[1], 120)
                ax.plot(bw / (sd * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((yg - mu) / sd) ** 2), yg, color=col, lw=0.9)
            ax.axhline(mu, color=col, ls="--", lw=0.7)
    ax.set_xlim(0, max(fmax * 1.12, 0.05))
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))


def _num(v) -> np.ndarray:
    """A curve's list as floats, None as NaN."""
    return np.array([np.nan if x is None else x for x in v], float)


def panel_contrast_idl(ax, curves, contrast: float, placeholder: Optional[str] = None):
    """IDL ``near2m_cpanel``: SNR=5 contrast (fg, solid) with the KLIP-FM cross-check dashed green.
    A curve with ``p16`` / ``p84`` gets its band, shaded.

    The injection grid's curves (``injection grid ...``, one per annulus) are points: the median
    over position angle at each separation, with its 16-84 % as a bar, and one line joins the
    points of every annulus in order of separation.  A narrow annulus' grid has one separation,
    which a line and a band alone do not draw (a user's note of 2026-11-10)."""
    grid = any(lab.startswith("injection grid") for lab, cc, _ in curves if cc)
    ax.set_title("SNR=5 Contrast (Injection Grid)" if grid else "SNR=5 Contrast (Inj-Calibrated)", fontsize=7.5)
    any_c = False
    pts = []                                # the injection grid's points: (r, median, p16, p84)
    for lab, cc, st in curves:
        if not cc:
            continue
        r = _num(cc.get("r_as", []))
        c = _num(cc.get("curve", []))
        if r.size and np.isfinite(c).any() and (c[np.isfinite(c)] > 0).any():
            if lab.startswith("injection grid") and c.size == r.size:
                lo = hi = np.full(r.size, np.nan)
                if cc.get("p16") is not None and cc.get("p84") is not None \
                        and len(cc["p16"]) == len(cc["p84"]) == r.size:
                    lo, hi = _num(cc["p16"]), _num(cc["p84"])
                ok = np.isfinite(r) & np.isfinite(c) & (c > 0)
                pts.append(np.stack([r[ok], c[ok], lo[ok], hi[ok]]))
                any_c = True
                continue
            fm = "KLIP-FM" in lab
            this = lab.startswith("this eval") or lab.startswith("eval ")
            col = "#3cb44b" if fm else ("#8a8a8a" if this else _fg())
            if cc.get("p16") is not None and cc.get("p84") is not None and len(cc["p16"]) == r.size:
                lo = np.array([np.nan if v is None else v for v in cc["p16"]], float)
                hi = np.array([np.nan if v is None else v for v in cc["p84"]], float)
                ok = np.isfinite(lo) & np.isfinite(hi) & (lo > 0) & (hi > 0)
                if ok.sum() >= 2:
                    ax.fill_between(r[ok], lo[ok], hi[ok], color=col, alpha=0.22, lw=0)
            ax.plot(r, np.where(c > 0, c, np.nan), color=col,
                    ls="--" if (fm or this) else "-", lw=1.3 if fm else (0.9 if this else 1.5))
            any_c = True
    if pts:
        r, c, lo, hi = np.concatenate(pts, axis=1)
        o = np.argsort(r, kind="stable")
        r, c, lo, hi = r[o], c[o], lo[o], hi[o]
        col = _fg()
        if r.size >= 2:
            ax.plot(r, c, color=col, ls="-", lw=1.2, zorder=2)
        bar = np.isfinite(lo) & np.isfinite(hi) & (lo > 0) & (hi > 0)
        if bar.any():
            ax.errorbar(r[bar], c[bar], yerr=[np.clip(c[bar] - lo[bar], 0, None), np.clip(hi[bar] - c[bar], 0, None)],
                        fmt="o", ms=3.5, color=col, ecolor=col, elinewidth=0.9, capsize=2.0, zorder=3)
        if (~bar).any():
            ax.plot(r[~bar], c[~bar], "o", ms=3.5, color=col, zorder=3)
    if any_c:
        ax.set_yscale("log")
        if np.isfinite(contrast) and contrast > 0:
            ax.axhline(contrast, color="#777777", ls=":", lw=0.7)
        if grid:
            # room above the points and their bars for the labels in the top right corner
            y0, y1 = ax.get_ylim()
            if 0 < y0 < y1:
                ax.set_ylim(y0, y1 * (y1 / y0) ** 0.4)
        if any("KLIP-FM" in lab for lab, cc, _ in curves if cc):
            # beside the grid's label on the finished frame, where the falling curves leave room;
            # at the foot of the panel the KLIP-FM curve ran through it at the outer edge
            if grid:
                ax.text(0.98, 0.84, "green dashed = KLIP-FM", transform=ax.transAxes, ha="right", va="top",
                        color="#3cb44b", fontsize=6.5)
            else:
                ax.text(0.98, 0.04, "green dashed = KLIP-FM", transform=ax.transAxes, ha="right", color="#3cb44b",
                        fontsize=6.5)
        if any(lab.startswith(("this eval", "eval ")) for lab, cc, _ in curves if cc):
            ax.text(0.98, 0.12, "gray dashed = this eval", transform=ax.transAxes, ha="right", color="#8a8a8a", fontsize=6.5)
        if grid:
            # top right: the curves fall with separation, so that corner stays clear
            ax.text(0.98, 0.92, "points = injection grid, bars 16-84 % over PA",
                    transform=ax.transAxes, ha="right", va="top", color=_fg(), fontsize=6.5)
    else:
        msg = placeholder or "after first best..."
        ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, fontsize=6.5, color="#888888", wrap=True)
    ax.set_xlabel('Separation (")')
    ax.set_ylabel("SNR=5 Contrast")


#: decimals a BEST / TEST line gives a parameter that two significant digits cannot tell apart:
#: the frame-correlation cut, which the search sets between 0.990 and 0.997 (MWC 758 ALES
#: session, 2026-11-03)
VEC_DECIMALS = {"corr_thresh": 4}


def _cv(v, base: Optional[str] = None) -> str:
    """Compact value for the BEST/TEST vectors: ints as ints, else 2 significant digits, or
    for ``base`` in :data:`VEC_DECIMALS` its decimals (``corr 0.9933``)."""
    if v is None or not np.isfinite(v):
        return "-"
    nd = VEC_DECIMALS.get(base) if base else None
    if nd is not None:
        return f"{float(v):.{int(nd)}f}"
    if abs(v - round(v)) < 1e-6:
        return str(int(round(v)))
    return f"{v:.2g}"


def _counts(vals, base: Optional[str] = None) -> str:
    """``14 x11, - x9``: each value once, in the order it first comes, with how many times."""
    order: List[str] = []
    n: Dict[str, int] = {}
    for v in vals:
        s = _cv(v, base)
        if s not in n:
            order.append(s)
            n[s] = 0
        n[s] += 1
    return ", ".join(s if n[s] == 1 else f"{s} x{n[s]}" for s in order)


def _parts_text(partitions: Sequence[Any], selected: Sequence[Any]) -> Tuple[str, str]:
    """``("g00 g02 g10 g12-g19", " (11/20)")``: the selected partitions without the prefix they
    all share, runs of three or more in the partitions' order merged, and how many of how
    many, the count apart so that a cut keeps it."""
    names = [str(p) for p in partitions]
    short, _ = _partition_tick_labels(names)
    chosen = {str(s) for s in selected}
    runs: List[List[str]] = []
    cur: List[str] = []
    for nm, sh in zip(names, short):
        if nm in chosen:
            cur.append(sh)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    items: List[str] = []
    for r in runs:
        items += [f"{r[0]}-{r[-1]}"] if len(r) >= 3 else r
    items += [str(s) for s in selected if str(s) not in names]
    n_in = len(chosen & set(names)) + sum(str(s) not in names for s in selected)
    return " ".join(items), f" ({n_in}/{len(names)})"


@dataclass
class _VecItem:
    """One line of a BEST / TEST block: its forms, the fullest first, and a tail a cut keeps."""
    forms: List[str]
    keep: str = ""


def _vec_forms(lab: str, vals: Sequence[float], base: Optional[str] = None) -> List[str]:
    """A per-partition vector's forms, the one to show first: up to 8 partitions the values in
    the partitions' order (``bin [5 7 9]``), past 8 each value once with its count
    (``k used 14 x11, - x9``), which a long run of values reads better as."""
    full = f"{lab} [{' '.join(_cv(v, base) for v in vals)}]"
    counts = f"{lab} {_counts(vals, base)}"
    return [full, counts] if len(vals) <= 8 else [counts, full]


def _vec_items(ad: AnnulusData, i: int) -> List[_VecItem]:
    """IDL ``near2m_pnvecstr``: a line per base parameter, its value, or with a slot per
    partition its values in the partitions' order (``bin [5 7 9]``) and, shorter, each value
    once with its count (``bin 5 x2, 9``); then the k each partition used, and the partitions
    in (``parts g00 g02 g10 g12-g19 (11/20)``).  A base with one slot shows one value, however
    many partitions there are."""
    if not (0 <= i < ad.n):
        return []
    out: List[_VecItem] = []
    for base in ad.bases:
        lab = COL_ABBREV.get(base, base)
        own = any(p.partition is not None for p in ad.params if p.role == "reduction" and p.base == base)
        if not own:
            dim = ad.dim_for(base, None)
            out.append(_VecItem([f"{lab} {_cv(np.nan if dim is None else ad.X[i, dim], base)}"]))
            continue
        vals = []
        for pid in ad.partitions:
            dim = ad.dim_for(base, pid)
            vals.append(np.nan if dim is None else ad.X[i, dim])
        out.append(_VecItem(_vec_forms(lab, vals, base)))
    kd = ad.k_used[i]
    klab = "k used" if "k_klip" in ad.bases else "k"
    if isinstance(kd, dict):
        vals = [kd.get(str(p), kd.get(p, np.nan)) for p in ad.partitions]
        vals = [np.nan if v is None else float(v) for v in vals]
        out.append(_VecItem(_vec_forms(klab, vals)))
    elif kd is not None:
        out.append(_VecItem([f"{klab} {_cv(kd)}"]))
    if ad.multi:
        body, tail = _parts_text(ad.partitions, ad.selected[i])
        out.append(_VecItem([f"parts {body}{tail}"], keep=tail))
    return out


def _vec_lines(ad: AnnulusData, i: int) -> List[str]:
    """The BEST / TEST lines of eval ``i`` in their fullest forms (:func:`_vec_items`)."""
    return [it.forms[0] for it in _vec_items(ad, i)]


def _cut(s: str, cap: int, keep: str = "") -> str:
    """``s`` in at most ``cap`` characters, cut after a whole word with "..." and ending on
    ``keep``."""
    if len(s) <= cap:
        return s
    tail = keep if keep and s.endswith(keep) and cap > len(keep) + 6 else ""
    body = s[:len(s) - len(tail)] if tail else s
    room = cap - len(tail) - 4                     # " ..." takes four
    if room < 1:
        return s[:max(cap, 0)]
    head = body[:room + 1]
    sp = head.rfind(" ")
    head = head[:sp] if sp > room // 2 else body[:room]
    return head.rstrip(" ,[") + " ..." + tail


def _inj_lines(ad: AnnulusData, i: int, src=None) -> List[str]:
    """``src`` overrides the history row -- the BEST block has to quote the injections that
    are in the picture it labels, which after validation is the committed trial's fresh
    draw, not the search evaluation at index ``i``."""
    if src is None:
        if not (0 <= i < ad.n) or not ad.sources[i]:
            return []
        src = ad.sources[i]
    if not src:
        return []
    con = ad.contrast[i] if 0 <= i < ad.n else float("nan")
    return [f"sep = {', '.join(f'{s[0]:.2f}' for s in src)}\"",
            f"PA = {', '.join(f'{s[1]:.0f}' for s in src)} deg",
            f"inj contrast = {con:.2E}"]


def _text_block(fig, x_lab, x_c1, x_c2, y_top, label, lab_lines, vec_lines, pitch, fs) -> float:
    """IDL ``near2m_2col`` + label column: header, injection lines under it, the parameter
    vectors alternating between two right-hand columns.  Returns the y below the block."""
    fig.text(x_lab, y_top, label, fontsize=fs + 0.5, weight="bold", va="top")
    for k, t in enumerate(lab_lines):
        fig.text(x_lab, y_top - (k + 1) * pitch, t, fontsize=fs, va="top")
    ncol = 0
    for k, t in enumerate(vec_lines):
        col, row = k % 2, k // 2
        fig.text(x_c1 if col == 0 else x_c2, y_top - row * pitch, t, fontsize=fs, va="top", family="monospace")
        ncol = max(ncol, row + 1)
    nrows = max(len(lab_lines) + 1, ncol)
    return y_top - (nrows + 0.6) * pitch


def _renderer(fig):
    """The figure's renderer, an Agg canvas given to a figure that has none (a bare ``Figure()``)."""
    get = getattr(fig.canvas, "get_renderer", None)
    if get is None:
        FigureCanvasAgg(fig)
        get = fig.canvas.get_renderer
    return get()


def _fit_prop(fig, renderer, s: str, width: float, fs: float) -> str:
    """``s`` cut with "..." until it is at most ``width`` (figure fraction) wide at ``fs`` points
    in the proportional font."""
    W = fig.bbox.width
    t = fig.text(0, 0, s, fontsize=fs)
    try:
        if t.get_window_extent(renderer).width / W <= width:
            return s
        lo, hi = 0, len(s)
        while lo < hi:                             # the longest head that fits with "..."
            mid = (lo + hi + 1) // 2
            t.set_text(s[:mid].rstrip() + "...")
            if t.get_window_extent(renderer).width / W <= width:
                lo = mid
            else:
                hi = mid - 1
        return s[:lo].rstrip() + "..." if lo > 0 else ""
    finally:
        t.remove()


class _RhsText:
    """A block of lines in the panel's upper-right region (elapsed / ETA), centered in its box."""

    def __init__(self, fig, lines: Sequence[str], fs: float = 7.0, gid: str = "rhs:eta"):
        self.fig, self.fs = fig, fs
        self.t = fig.text(0, 0, "\n".join(lines), fontsize=fs, va="top", ha="center", linespacing=1.5, gid=gid)

    def size(self, s: float, r) -> Tuple[float, float]:
        self.t.set_fontsize(max(self.fs * s, 5.0))
        self.t.set_linespacing(1.5 if s >= 0.85 else 1.3)
        bb = self.t.get_window_extent(r)
        return bb.width / self.fig.bbox.width, bb.height / self.fig.bbox.height

    def place(self, x0, y0, x1, y1) -> None:
        self.t.set_position(((x0 + x1) / 2.0, y1))


class _RhsLegend:
    """The corner's marker key, right-aligned in its box, a line per marker."""

    ENTRIES = (("o", "warm-up / explore"), ("O", "TPE"), ("s", "best"), ("^", "valid"), ("*", "final"))

    def __init__(self, fig, fg: str, fs: float = 6.5):
        self.fig, self.fs = fig, fs
        self.texts = [fig.text(0, 0, txt, ha="right", va="center", fontsize=fs, gid="rhs:legend")
                      for _, txt in self.ENTRIES]
        self.marks = []
        for mk, _ in self.ENTRIES:
            ln = matplotlib.lines.Line2D([0], [0], marker=mk.lower(), ms=5, mfc=fg if mk == "O" else "none", mec=fg,
                                         ls="none", transform=fig.transFigure, gid="rhs:legend")
            fig.add_artist(ln)
            self.marks.append(ln)
        self.pitch = 0.022

    def size(self, s: float, r) -> Tuple[float, float]:
        for t in self.texts:
            t.set_fontsize(max(self.fs * s, 5.0))
        self.pitch = max(0.022 * s, 0.0155)
        w = max(t.get_window_extent(r).width for t in self.texts) / self.fig.bbox.width
        return w + 0.021, len(self.texts) * self.pitch

    def place(self, x0, y0, x1, y1) -> None:
        for k, (t, ln) in enumerate(zip(self.texts, self.marks)):
            yy = y1 - (k + 0.5) * self.pitch
            t.set_position((x1 - 0.016, yy))
            ln.set_data([x1 - 0.007], [yy])


class _RhsAxes:
    """A panel of the upper-right region: its axes, with the room its title, ticks and labels
    take around it measured once, so that its whole box is what gets placed."""

    def __init__(self, ax, r, h: float = 0.086, min_w: float = 0.06, pref_w: Optional[float] = None):
        self.ax, self.h, self.min_w = ax, h, min_w
        self.pref_w = max(min_w, pref_w or 0.0)       # the width it reads well at (all its tick labels, say)
        self.need_w = self.pref_w
        fig = ax.figure
        W, H = fig.bbox.width, fig.bbox.height
        tb, pos = ax.get_tightbbox(r), ax.get_position()
        self.m = (max(pos.x0 - tb.x0 / W, 0.0), max(pos.y0 - tb.y0 / H, 0.0),
                  max(tb.x1 / W - pos.x1, 0.0), max(tb.y1 / H - pos.y1, 0.0))   # left, bottom, right, top
        title = ax.title.get_text()
        self.title_w = ax.title.get_window_extent(r).width / W if title else 0.0

    def size(self, s: float, r) -> Tuple[float, float]:
        l, b, rr, t = self.m
        return l + max(self.need_w, self.title_w) + rr, b + max(self.h * s, 0.04) + t

    def place(self, x0, y0, x1, y1) -> None:
        l, b, rr, t = self.m
        self.ax.set_position([x0 + l, y0 + b, max(x1 - rr - x0 - l, 0.01), max(y1 - t - y0 - b, 0.01)])


def _stair_left(diag: Sequence[Tuple[float, float, float, float]], yb: float, yt: float, x_min: float,
                padx: float, pady: float) -> float:
    """The left edge of the room right of the corner's diagonal cells, for a box between ``yb``
    and ``yt``: past every diagonal cell it would share a height with."""
    left = x_min
    for x0, y0, x1, y1 in diag:
        if y1 + pady > yb and y0 - pady < yt:
            left = max(left, x1 + padx)
    return left


def _place_rhs(r, eta, legend, panels: Sequence[_RhsAxes], diag, x_min: float, x_right: float, y_top: float,
               y_bot: float, gap: float = 0.008, padx: float = 0.012,
               pady: float = 0.010) -> Dict[str, Any]:
    """Lay the upper-right region out from the corner's diagonal cells: the elapsed / ETA text,
    the partition panels and the marker key, each by its whole box, so that none crosses a
    cell, another box or the figure's edge.  The arrangements, the first that fits at the
    largest scale: the panels and the key down the right and the text beside them, the panels
    down the right and the text and the key beside them, all in one column with the text and
    the key side by side on top, and all in one column.  The scale shrinks the fonts, the
    panels' heights and the key's pitch, from 1 to 0.6.  Returns the boxes placed and the
    scale."""
    items = {"eta": eta, "legend": legend}
    for k, p in enumerate(panels):
        items[f"panel{k}"] = p
    pnames = [f"panel{k}" for k in range(len(panels))]

    def lane(names, sizes, right_of, y0):
        """Stack ``names`` down from ``y0``, each right-aligned to ``right_of(yb, yt)`` and left of
        the stairs.  None when one does not fit."""
        out, y = {}, y0
        for nm in names:
            w, h = sizes[nm]
            yb = y - h
            if yb < y_bot:
                return None
            left, right = _stair_left(diag, yb, y, x_min, padx, pady), right_of(yb, y)
            if right - left < w:
                return None
            out[nm] = (left, yb, right, y)
            y = yb - gap
        return out

    def beside(placed):
        """The right edge for a box beside the boxes ``placed``: left of each it shares a height with."""
        def right_of(yb, yt):
            x = x_right
            for x0, y0, x1, y1 in placed.values():
                if y0 - gap < yt and y1 + gap > yb:
                    x = min(x, x0 - gap)
            return x
        return right_of

    def full(yb, yt):
        return x_right

    arrangements = [(pnames + ["legend"], ["eta"]), (pnames, ["eta", "legend"])] if panels else [([], ["eta", "legend"])]
    # the panels at the widths they read well at first, then at the least they can take
    for s, wide in [(s, True) for s in np.arange(1.0, 0.59, -0.05)] + [(s, False) for s in np.arange(1.0, 0.59, -0.05)]:
        if not wide and all(p.pref_w <= p.min_w for p in panels):
            break
        for p in panels:
            p.need_w = p.pref_w if wide else p.min_w
        sizes = {nm: it.size(float(s), r) for nm, it in items.items()}
        for right_lane, left_lane in arrangements:
            R = lane(right_lane, sizes, full, y_top)
            if R is None:
                continue
            L = lane(left_lane, sizes, beside(R), y_top)
            if L is not None:
                return _rhs_commit(items, {**R, **L}, float(s))
        # one column: the text and the key side by side on top, then the panels
        we, he = sizes["eta"]
        wl, hl = sizes["legend"]
        sizes["top"] = (we + gap + wl, max(he, hl))
        R = lane(["top"] + pnames, sizes, full, y_top)
        if R is not None:
            x0, y0, x1, y1 = R.pop("top")
            R["legend"] = (x1 - wl, y1 - hl, x1, y1)
            R["eta"] = (x0, y1 - he, x1 - wl - gap, y1)
            return _rhs_commit(items, R, float(s))
        R = lane(["eta", "legend"] + pnames, sizes, full, y_top)
        if R is not None:
            return _rhs_commit(items, R, float(s))
    # nothing fits at 0.6: one column, the key and then the panels dropped from the bottom up
    for p in panels:
        p.need_w = p.min_w
    sizes = {nm: it.size(0.6, r) for nm, it in items.items()}
    names = ["eta"] + pnames + ["legend"]
    while names:
        R = lane(names, sizes, full, y_top)
        if R is not None:
            break
        names.pop()
    for nm in items:
        if nm not in (R or {}):
            for a in _rhs_artists(items[nm]):
                a.set_visible(False)
    return _rhs_commit(items, R or {}, 0.6)


def _tick_pitch(ax, r, factor: float) -> float:
    """``factor`` times the widest x tick label of ``ax``, as a figure fraction: what one label
    needs along the axis."""
    labs = [t for t in ax.get_xticklabels() if t.get_text()]
    if not labs:
        return 0.0
    return factor * max(t.get_window_extent(r).width for t in labs) / ax.figure.bbox.width


def _fit_partition_ticks(ax_eff, ax_cnt, npart: int, fig) -> None:
    """Thin the partition panels' tick labels to what their widths hold, as placed: the effect
    panel keeps every k-th name, the count panel takes integer ticks a label apart."""
    r = _renderer(fig)
    labs = [t for t in ax_eff.get_xticklabels() if t.get_text()]
    if labs:
        texts = [t.get_text() for t in ax_eff.get_xticklabels()]
        per = 1.25 * max(t.get_window_extent(r).width for t in labs)
        w = ax_eff.get_window_extent(r).width
        k = max(1, int(np.ceil(len(texts) * per / max(w, 1.0))))
        if k > 1:
            ax_eff.set_xticklabels([t if j % k == 0 else "" for j, t in enumerate(texts)],
                                   rotation=labs[0].get_rotation(), fontsize=labs[0].get_fontsize())
    labs = [t for t in ax_cnt.get_xticklabels() if t.get_text()]
    if labs and npart > 1:
        per = 2.2 * max(t.get_window_extent(r).width for t in labs)
        w = ax_cnt.get_window_extent(r).width
        if npart * per > w:
            ax_cnt.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=max(2, int(w / per)), integer=True))
            ax_cnt.set_xlim(0.5, npart + 0.5)


def _rhs_artists(it) -> List[Any]:
    if isinstance(it, _RhsText):
        return [it.t]
    if isinstance(it, _RhsLegend):
        return list(it.texts) + list(it.marks)
    return [it.ax]


def _rhs_commit(items, boxes, s: float) -> Dict[str, Any]:
    for nm, b in boxes.items():
        items[nm].place(*b)
    return {"boxes": boxes, "scale": s}


def _settings_blocks(fig, blocks: Sequence[Tuple[str, List[str], List[_VecItem]]], x_lab: float, x_c1: float,
                     x_c2: float, x_r: float, y_top: float, y_floor: float, pitch: float, fs: float,
                     min_pitch: float = 0.0135) -> Tuple[float, Dict[str, Tuple[float, float, float, float]]]:
    """The BEST / TEST blocks (IDL ``near2m_2col`` with a label column), every line fitted to its
    column as measured.  ``blocks``: ``[(label, label column lines, items)]``.  The items go in
    two columns when each has a form that fits its own.  Otherwise each gets a line of its own
    across both, at a pitch that keeps the blocks above ``y_floor``, as long as that pitch is at
    least ``min_pitch``.  Whatever still does not fit is cut with "...".  Returns the y under the
    blocks and each column's box, by the ``gid`` its texts carry."""
    r = _renderer(fig)
    probe = fig.text(0, 0, "M" * 40, fontsize=fs, family="monospace")
    cw = probe.get_window_extent(r).width / 40.0 / fig.bbox.width     # one character, figure fraction
    probe.remove()
    pad = 0.8 * cw
    n1 = int((x_c2 - x_c1 - pad) / cw)
    n2 = int((x_r - x_c2) / cw)
    nw = int((x_r - x_c1) / cw)

    def fits(forms, cap):
        return any(len(f) <= cap for f in forms)

    two = all(fits(it.forms, n1 if k % 2 == 0 else n2) for _, _, items in blocks for k, it in enumerate(items))
    rows2 = sum(max(len(lab) + 1, -(-len(items) // 2)) + 0.6 for _, lab, items in blocks)
    rows1 = sum(max(len(lab) + 1, len(items)) + 0.6 for _, lab, items in blocks)
    room = max(y_top - y_floor, 0.0)
    if not two and room / max(rows1, 1e-9) < min_pitch:
        two = True                                 # no room for a line each: two columns, cut
    rows = rows2 if two else rows1
    p = min(pitch, room / max(rows, 1e-9))
    cols = {"settings:lab": (x_lab, y_floor, x_c1 - pad, y_top), "settings:c1": (x_c1, y_floor, x_c2 - pad, y_top),
            "settings:c2": (x_c2, y_floor, x_r, y_top), "settings:wide": (x_c1, y_floor, x_r, y_top)}
    y = y_top
    for label, lab_lines, items in blocks:
        fig.text(x_lab, y, label, fontsize=fs + 0.5, weight="bold", va="top", gid="settings:lab")
        for k, t in enumerate(lab_lines):
            fig.text(x_lab, y - (k + 1) * p, _fit_prop(fig, r, t, x_c1 - pad - x_lab, fs), fontsize=fs, va="top",
                     gid="settings:lab")
        for k, it in enumerate(items):
            if two:
                row, x, cap, gid = k // 2, (x_c1, x_c2)[k % 2], (n1, n2)[k % 2], ("settings:c1", "settings:c2")[k % 2]
            else:
                row, x, cap, gid = k, x_c1, nw, "settings:wide"
            s = next((f for f in it.forms if len(f) <= cap), None)
            if s is None:
                s = _cut(min(it.forms, key=len), cap, it.keep)
            fig.text(x, y - row * p, s, fontsize=fs, va="top", family="monospace", gid=gid)
        n = max(len(lab_lines) + 1, -(-len(items) // 2) if two else len(items))
        y -= (n + 0.6) * p
    return y, cols


def render_step(ad: AnnulusData, i: int, images: StepImages, out_png: Optional[str] = None,
                out_pdf: Optional[str] = None, curves: Sequence[Tuple[str, Dict[str, Any], Dict[str, Any]]] = (),
                elapsed_s: float = np.nan, eta_s: float = np.nan, cmap: str = "inferno", dpi: int = 100,
                fig: Optional[Figure] = None, step_label: str = "", contrast_note: Optional[str] = None,
                style: str = "idl", white: bool = False, loop_s: float = np.nan, last_s: float = np.nan,
                eta_full_s: float = np.nan, corner_partition: Optional[str] = "__cycle__",
                timing: Optional[Dict[str, Any]] = None) -> Figure:
    """Draw the main live panel of an evaluation.

    ``style="idl"`` draws the IDL predecessor's ``near2m_show`` window: two rows of five image cells
    (test, test without injections, best, and the stitch without and with injections) over their S/N
    maps with each source's ``raw/corr`` label, the convergence trace beside its rotated S/N histogram,
    the KLIP-FM and injected-PSF squares, the partition inclusion and the 5-sigma contrast, and on the
    right the BEST and TEST parameter vectors, the elapsed and remaining times, the partition panels
    and the S/N landscape.  The stitched cells stretch each tile by its own sigma when
    ``images.stitch_edges`` gives the tiles, and the best cell names the trial it shows
    (``images.best_trial``).  ``style="classic"`` is the earlier klip-tpe layout
    (:func:`render_step_classic`).

    Parameters
    ----------
    ad : AnnulusData
        The annulus.
    i : int
        Index of the current evaluation.
    images : StepImages
        The images and labels.
    out_png : str or None, default None
        PNG to write.
    out_pdf : str or None, default None
        PDF to write.
    curves : sequence of tuple, default ()
        Contrast curves, as ``(label, curve, plot keywords)``.
    elapsed_s : float, default nan
        The run's elapsed time, in seconds.
    eta_s : float, default nan
        Time left for this annulus, in seconds, the IDL predecessor's ``rem_ann``.
    cmap : str, default "inferno"
        Color map of the images.
    dpi : int, default 100
        Resolution.
    fig : Figure or None, default None
        Figure to draw into.  None makes one.
    step_label : str, default ""
        The header line, such as "NEW BEST".
    contrast_note : str or None, default None
        What the contrast panel says when no curve can be drawn.
    style : {"idl", "classic"}, default "idl"
        The layout.
    white : bool, default False
        Whether to draw on white, as the IDL predecessor's snapshots are, instead of black.
    loop_s : float, default nan
        Interval between two finished evaluations, in seconds.
    last_s : float, default nan
        The newest evaluation's time, in seconds, unused since ``timing`` gives it.
    eta_full_s : float, default nan
        Time left for the run, in seconds, the IDL predecessor's ``rem``.
    corner_partition : str or None, default "__cycle__"
        The partition the S/N landscape shows.  "__cycle__" steps through them by panel, and None pools
        them.
    timing : dict or None, default None
        ``avg``, ``last``, ``every`` and ``flight`` from the live display (:meth:`LiveDisplay._timing`).

    Returns
    -------
    fig : Figure
        The figure.
    """
    if style == "classic":
        return render_step_classic(ad, i, images, out_png, out_pdf, curves, elapsed_s, eta_s, cmap, dpi, fig,
                                   step_label, contrast_note, timing=timing)
    with _rc(idl=True, dark=not white):
        if fig is None:
            fig = Figure(figsize=panel_size(dpi), dpi=dpi)
            FigureCanvasAgg(fig)
        else:
            fig.clf()
            fig.set_size_inches(*panel_size(fig.get_dpi()))
        fig.patch.set_facecolor("black" if not white else "white")
        fg = _fg()
        bi = images.best_index if images.best_index >= 0 else ad.best()[0]
        n_ok = 0 <= i < ad.n
        cur_src = ad.sources[i] if n_ok else []
        cur_ps, cur_rps = (ad.per_source[i], ad.raw_per_source[i]) if n_ok else ([], [])
        cur_cps = (ad.clean_per_source[i] or []) if n_ok else []
        b_ok = 0 <= bi < ad.n
        best_src = ad.sources[bi] if b_ok else []
        best_ps, best_rps = (ad.per_source[bi], ad.raw_per_source[bi]) if b_ok else ([], [])
        y_i, y_b = (ad.y[i] if n_ok else np.nan), (ad.y[bi] if b_ok else np.nan)
        raw_i, raw_b = (ad.raw[i] if n_ok else np.nan), (ad.raw[bi] if b_ok else np.nan)
        who_b = "Best"
        t_best = f"Best (Eval {bi + 1})" if b_ok else "Best"
        if images.best_sources is not None:        # the image's own injections; see StepImages
            other = not _same_sources(images.best_sources, best_src)
            best_src = list(images.best_sources)
            best_ps = list(images.best_labels or [])
            best_rps = [None] * len(best_src)
            if other:                              # another trial than the history's at bi
                y_b, raw_b = _label_stat(best_ps), np.nan
                if images.best_trial:
                    who_b = f"Best ({_title_case(images.best_trial)})"
                    # the picture is that trial's, with its injections, not eval bi's search draw
                    t_best = f"Best (Eval {bi + 1}, {_title_case(images.best_trial)})" if b_ok else who_b
        if images.cur_override:                    # validation trial in the current cells
            ov = images.cur_override
            cur_src = list(ov.get("sources") or [])
            cur_ps = list(ov.get("per_source") or [])
            cur_rps = list(ov.get("raw_per_source") or [])
            cur_cps = list(ov.get("clean_per_source") or [])
            y_i = float(ov.get("score", np.nan)); raw_i = float(ov.get("raw", np.nan))
        stat = "mean" if len(best_src) == 2 else "median"
        note = images.note
        # ---- geometry (IDL normal coordinates) -------------------------------------
        lx0, lx1, hx0, hx1 = 0.025, 0.605, 0.645, 0.995
        gap, cbw, cbgap = 0.013, 0.009, 0.006
        ncols = 5
        colw = (lx1 - lx0 - (ncols - 1) * gap - cbgap - cbw) / ncols
        xs = [lx0 + k * (colw + gap) for k in range(ncols)]
        cbx0 = xs[-1] + colw + cbgap
        img_y0, img_y1 = 0.769, 0.962          # the IDL near2m_show coordinates (panel = 1850 x 990 px)
        st_y0, st_y1 = 0.524, 0.717
        chA0, chA1 = 0.304, 0.469
        chB0, chB1 = 0.064, 0.229
        cxa0, cxa1, cxb0, cxb1 = 0.028, 0.300, 0.350, 0.608
        # stitched cells: the running stitch when given, else (annulus 1) the best images
        st_clean = images.stitch_clean if images.stitch_clean is not None else images.best_clean
        st_inj = images.stitch_inj if images.stitch_inj is not None else images.best_inj
        st_noise = images.stitch_noise if images.stitch_clean is not None else images.best_noise
        st_src = images.stitch_sources if images.stitch_inj is not None else best_src
        st_lab = None if images.stitch_inj is not None else [_lbl(v, r) for v, r in zip(best_ps, best_rps or [None] * len(best_ps))]
        # a stitch scaled so its noise falls continuously, or each tile at its own sigma, or one
        # stretch (stitch_scale); the S/N cells below are the stitch's own
        st_e = images.stitch_edges if images.stitch_clean is not None else None
        st_c, st_i, st_kw, st_cb = _stitch_cells(st_clean, st_inj, st_e, images.stitch_scale, ad)
        st_name = images.stitch_label or "Stitched Best"
        st_snr = "Stitched SNR" if st_name == "Stitched Best" else f"{st_name} SNR"

        def cell(x0, y0, y1, img, title, **kw):
            ax = _sq_box(fig, x0, y0, x0 + colw, y1)
            ax._no_caption = True
            draw_image(ax, img, ad, title, cmap, note=note, **kw)
            ax.set_title(title, fontsize=7.5)
            if x0 > xs[0]:
                # the row's first cell carries the y axis: each cell's own ticks and "arcsec"
                # stood over the right edge of the cell before it
                ax.set_ylabel("")
                ax.tick_params(labelleft=False)
            return ax

        # ---- row 1: images ---------------------------------------------------------
        t0 = images.cur_label or f"Ann {ad.annulus + 1}/{ad.nann}  Eval {i + 1}/{ad.n_iter}"
        cell(xs[0], img_y0, img_y1, images.cur_inj, t0)
        cell(xs[1], img_y0, img_y1, images.cur_clean, "Test (No Inj)")
        cell(xs[2], img_y0, img_y1, images.best_inj, t_best)
        cell(xs[3], img_y0, img_y1, st_c, f"{st_name} (No Inj)", **st_kw)
        cell(xs[4], img_y0, img_y1, st_i, f"{st_name} (With Inj)", **st_kw)
        cax = _box(fig, cbx0, img_y0 + 0.012, cbx0 + cbw, img_y1 - 0.012)
        fig.colorbar(matplotlib.cm.ScalarMappable(norm=mcolors.Normalize(-1, 5), cmap=cmap), cax=cax)
        cax.set_ylabel(st_cb, fontsize=6.5)
        cax.tick_params(labelsize=6)
        # ---- row 2: S/N maps -------------------------------------------------------
        cur_lab = [_lbl(v, r) for v, r in zip(cur_ps, cur_rps or [None] * len(cur_ps))]
        best_lab = [_lbl(v, r) for v, r in zip(best_ps, best_rps or [None] * len(best_ps))]
        # an evaluation of several draws scores their mean, and its images are the last draw's
        d_i = None if (images.cur_override or not n_ok) else _eval_draws(ad, i)
        d_b = None if (images.best_sources is not None or not b_ok) else _eval_draws(ad, bi)
        tt = _snr_title("Test", raw_i, y_i, len(cur_src), d_i)
        tb = _snr_title(who_b, raw_b, y_b, len(best_src), d_b)
        for x0, d, img_, src_, lab_, title_, nz_ in ((xs[0], d_i, images.cur_inj, cur_src, cur_lab, tt, images.cur_noise),
                                                      (xs[2], d_b, images.best_inj, best_src, best_lab, tb,
                                                       images.best_noise)):
            ax_ = cell(x0, st_y0, st_y1, _snr_map(img_, ad, src_, noise=nz_), title_, sources=src_, labels=lab_,
                       snr=True)
            cap = _draw_caption(d)
            if cap and img_ is not None:
                ax_.text(0.03, 0.97, cap, transform=ax_.transAxes, fontsize=6, color=SRC_COLOR, va="top", ha="left")
        cell(xs[1], st_y0, st_y1, _snr_map(images.cur_clean, ad, cur_src, noise=images.cur_noise), "Test S/N (No Inj)",
             sources=cur_src, labels=[_lbl(None if c is None else float(c)) for c in cur_cps] or None, snr=True)
        cell(xs[3], st_y0, st_y1, _snr_map(st_clean, ad, None, noise=st_noise), f"{st_snr} (No Inj)", snr=True)
        cell(xs[4], st_y0, st_y1, _snr_map(st_inj, ad, st_src, noise=st_noise), f"{st_snr} (With Inj)", sources=st_src,
             labels=st_lab, snr=True)
        cax = _box(fig, cbx0, st_y0 + 0.012, cbx0 + cbw, st_y1 - 0.012)
        fig.colorbar(matplotlib.cm.ScalarMappable(norm=mcolors.Normalize(*SNR_RANGE), cmap=cmap), cax=cax)
        cax.set_ylabel("Image SNR", fontsize=6.5)
        cax.tick_params(labelsize=6)
        # ---- row A: convergence | S/N dist | KLIP-FM | injected PSF ------------------
        yr = panel_convergence_idl(_box(fig, cxa0, chA0, cxa1, chA1), ad, current=i)
        sqw = (chA1 - chA0) * fig.get_figheight() / fig.get_figwidth()
        xi0 = cxb1 - sqw
        xf0 = xi0 - 0.024 - sqw
        xh0, xh1 = cxa1 + 0.012, xf0 - 0.024
        panel_snrhist_h(_box(fig, xh0, chA0, max(xh1, xh0 + 0.02), chA1), ad, yr)
        ax = _box(fig, xf0, chA0, xf0 + sqw, chA1)
        fm_ok = images.fm_image is not None and np.ndim(images.fm_image) == 2 and np.isfinite(images.fm_image).any()
        if fm_ok:
            draw_image(ax, images.fm_image, ad, "KLIP-FM Model (Best)", cmap, flatten=False, scale="symlog")
        else:
            ax.set_xticks([]); ax.set_yticks([])
            ax.text(0.5, 0.5, getattr(images, "fm_unavailable", None) or "(after 1st best)",
                    ha="center", va="center", transform=ax.transAxes, fontsize=6.5)
        ax.set_title("KLIP-FM Model (Best)  [symlog]", fontsize=7.5)
        ax = _box(fig, xi0, chA0, xi0 + sqw, chA1)
        im_ok = images.inj_model is not None and np.ndim(images.inj_model) == 2 and np.isfinite(images.inj_model).any()
        if im_ok:
            draw_image(ax, images.inj_model, ad, "Injected PSF (Best)", cmap, flatten=False,
                       vrange=(0.0, float(np.nanmax(images.inj_model)) or 1.0))
        else:
            ax.set_xticks([]); ax.set_yticks([])
            ax.text(0.5, 0.5, getattr(images, "inj_model_note", None) or "(after 1st best)", ha="center",
                    va="center", transform=ax.transAxes, fontsize=6.5, wrap=True)
        ax.set_title("Injected PSF (Best)", fontsize=7.5)
        # ---- row B: partition inclusion | contrast -------------------------------------
        plabel = str(getattr(ad, "partition_label", None) or "night")
        ax = _box(fig, cxa0, chB0, cxa1, chB1)
        if ad.multi:
            panel_inclusion(ax, ad, colorbar=False)
            ax.set_title("", loc="left")
            ax.set_title(f"{_title_word(plabel)} Inclusion (Color=SNR)", fontsize=7.5)
            ax.set_ylabel(_title_word(plabel))
        else:                                   # single night: IDL mwcm_pimppanel instead
            panel_importance_live(ax, ad)
        panel_contrast_idl(_box(fig, cxb0, chB0, cxb1, chB1), curves, float(ad.contrast[i]) if n_ok else np.nan,
                           placeholder=contrast_note)
        # ---- right column: title, BEST / TEST blocks -------------------------------------
        fig.text((hx0 + hx1) / 2 - 0.02, 0.982, f"{ad.run_name}  --  Annulus {ad.annulus + 1}/{ad.nann}  TPE Optimization",
                 ha="center", va="top", fontsize=10.5)
        if step_label:
            fig.text(lx0, 0.985, step_label, fontsize=8, va="top", color="#00d000")
        pitch, fs = 0.0185, 6.4
        xlab, xc1, xc2, xr = hx0 + 0.008, hx0 + 0.118, hx0 + 0.238, hx1 - 0.003
        # the corner's grid, and its title over its colorbar, which the blocks stay above
        crect = (hx0, 0.035, hx1 - hx0, 0.635)
        c_title_top = crect[1] + crect[3] + 0.040 + 1.3 * 7.5 / 72.0 / fig.get_figheight()
        blocks = []
        if b_ok:
            blocks.append(("BEST", _inj_lines(ad, bi, images.best_sources), _vec_items(ad, bi)))
        if n_ok:
            blocks.append(("TEST", _inj_lines(ad, i), _vec_items(ad, i)))
        layout: Dict[str, Any] = {}
        if blocks:
            _, layout = _settings_blocks(fig, blocks, xlab, xc1, xc2, xr, 0.955, c_title_top + 0.006, pitch, fs)
        # ---- corner (lower-left triangle of the right region) -----------------------------
        # With a slot per partition for some reduction parameter, one partition at a time,
        # cycling, as IDL does.  Pooling every partition into one picture overlays landscapes
        # that need not agree -- a parameter can be good on one night and bad on the next, and
        # the pooled cloud shows a blur that is true of no night in particular.  With global
        # reduction parameters there is one landscape, and the corner pools it
        # (``AnnulusData.replicated``).  ``corner_partition`` selects it: "__cycle__" steps
        # through by panel, a partition id pins one, None restores the pooled view.
        pid = corner_partition
        if pid == "__cycle__":
            pid = (ad.partitions[i % len(ad.partitions)]
                   if ad.replicated and len(ad.partitions) > 1 else None)
        if pid is not None and str(pid) not in [str(p) for p in ad.partitions]:
            pid = None
        cs = ad.corner(pid)
        top_rows = np.zeros(len(cs["y"]), bool)
        tm = ad.top_mask()
        for r, e in enumerate(cs["eval"]):
            top_rows[r] = tm[e]
        warm = np.array([_is_random_phase(ad.phases[e]) for e in cs["eval"]], bool)
        cur_pt = ad.eval_point(i, cs, pid) if n_ok else None
        # always say which landscape this is -- one night's, or the pooled blur
        npart = len(ad.partitions)
        if pid is not None:
            j = [str(p) for p in ad.partitions].index(str(pid)) + 1
            scope = f"   ({_title_word(plabel)} {j} of {npart}: {pid}, {len(cs['y'])} Evals Incl. It)"
        else:
            scope = (f"   ({npart} {_title_word(plabel)}s Pooled, 1 Point per {_title_word(plabel)} per Eval)"
                     if ad.replicated and npart > 1 else "")
        cells = draw_corner(fig, cs, ad, f"S/N Landscape -- {_title_word(stat)} S/N{scope}",
                            rect=crect, warm=warm,
                            best_pt=_best_pt(ad, cs, pid), cur_pt=cur_pt, cands=_cands(ad, cs, pid),
                            top_mask=top_rows, compact=True, max_points=CORNER_MAX_POINTS) or {}
        # ---- upper-right triangle: elapsed/ETA, night panels, legend ------------------------
        tot = elapsed_s + eta_full_s if np.isfinite(elapsed_s) and np.isfinite(eta_full_s) else np.nan
        # A trial's own time: from its dispatch until it was processed (eval), and until its
        # last reduction was back (reduce), over the last 50 trials and for this one.  With
        # several trials in flight the interval between two evaluations is the throughput,
        # not the time any of them takes, so it gets its own line and keeps the ETAs.
        tt = _trial_times(ad, i, timing)
        flight = int((timing or {}).get("flight") or 0)
        # durations with explicit units (only the 'done' line is a clock time)
        eta_lines = [f"Elapsed  {_fmt_dur(elapsed_s)}", f"ETA(ann)  {_fmt_dur(eta_s)}",
                     f"ETA(full)  {_fmt_dur(eta_full_s)}", f"Est. total  {_fmt_dur(tot)}",
                     f"done  {_fmt_clock(time.time() + eta_full_s) if np.isfinite(eta_full_s) else '--'}",
                     "avg  eval {}  (reduce {})".format(*(_sec(v) for v in tt["avg"])),
                     "last eval {}  (reduce {})".format(*(_sec(v) for v in tt["last"])),
                     (f"1 done every {loop_s:.1f} s" + (f"  ({flight} in flight)" if flight else ""))
                     if np.isfinite(loop_s) else "1 done every --"]
        # Every box of this region is laid out from the corner's diagonal cells as drawn, by its
        # whole extent (title, ticks and labels included), and shrunk to fit: at fixed figure
        # fractions the "S/N vs # groups" axes of a 20-group run started inside the third
        # diagonal cell of a 5-parameter corner (MWC 758 ALES session, 2026-11-02).
        rend = _renderer(fig)
        panels: List[_RhsAxes] = []
        if ad.multi:                            # single night: no night effect / S/N vs # nights panels
            prov = (hx0 + 0.05, 0.40, hx1 - 0.01, 0.486)
            ax = _box(fig, *prov)
            panel_partition_effect(ax, ad)
            ax.set_title("", loc="left")
            ax.set_title(f"{_title_word(plabel)} Effect ({'Black' if white else 'White'}=In, Gray=Out)", fontsize=7)
            ax.set_xlabel(_title_word(plabel)); ax.set_ylabel(f"{_title_word(stat)} S/N", fontsize=6.5)
            ax.tick_params(labelsize=6)
            if npart > 10:
                ax.set_xticklabels([t.get_text() for t in ax.get_xticklabels()], rotation=90, fontsize=6)
            ax_eff = ax
            panels.append(_RhsAxes(ax, rend, pref_w=npart * _tick_pitch(ax, rend, 1.25)))
            ax = _box(fig, *prov)
            panel_partition_count(ax, ad)
            if ax.get_legend():
                ax.get_legend().remove()
            ax.set_title("", loc="left")
            ax.set_title(f"S/N vs # {_title_word(plabel)}s", fontsize=7)
            ax.set_xlabel(f"# {_title_word(plabel)}s"); ax.set_ylabel(f"{_title_word(stat)} S/N", fontsize=6.5)
            ax.tick_params(labelsize=6)
            ax_cnt = ax
            panels.append(_RhsAxes(ax, rend, pref_w=min(npart, 10) * _tick_pitch(ax, rend, 2.2)))
        eta = _RhsText(fig, eta_lines)
        legend = _RhsLegend(fig, fg)
        diag = []
        for k in range(len(cs["names"])):
            if (k, k) in cells:
                pb = cells[(k, k)].get_position()
                diag.append((pb.x0, pb.y0, pb.x1, pb.y1))
        rhs = _place_rhs(rend, eta, legend, panels, diag, hx0 + 0.004, hx1 - 0.004,
                         crect[1] + crect[3] - 0.004, crect[1])
        if ad.multi:
            _fit_partition_ticks(ax_eff, ax_cnt, npart, fig)
        layout.update({f"rhs:{nm}": b for nm, b in rhs["boxes"].items()})
        layout["rhs:scale"] = rhs["scale"]
        # each text column's and panel's box, and the panels' axes, for the layout tests
        fig._klip_layout = layout
        fig._klip_axes = {f"rhs:panel{k}": p.ax for k, p in enumerate(panels)}
        if out_png:
            os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
            fig.savefig(out_png, dpi=dpi, facecolor=fig.get_facecolor())
        if out_pdf:
            os.makedirs(os.path.dirname(os.path.abspath(out_pdf)), exist_ok=True)
            fig.savefig(out_pdf, facecolor=fig.get_facecolor())
    return fig


def _trial_times(ad: AnnulusData, i: int, timing: Optional[Dict[str, Any]]) -> Dict[str, Tuple[float, float]]:
    """``{"avg": (eval, reduce), "last": (eval, reduce)}`` in seconds, NaN when unknown.

    ``timing`` comes from the live display (:meth:`LiveDisplay._timing`): ``eval`` is a
    trial's whole time, from its dispatch until it was processed, and ``reduce`` the part
    until its last reduction was back.  Without it -- a panel drawn after the run, or a
    validation trial -- only the records' reduction times are known."""
    if timing and timing.get("avg") is not None:
        return {"avg": tuple(timing["avg"]), "last": tuple(timing["last"])}
    rd = np.asarray((ad.extra or {}).get("reduce", ()), float)
    fin = rd[:i + 1][np.isfinite(rd[:i + 1])]
    last = float(rd[i]) if 0 <= i < rd.size and np.isfinite(rd[i]) else np.nan
    return {"avg": (np.nan, float(np.mean(fin[-50:])) if fin.size else np.nan), "last": (np.nan, last)}


def _sec(v: float) -> str:
    return f"{v:.1f} s" if np.isfinite(v) else "--"


def _step_text(ad: AnnulusData, i: int, bi: int, elapsed_s: float, eta_s: float,
               timing: Optional[Dict[str, Any]] = None) -> List[str]:
    if not (0 <= i < ad.n):
        return ["no evaluation"]
    ph = ad.phases[i]
    y = ad.y[i]
    raw = ad.raw[i]
    cps = ad.clean_per_source[i]
    cl = np.nan
    if cps:
        v = np.array([np.nan if c is None else max(float(c), 0.0) for c in cps])
        cl = float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan
    kd = ad.k_used[i]
    if isinstance(kd, dict):
        kstr = " ".join(f"{p}={_fmtval(v)}" for p, v in kd.items())
    else:
        kstr = _fmtval(kd) if kd is not None else ("searched" if "k_klip" in ad.bases else "--")
    _dw = (ad.extra.get("draws") or [None] * ad.n)[i] if isinstance(ad.extra, dict) else None
    # RunConfig.score_floor: the score is the floor and the mean of the draws lies below it
    _uf = _dw.get("score_unfloored") if isinstance(_dw, dict) else None
    lines = [
        f"eval {i + 1}/{ad.n_iter}   phase {ph}   [{ad.search_mode}]",
        f"score      {_fnum(y)}   (search, upward-biased"
        + (f", floored from {_fnum(float(_uf))}" if _uf is not None else "") + ")",
    ]
    if _dw and _dw.get("draw_n"):
        _ds = _dw.get("draw_scores") or []
        _txt = ", ".join("--" if v is None else f"{float(v):.2f}" for v in _ds)
        _sd = _dw.get("draw_sd")
        lines.append(("  mean of" if _uf is not None else "  = mean of") + f" {int(_dw['draw_n'])} draws [{_txt}]"
                     + (f"   sd {float(_sd):.2f}" if _sd is not None else "")
                     + ("   (image is the last draw)" if len(_ds) > 1 else ""))
    lines += [
        f"raw        {_fnum(raw)}   clean term {_fnum(cl)}",
        f"best       {_fnum(ad.y[bi]) if bi >= 0 else '--'} @ eval {bi + 1 if bi >= 0 else '--'}   (search)",
    ]
    if ad.winner is not None:
        w = ad.winner
        el = w.get("election_score")
        lines.append(f"validated  {_fnum(float(w['winner_score']))} @ eval {int(w['winner_index']) + 1}"
                     + (f" (fresh draws, elected at {_fnum(float(el))})" if el is not None else "")
                     if w.get("validated") else "validated  -- (not validated)")
    else:
        lines.append("validated  -- (after search)")
    lines += [
        f"contrast   {ad.contrast[i]:.3e}   sources {len(ad.sources[i])}",
        f"k          {kstr}",
        "eval       {}  (reduce {})   elapsed {}   ETA {}".format(
            *(_sec(v) for v in _trial_times(ad, i, timing)["last"]), _fmt_hms(elapsed_s), _fmt_hms(eta_s)),
        "",
    ]
    lines += ad.config_lines(i, "-- current config --")
    if bi >= 0 and bi != i:
        lines.append("")
        lines += ad.config_lines(bi, f"-- best config (eval {bi + 1}) --")
    if ad.multi:
        lines.append("")
        lines.append("included: " + ", ".join(ad.selected[i]))
    return lines


# ----------------------------------------------------------------------------
# post-hoc books
# ----------------------------------------------------------------------------
def _fits(path: str) -> Optional[np.ndarray]:
    if not os.path.exists(path):
        return None
    try:
        from astropy.io import fits
        return np.asarray(fits.getdata(path), float)
    except Exception:
        return None


def _same_sources(a, b, tol_as: float = 1e-3, tol_deg: float = 0.01) -> bool:
    """Whether two source lists hold the same positions in any order: separations within
    ``tol_as`` arcsec, angles within ``tol_deg`` degrees."""
    a, left = list(a or []), list(b or [])
    if len(a) != len(left):
        return False
    for p in a:
        for j, q in enumerate(left):
            dth = abs((float(p[1]) - float(q[1]) + 180.0) % 360.0 - 180.0)
            if abs(float(p[0]) - float(q[0])) <= tol_as and dth <= tol_deg:
                del left[j]
                break
        else:
            return False
    return True


def _label_stat(vals) -> float:
    """The median of the finite values circled in a S/N cell (for two sources, their mean), as
    its title gives it (:func:`_snr_title`); nan when none is finite."""
    v = []
    for x in vals or []:
        try:
            f = float(x)
        except (TypeError, ValueError):
            continue
        if np.isfinite(f):
            v.append(f)
    return float(np.median(v)) if v else float("nan")


# ----------------------------------------------------------------------------
# IDL parity books: importance / parallel coordinates / rank / slice / products sheet
# ----------------------------------------------------------------------------
def eta_squared(x: np.ndarray, y: np.ndarray, nbins: int = 8) -> float:
    """Main-effect variance fraction of ``y`` explained by binning on ``x``
    (``eta^2 = Var(E[y|bin]) / Var(y)``; the IDL ``eval_importance`` statistic)."""
    g = np.isfinite(x) & np.isfinite(y)
    x, y = x[g], y[g]
    if x.size < 2 * nbins or np.nanstd(y) == 0:
        return float("nan")
    u = np.unique(x)
    if u.size <= nbins:
        codes = np.searchsorted(u, x)
    else:
        edges = np.quantile(x, np.linspace(0, 1, nbins + 1))
        codes = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, nbins - 1)
    ybar = y.mean()
    num = sum(((y[codes == c].mean() - ybar) ** 2) * (codes == c).sum() for c in np.unique(codes))
    return float(num / (((y - ybar) ** 2).sum() or np.nan))


def _pages(ad: AnnulusData):
    """(label, corner-set) per page: one page per partition (IDL 'Night N') or one global page."""
    if ad.replicated and ad.partitions:
        return [(f"{pid}", ad.corner(pid)) for pid in ad.partitions]
    return [("All", ad.corner(None))]


def _subplots(nrow, ncol, figsize=(8, 6), squeeze=True):
    fig = Figure(figsize=figsize)
    axes = fig.subplots(nrow, ncol, squeeze=squeeze)
    return fig, axes


def render_importance(ad: AnnulusData, out_pdf: str) -> str:
    """IDL ``eval_importance``: horizontal bars of eta^2 per parameter, one page per partition."""
    from matplotlib.backends.backend_pdf import PdfPages
    with _rc(), PdfPages(out_pdf) as pdf:
        for label, cs in _pages(ad):
            fig = Figure(figsize=(7.5, 5.5))
            ax = fig.add_subplot(111)
            eta = np.array([eta_squared(cs["X"][:, j], cs["y"]) for j in range(len(cs["names"]))])
            order = np.argsort(np.nan_to_num(eta, nan=-1))
            ax.barh(np.arange(len(order)), np.nan_to_num(eta[order]), color="#1f77b4")
            ax.set_yticks(np.arange(len(order)))
            ax.set_yticklabels([cs["names"][j] for j in order], fontsize=8)
            for k, j in enumerate(order):
                if np.isfinite(eta[j]):
                    ax.text(eta[j] + 0.002, k, f"{eta[j]:.2f}", va="center", fontsize=7)
            ax.set_xlabel("Main-Effect Variance Fraction (eta^2)")
            ax.set_title(f"{ad.run_name}  Annulus {ad.annulus + 1}  {label}: Parameter Importance  (n={cs['y'].size})", fontsize=9)
            fig.tight_layout()
            pdf.savefig(fig)
            pass
    return out_pdf


def render_paracoord(ad: AnnulusData, out_pdf: str, max_lines: int = 3000) -> str:
    """IDL ``eval_paracoord``: parallel coordinates (parameters normalized to [0, 1]),
    lines colored by score, best in red; one page per partition."""
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib import cm
    with _rc(), PdfPages(out_pdf) as pdf:
        for label, cs in _pages(ad):
            X, y = cs["X"], cs["y"]
            if X.size == 0:
                continue
            Z = (X - cs["lo"]) / np.where(cs["hi"] > cs["lo"], cs["hi"] - cs["lo"], 1.0)
            fig = Figure(figsize=(11, 5.5))
            ax = fig.add_subplot(111)
            norm = mcolors.Normalize(np.nanmin(y), np.nanmax(y))
            order = np.argsort(y)                                   # best drawn last
            if order.size > max_lines:
                order = order[-max_lines:]
            xs = np.arange(Z.shape[1])
            for r in order:
                ax.plot(xs, Z[r], color=cm.viridis(norm(y[r])), lw=0.5, alpha=0.35)
            ax.plot(xs, Z[order[-1]], color="red", lw=1.6, label=f"best {y[order[-1]]:.2f}")
            for j in xs:
                ax.axvline(j, color="k", lw=0.5, alpha=0.4)
            ax.set_xticks(xs)
            ax.set_xticklabels(cs["names"], rotation=45, ha="right", fontsize=8)
            ax.set_ylim(-0.02, 1.02); ax.set_ylabel("Normalized Parameter Value")
            sm = cm.ScalarMappable(norm=norm, cmap="viridis"); sm.set_array([])
            fig.colorbar(sm, ax=ax, pad=0.01).set_label("Search Score")
            ax.set_title(f"{ad.run_name}  Annulus {ad.annulus + 1}  {label}: Parallel Coordinates (Color = Score)", fontsize=9)
            ax.legend(loc="upper right", fontsize=8)
            fig.tight_layout()
            pdf.savefig(fig)
            pass
    return out_pdf


def render_rank(ad: AnnulusData, out_pdf: str) -> str:
    """IDL ``eval_rank``: the two most important parameters (top eta^2) against each
    other, color = score rank; one page per partition."""
    from matplotlib.backends.backend_pdf import PdfPages
    with _rc(), PdfPages(out_pdf) as pdf:
        for label, cs in _pages(ad):
            X, y = cs["X"], cs["y"]
            if X.shape[0] < 4 or X.shape[1] < 2:
                continue
            eta = np.array([eta_squared(X[:, j], y) for j in range(X.shape[1])])
            j1, j2 = np.argsort(np.nan_to_num(eta, nan=-1))[-2:][::-1]
            rank = np.argsort(np.argsort(y))
            fig = Figure(figsize=(7.5, 6))
            ax = fig.add_subplot(111)
            sc = ax.scatter(X[:, j1], X[:, j2], c=rank, cmap="viridis", s=12, alpha=0.85)
            b = np.nanargmax(y)
            ax.scatter([X[b, j1]], [X[b, j2]], marker="*", s=160, facecolor="none", edgecolor="red", lw=1.5, label="best")
            ax.set_xlabel(f"{cs['names'][j1]}  (eta^2 {eta[j1]:.2f})"); ax.set_ylabel(f"{cs['names'][j2]}  (eta^2 {eta[j2]:.2f})")
            fig.colorbar(sc, ax=ax).set_label("Score Rank (High = Better)")
            ax.set_title(f"{ad.run_name}  Annulus {ad.annulus + 1}  {label}: Rank (Top-2 eta^2 Parameters)", fontsize=9)
            ax.legend(fontsize=8)
            fig.tight_layout()
            pdf.savefig(fig)
            pass
    return out_pdf


def render_slice(ad: AnnulusData, out_pdf: str) -> str:
    """IDL ``eval_slice``: score vs each parameter (all evaluations of the partition),
    best marked with a red line, binned median overplotted; one page per partition."""
    from matplotlib.backends.backend_pdf import PdfPages
    with _rc(), PdfPages(out_pdf) as pdf:
        for label, cs in _pages(ad):
            X, y = cs["X"], cs["y"]
            if X.size == 0:
                continue
            npar = X.shape[1]
            ncol = 3; nrow = int(np.ceil(npar / ncol))
            fig, axes = _subplots(nrow, ncol, figsize=(10, 3.0 * nrow), squeeze=False)
            b = int(np.nanargmax(y))
            for j, ax in enumerate(axes.flat):
                if j >= npar:
                    ax.axis("off"); continue
                x = X[:, j]
                ax.scatter(x, y, s=6, alpha=0.45, color="#1f77b4")
                g = np.isfinite(x) & np.isfinite(y)
                if g.sum() > 20:
                    edges = np.quantile(x[g], np.linspace(0, 1, 9))
                    mids, meds = [], []
                    for lo_, hi_ in zip(edges[:-1], edges[1:]):
                        m = g & (x >= lo_) & (x <= hi_)
                        if m.sum() >= 3:
                            mids.append(np.median(x[m])); meds.append(np.median(y[m]))
                    ax.plot(mids, meds, color="k", lw=1.2)
                ax.axvline(x[b], color="red", lw=1.0)
                ax.set_xlabel(cs["names"][j], fontsize=8); ax.set_ylabel("Score", fontsize=8)
                ax.tick_params(labelsize=7)
            fig.suptitle(f"{ad.run_name}  Annulus {ad.annulus + 1}  {label}: Objective vs Parameter (Slices), Red = Best", fontsize=9)
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            pdf.savefig(fig)
            pass
    return out_pdf


def render_products_sheet(run_dir: str, ia: int, out_pdf: str, run: Optional[Dict[str, Any]] = None) -> str:
    """One PDF with the annulus' final images (the IDL ``eval_best / eval_noinj /
    eval_nosub / eval_snrmap(_inj) / eval_stitch(_inj)`` set): winner injected + clean,
    per-partition stacks, S/N maps, and the run-level stitches when present."""
    from matplotlib.backends.backend_pdf import PdfPages
    ad = annulus_from_run(run_dir, ia, run)
    d = os.path.join(run_dir, f"annulus{ia + 1:02d}")
    items = [("Winner: Injected", os.path.join(d, "best_inj.fits")), ("Winner: Clean (No Injection)", os.path.join(d, "best_clean.fits")),
             ("KLIP-FM Response (Test Spiral)", os.path.join(d, "best_fm.fits")),
             ("KLIP-FM: The Winner's Injections", os.path.join(d, "best_fm_inj.fits")),
             ("Stitch: Clean", os.path.join(run_dir, "klip_stitched.fits")), ("Stitch: Injected", os.path.join(run_dir, "klip_stitched_inj.fits")),
             ("Stitch: S/N (Clean)", os.path.join(run_dir, "klip_stitched_snr.fits")), ("Stitch: S/N (Injected)", os.path.join(run_dir, "klip_stitched_snr_inj.fits"))]
    src = ad.winner.get("winner_sources") if ad.winner else None
    with _rc(), PdfPages(out_pdf) as pdf:
        fig, axes = _subplots(2, 4, figsize=(15, 7.6))
        k = 0
        for title, path in items:
            img = _fits(path)
            if img is None:
                continue
            if k >= 8:
                break
            ax = axes.flat[k]; k += 1
            draw_image(ax, img, ad, title, sources=src if "inj" in title.lower() else None,
                       snr="S/N" in title)
        for ax in axes.flat[k:]:
            ax.axis("off")
        fig.suptitle(f"{ad.run_name}  Annulus {ia + 1}: Final Products", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        pdf.savefig(fig); pass
        # per-partition stacks
        for key, title in (("best_inj_partitions.fits", "Winner per Partition: Injected"), ("best_clean_partitions.fits", "Winner per Partition: Clean")):
            st = _fits(os.path.join(d, key))
            if st is None or st.ndim != 3:
                continue
            n = st.shape[0]
            fig, axes = _subplots(1, n, figsize=(3.2 * n, 3.6), squeeze=False)
            parts = (ad.winner or {}).get("partitions") or [str(i) for i in range(n)]
            for j in range(n):
                draw_image(axes[0][j], st[j], ad, f"{title.split(':')[1].strip()} {parts[j] if j < len(parts) else j}",
                           sources=src if "inj" in key else None)
            fig.suptitle(f"{ad.run_name}  Annulus {ia + 1}: {title}", fontsize=10)
            fig.tight_layout(rect=(0, 0, 1, 0.94))
            pdf.savefig(fig); pass
    return out_pdf


def render_verify_books(run_dir: str, ia: int, out_dir: Optional[str] = None,
                        run: Optional[Dict[str, Any]] = None, n_boot: int = 200) -> Dict[str, str]:
    """IDL ``verify_limits`` / ``verify_subsets_inj`` for one annulus, recomputed from
    the saved per-partition stacks (``best_*_partitions.fits``) and the winner's
    injections: (1) contrast limit vs separation per TAP, color = FAP; (2) combined
    clean image + night-STIM map, and the five subset combines around every injection.
    The combined image is the annulus' own (``best_clean.fits`` / ``best_inj.fits``), as
    in the annulus' verify report."""
    from matplotlib.backends.backend_pdf import PdfPages
    from .verify import (DEFAULT_FAP_LIST, DEFAULT_TAP_LIST, SUBSET_NAMES, contrast_limit, limit_tables,
                         verify_injections)
    run = run or load_run(run_dir)
    ad = annulus_from_run(run_dir, ia, run)
    d = os.path.join(run_dir, f"annulus{ia + 1:02d}")
    out_dir = out_dir or d
    comb_c = _fits(os.path.join(d, "best_clean.fits"))
    comb_i = _fits(os.path.join(d, "best_inj.fits"))
    stack = _fits(os.path.join(d, "best_clean_partitions.fits"))
    istack = _fits(os.path.join(d, "best_inj_partitions.fits"))
    if stack is None:
        stack = comb_c
    if istack is None:
        istack = comb_i
    src = [tuple(map(float, s)) for s in ((ad.winner or {}).get("winner_sources") or [])]
    out: Dict[str, str] = {}
    if istack is None or not src:
        return out
    fwhm, px = float(ad.fwhm), float(ad.pxscale)
    setup = run.get("setup") or run.get("checkpoint") or {}
    excl = float(((setup.get("objective") or {}).get("metric") or {}).get("excl_fwhm") or 1.5)
    vkw = dict(known=[tuple(k) for k in (ad.known or ())], angle_convention=ad.angle_convention, excl_fwhm=excl,
               rules=(ad.extra or {}).get("rules") if isinstance(ad.extra, dict) else None)
    # the run's sidelobe rule, as its verify_report took it (the objective records it)
    sl = (setup.get("objective") or {}).get("sidelobes")
    if isinstance(sl, dict):
        from .metrics import Sidelobes
        vkw["sidelobes"] = Sidelobes(**{k: sl[k] for k in ("rotation_deg", "mode", "min_apertures", "floor_fwhm",
                                                            "radial_fwhm") if k in sl})
    # Path A on the annulus' combined images, when both are there and fit the stacks
    fr = np.shape(istack)[-2:]
    own = (comb_c is not None and comb_i is not None and np.ndim(comb_c) == 2 and np.shape(comb_c) == fr
           and np.shape(comb_i) == fr)
    rows, maps = verify_injections(istack, src, fwhm, px, combined=comb_i if own else None,
                                   clean=comb_c if own else None, **vkw)
    # ---- page 1: limits vs separation (winner injections) + search-eval curve (all evals)
    ev_rows = []
    for i in range(len(ad.y)):
        for (rho, th, con), v in zip(ad.sources[i] or [], ad.per_source[i] or []):
            if v is not None and np.isfinite(v) and v > 0 and con > 0:
                ev_rows.append({"rho": rho, "theta": th, "contrast": con, "snr": float(v),
                                "nap": int(np.floor(2 * np.pi * (rho / px) / fwhm))})
    lim_ev = limit_tables(ev_rows, fwhm, px) if ev_rows else None
    fap_img = (0.05, 0.10, 0.20, 1.0 / 3.0, 0.50)                     # per-image FAPs (IDL legend)
    taps = (0.95, 0.90, 2.0 / 3.0, 0.50)
    cols = ["#3b8fd8", "#2e8b57", "#f5a623", "#d0021b", "#9013fe"]
    path1 = os.path.join(out_dir, "verify_limits.pdf")
    with _rc(), PdfPages(path1) as pdf:
        for label, lim in (("Winner Injections", maps.get("limits")), ("All Search-Eval Injections", lim_ev)):
            if lim is None:
                continue
            smp = lim["samples"]
            fig, axes = _subplots(2, 2, figsize=(9, 7))
            for ax, tap in zip(axes.flat, taps):
                for fa, c in zip(fap_img, cols):
                    xs, ys = [], []
                    for b in lim["bins"]:
                        ww = np.abs(smp["rho"] - b["sep"]) <= lim["rbin_as"]
                        napm = max(float(np.mean(smp["nap"][ww])), 1.0)
                        ys.append(contrast_limit(fa / napm, tap, smp["contrast"][ww], smp["snr"][ww], smp["nap"][ww]))
                        xs.append(b["sep"])
                    ax.plot(xs, ys, "o-", ms=4, color=c, label=f"FAP = {fa*100:.0f}%/img")
                ax.set_yscale("log"); ax.set_xlim(0, max(ad.outrad * px * 1.1, 0.1))
                ax.set_title(f"TAP = {tap*100:.1f}%".replace(".0%", "%"))
                ax.set_xlabel("Separation (arcsec)"); ax.set_ylabel("Contrast (Companion/Star)")
            axes.flat[0].legend(fontsize=7, frameon=False)
            fig.suptitle(f"{ad.run_name}  Annulus {ia + 1}: Detection Limits ({label}, n={lim['n_inj']})", fontsize=10)
            fig.tight_layout(rect=(0, 0, 1, 0.95))
            pdf.savefig(fig)
    out["verify_limits"] = path1
    # ---- page 2: combined clean + night-STIM, subset stamps per injection
    path2 = os.path.join(out_dir, "verify_subsets_inj.pdf")
    cmaps = (verify_injections(np.asarray(stack, float), src, fwhm, px, combined=comb_c if own else None, **vkw)[1]
             if stack is not None and np.shape(stack)[-2:] == fr else maps)
    with _rc(), PdfPages(path2) as pdf:
        nsrc = len(rows)
        fig = Figure(figsize=(11, 3.4 + 2.4 * nsrc))
        gs = GridSpec(1 + nsrc, 5, figure=fig, height_ratios=[1.6] + [1.0] * nsrc)
        ax = fig.add_subplot(gs[0, 0:2]); draw_image(ax, cmaps["subsets"]["combined"], ad, "Combined (Clean)", sources=src)
        ax = fig.add_subplot(gs[0, 2:4]); draw_image(ax, cmaps["stim"], ad, "Night-STIM", cmap="inferno", sources=src, flatten=False)
        ax = fig.add_subplot(gs[0, 4]); ax.axis("off")
        ax.text(0, 1, "\n".join([f"inj{r['index']}: rho={r['rho']:.2f}\"  PA={r['theta']:.0f}  c={r['contrast']:.1E}\n"
                                 f"   S/N={r['snr']:.2f}  FAP={r['fap']:.1E}\n   STIM={r['stim']:.2f}  STIM-FAP={r['stim_fap']:.1E}"
                                 for r in rows]), va="top", fontsize=7, family="monospace", transform=ax.transAxes)
        half = int(round(3.0 * fwhm))
        for m, r in enumerate(rows):
            x0, y0 = int(round(r["x"])), int(round(r["y"]))
            for j, name in enumerate(SUBSET_NAMES):
                ax = fig.add_subplot(gs[1 + m, j])
                img = maps["subsets"][name]
                ax.set_title(_title_case(name), fontsize=8)
                if img is None or not np.isfinite(img).any():
                    ax.axis("off"); continue
                cut = img[max(y0 - half, 0):y0 + half + 1, max(x0 - half, 0):x0 + half + 1]
                v = cut[np.isfinite(cut)]
                lo, hi = (np.percentile(v, [1, 99.7]) if v.size else (0, 1))
                ax.imshow(cut, origin="lower", cmap="inferno", vmin=lo, vmax=hi)
                ax.add_patch(matplotlib.patches.Circle((x0 - max(x0 - half, 0), y0 - max(y0 - half, 0)), 0.9 * fwhm,
                                                       fill=False, ec="lime", lw=0.8))
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_xlabel(f"S/N {r['subsets'].get(name, float('nan')):.1f}", fontsize=8)
        fig.suptitle(f"{ad.run_name}  Annulus {ia + 1}: Winner Injections, Night Subsets + STIM", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        pdf.savefig(fig)
    out["verify_subsets_inj"] = path2
    return out


def plot_annulus_books(run_dir: str, ia: int, run: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    """Post-hoc per-annulus books into ``run_dir/annulusNN/``: corner, landscapes,
    parameter-histogram book, EDF, partition map, k-book.  Returns ``{name: path}``."""
    ad = annulus_from_run(run_dir, ia, run)
    d = os.path.join(run_dir, f"annulus{ia + 1:02d}")
    os.makedirs(d, exist_ok=True)
    out = {}
    out["corner"] = render_corner(ad, os.path.join(d, "corner.pdf"))
    out["landscapes"] = render_landscapes(ad, os.path.join(d, "landscapes.pdf"))
    out["parhist"] = render_parhist_book(ad, os.path.join(d, "parhist.pdf"))
    out["edf"] = render_edf(ad, os.path.join(d, "edf.png"))
    out["nightmap"] = render_nightmap(ad, os.path.join(d, "partition_map.png"))
    out["kbook"] = render_kbook(ad, os.path.join(d, "kbook.pdf"))
    out["importance"] = render_importance(ad, os.path.join(d, "importance.pdf"))
    out["paracoord"] = render_paracoord(ad, os.path.join(d, "paracoord.pdf"))
    out["rank"] = render_rank(ad, os.path.join(d, "rank.pdf"))
    out["slice"] = render_slice(ad, os.path.join(d, "slice.pdf"))
    try:
        try:
            out.update(render_verify_books(run_dir, ia, run=run))
        except Exception as exc:  # pragma: no cover - diagnostic book only
            out["verify_error"] = repr(exc)
        out["products"] = render_products_sheet(run_dir, ia, os.path.join(d, "products.pdf"), run)
    except Exception:
        pass
    return out


def plot_calibration(run_dir: str, ia: int, run: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Post-hoc calibration panel from ``calibration.json`` (images: the seed eval has
    none on disk, so the winner FITS are shown with a note)."""
    ad = annulus_from_run(run_dir, ia, run)
    if ad.calibration is None:
        return None
    d = os.path.join(run_dir, f"annulus{ia + 1:02d}")
    seed = 0 if (ad.n and ad.phases[0] == "seed") else -1
    return render_calibration(ad, ad.calibration, os.path.join(d, "calibration_panel.png"),
                              sources=ad.sources[seed] if seed >= 0 else None,
                              per_source=ad.per_source[seed] if seed >= 0 else None,
                              clean_per_source=ad.clean_per_source[seed] if seed >= 0 else None)


def load_eval_images(run_dir: str, ia: int, i: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """The saved per-eval crops of eval ``i`` (0-based) of annulus ``ia`` re-embedded in a
    NaN frame of the full image size: ``(inj, clean)``; ``None`` where not saved."""
    out = []
    for tag in ("inj", "clean"):
        path = os.path.join(run_dir, f"annulus{ia + 1:02d}", "evals", f"eval{i + 1:04d}_{tag}.fits.gz")
        img = None
        if os.path.exists(path):
            try:
                from astropy.io import fits
                with fits.open(path) as h:
                    crop = np.asarray(h[0].data, float)
                    hd = h[0].header
                    full = np.full((int(hd.get("FULLNY", crop.shape[0])), int(hd.get("FULLNX", crop.shape[1]))), np.nan)
                    x0, y0 = int(hd.get("CROPX0", 0)), int(hd.get("CROPY0", 0))
                    full[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
                    img = full
            except Exception:
                img = None
        out.append(img)
    return out[0], out[1]


def _header_sources(path: str) -> Optional[List[Tuple[float, float, float]]]:
    """The injected sources a product's FITS header lists (``INJRHOn`` / ``INJPAn`` / ``INJCONn``)."""
    try:
        from astropy.io import fits
        h = fits.getheader(path)
    except Exception:
        return None
    out = []
    for j in range(1, int(h.get("INJNSRC", 0) or 0) + 1):
        if f"INJRHO{j}" in h and f"INJPA{j}" in h:
            out.append((float(h[f"INJRHO{j}"]), float(h[f"INJPA{j}"]), float(h.get(f"INJCON{j}", 0.0))))
    return out or None


def annulus_end_elapsed(run_dir: str, ia: int) -> Optional[float]:
    """The run's elapsed time (s) at the end of annulus ``ia`` (0-based), its annulus-done
    frame's "Elapsed": the runner's record (``annulus_done.json``, runs since 2026-11-10), else
    estimated from ``heartbeat.json`` and the time the annulus-done frame was written
    (``step_display_white.png``) or, without it, ``winner.json``, when the run was not resumed
    after it.  None when neither tells."""
    d = os.path.join(run_dir, f"annulus{ia + 1:02d}")
    try:
        with open(os.path.join(d, "annulus_done.json")) as f:
            return float(json.load(f)["elapsed_s"])
    except Exception:
        pass
    try:
        with open(os.path.join(run_dir, "heartbeat.json")) as f:
            hb = json.load(f)
        el, t, t0 = float(hb["elapsed_s"]), float(hb["t"]), float(hb.get("started", -np.inf))
    except Exception:
        return None
    for name in ("step_display_white.png", "winner.json"):
        path = os.path.join(d, name)
        if os.path.exists(path):
            T = os.path.getmtime(path)
            if t0 <= T <= t + 1.0:
                return el - (t - T)
            return None
    return None


def _redrawn_final_frame(run_dir: str, ia: int, full: "AnnulusData", i: int, c_inj, c_clean, b_inj, b_clean,
                         fm_note: Optional[str], inj_model_fn=None) -> Tuple["StepImages", Dict[str, Any]]:
    """Return the cells of an annulus' live annulus-done frame, made again from the run's products.

    The best cells hold the validated winner, its committed trial (``best_inj.fits``) circled at its own
    sources, and the stitched cells the running stitch of the finished annuli with its tiles' edges
    (:meth:`klip_tpe.runner.Runner.annulus_end_stitch`).  The KLIP-FM model of the winner's injections,
    their injected-PSF model and the run's elapsed time at the annulus' end
    (:func:`annulus_end_elapsed`) come with them, as :meth:`LiveDisplay.on_annulus_done` drew them.

    Parameters
    ----------
    run_dir : str
        The run directory.
    ia : int
        The annulus, counted from 0.
    full : AnnulusData
        The annulus with every evaluation and its winner.
    i : int
        Index of the last evaluation.
    c_inj : ndarray or None
        The last evaluation's injected image.
    c_clean : ndarray or None
        The last evaluation's clean image.
    b_inj : ndarray or None
        The committed trial's injected image, ``best_inj.fits``.  None takes the winner's own evaluation.
    b_clean : ndarray or None
        The committed trial's clean image.
    fm_note : str or None
        Why the run has no KLIP-FM, for its cell.
    inj_model_fn : callable or None, default None
        Function ``inj_model_fn(sources, shape) -> image`` for an injected-PSF model the run did not save.

    Returns
    -------
    cells : StepImages
        The cells.
    frame : dict
        ``elapsed_s`` and ``step_label``.
    """
    from .runner import Runner
    w = full.winner or {}
    d = os.path.join(run_dir, f"annulus{ia + 1:02d}")
    wi = int(w.get("winner_index", -1))
    b_src = [tuple(float(v) for v in s[:3]) for s in (w.get("winner_sources") or [])] or None
    if b_inj is None:                    # no committed trial on disk: the winner's own evaluation
        b_inj, b_clean = load_eval_images(run_dir, ia, wi)
        b_src = None
    b_lab = None
    if b_src is not None:
        ps = list(w.get("per_source") or [])
        b_lab = ps if len(ps) == len(b_src) else [None] * len(b_src)
    m_src = b_src if b_src is not None else (full.sources[wi] if 0 <= wi < full.n else [])
    fm_inj = _fits(os.path.join(d, "best_fm_inj.fits"))
    fm_img = fm_inj if fm_inj is not None else _fits(os.path.join(d, "best_fm.fits"))
    fm_src = (_header_sources(os.path.join(d, "best_fm_inj.fits" if fm_inj is not None else "best_fm.fits"))
              or (b_src if fm_inj is not None else None))
    inj_model = _fits(os.path.join(d, "best_inj_model.fits"))
    inj_note = None
    if inj_model is None and inj_model_fn is not None and b_inj is not None and m_src:
        inj_model = inj_model_fn(m_src, np.shape(b_inj))
    if inj_model is None:
        inj_note = "not saved by this run\n(klip-tpe render\n--with-data draws it)"
    stitch = {}
    if ia > 0:                           # annulus 1 shows the best images, as the IDL does
        st = Runner.annulus_end_stitch(run_dir, ia)
        if st is not None and st.get("clean") is not None:
            stitch = {"stitch_clean": st["clean"], "stitch_edges": st.get("edges"), "stitch_noise": st.get("noise")}
            if st.get("inj") is not None:
                stitch.update(stitch_inj=st["inj"], stitch_sources=st.get("sources"))
    # the committed trial's clean image's expected noise, which its S/N maps take
    b_noise = _fits(os.path.join(d, "best_noise.fits")) if b_src is not None else None
    if b_noise is not None and np.shape(b_noise) != np.shape(b_clean):
        b_noise = None
    imgs = StepImages(fm_unavailable=fm_note, cur_clean=c_clean, cur_inj=c_inj, best_inj=b_inj, best_clean=b_clean,
                      best_noise=b_noise,
                      best_index=wi, best_sources=b_src, best_labels=b_lab,
                      best_trial="validation trial" if w.get("validated") else None,
                      note="annulus complete", fm_image=fm_img, fm_sources=fm_src,
                      fm_label=("KLIP-FM Model (Winner's Injections)" if fm_inj is not None
                                else "KLIP-FM Cross-Check (Winner, Test Spiral)"),
                      cur_label=f"Ann {ia + 1}/{full.nann}  Last Eval {i + 1}", inj_model=inj_model,
                      inj_model_note=inj_note, **stitch)
    el = annulus_end_elapsed(run_dir, ia)
    lab = "annulus done -- " + ("VALIDATED winner" if w.get("validated") else "winner NOT validated") + \
        " (rebuilt from log)"
    return imgs, {"elapsed_s": el, "step_label": lab}


def _final_stitch_cells(run_dir: str, imgs: "StepImages") -> Optional["StepImages"]:
    """Return an annulus-done frame's cells with the run's final stitch in the stitched cells.

    The running stitch the last annulus-done frame shows is an equal-weight stitch without the seam
    patches, and on NEAR2 (2026-11-15) it differed from the final stitch by up to 0.5 sigma beyond 1.44".
    The run's last frame (:meth:`LiveDisplay.on_finish`, :func:`render_steps`) shows the final one.

    Parameters
    ----------
    run_dir : str
        The run directory, with ``klip_stitched.fits`` and ``klip_stitched_inj.fits``.
    imgs : StepImages
        The last annulus-done frame's cells.

    Returns
    -------
    cells : StepImages or None
        A copy with ``klip_stitched.fits``, its injected stitch and their sources and tile edges in the
        stitched cells, named "Final Stitch", None without a final stitch.
    """
    import dataclasses
    path = os.path.join(run_dir, "klip_stitched.fits")
    clean = _fits(path)
    if clean is None or clean.ndim != 2:
        return None
    ipath = os.path.join(run_dir, "klip_stitched_inj.fits")
    inj = _fits(ipath)
    inj = inj if inj is not None and inj.ndim == 2 else None
    nz = _fits(os.path.join(run_dir, "klip_stitched_noise.fits"))
    return dataclasses.replace(imgs, stitch_clean=clean, stitch_inj=inj,
                               stitch_sources=_header_sources(ipath) if inj is not None else None,
                               stitch_edges=_header_edges(path), stitch_label="Final Stitch", note="run complete",
                               stitch_noise=nz if nz is not None and np.shape(nz) == np.shape(clean) else None)


def render_steps(run_dir: str, annuli: Optional[Sequence[int]] = None, every: int = 1, dpi: int = 90,
                 out_dir: Optional[str] = None, movie: bool = True,
                 partition_label: Optional[str] = None, movie_dir: Optional[str] = None,
                 inj_model_fn=None, reducer=None, stitch_scale: Optional[str] = None,
                 pdf_every: int = 0) -> List[str]:
    """Draw the step panels of a run again from its log and the crops it saved.

    Each annulus' every ``every``-th evaluation and its last are drawn from the per-evaluation crops
    (``annulusNN/evals/``), and where a crop is missing the image cells show the annulus winner's FITS
    with a note.  An annulus' last frame is its annulus-done frame, as the live display drew it
    (:func:`_redrawn_final_frame`), and a finished run ends, as the live one does, on the frame of its
    final stitch (:func:`_final_stitch_cells`), its "Elapsed" from ``heartbeat.json``.  ``klip-tpe
    render`` is this from a terminal.  The PNGs go to ``out_dir``, and with ``movie`` the movie
    ``opt_steps.gif`` and ``.mp4`` to ``movie_dir``.  With ``pdf_every`` the step PDFs the live display
    writes, which it skips while a panel is being drawn, go to ``out_dir/annulusNN/``.

    Parameters
    ----------
    run_dir : str
        The run directory.
    annuli : sequence of int or None, default None
        Annuli to draw, counted from 0.  None draws every one.
    every : int, default 1
        Interval between the evaluations drawn.
    dpi : int, default 90
        Resolution.
    out_dir : str or None, default None
        Directory of the PNGs.  None takes ``<run_dir>/steps``.
    movie : bool, default True
        Whether to put the movie together.
    partition_label : str or None, default None
        What the partition panels call the partitions, for a run written before the reducer carried a
        name.
    movie_dir : str or None, default None
        Directory of the movie.  None takes the run directory, where the live run's movie is.
    inj_model_fn : callable or None, default None
        Function ``inj_model_fn(sources, shape) -> image``, the injected-PSF model of the sources
        (:func:`klip_tpe.injection.injected_model` on the run's reducer), for every frame's best
        evaluation and for a last frame whose run did not save it.
    reducer : Reducer or None, default None
        The run's reducer, built as the run built it, such as by a script, from which that model is
        drawn when ``inj_model_fn`` is None.
    stitch_scale : {"radial", "tile", "one"} or None, default None
        How the stitched image cells are scaled (:data:`STITCH_SCALES`).  None takes
        :data:`STITCH_SCALE`.
    pdf_every : int, default 0
        Interval between the evaluations drawn as ``eval_NNNN_panel.pdf`` too, each annulus' last
        among them, as ``LiveDisplay(pdf_every=)`` writes them.  0 writes none.  One off the ``every``
        grid is drawn as a PDF alone, so the PNGs and the movie stay those of ``every``.

    Returns
    -------
    paths : list of str
        The PNGs written.

    Raises
    ------
    ValueError
        If the reducer's plate scale is not the run's (``run_setup.json``).
    """
    scale_given = check_stitch_scale(stitch_scale)
    pdf_every = max(int(pdf_every or 0), 0)
    run = load_run(run_dir)
    if reducer is not None and inj_model_fn is None:
        from .injection import injected_model
        px = ((run.get("setup") or {}).get("reducer") or {}).get("pxscale")
        if px is not None and abs(float(getattr(reducer, "pxscale", px)) - float(px)) > 1e-9 * max(abs(float(px)), 1.0):
            raise ValueError(f"the reducer has {float(reducer.pxscale):g}\"/px, the run {float(px):g}\"/px "
                             f"(run_setup.json): its injected PSF would be drawn at another scale")
        inj_model_fn = lambda sources, shape: injected_model(reducer, sources, shape)   # noqa: E731
    out_dir = out_dir or os.path.join(run_dir, "steps")
    os.makedirs(out_dir, exist_ok=True)
    try:
        with open(os.path.join(run_dir, "run_setup.json")) as f:
            fm_note = _fm_unavailable_note(json.load(f).get("reducer"))
    except Exception:
        fm_note = None
    from .plots import _annuli
    ias = list(annuli) if annuli is not None else _annuli(run)
    paths: List[str] = []
    step = 0
    fig = None
    # the finished annuli's curves stay on the panel, as on the live panel (LiveDisplay._curves):
    # every annulus before the one drawn, whichever annuli this call draws
    finished: Dict[int, List[Tuple[str, Dict[str, Any], Dict[str, Any]]]] = {}
    for ja, wj in sorted((run.get("winners") or {}).items()):
        wj = wj or {}
        cj = wj.get("grid_curve") or wj.get("contrast_curve")
        tag = f" annulus {int(ja) + 1}"
        lst = []
        if cj:
            lst.append(("injection grid (median over PA)" + tag if wj.get("grid_curve") else
                        "validated winner (injection-calibrated)" + tag, cj, {"color": VALID_COLOR, "lw": 1.6}))
        if wj.get("fm_curve"):
            lst.append(("KLIP-FM cross-check (winner)" + tag, wj["fm_curve"], {"color": FM_COLOR, "lw": 1.4}))
        finished[int(ja)] = lst
    inj_cache: Dict[Tuple[int, int], Optional[np.ndarray]] = {}
    last_ia = max(_annuli(run)) if _annuli(run) else None
    last_done = None                        # the run's last annulus-done frame, for its final frame
    for ia in ias:
        full = annulus_from_run(run_dir, ia, run)
        done = [c for ja in sorted(finished) if ja < ia for c in finished[ja]]
        d = os.path.join(run_dir, f"annulus{ia + 1:02d}")
        b_inj, b_clean = _fits(os.path.join(d, "best_inj.fits")), _fits(os.path.join(d, "best_clean.fits"))
        b_fm = _fits(os.path.join(d, "best_fm_inj.fits"))           # the winner's injections, as live
        if b_fm is None:
            b_fm = _fits(os.path.join(d, "best_fm.fits"))
        note = "winner FITS (rebuilt)" if b_inj is not None else "no images in log"
        wcurve = (full.winner or {}).get("grid_curve") or (full.winner or {}).get("contrast_curve")
        fmcurve = (full.winner or {}).get("fm_curve")
        for i in range(full.n):
            png_due = not i % max(every, 1) or i == full.n - 1
            pdf_due = bool(pdf_every) and ((i + 1) % pdf_every == 0 or i == full.n - 1)
            if not (png_due or pdf_due):
                continue
            ad = annulus_from_run(run_dir, ia, run, upto=i + 1)
            if partition_label:
                ad.partition_label = str(partition_label)
            ad.winner = None if i < full.n - 1 else full.winner
            bi, _ = ad.best()
            c_inj, c_clean = load_eval_images(run_dir, ia, i)
            e_inj, e_clean = load_eval_images(run_dir, ia, bi) if bi != i else (c_inj, c_clean)
            have = c_inj is not None
            final = i == full.n - 1 and bool(full.winner)
            ff = {}
            if final:
                imgs, ff = _redrawn_final_frame(run_dir, ia, full, i, c_inj, c_clean, b_inj, b_clean, fm_note,
                                                inj_model_fn)
            else:
                best_img = e_inj if e_inj is not None else b_inj
                mdl = None
                if inj_model_fn is not None and best_img is not None and 0 <= bi < ad.n and ad.sources[bi]:
                    key = (ia, int(bi))
                    if key not in inj_cache:
                        inj_cache[key] = inj_model_fn(ad.sources[bi], np.shape(best_img))
                    mdl = inj_cache[key]
                imgs = StepImages(fm_unavailable=fm_note, cur_clean=c_clean, cur_inj=c_inj, best_inj=best_img,
                                  best_clean=e_clean if e_clean is not None else b_clean, best_index=bi,
                                  note=None if have else note, fm_image=b_fm if i == full.n - 1 else None,
                                  inj_model=mdl)
            curves = []
            if have and i < full.n - 1:
                lc = _live_curve(c_clean, ad, i)
                if lc:
                    curves.append((f"eval {i + 1} preview", lc, {}))
            curves += done
            if wcurve and i == full.n - 1:
                # the labels of the live frame's (LiveDisplay._curves)
                lab = ("injection grid (median over PA)" if (full.winner or {}).get("grid_curve")
                       else "validated winner (injection-calibrated)")
                curves.append((lab, wcurve, {"color": VALID_COLOR, "lw": 1.6}))
                if fmcurve:
                    curves.append(("KLIP-FM cross-check (winner)", fmcurve, {"color": FM_COLOR, "lw": 1.4}))
            p = os.path.join(out_dir, f"step{step:04d}.png") if png_due else None
            pdf = os.path.join(out_dir, f"annulus{ia + 1:02d}", f"eval_{i + 1:04d}_panel.pdf") if pdf_due else None
            el = ff.get("elapsed_s")
            if el is None:
                el = float(np.nansum(full.wall[:i + 1]))
            if final:
                cnote = "no validated curve for this annulus" if not curves else None
            else:
                cnote = None if have else "rebuilt from log: no live images, so no per-eval preview"
            imgs.stitch_scale = scale_given
            more = {"out_pdf": pdf} if pdf else {}     # by keyword, as a panel without one was always asked
            fig = render_step(ad, i, imgs, p, curves=curves, elapsed_s=float(el),
                              eta_s=float(np.nanmean(full.wall[:i + 1]) * (full.n - i - 1)) if i + 1 < full.n else 0.0,
                              dpi=dpi, fig=fig, step_label=ff.get("step_label") or "(rebuilt from log)",
                              contrast_note=cnote, **more)
            if p is None:
                continue
            paths.append(p)
            step += 1
            if final and ia == last_ia:
                last_done = (ad, i, imgs, curves, float(el), cnote)
    # the run's last frame: the final stitch, once the run has finished (LiveDisplay.on_finish)
    if last_done is not None and os.path.exists(os.path.join(run_dir, "final_results.json")):
        ad, i, imgs, curves, el, cnote = last_done
        cells = _final_stitch_cells(run_dir, imgs)
        if cells is not None:
            try:
                with open(os.path.join(run_dir, "heartbeat.json")) as f:
                    hb = json.load(f)
                if hb.get("stage") == "finished":
                    el = float(hb["elapsed_s"])
            except Exception:
                pass
            p = os.path.join(out_dir, f"step{step:04d}.png")
            cells.stitch_scale = scale_given
            fig = render_step(ad, i, cells, p, curves=curves, elapsed_s=el, eta_s=0.0, dpi=dpi, fig=fig,
                              step_label="run complete -- final stitch (rebuilt from log)", contrast_note=cnote)
            paths.append(p)
            step += 1
    if movie and paths:
        try:
            from .animate import make_movie
            setup = run.get("setup") or run.get("checkpoint") or {}
            intro = render_intro(dict(setup, run_dir=run_dir), os.path.join(out_dir, "intro.png"))
            md = movie_dir or run_dir
            os.makedirs(md, exist_ok=True)
            make_movie(paths, os.path.join(md, "opt_steps.gif"), os.path.join(md, "opt_steps.mp4"), intro=intro)
        except Exception:
            pass
    return paths


# ----------------------------------------------------------------------------
# the live callback
# ----------------------------------------------------------------------------
def _head_curves(live: Optional[Dict[str, Any]], best: Optional[Dict[str, Any]], done: bool = False
                 ) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """Return the contrast panel's first curves, the evaluation's preview and the best evaluation's.

    Parameters
    ----------
    live : dict or None
        This evaluation's preview (:func:`_live_curve_info`).
    best : dict or None
        The best evaluation's preview.
    done : bool, default False
        Whether it is the finished annulus' frame, which leaves the best evaluation's preview out.

    Returns
    -------
    curves : list of tuple
        Each curve's label, dict and line style.
    """
    out = []
    if live:
        out.append(("this eval (preview from its sources)", live, {"color": CUR_COLOR, "lw": 0.9, "ls": "--"}))
    if best and not done:
        out.append(("best eval (preview)", best, {"color": PHASE_COLORS["tpe"], "lw": 1.3}))
    return out


def _abs(path: Optional[str]) -> Optional[str]:
    """Return a path made absolute, for a process that runs in another directory.

    Parameters
    ----------
    path : str or None
        The path.

    Returns
    -------
    path : str or None
        The absolute path, None for None.
    """
    return None if path is None else os.path.abspath(path)


def stitch_cells(run_dir: str, ia: int, sources=None) -> Dict[str, Any]:
    """Return the stitched cells of a panel, the running stitch read from a run directory.

    Parameters
    ----------
    run_dir : str
        The run directory.
    ia : int
        The annulus drawn, counted from 0.  The first annulus has no stitched cells.
    sources : list, callable or None, default None
        The sources injected in the stitch, or a function returning them, asked only when there is an
        injected stitch.

    Returns
    -------
    cells : dict
        ``stitch_clean``, ``stitch_edges``, ``stitch_inj``, ``stitch_sources`` and ``stitch_noise`` as far as
        ``klip_stitched_running.fits``, ``klip_stitched_running_inj.fits`` and
        ``klip_stitched_running_noise.fits`` give them.
    """
    if ia <= 0:
        return {}
    out: Dict[str, Any] = {}
    for key, name in (("stitch_clean", "klip_stitched_running.fits"), ("stitch_inj", "klip_stitched_running_inj.fits")):
        img = _fits(os.path.join(run_dir, name))
        if img is not None and img.ndim == 2:
            out[key] = img
    if "stitch_clean" in out:
        out["stitch_edges"] = _header_edges(os.path.join(run_dir, "klip_stitched_running.fits"))
        nz = _fits(os.path.join(run_dir, "klip_stitched_running_noise.fits"))
        if nz is not None and np.shape(nz) == np.shape(out["stitch_clean"]):
            out["stitch_noise"] = nz
    if "stitch_inj" in out:
        out["stitch_sources"] = (sources() if callable(sources) else sources) or None
    return out


def corner_pick(ad: "AnnulusData", mode: Optional[str], k: int) -> Tuple[Optional[str], int]:
    """Return the partition whose landscape a panel shows, and how far the cycle moves.

    Pooling every partition into one corner overlays landscapes that need not agree.  A parameter can
    be good on one night and poor on the next, and the pooled cloud is then a blur true of no night in
    particular.  So the panel shows one at a time and advances by one each frame, and the title says
    which.

    Parameters
    ----------
    ad : AnnulusData
        The annulus.
    mode : str or None
        ``"cycle"`` (or None) steps through the partitions, ``"pooled"`` overlays them, a partition id pins
        it.
    k : int
        The cycle's count, the panels drawn so far.

    Returns
    -------
    partition : str or None
        The partition, None for the pooled landscape.
    step : int
        1 when the cycle moved, else 0.
    """
    parts = [str(p) for p in (getattr(ad, "partitions", None) or [])]
    if mode == "pooled" or not getattr(ad, "replicated", False) or len(parts) < 2:
        return None, 0
    if mode not in ("cycle", "", None):
        return (mode if mode in parts else None), 0
    return parts[k % len(parts)], 1


def injected_model_image(runner, sources, shape) -> Optional[np.ndarray]:
    """IDL ``disp_injmdl``: the injected-PSF model of ``sources`` as it appears in the final
    (north-up) image, from ``runner``'s reducer (:func:`klip_tpe.injection.injected_model`)."""
    from .injection import injected_model
    return injected_model(getattr(runner, "reducer", None), sources, shape)


class LiveDisplay(RunCallback):
    """Live display callback.

    Parameters
    ----------
    run_dir
        where to write (``steps/``, ``annulusNN/``, ``opt_steps.gif``).
    every
        render cadence in evaluations (a new best and the last evaluation of an
        annulus always render).
    pdf_every
        write ``annulusNN/eval_NNNN_panel.pdf`` every this many evaluations.  A PDF due
        while a panel is still being drawn goes with the next panel drawn, so the run
        never waits for one (:meth:`_skip_pdf`).  0 writes none, forced ones included.
    pdf_force_every
        draw the step PDF every this many evaluations even while another panel is being
        drawn, as the annulus' last always is, so a run faster than its PDFs still has
        those.  It waits behind the panel being drawn, and the next one is forced only
        once it is done (:meth:`_forced_pending`).  0 forces none.
    save_png, show, cmap, dpi
        as named; ``show=True`` keeps an interactive window (``plt.ion``).
    movie
        assemble ``opt_steps.gif`` (and ``.mp4`` when an ffmpeg backend exists) at the end.
    stitch_scale
        how the stitched image cells are scaled, ``"radial"``, ``"tile"`` or ``"one"``
        (:data:`STITCH_SCALES`).  None keeps :data:`STITCH_SCALE`.  Given, it is this
        process's default and the panels process's too.
    """

    def __init__(self, run_dir: str, every: int = 1, pdf_every: int = 10, save_png: bool = True, show: bool = False,
                 cmap: str = "inferno", dpi: int = 100, movie: bool = True, log=None, aliens: bool = False,
                 window_scale: float = 1.0, movie_every: Optional[int] = None, title: Optional[str] = None,
                 stitch_scale: Optional[str] = None, pdf_force_every: int = 200):
        """``aliens=True`` plays IDL's five-act launch movie in the live window during the
        first annulus' calibration and writes ``intro_frames/`` + ``intro.gif``; off by
        default (the calibration panel alone is shown).  ``movie_every`` (evaluations;
        default = ``pdf_every``) rebuilds the running per-annulus progress movie
        ``annulusNN/progress.gif`` / ``.mp4`` (IDL ``annNN_progress.gif`` on the pdf batch);
        0 = only at annulus end.  ``title`` names the run on the panels and the annulus books
        in place of the run directory's name (the README panel's "RX J0534")."""
        self.run_dir = run_dir
        self.title = None if title is None or not str(title).strip() else str(title)
        self.stitch_scale = check_stitch_scale(stitch_scale)
        if self.stitch_scale is not None:
            global STITCH_SCALE
            STITCH_SCALE = self.stitch_scale     # the frames this process draws (thread mode)
        self.movie_every = max(int(pdf_every if movie_every is None else movie_every), 0)
        self._ann_frames: List[str] = []
        self.aliens = bool(aliens)
        self.window_scale = float(window_scale)     # live window = panel size x this (1.0 = the IDL 1850 x 990 window, 1:1 pixels)
        self.every = max(int(every), 1)
        self.pdf_every = max(int(pdf_every), 0)
        self.pdf_force_every = max(int(pdf_force_every or 0), 0)
        # show: False | True/"window" (matplotlib GUI window) | "inline" (update an output cell in
        # place, Jupyter) | "auto" (inline inside a notebook kernel, window otherwise)
        mode = show if isinstance(show, str) else ("window" if show else "")
        mode = mode.lower()
        if mode == "auto":
            mode = "inline" if _in_notebook() else "window"
        # "inline" outside a Jupyter kernel used to push the panel to an IPython display
        # handle that renders nothing in a terminal -- no window, no warning, and no hint
        # that a live display exists at all.  The tutorials are .py files as well as
        # notebooks, so a student running one as a script hit exactly that.  Fall back to
        # the window and say so.
        self._inline_fallback = mode == "inline" and not _in_notebook()
        if self._inline_fallback:
            mode = "window"
            # A scale below 1 sized a notebook's output cell (tutorial 7 asks for 0.55).  The
            # window it falls back to has a fixed size, so that scale left it too small to
            # read: the window gets the whole panel instead, shrunk to fit the screen as ever.
            self.window_scale = max(self.window_scale, 1.0)
        self.inline = mode == "inline"
        self.save_png, self.show, self.cmap, self.dpi, self.movie = save_png, bool(mode), cmap, int(dpi), movie
        # before any GUI toolkit starts: on a Wayland desktop the window goes through XWayland,
        # where the window manager holds its size (winsize.prefer_x11_on_wayland)
        self._wayland_note = prefer_x11_on_wayland() if (self.show and not self.inline) else None
        self._handle = None                          # IPython display handle (inline mode)
        self._log = log
        self._records: List[Dict[str, Any]] = []
        self._ia = -1
        self._step = self._next_step()
        self._paths: List[str] = []
        self._fig = None
        self._best_curve: Optional[Dict[str, Any]] = None
        self._live_reason: Optional[str] = None                 # why the last live preview could not be built
        self._last_images: Dict[str, Any] = {}                  # last on_eval images (annulus-done frame)
        self._calib_info: Optional[Dict[str, Any]] = None
        self._calib_pending = False
        self._val_args: Optional[Dict[str, Any]] = None
        self._t0 = time.time()
        self._setup: Dict[str, Any] = {}
        self._books: List[Any] = []                              # annulus books being drawn elsewhere

    def _next_step(self) -> int:
        """Carry on numbering panels where the run left off.

        A resumed run used to restart at ``step0000.png`` and overwrite the panels of every
        earlier segment one by one -- losing the visual history and scrambling the progress
        movie.  The panels on disk are the record of what the run has done, so a restart
        appends to them.
        """
        import glob as _glob
        import re as _re
        n = -1
        for p in _glob.glob(os.path.join(self.run_dir, "steps", "step*.png")):
            m = _re.search(r"step(\d+)\.png$", os.path.basename(p))
            if m:
                n = max(n, int(m.group(1)))
        return n + 1

    # -- plumbing ------------------------------------------------------------------
    _inj_model: Optional[np.ndarray] = None
    _inj_model_for: int = -1

    def _say(self, runner, msg: str) -> None:
        try:
            (self._log or (runner.log if runner is not None else print))(f"  [display] {msg}")
        except Exception:
            pass

    def _guard(self, runner, what: str, fn, *a, **kw):
        try:
            return fn(*a, **kw)
        except Exception as exc:
            self._say(runner, f"{what} failed: {exc!r}\n" + traceback.format_exc(limit=3))
            return None

    def _ann_dir(self, ia: int) -> str:
        d = os.path.join(self.run_dir, f"annulus{ia + 1:02d}")
        os.makedirs(d, exist_ok=True)
        return d

    def _interactive_backend(self, runner) -> bool:
        """Make sure pyplot has a GUI backend for ``show``; fall back to PNG-only with a
        log line when none is available (e.g. a headless Python or no GUI toolkit)."""
        if getattr(self, "_gui_checked", False) or self.inline:
            return self.show
        self._gui_checked = True
        if getattr(self, "_inline_fallback", False):
            self._say(runner, 'live display: show="inline" only works inside a Jupyter kernel -- '
                              "opening a window instead")
        note = getattr(self, "_wayland_note", None) or prefer_x11_on_wayland()
        if note:
            self._say(runner, f"live window: {note}")
        import matplotlib
        matplotlib.rcParams["toolbar"] = "None"        # no home/arrows bar under the live panel
        cur = matplotlib.get_backend().lower()
        import sys as _sys
        forced = os.environ.get("KLIP_TPE_BACKEND")
        if forced:
            prefer = (forced,)
        elif _sys.platform == "darwin":
            prefer = ("MacOSX", "QtAgg", "TkAgg")
        else:
            prefer = ("QtAgg", "TkAgg", "GTK3Agg")
        if not forced and cur in ("macosx", "qtagg", "qt5agg", "tkagg", "gtk3agg", "gtk4agg", "wxagg"):
            return True
        for cand in prefer:
            try:
                matplotlib.use(cand, force=True)
                import matplotlib.pyplot as plt
                plt.figure(); plt.close()
                self._say(runner, f"live window: using the {cand} backend")
                return True
            except Exception:
                continue
        self._say(runner, "live window: no interactive matplotlib backend available (MacOSX/Qt/Tk) -- "
                          "showing nothing on screen; the panel is still written to steps/stepNNNN.png. "
                          "Install a GUI toolkit (pip install PyQt6) or run inside a framework Python.")
        self.show = False
        return False

    def _figure(self) -> Figure:
        """Offscreen (Agg) figure for the step panel -- used by the render thread only."""
        if self._fig is None:
            self._fig = Figure(figsize=panel_size(self.dpi), dpi=self.dpi)
            FigureCanvasAgg(self._fig)
        return self._fig

    def _figure2(self) -> Figure:
        """Second offscreen figure for what the main thread draws (intro, calibration panel)."""
        if getattr(self, "_fig2", None) is None:
            self._fig2 = Figure(figsize=panel_size(self.dpi), dpi=self.dpi)
            FigureCanvasAgg(self._fig2)
        return self._fig2

    # -- the live window is a viewer: it only ever blits a rendered PNG ------------------
    #
    # Deliberately CLASS attributes, so every LiveDisplay in a process shares one window.  A
    # benchmark is dozens of runs one after another, each with its own run directory and so
    # its own LiveDisplay; per-instance windows would open twenty-four of them and leave them
    # open, since on_finish tears down the render pool but never the window.  Sharing makes
    # the window follow whichever run is going, which is what watching a batch wants.  Only
    # one display is ever live at a time in a process (a batch runs its slots sequentially),
    # so there is nothing to contend over.
    _win = None
    _win_dir = None
    #: device pixels the panel fills in the window (the render thread draws its copies at it)
    _win_px = None
    #: what the window shows, kept to redraw it when the window's pixels change
    _win_src = None

    def _window_show(self, png: Optional[str] = None, fig: Optional[Figure] = None,
                     img: Optional[np.ndarray] = None) -> None:
        """Show a panel in the live window, pixel for pixel: offscreen ``fig`` drawn at the
        window's size, else ``img`` (the render thread's copy at that size), else ``png``
        resampled to it.  Main thread only."""
        if not self.show:
            return
        if self.inline:
            self._inline_show(png=png, fig=fig)
            return
        if not getattr(self, "_gui_checked", False) and not self._interactive_backend(None):
            return                                  # also pins rcParams["toolbar"] = "None" before the window exists
        try:
            import matplotlib.pyplot as plt
            C = LiveDisplay                       # the window lives on the class (see above)
            if C._win is None or not plt.fignum_exists(C._win.number):
                self._open_window(plt)
            if C._win_dir != self.run_dir:         # a batch moved on to the next run
                C._win_dir = self.run_dir
                try:
                    C._win.canvas.manager.set_window_title(f"klip-tpe live -- {os.path.basename(self.run_dir)}")
                except Exception:
                    pass
            box = panel_box(C._win, PANEL_PX)
            if fig is not None and png and _fills((int(fig.bbox.width), int(fig.bbox.height)), box):
                fig = None                         # the PNG just written from it is that size: no second draw
            if fig is not None:
                img = screen_copy(fig, box)        # drawn at the window's size: sharp text
            elif img is not None and not _fills(img, box):
                img = None                         # drawn for an earlier window size
            if img is None and png:
                img = plt.imread(png)
            if img is None:
                return
            C._win_src = (png, img)
            C._win_px = show_panel(C._win, img, PANEL_PX)
            C._win.canvas.draw_idle()
            C._win.canvas.flush_events()           # no show()/pause -> the window is never raised
            note = keep_window_size(C._win)
            if note:
                self._say(None, f"live window: {note}")
            # the WINDOW is shared, the pump clock is not: a display that has just taken the
            # window over should service the event loop at once rather than inherit the
            # previous one's throttle (and shared clocks leak between runs in one process)
            self._last_pump = time.time()
            self._arm_pump()
        except Exception as exc:
            self._say(None, f"live window update failed: {exc!r}")
            self.show = False

    def _open_window(self, plt) -> None:
        """Open the shared live window at ``window_scale`` x the panel, shrunk to fit the
        screen, with resizing off before it first appears (:func:`winsize.open_panel_window`)."""
        C = LiveDisplay
        plt.ion()
        C._win, info = open_panel_window(PANEL_PX, self.window_scale, self.dpi,
                                         f"klip-tpe live -- {os.path.basename(self.run_dir)}")
        C._win_dir, C._win_px, C._win_src = self.run_dir, None, None
        import matplotlib
        dpr = float(getattr(C._win.canvas, "device_pixel_ratio", 1.0) or 1.0)   # 2 on a 2x screen
        w_px, h_px = (int(v) for v in np.round(np.asarray(C._win.get_size_inches()) * C._win.dpi / dpr))
        where = matplotlib.get_backend() + (f" on {info['platform']}" if info["platform"] else "")
        size = f"{w_px} x {h_px} px"
        if info["scale"] < info["asked"] - 1e-3:
            size += f" (the panel at {info['scale']:.2f}, the largest that fits the screen)"
        note = ""
        if not info["fixed"]:
            note = " (a resized window returns to this size"
            note += ("; pip install pyobjc-framework-Cocoa to remove the resize control)"
                     if "macosx" in matplotlib.get_backend().lower() else ")")
        self._say(None, f"live window: {where}, {size}, fixed size{note}")
        if info.get("note"):
            self._say(None, f"live window: {info['note']}")

    def _relayout(self) -> None:
        """Redraw the panel when the window's pixels change (a move to a screen with another
        scale, or a size the window manager held it at), and have the render thread draw
        its copies at the new size."""
        C = LiveDisplay
        win = self._win
        if win is None or C._win_src is None:
            return
        box = panel_box(win, PANEL_PX)
        if C._win_px is not None and tuple(box) == tuple(C._win_px):
            return
        png, img = C._win_src
        if png and os.path.exists(png):
            import matplotlib.pyplot as plt
            img = plt.imread(png)
        C._win_px = show_panel(win, img, PANEL_PX)
        win.canvas.draw_idle()

    def _inline_show(self, png: Optional[str] = None, fig: Optional[Figure] = None) -> None:
        """Jupyter: push the panel into one output cell, updated in place (an IPython
        display handle), at ``window_scale`` x the panel size.  Width and height are both
        given and the image is unconfined, so it keeps that size whatever the width of the
        notebook, and an update does not collapse the cell while the new frame loads."""
        try:
            from IPython.display import Image, display
        except Exception as exc:
            self._say(None, f"inline display needs IPython ({exc!r}); showing nothing")
            self.show = False
            return
        try:
            if fig is not None:
                import io
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=self.dpi, facecolor=fig.get_facecolor())
                data = buf.getvalue()
            elif png and os.path.exists(png):
                with open(png, "rb") as f:
                    data = f.read()
            else:
                return
            w, h = (int(v * self.window_scale) for v in PANEL_PX)          # as the window rounds it
            img = Image(data=data, format="png", width=w, height=h, unconfined=True)
            if self._handle is None:
                self._handle = display(img, display_id=True)
            else:
                self._handle.update(img)
        except Exception as exc:
            self._say(None, f"inline display update failed: {exc!r}")
            self.show = False

    # -- background rendering of the step panel ------------------------------------------
    def _render_pool(self):
        import concurrent.futures as cf
        if getattr(self, "_rex", None) is None:
            self._rex = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="klip-render")
            self._renders: List[Tuple[Any, str]] = []
        return self._rex

    def _submit_render(self, png: Optional[str], fn, *args, **kw):
        """Run ``fn`` on the render thread.

        When it draws a panel for the window, a second draw at the window's own pixel size follows (~1 s,
        against ~4 s for the panel), so the window shows text rendered for its screen instead of resampled to
        it.  The job's result is that copy, None where the PNG is already that size.

        Parameters
        ----------
        png : str or None
            The panel's PNG, None for a job that draws none.
        fn : callable
            The job, called as ``fn(*args, **kw)``.

        Returns
        -------
        future : concurrent.futures.Future
            The job's future.
        """
        want = LiveDisplay._win_px if (png and self.show and not self.inline) else None

        def _job():
            fn(*args, **kw)
            box = LiveDisplay._win_px or want      # the window's newest size
            if not box:
                return None
            f = self._figure()
            if _fills((int(f.bbox.width), int(f.bbox.height)), box):
                return None                        # the PNG on disk is that size already
            return screen_copy(f, box)
        fut = self._render_pool().submit(_job)
        self._renders.append((fut, png))
        from .parallel import IDLE_HOOKS
        if self.show and self._show_latest not in IDLE_HOOKS:
            IDLE_HOOKS.append(self._show_latest)
        return fut

    #: how long to let the render thread finish before giving up on this evaluation's panel
    RENDER_GRACE = 0.25
    #: the same for a validation trial: none.  A validation panel takes several times longer
    #: to draw than a trial takes to score, so the thread is busy at nearly every trial, and
    #: the search's grace made nearly every trial wait it out on the main thread: about
    #: 0.25 s of a NEAR2 trial's 0.52-0.68 s, 5 min of each annulus' validation.
    VALIDATION_GRACE = 0.0
    #: the same for the panel process (:mod:`klip_tpe.panels`), search and validation alike: none.
    #: The panels no longer slow the main thread, so a wait for one would be the only cost they had.
    PROCESS_GRACE = 0.0
    #: the longest the run waits for the panel process at an annulus' end, after which it draws the
    #: panels itself
    PROCESS_WAIT = 900.0
    _skipped_panels = 0
    _skip_warned = False
    #: a PDF came due while the panels were busy, and goes with the next panel drawn
    _pdf_owed = False
    _pdf_warned = False
    #: this annulus' step PDFs: due, drawn and skipped
    _pdf_due_n = 0
    _pdf_drawn_n = 0
    _pdf_skipped_n = 0
    #: the last forced PDF's panel: its message to the panel process, or its future on the render thread
    _forced_id: Optional[int] = None
    _forced_fut = None

    def _render_room(self, grace: Optional[float] = None) -> bool:
        """Return whether a panel can be drawn now without putting one behind another.

        A busy render thread is given a short grace period, long enough that a fast panel simply
        finishes and nothing is skipped at all, and this evaluation goes without a panel only if the
        thread is still busy afterwards.  The panel process gets :attr:`PROCESS_GRACE`, none in
        production, since a wait there is the only cost its panels have.

        Parameters
        ----------
        grace : float or None, default None
            The render thread's grace in seconds, None for :attr:`RENDER_GRACE`.

        Returns
        -------
        room : bool
            True when nothing is being drawn by the end of the grace.

        Notes
        -----
        The window is a live view, so its lag must be bounded by how long *one* panel takes to draw,
        never by how long the run has been going.  ``--display-every 1`` asks for a panel per evaluation.
        A NEAR panel takes far longer to draw than an evaluation takes to run, so without a gate the
        single render thread accumulated a queue that grew for the whole run.  The thread was always
        drawing a frame from minutes ago, the window drifted further behind the longer it lasted (about
        250 evaluations stale and still growing when it was reported), and every queued job held its
        image arrays alive.

        The gate belongs here, before the panel is promised, rather than on the queue.  A panel that was
        never requested costs nothing, whereas canceling one already promised would leave a hole in
        ``steps/`` that the progress movie and the resumed history both read.
        """
        from .parallel import run_idle_hooks
        pp = self._pp
        if pp is not None and pp.broken is None:
            deadline = time.time() + float(self.PROCESS_GRACE)          # drawn elsewhere: no wait here
            while pp.busy("panel"):
                if time.time() >= deadline or pp.broken is not None:
                    return False
                run_idle_hooks()
                time.sleep(0.02)
            return True
        deadline = time.time() + (self.RENDER_GRACE if grace is None else float(grace))
        while True:
            # getattr: the gate runs on the first evaluation, before any render pool exists
            if not any(not f.done() for f, _ in (getattr(self, "_renders", None) or ())):
                return True
            if time.time() >= deadline:
                return False
            run_idle_hooks()                      # the window stays alive while we wait
            time.sleep(0.02)

    #: which landscape the live panel shows: "cycle" steps through the partitions one panel
    #: at a time (IDL), "pooled" overlays them all, a partition id pins one
    corner_mode: str = "cycle"
    _corner_i: int = 0

    def _next_corner_partition(self, ad) -> Optional[str]:
        """Return the partition whose landscape this panel shows, and step the cycle on (:func:`corner_pick`).

        Parameters
        ----------
        ad : AnnulusData
            The annulus.

        Returns
        -------
        partition : str or None
            The partition, None for the pooled landscape.
        """
        pid, step = corner_pick(ad, self.corner_mode, self._corner_i)
        self._corner_i += step
        return pid

    def _skip_panel(self) -> None:
        """Record, and explain once, an evaluation that went without a panel."""
        self._skipped_panels += 1
        if self._skip_warned:
            return
        self._skip_warned = True
        self._say(None, f"a panel takes longer to draw than an evaluation takes to run, so some "
                        f"evaluations are going without one -- this keeps the window showing the "
                        f"current state instead of falling further behind. The run is unaffected; "
                        f"draw every panel afterwards with  klip-tpe render --run-dir {self.run_dir}")

    def _skip_pdf(self, runner) -> None:
        """Record, and explain once, a step PDF that went without its panel.

        The PDF goes with the next panel drawn instead, named for that panel's evaluation.  The annulus' last
        evaluation always gets one, and so does one every :attr:`pdf_force_every` evaluations
        (:meth:`_forced_pending`).  Every PDF due used to be drawn.  On NOMIC's Procyon runs one took about
        13 s and came due every 5 s, so they queued up for the whole annulus, and the run waited up to 15 min
        at each annulus' end before it gave up on the panel process.

        Parameters
        ----------
        runner : Runner
            The runner.
        """
        self._pdf_owed = True
        self._pdf_skipped_n += 1
        if self._pdf_warned:
            return
        self._pdf_warned = True
        n = self.pdf_force_every
        also = (f"Those of evaluations {n}, {2 * n}, ... and of the annulus' last are drawn even so "
                f"(--pdf-force-every). " if n else "That of the annulus' last is drawn even so. ")
        self._say(runner, f"a step PDF came due while a panel was still being drawn, so it goes with the next "
                          f"panel drawn instead, and so do later ones -- the run does not wait for them. {also}Draw "
                          f"them all afterwards with  klip-tpe render --run-dir {self.run_dir} --pdf-every "
                          f"{self.pdf_every}")

    def _pdf_report(self, runner, ia: int) -> None:
        """Log how many of an annulus' step PDFs were drawn, when some were skipped, and start the counts again.

        Parameters
        ----------
        runner : Runner
            The runner.
        ia : int
            The annulus, counted from 0.
        """
        due, drawn, skipped = self._pdf_due_n, self._pdf_drawn_n, self._pdf_skipped_n
        self._pdf_due_n = self._pdf_drawn_n = self._pdf_skipped_n = 0
        self._pdf_owed = False
        if not skipped:
            return
        self._say(runner, f"annulus {ia + 1}: {drawn} step PDFs drawn for the {due} due -- one due while a panel "
                          f"was still being drawn went with the next panel drawn. Draw them all with  klip-tpe "
                          f"render --run-dir {self.run_dir} --pdf-every {self.pdf_every} --annulus {ia + 1}")

    def _pdf_path(self, runner, i: int) -> str:
        """Return the step PDF of the panel about to be drawn, and settle the one owed.

        Parameters
        ----------
        runner : Runner
            The runner.
        i : int
            The panel's evaluation, counted from 0.

        Returns
        -------
        path : str
            ``annulusNN/eval_NNNN_panel.pdf``.
        """
        self._pdf_owed = False
        self._pdf_drawn_n += 1
        return os.path.join(self._ann_dir(runner.ia), f"eval_{i + 1:04d}_panel.pdf")

    def _forced_pending(self) -> bool:
        """Return whether the last forced PDF's panel still waits to be drawn or is being drawn.

        A forced PDF waits behind the panel being drawn.  Were the next one forced too while it still waited,
        forced PDFs coming faster than they are drawn would queue up as every PDF due once did, so the next
        one goes with the next panel drawn instead, as any PDF due then does.

        Returns
        -------
        pending : bool
            True while it is, in the panel process or on the render thread.

        Notes
        -----
        A user's note of 2026-11-29 asked for a PDF every 200 evaluations whatever the run's pace.  A PDF due
        while a panel was being drawn went with the next panel drawn, at whatever evaluation that was, so where
        a run's PDFs fell, and how many there were, followed its pace.
        """
        pp = self._pp
        if pp is not None and pp.broken is None:
            return pp.pending(self._forced_id)
        fut = self._forced_fut
        return fut is not None and not fut.done()

    #: the main thread must hand the GUI a turn at least this often or macOS stops
    #: compositing the window (it is marked unresponsive after ~2 s)
    PUMP_EVERY = 0.05
    PUMP_WARN = 8.0
    _last_pump = 0.0
    _pump_warned = False

    def _pump(self) -> None:
        """Give the GUI event loop a turn.  Main thread only, throttled, never raises.

        This is what keeps the live window from freezing.  Rendering happens off-thread
        and the window only blits, but the blit and the event loop belong to the main
        thread -- and between renders (one per ``every`` evaluations, tens of seconds) the
        main thread is inside NumPy.  macOS marks a process that has not serviced events
        for ~2 s as unresponsive, stops compositing it and leaves the last painted frame on
        screen.  Pumping on every idle tick, not only when a new frame is ready, is the
        difference between a live window and a stale one.
        """
        if not self.show or self.inline or self._win is None:
            return
        if threading.current_thread() is not threading.main_thread():
            return
        now = time.time()
        gap = now - (self._last_pump or now)
        if now - (self._last_pump or 0.0) < self.PUMP_EVERY:
            return
        self._last_pump = now               # per display, not per window (see _window_show)
        if gap > self.PUMP_WARN and not self._pump_warned:
            self._pump_warned = True
            self._say(None, f"the live window went {gap:.0f}s without a GUI turn, so it may look "
                            f"frozen (the run is unaffected). A window that cannot freeze: "
                            f"klip-tpe view --run-dir {self.run_dir}")
        try:
            import matplotlib.pyplot as plt
            if plt.fignum_exists(self._win.number):
                self._win.canvas.flush_events()
                note = keep_window_size(self._win)
                if note:
                    self._say(None, f"live window: {note}")
                self._relayout()
        except Exception:
            pass

    def _arm_pump(self) -> None:
        """Register the idle hook as soon as the window exists, so the event loop is
        serviced from the first evaluation rather than from the first render."""
        from .parallel import IDLE_HOOKS
        if self.show and not self.inline and self._show_latest not in IDLE_HOOKS:
            IDLE_HOOKS.append(self._show_latest)

    def _show_latest(self) -> None:
        """Put the newest finished panel in the window, and log the panels that failed.

        It runs on the main thread, as an idle hook and after each panel asked for, and takes the panel
        process' reports or the render thread's finished panels.
        """
        self._pump()                     # always, even with no render pending
        pp = self._pp
        if pp is not None:
            shown = None
            for r in pp.take():
                if not r.get("ok"):
                    self._say(None, f"{r.get('kind', 'panel')} failed in the panel process: {r.get('error', '')}")
                elif r.get("kind") in ("panel", "final_grid_panel") and r.get("png"):
                    shown = (r["png"], r.get("screen"))
            if shown and self.show and not self._intro_on:
                self._window_show(png=shown[0], img=shown[1])
        if self._fg_state is not None:
            self._fg_draw()                      # a state of the final grid that came while one was drawn
        if not getattr(self, "_renders", None):
            return
        latest = None
        keep = []
        for fut, png in self._renders:
            if fut.done():
                try:
                    r = fut.result()
                    if png:
                        latest = (png, r if isinstance(r, np.ndarray) else None)
                except Exception as exc:
                    self._say(None, f"render failed: {exc!r}")
            else:
                keep.append((fut, png))
        self._renders = keep
        if latest and self.show and not self._intro_on:
            self._window_show(png=latest[0], img=latest[1])

    def _wait_renders(self) -> None:
        """Wait for the panels and movies asked for, then show the newest panel."""
        pp = self._pp
        if pp is not None:
            if pp.broken is None:
                pp.send({"op": "wait"}, reply=True)        # after the panels sent and the movie being made
                if not pp.wait(timeout=self.PROCESS_WAIT) and pp.broken is None:
                    pp.fail(f"its panels were not done after {self.PROCESS_WAIT:.0f} s")
            self._show_latest()
        for fut in list(getattr(self, "_movies", []) or []):
            try:
                fut.result()
            except Exception:
                pass
        for fut, _ in list(getattr(self, "_renders", []) or []):
            try:
                fut.result()
            except Exception:
                pass
        self._show_latest()

    # -- the panel process (klip_tpe.panels) -----------------------------------------------
    _pp = None
    _pp_off = False
    _pp_key = None
    _pp_bkey = None
    _pp_sent = 0
    _rec_gen = 0

    def _reset_records(self, records: Optional[Sequence[Dict[str, Any]]] = None) -> None:
        """Start the annulus' records again, empty or with ``records``, and the panel process' copy with them.

        Parameters
        ----------
        records : sequence of dict or None, default None
            The records, None for none.
        """
        self._records = list(records or [])
        self._rec_gen = getattr(self, "_rec_gen", 0) + 1
        self._pp_sent = 0

    def _panel_proc(self):
        """Return the process that draws the step panels, started at the first panel.

        ``KLIP_TPE_PANELS=thread`` keeps the panels on the render thread (:mod:`klip_tpe.panels`), and so does
        a process that cannot start or that stops, with a line in the log.

        Returns
        -------
        process : PanelProcess or None
            The process, None when the panels are drawn on the render thread.
        """
        pp = self._pp
        if pp is not None:
            if pp.broken is None:
                return pp
            self._say(None, f"the panel process stopped, so the panels are drawn here from now on: {pp.broken}")
            self._close_panels()
            self._pp_off = True
            return None
        if self._pp_off:
            return None
        from . import panels
        if panels.engine() != "process":
            self._pp_off = True
            return None
        try:
            self._pp = panels.PanelProcess({"run_dir": os.path.abspath(self.run_dir), "dpi": self.dpi,
                                            "corner_mode": self.corner_mode})
        except Exception as exc:                  # noqa: BLE001 - the render thread draws them
            self._say(None, f"no panel process ({exc!r}), so the panels are drawn here")
            self._pp_off = True
            return None
        self._pp_key = self._pp_bkey = None
        self._pp_sent = 0
        return self._pp

    def _close_panels(self) -> None:
        """Let the panel process finish what it was sent, then end it."""
        pp, self._pp = self._pp, None
        if pp is not None:
            try:
                pp.close()
            except Exception:                     # noqa: BLE001 - the run is unaffected
                pass

    def _eta_counts(self, runner):
        """Return the annulus' size and records so far as :meth:`_eta_estimate` reads them from its data.

        Parameters
        ----------
        runner : Runner
            The runner.

        Returns
        -------
        counts : SimpleNamespace
            ``n`` and ``n_iter``.
        """
        import types
        return types.SimpleNamespace(n=len(self._records), n_iter=_per_annulus(runner.cfg.n_iter, runner.ia))

    def _window_box(self, png: Optional[str]):
        """Return the window's pixels a panel's screen copy is drawn at.

        Parameters
        ----------
        png : str or None
            The panel's PNG, None when the panels are not saved.

        Returns
        -------
        box : tuple of 2 int or None
            The window's width and height in device pixels, None without a window.
        """
        return LiveDisplay._win_px if (png and self.show and not self.inline) else None

    def _remote_sync(self, pp, runner, model: bool = True) -> None:
        """Send the panel process what it lacks for the next panel.

        That is the annulus' recipe (:func:`runner_recipe`) when the annulus, its calibration or the finished
        annuli changed, the records it has not had, and the best images when the runner keeps others.

        Parameters
        ----------
        pp : PanelProcess
            The process.
        runner : Runner
            The runner.
        model : bool, default True
            Whether the injected-PSF model of the best evaluation's sources goes with new best images, as in
            the search.  Validation keeps the search's.
        """
        key = (self._rec_gen, runner.ia, id(getattr(runner, "_display_calib", None)),
               sum(r is not None for r in runner.results))
        if key != self._pp_key:
            reset = self._pp_key is None or self._pp_key[0] != self._rec_gen
            recipe = runner_recipe(runner)
            if self.title:
                recipe["run_name"] = self.title
            if self.stitch_scale is not None:
                recipe["stitch_scale"] = self.stitch_scale       # the panels process takes it out
            rules = recipe.get("rules")
            if isinstance(rules, dict) and callable(rules.get("kernel_at")):
                from .books import _snapshot                 # the kernels sampled, as the books get them
                recipe["rules"] = _snapshot(annulus_from_records([], **recipe)).extra["rules"]
            pp.send({"op": "recipe", "kw": recipe, "reset": reset})
            if reset:
                self._pp_sent, self._pp_bkey = 0, None
            self._pp_key = key
        if self._pp_sent < len(self._records):
            pp.send({"op": "records", "start": self._pp_sent, "recs": self._records[self._pp_sent:]})
            self._pp_sent = len(self._records)
        bimg = self._best_images(runner)
        brec = bimg.get("record")
        bkey = (runner.ia, None if brec is None else brec.index, id(bimg.get("inj")), id(bimg.get("clean")))
        if bkey == self._pp_bkey:
            return
        fields = {"best_inj": bimg.get("inj"), "best_clean": bimg.get("clean"), "best_noise": self._best_noise(runner)}
        if model:
            if brec is not None and getattr(brec, "annulus", runner.ia) == runner.ia:
                b_src = [s.as_tuple() if hasattr(s, "as_tuple") else tuple(s) for s in (brec.sources or [])]
                mkey = (runner.ia, int(brec.index), tuple(tuple(np.round(t, 6)) for t in b_src))
                if self._inj_model is None or getattr(self, "_inj_model_key", None) != mkey:
                    b_img = bimg.get("inj")
                    self._inj_model = injected_model_image(runner, b_src, None if b_img is None else np.shape(b_img))
                    self._inj_model_key = mkey
            fields["inj_model"] = self._inj_model
        pp.send({"op": "best", "fields": fields})
        self._pp_bkey = bkey

    def _on_eval_remote(self, pp, runner, record, inj, i: int, cur_inj, cur_clean, is_best: bool, last: bool,
                        pdf_want: bool, movie_due: bool, drawn: bool, calib: bool,
                        cur_noise: Any = None, forced: bool = False) -> None:
        """Hand a drawn evaluation's panel to the panel process.

        The process gets the records it lacks, the best images when they changed, this evaluation's images
        and the panel's numbers, and builds the annulus' data, the contrast preview and the stitched cells
        itself.  The main thread builds the data only for the calibration panel, once an annulus.  A panel
        is skipped at once when the process is still drawing one, but for the annulus' last evaluation and a
        forced PDF's, and a new best evaluation's preview still goes for the panels to come.  A PDF that is
        skipped goes with the next panel drawn (:meth:`_skip_pdf`).

        Parameters
        ----------
        pp : PanelProcess
            The process.
        runner : Runner
            The runner.
        record : EvalRecord
            The evaluation's record.
        inj : EvalImages or None
            Its injected images.
        i : int
            Its index.
        cur_inj : ndarray or None
            Its injected image.
        cur_clean : ndarray or None
            Its clean image.
        is_best : bool
            Whether it is the best so far.
        last : bool
            Whether it is the annulus' last.
        pdf_want : bool
            Whether its panel goes to a PDF too, one being due now or owed from earlier.
        movie_due : bool
            Whether the progress movie is due.
        drawn : bool
            Whether it gets a panel.
        calib : bool
            Whether the calibration panel waits for it.
        cur_noise : ndarray or callable or None, default None
            Its clean image's expected noise, for its S/N maps, or a function of no arguments returning it,
            called only when the panel goes out.  At ``--display-every 1`` every evaluation is drawn but most
            panels of a quick search are skipped, and the map of the whole frame was made for each of them on
            the run's main thread (a user's note of 2026-12-08).
        forced : bool, default False
            Whether its PDF is drawn even while another panel is (:meth:`_forced_pending`).
        """
        if calib:
            ad = self._data(runner)
            self._calib_pending = False
            self._guard(runner, "calibration panel", render_calibration, ad, self._calib_info,
                        os.path.join(self._ann_dir(runner.ia), "calibration_panel.png"), clean=cur_clean, inj=cur_inj,
                        sources=ad.sources[i], per_source=ad.per_source[i], clean_per_source=ad.clean_per_source[i],
                        cmap=self.cmap, target=tuple(runner.cfg.calibration.target))
        if not drawn:
            if movie_due:
                self._submit_progress_movie(runner.ia)
            return
        if not (last or forced or self._render_room()):
            if is_best and cur_clean is not None:
                self._remote_sync(pp, runner)
                pp.send({"op": "best_curve", "i": i, "clean": cur_clean})
            self._skip_panel()
            if pdf_want:
                self._skip_pdf(runner)
            if movie_due:
                self._submit_progress_movie(runner.ia)
            return
        self._remote_sync(pp, runner)
        if callable(cur_noise):
            cur_noise = cur_noise()
        bimg = self._best_images(runner)
        brec = bimg.get("record")
        bi = int(brec.index) if brec is not None and getattr(brec, "annulus", runner.ia) == runner.ia else None
        fm = bimg.get("fm") or {}
        fm_img = fm.get("fm_image")
        if fm_img is None and inj is not None and getattr(inj, "fm_image", None) is not None:
            fm_img = inj.fm_image
        fm_src = [s.as_tuple() if hasattr(s, "as_tuple") else tuple(s) for s in (fm.get("sources") or [])] or None
        elapsed = time.time() - runner.wall0 + runner.wall_prev
        et = self._eval_times[-50:]
        per = (et[-1] - et[0]) / (len(et) - 1) if len(et) >= 2 else np.nan
        last_s = et[-1] - et[-2] if len(et) >= 2 else np.nan
        eta, eta_full = self._eta_estimate(runner, self._eta_counts(runner), per)
        png = os.path.join(self.run_dir, "steps", f"step{self._step:04d}.png") if self.save_png else None
        pdf = self._pdf_path(runner, i) if pdf_want else None
        if png:
            os.makedirs(os.path.dirname(png), exist_ok=True)
        self._note_trial(record)        # its time so far: everything but drawing this panel
        timing = self._timing(runner, per)
        mid = pp.send({"op": "panel", "i": i, "is_best": bool(is_best), "live": True, "corner": True, "stitch": True,
                       "stitch_sources": self._stitch_sources(runner) if runner.ia > 0 else None,
                       "cur": {"cur_clean": cur_clean, "cur_inj": cur_inj, "cur_noise": cur_noise},
                       "img": {"fm_unavailable": getattr(self, "_fm_note", None) or _fm_wait_note(runner),
                               "best_index": bi, "fm_image": fm_img, "fm_sources": fm_src,
                               "fm_label": None if bi is None else f"KLIP-FM preview (best, eval {bi + 1})"},
                       "tail": self._curve_tail(runner, runner.ia),
                       "kw": {"elapsed_s": elapsed, "eta_s": eta, "eta_full_s": eta_full, "cmap": self.cmap,
                              "loop_s": per, "last_s": last_s, "step_label": "NEW BEST" if is_best else "",
                              "timing": timing},
                       "png": _abs(png), "pdf": _abs(pdf), "box": self._window_box(png)}, reply=True)
        if forced:
            self._forced_id = mid
        if png:
            self._paths.append(png); self._ann_frames.append(png)
            self._step += 1
        if movie_due:
            self._submit_progress_movie(runner.ia)
        self._show_latest()

    def _validation_remote(self, pp, runner, ia: int, ci: int, n_cand: int, e: int, t: int, n_valid: int,
                           inj, clean, sources, r, trials) -> None:
        """Hand a validation trial's panel to the panel process, as :meth:`on_validation_trial` draws it.

        Parameters
        ----------
        pp : PanelProcess
            The process.
        runner : Runner
            The runner.
        ia : int
            The annulus, counted from 0.
        ci : int
            The candidate, counted from 0.
        n_cand : int
            Number of candidates.
        e : int
            The candidate's evaluation.
        t : int
            The trial, counted from 0.
        n_valid : int
            Number of trials.
        inj : EvalImages or ndarray or None
            The trial's injected images.
        clean : EvalImages or ndarray or None
            Its clean images.
        sources : sequence
            Its sources.
        r : ScoreResult
            Its score.
        trials : sequence of float
            The candidate's trial scores so far.
        """
        if not self._records:
            return
        self._eta_mark(runner, "val")                # every trial, drawn or not: it is the ETA's clock
        if not self._render_room():
            self._skip_panel()
            return
        et = getattr(self, "_eval_times", [])[-50:]
        per = (et[-1] - et[0]) / (len(et) - 1) if len(et) >= 2 else np.nan
        trials_left = (n_cand - ci - 1) * n_valid + (n_valid - t - 1)
        eta, eta_full = self._eta_estimate(runner, self._eta_counts(runner), per, in_validation=True,
                                           trials_left=trials_left)
        img_i = None if inj is None else getattr(inj, "image", inj)
        img_c = None if clean is None else getattr(clean, "image", clean)
        src = [s.as_tuple() if hasattr(s, "as_tuple") else tuple(s) for s in sources]
        ps = [None if not np.isfinite(v) else float(v) for v in getattr(r, "per_source", [])]
        rps = getattr(r, "raw_per_source", None)
        rps = None if rps is None else [None if not np.isfinite(v) else float(v) for v in rps]
        cps = getattr(r, "clean_per_source", None)
        cps = None if cps is None else [None if not np.isfinite(v) else float(v) for v in cps]
        done = [v for v in trials if v is not None and np.isfinite(v)]
        med = float(np.median(done)) if done else np.nan
        self._remote_sync(pp, runner, model=False)
        bimg = self._best_images(runner)
        b_src = [s.as_tuple() if hasattr(s, "as_tuple") else tuple(s)
                 for s in (bimg.get("sources") or [])] or None
        brec = bimg.get("record")
        png = os.path.join(self.run_dir, "steps", f"step{self._step:04d}.png") if self.save_png else None
        if png:
            os.makedirs(os.path.dirname(png), exist_ok=True)
        label = f"VALIDATION  cand {ci + 1}/{n_cand}  trial {t + 1}/{n_valid}  median so far {med:.2f}" if done else \
            f"VALIDATION  cand {ci + 1}/{n_cand}  trial {t + 1}/{n_valid}"
        pp.send({"op": "panel", "i": int(e), "winner_none": True, "stitch": True,
                 "stitch_sources": self._stitch_sources(runner) if runner.ia > 0 else None,
                 "cur": {"cur_clean": img_c, "cur_inj": img_i},
                 "img": {"fm_unavailable": getattr(self, "_fm_note", None), "best_index": int(e), "best_sources": b_src,
                         "best_labels_from": None if b_src is None else
                         (None if brec is None else int(brec.index), len(b_src)),
                         "fm_image": (bimg.get("fm") or {}).get("fm_image"),
                         "cur_label": f"Ann {ia + 1}/{runner.cfg.nann}  Valid {ci + 1}/{n_cand} "
                                      f"Trial {t + 1}/{n_valid} (Eval {e + 1})",
                         "cur_override": {"sources": src, "per_source": ps, "raw_per_source": rps,
                                          "clean_per_source": cps, "score": float(getattr(r, "score", np.nan)),
                                          "raw": np.nan}},
                 "tail": self._curve_tail(runner, runner.ia),
                 "kw": {"elapsed_s": time.time() - runner.wall0 + runner.wall_prev, "eta_s": eta,
                        "eta_full_s": eta_full, "cmap": self.cmap, "loop_s": per, "step_label": label},
                 "png": _abs(png), "pdf": None, "box": self._window_box(png)}, reply=True)
        if png:
            self._paths.append(png); self._ann_frames.append(png); self._step += 1
        self._show_latest()

    def _running_stitch(self, runner) -> Dict[str, Any]:
        """Return the running stitch for the stitched cells, after the first annulus.

        Parameters
        ----------
        runner : Runner
            The runner.

        Returns
        -------
        cells : dict
            ``stitch_clean``, ``stitch_edges`` (its ``EDGES`` header), ``stitch_inj`` and ``stitch_sources``
            as far as ``klip_stitched_running*.fits`` give them, empty in annulus 1, which shows the best
            images, as the IDL predecessor does.  While an annulus runs its running best is in the stitch
            with that evaluation's sources, and once it is done its winner with the winner's.
        """
        ia = int(getattr(runner, "ia", 0) or 0)
        return stitch_cells(self.run_dir, ia, (lambda: self._stitch_sources(runner)) if ia > 0 else None)

    def _stitch_sources(self, runner) -> Optional[List[Tuple[float, ...]]]:
        """Return the sources injected in the running stitch.

        Parameters
        ----------
        runner : Runner
            The runner.

        Returns
        -------
        sources : list of tuple or None
            Each finished annulus' winner's sources, and while an annulus runs its running best's, None
            without any.
        """
        src = []
        done = False
        for r in getattr(runner, "results", []) or []:
            if r is not None:
                src.extend(tuple(t) for t in getattr(r, "winner_sources", []) or [])
                done = done or int(getattr(r, "annulus", -1)) == int(getattr(runner, "ia", -2))
        # while the annulus runs, its running best is in the stitch with that eval's sources;
        # once it is done, its winner is, with the winner's sources (counted above)
        b = self._best_images(runner)
        brec = b.get("record")
        if not done and brec is not None and getattr(brec, "sources", None):
            src.extend(t.as_tuple() if hasattr(t, "as_tuple") else tuple(t) for t in brec.sources)
        return src or None

    def _data(self, runner) -> AnnulusData:
        ad = None
        if not self._records and getattr(runner, "history", None) is not None and len(runner.history):
            # resumed mid-annulus: the live record list is empty, take the annulus from the log on disk
            try:
                ad = annulus_from_run(self.run_dir, runner.ia)
            except Exception:
                ad = None
        if ad is None:
            ad = annulus_from_runner(runner, self._records)
        if self.title:
            ad.run_name = self.title
        return ad

    def _curves(self, runner, ad: AnnulusData, live: Optional[Dict[str, Any]], done: bool = False):
        """Return the contrast panel's curves.

        They are this evaluation's preview, the best evaluation's preview (and its KLIP-FM preview with
        ``fm_preview``) and, once an annulus is finished, its validated injection curve with the KLIP-FM
        cross-check curve.

        Parameters
        ----------
        runner : Runner
            The runner.
        ad : AnnulusData
            The annulus.
        live : dict or None
            This evaluation's preview.
        done : bool, default False
            Whether it is the finished annulus' frame.

        Returns
        -------
        curves : list of tuple
            Each curve's label, dict and line style.

        Notes
        -----
        The finished annulus' frame leaves the best evaluation's preview out.  It is that evaluation's own
        few injections, and validation's curve replaces it.  Left in, it drew a second solid curve beside
        the validated one in the IDL panel, which colors both alike, so the final frame showed two curves
        that disagree for no reason a reader could see.
        """
        return _head_curves(live, self._best_curve, done) + self._curve_tail(runner, ad.annulus, done)

    def _curve_tail(self, runner, annulus: int, done: bool = False) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        """Return the contrast panel's curves after the two previews.

        They are the best evaluation's KLIP-FM preview while the annulus runs and the validated curves of
        every finished annulus, the run's own.

        Parameters
        ----------
        runner : Runner
            The runner.
        annulus : int
            The annulus drawn, counted from 0.
        done : bool, default False
            Whether it is the finished annulus' frame.

        Returns
        -------
        curves : list of tuple
            Each curve's label, dict and line style.
        """
        out = []
        fm_prev = (self._best_images(runner).get("fm") or {}).get("curve") if not done else None
        if fm_prev:
            out.append(("KLIP-FM preview (best eval)", fm_prev, {"color": FM_COLOR, "lw": 1.0, "ls": "--"}))
        # validated winners of EVERY finished annulus stay on the panel (IDL's cumulative curve):
        # the injection grid's curve where the run made one (one injection per reduction, the
        # median over position angle with its 16-84 % band), else the validation samples' fit
        for r in runner.results:
            if r is None:
                continue
            tag = f" annulus {r.annulus + 1}" if r.annulus != annulus else ""
            if getattr(r, "grid_curve", None):
                out.append((f"injection grid (median over PA){tag}", r.grid_curve, {"color": VALID_COLOR, "lw": 1.6}))
            elif r.contrast_curve:
                out.append((f"validated winner (injection-calibrated){tag}", r.contrast_curve,
                            {"color": VALID_COLOR, "lw": 1.6}))
            if getattr(r, "fm_curve", None):
                out.append((f"KLIP-FM cross-check (winner){tag}", r.fm_curve, {"color": FM_COLOR, "lw": 1.4}))
        return out

    @staticmethod
    def _best_images(runner) -> Dict[str, Any]:
        b = getattr(runner, "best_images", None)
        if b is None:
            b = getattr(runner, "_best_images", None)
        return b or {}

    @staticmethod
    def _noise(runner, ev) -> Optional[np.ndarray]:
        """Return the expected noise of an evaluation's clean images for their S/N maps, or None.

        Parameters
        ----------
        runner : Runner
            The runner, whose ``_noise_of`` gives it under ``RunConfig.snr_noise``.
        ev : EvalImages or None
            The clean images, with their residual frames' counts.

        Returns
        -------
        noise : ndarray or None
            The map, None without one.
        """
        fn = getattr(runner, "_noise_of", None)
        if fn is None or ev is None or not hasattr(ev, "counts"):
            return None
        try:
            return fn(ev)
        except Exception:                   # noqa: BLE001 - the S/N cells do without it
            return None

    def _best_noise(self, runner) -> Optional[np.ndarray]:
        """Return the expected noise of the best images, the running best's or an annulus winner's, or None.

        Parameters
        ----------
        runner : Runner
            The runner.

        Returns
        -------
        noise : ndarray or None
            The map, None without one.
        """
        b = self._best_images(runner)
        ci = b.get("clean_images")
        if ci is not None and b.get("clean") is not None and getattr(ci, "image", None) is b.get("clean"):
            return self._noise(runner, ci)
        d = (getattr(runner, "_ann_images", None) or {}).get(int(getattr(runner, "ia", -1)))
        if d is not None and b.get("clean") is not None and d.get("clean") is b.get("clean"):
            return d.get("noise")
        return None

    # -- hooks ---------------------------------------------------------------------
    # -- launch movie (IDL near2m_intro_frame) -------------------------------------
    _intro_f: int = 0
    _intro_on: bool = False
    _intro_last: float = 0.0

    def _intro_tick(self) -> None:
        """Advance the launch movie one frame in the live window (called from the main
        thread while it waits for worker results)."""
        if not self._intro_on or not self.show:
            return
        from .intro import FRAME_DT, N_RELEASE, draw_intro_frame
        now = time.time()
        if now - self._intro_last < FRAME_DT:
            return
        self._intro_last = now
        try:
            fig = self._figure2()
            draw_intro_frame(fig, self._intro_f)
            self._window_show(fig=fig)
            if self.save_png and self._intro_f % 2 == 0 and getattr(self, "_intro_dir", None):
                fig.savefig(os.path.join(self._intro_dir, f"introframe_{self._intro_f:05d}.png"), dpi=80,
                            facecolor=fig.get_facecolor())
        except Exception as exc:
            self._say(None, f"intro stopped: {exc!r}")
            self._intro_on = False
            return
        self._intro_f += 1
        if self._intro_f >= N_RELEASE:
            self._intro_on = False                 # hand the window to the calibration panel
            self._intro_gif()

    def _intro_gif(self) -> None:
        """Assemble intro.gif from whatever intro frames were captured."""
        d = getattr(self, "_intro_dir", None)
        if not d or not os.path.isdir(d):
            return
        paths = sorted(os.path.join(d, f) for f in os.listdir(d) if f.startswith("introframe_") and f.endswith(".png"))
        if len(paths) < 2 or os.path.exists(os.path.join(self.run_dir, "intro.gif")):
            return
        try:
            from .animate import make_movie
            from .intro import FRAME_DT
            make_movie(paths, os.path.join(self.run_dir, "intro.gif"), None, fps=1.0 / (FRAME_DT * 2 * 1.2))
        except Exception:
            pass

    def _intro_stop(self) -> None:
        was_on = self._intro_on
        self._intro_on = False
        if was_on:
            self._intro_gif()
        try:
            from .parallel import IDLE_HOOKS
            if self._intro_tick in IDLE_HOOKS:
                IDLE_HOOKS.remove(self._intro_tick)
        except Exception:
            pass

    # ---- ETA bookkeeping (IDL: measured per-annulus calib + validation reserves) ---------------
    def _eta_clock(self, runner) -> Dict[str, Any]:
        c = getattr(self, "_eta", None)
        if c is None:
            c = self._eta = dict(ia=-1, ann_t0=np.nan, search_t0=np.nan, val_t0=np.nan, val_times=[],
                                 t_cal_tot=0.0, n_cal=0, t_val_tot=0.0, n_val=0)
        if c["ia"] != runner.ia:                       # new annulus: its calibration starts now
            c.update(ia=runner.ia, ann_t0=time.time(), search_t0=np.nan, val_t0=np.nan, val_times=[])
        return c

    def _eta_mark(self, runner, phase: str) -> None:
        """``phase`` = 'cal' (a calibration trial), 'search' (an evaluation), 'val' (a
        validation trial) or 'done' (annulus finished): closes the calibration /
        validation stopwatches like IDL's ``t_cal_tot`` / ``t_val_tot``."""
        c = self._eta_clock(runner)
        now = time.time()
        if phase == "search" and not np.isfinite(c["search_t0"]):
            c["search_t0"] = now
            if np.isfinite(c["ann_t0"]):
                c["t_cal_tot"] += now - c["ann_t0"]; c["n_cal"] += 1
        elif phase == "val":
            if not np.isfinite(c["val_t0"]):
                c["val_t0"] = now
            c["val_times"].append(now)
        elif phase == "done" and np.isfinite(c["val_t0"]):
            c["t_val_tot"] += now - c["val_t0"]; c["n_val"] += 1
            c["val_t0"] = np.nan

    def _eta_estimate(self, runner, ad: AnnulusData, per: float, in_validation: bool = False,
                      trials_left: int = 0) -> Tuple[float, float]:
        """IDL ``rem_ann`` / ``rem`` (optimize_near_2_tpe, 'ETA / elapsed'): remaining wall
        time for this annulus and for the whole run.  Remaining evals (this annulus +
        future annuli) at the current per-eval loop time, plus the measured calibration and
        validation time per annulus for every future annulus, this annulus' pending
        validation (``cal_avg * n_top * (1 + n_valid) / 3`` until the first one is
        measured; during validation the measured per-trial time x trials left) and a
        reserve for still-available re-calibration restarts (``recal_check`` evals each)."""
        c = self._eta_clock(runner)
        cfg = runner.cfg
        av = float(per) if np.isfinite(per) else np.nan
        if not np.isfinite(av):
            return np.nan, np.nan
        vc, cc = cfg.validation, cfg.calibration
        n_fut = max(cfg.nann - 1 - runner.ia, 0)
        rem_this = 0 if in_validation else max(ad.n_iter - ad.n, 0)
        rem_fut = sum(cfg.per_annulus(cfg.n_iter, j) for j in range(runner.ia + 1, cfg.nann))
        cal_avg = c["t_cal_tot"] / c["n_cal"] if c["n_cal"] else 0.0
        has_val = vc.n_top >= 1 and vc.n_valid >= 1
        val_est = cal_avg * (vc.n_top * (1.0 + vc.n_valid)) / 3.0 if has_val else 0.0
        val_avg = c["t_val_tot"] / c["n_val"] if c["n_val"] else val_est
        if in_validation:
            vt = c["val_times"]
            per_trial = (vt[-1] - c["val_t0"]) / max(len(vt) - 1, 1) if len(vt) >= 2 else av
            val_this = per_trial * max(trials_left, 0)
        else:
            val_this = val_avg
        ovh_fut = (cal_avg + val_avg) * n_fut
        recal_left = max(cc.recal_budget - getattr(runner, "_recal_done", 0), 0) if cc.recal_check > 0 else 0
        recal_rsv = recal_left * cc.recal_check * av if (not in_validation and ad.n < cc.recal_check) else 0.0
        rem_ann = av * rem_this + val_this + recal_rsv
        rem_full = av * (rem_this + rem_fut) + val_this + ovh_fut + recal_rsv
        return float(rem_ann), float(rem_full)

    def on_setup(self, runner) -> None:
        self._t0 = time.time()
        if self.show:
            self._interactive_backend(runner)
        try:
            p = os.path.join(runner.run_dir, "run_setup.json")
            with open(p) as f:
                self._setup = json.load(f)
        except Exception:
            self._setup = {"config": runner.cfg.to_dict(), "space": runner.space.to_dict(), "run_dir": runner.run_dir}
        try:
            self._fm_note = _fm_unavailable_note(runner.reducer.describe())
        except Exception:
            self._fm_note = None
        resumed = bool(getattr(runner, "_resumed", False))
        if not resumed:
            self._guard(runner, "intro", render_intro, dict(self._setup, run_dir=runner.run_dir),
                        os.path.join(self.run_dir, "steps", "intro.png"), dpi=self.dpi)
        if self.show:
            # open the window now: on a resume with the newest frame of the run (the next
            # evaluation may be minutes away), on a fresh start with the intro card
            sd = os.path.join(self.run_dir, "steps")
            frames = sorted(f for f in (os.listdir(sd) if os.path.isdir(sd) else []) if f.startswith("step") and f.endswith(".png"))
            first = os.path.join(sd, frames[-1]) if frames else os.path.join(sd, "intro.png")
            if os.path.exists(first):
                self._guard(runner, "window", self._window_show, first)
        # launch movie (opt-in): with a live window the frames are captured from the window as
        # it plays (IDL cgsnapshot); otherwise they are rendered here, on the main thread -- a
        # background thread would garbage-collect Tk objects off the GUI thread.
        if self.aliens and self.save_png and getattr(runner, "ia", 0) == 0 and not resumed:
            self._intro_dir = os.path.join(self.run_dir, "intro_frames")
            os.makedirs(self._intro_dir, exist_ok=True)
            if not self.show:
                from .intro import render_intro_frames
                self._guard(runner, "intro movie", render_intro_frames, self.run_dir, log=lambda m: self._say(runner, m))
        if self.aliens and self.show and getattr(runner, "ia", 0) == 0 and not resumed:
            from .parallel import IDLE_HOOKS
            self._intro_on, self._intro_f = True, 0
            if self._intro_tick not in IDLE_HOOKS:
                IDLE_HOOKS.append(self._intro_tick)

    def on_calibration_trial(self, runner, ia: int, trial: int, contrast: float, msnr: float, images) -> None:
        """IDL ``near2m_calshow``: after every calibration trial draw the clean | injected
        panel (window, once the launch movie has released it) and save it as
        ``steps/calib_annNN_trialNNNN.png`` (IDL ``calib_annNN_iter_NNNN.png``)."""
        from .intro import draw_calshow
        self._eta_mark(runner, "cal")
        inj = clean = None
        src, ps, cps = [], None, None
        if isinstance(images, dict) and images.get("inj") is not None:
            ev_i, ev_c = images.get("inj"), images.get("clean")
            inj = getattr(ev_i, "image", ev_i)
            clean = None if ev_c is None else getattr(ev_c, "image", ev_c)
            src = [s.as_tuple() if hasattr(s, "as_tuple") else tuple(s) for s in images.get("sources") or []]
            ps, cps = images.get("per_source"), images.get("clean_per_source")
        self._reset_records()
        self._ia = ia
        ad = self._guard(runner, "calibration data", self._data, runner)
        if ad is None:
            return
        png = os.path.join(self.run_dir, "steps", f"calib_ann{ia + 1:02d}_trial{trial:04d}.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig = self._figure2()
        draw_calshow(fig, ad, clean, inj, src, trial, contrast, msnr, per_source=ps, clean_per_source=cps, cmap=self.cmap)
        fig.savefig(png, dpi=self.dpi, facecolor=fig.get_facecolor())
        self._calib_paths = getattr(self, "_calib_paths", []) + [png]
        if self.show and not self._intro_on:
            self._window_show(fig=fig)

    def on_calibration(self, runner, info: Dict[str, Any], images=None) -> None:
        """``images`` (from the runner) = the last calibration measurement at the default
        config: ``{'inj': EvalImages, 'clean': EvalImages | None, 'sources': [...],
        'per_source': [...], 'clean_per_source': [...]}`` -> render the panel with them
        now.  Without images (failed measurement / older runner) fall back to the seed
        evaluation's images (same config, calibrated contrast), else render bare."""
        self._calib_info = dict(info or {})
        runner._display_calib = self._calib_info
        self._eta_mark(runner, "cal")
        self._reset_records()
        self._ia = runner.ia
        self._calib_pending = False
        inj = clean = None
        src = ps = cps = None
        if isinstance(images, dict) and images.get("inj") is not None:
            ev_i, ev_c = images.get("inj"), images.get("clean")
            inj = getattr(ev_i, "image", ev_i)
            clean = None if ev_c is None else getattr(ev_c, "image", ev_c)
            src = [s.as_tuple() if hasattr(s, "as_tuple") else tuple(s) for s in images.get("sources") or []]
            ps, cps = images.get("per_source"), images.get("clean_per_source")
        elif images is not None and getattr(images, "image", None) is not None:     # a bare EvalImages
            inj = images.image
        if inj is None or np.ndim(inj) != 2:
            self._calib_pending = bool(runner.cfg.seed_default)
            if self._calib_pending:
                return
        ad = self._guard(runner, "calibration data", self._data, runner)
        if ad is not None:
            self._guard(runner, "calibration panel", render_calibration, ad, self._calib_info,
                        os.path.join(self._ann_dir(runner.ia), "calibration_panel.png"), clean=clean, inj=inj,
                        sources=src, per_source=ps, clean_per_source=cps, cmap=self.cmap,
                        target=tuple(runner.cfg.calibration.target))

    def on_draw(self, runner, draw: int, n_draws: int, record, inj, clean) -> None:
        """Keep the live image current between a trial's remeasurements.

        Deliberately light: it refreshes the images the next panel will use and nothing
        else.  It does NOT touch ``_eval_times`` (the source of the completion rate and both
        ETAs), the ``_records`` list, or the panel cadence counter -- a draw is part of a trial, not a
        trial, and counting it as one would divide the ETA by ``n_remeasure`` and report the
        gap between draws as the cost of an evaluation.  The trial's own panel arrives
        through :meth:`on_eval` once the draws are averaged, showing the last draw's image
        beside the mean.
        """
        try:
            img = None if inj is None else inj.image
            if img is not None and np.ndim(img) == 2 and img.shape[0] >= 4:
                self._last_images = {"inj": img, "clean": None if clean is None else clean.image,
                                     "index": record.index, "draw": int(draw) + 1, "n_draws": int(n_draws)}
        except Exception as exc:
            self._say(runner, f"on_draw failed: {exc!r}")

    def on_eval(self, runner, record, inj, clean, is_best: bool) -> None:
        self._trial_noted = False
        try:
            self._collect_books(runner)          # an earlier annulus' books, once they are written
            self._on_eval(runner, record, inj, clean, is_best)
        except Exception as exc:
            self._say(runner, f"on_eval failed: {exc!r}\n" + traceback.format_exc(limit=3))
        finally:
            if not self._trial_noted:
                self._note_trial(record)

    def _note_trial(self, record) -> None:
        """This trial's own times for the panel: ``eval`` from its dispatch until now, when
        the runner has processed it (the display is the last thing it does) and so has the
        display, and ``reduce`` until its last reduction was back."""
        t = (getattr(record, "meta", None) or {}).get("t_dispatch")
        rd = getattr(record, "reduce_s", None)
        tt = self.__dict__.setdefault("_trial_times", [])
        tt.append((time.time() - float(t) if t is not None else np.nan, np.nan if rd is None else float(rd)))
        if len(tt) > 200:                                # only the last 50 are ever read
            del tt[:-200]
        self._trial_noted = True

    def _timing(self, runner, per: float) -> Dict[str, Any]:
        """The panel's timing (:func:`_trial_times`): the mean eval and reduce times of the
        last 50 trials, the newest trial's, and how many trials are in flight."""
        tt = self.__dict__.get("_trial_times") or [(np.nan, np.nan)]

        def mean(vals):
            v = np.array([x for x in vals if np.isfinite(x)], float)
            return float(v.mean()) if v.size else np.nan
        last50 = tt[-50:]
        now = getattr(runner, "_batch_now", None)          # 1 under --batch auto on a serial reducer
        flight = now() if callable(now) else getattr(runner.cfg, "batch", 1)
        lanes = getattr(runner, "_lanes", None)            # the cards on lanes of their own (--gpu-place side)
        if isinstance(lanes, list) and lanes:
            flight = sum(len(L.get("pend") or ()) for L in lanes)
        return {"avg": (mean([e for e, _ in last50]), mean([r for _, r in last50])), "last": tt[-1],
                "every": per, "flight": max(int(flight or 1), 1)}

    def _on_eval(self, runner, record, inj, clean, is_best: bool) -> None:
        # Time every evaluation, before any gate decides whether this one gets a panel.
        # These timestamps are the run's clock: the panel's completion rate ("1 done every")
        # and both ETAs are derived from them, so sampling them only on the evaluations that
        # happen to be drawn reports the interval between *panels* instead -- a run
        # evaluating every 8 s read 80 s/eval once one panel in ten was being drawn, and the
        # ETA with it.
        self._eval_times = getattr(self, "_eval_times", [])
        self._eval_times.append(time.time())
        if len(self._eval_times) > 200:                 # only the last 50 are ever read
            del self._eval_times[:-200]
        if self._intro_on or record.index == 0:
            self._intro_stop()
        if runner.ia != self._ia or record.index == 0:
            self._reset_records()
            self._ann_frames = []
            self._ia = runner.ia
            self._best_curve = None
            self._live_reason = None
            self._last_images = {}
            self._pdf_owed = False
            self._pdf_due_n = self._pdf_drawn_n = self._pdf_skipped_n = 0
            self._forced_id = self._forced_fut = None
        self._eta_mark(runner, "search")
        if record.index > len(self._records):
            # resumed mid-annulus: the evaluations before the restart are in results.jsonl
            try:
                from .plots import load_run
                prior = {int(r.get("index", -1)): r for r in _annulus_records(load_run(self.run_dir), runner.ia)}
                if all(k in prior for k in range(record.index)):
                    self._reset_records([prior[k] for k in range(record.index)])
                    self._say(runner, f"display: restored {record.index} earlier evaluations of annulus "
                                      f"{runner.ia + 1} from results.jsonl")
            except Exception as exc:
                self._say(runner, f"display: could not restore earlier evaluations ({exc!r})")
        rec = _record_dict(record)
        if record.index < len(self._records):        # re-emission (should not happen) -> replace
            self._records[record.index] = rec
            self._pp_sent = min(getattr(self, "_pp_sent", 0), record.index)
        else:
            self._records.append(rec)
        i = record.index
        cur_inj = None if inj is None else inj.image
        cur_clean = None if clean is None else clean.image
        if cur_inj is not None and (np.ndim(cur_inj) != 2 or cur_inj.shape[0] < 4):
            cur_inj = None
        if cur_inj is not None or cur_clean is not None:
            self._last_images = {"inj": cur_inj, "clean": cur_clean, "index": i}
        last = (i + 1) >= _per_annulus(runner.cfg.n_iter, runner.ia)      # AnnulusData.n_iter
        # The PDF and the progress movie are due every pdf_every / movie_every EVALUATIONS,
        # whatever the panel cadence.  Both used to be decided after the ``every`` gate, so
        # with every=2 and pdf_every=10 the panel of evaluation 10 was never drawn (only
        # evaluations 1, 3, 5, ... are) and neither came round until the annulus ended.
        pdf_due = bool(self.pdf_every) and ((i + 1) % self.pdf_every == 0 or last)
        # The PDF every pdf_force_every evaluations is drawn even while another panel is, as the last's is, so
        # a run faster than its PDFs still has those.  Only one waits at a time (_forced_pending).
        force_due = bool(self.pdf_every and self.pdf_force_every) and (i + 1) % self.pdf_force_every == 0
        pdf_due = pdf_due or force_due
        forced = force_due and not self._forced_pending()
        movie_due = bool(self.movie and self.movie_every and self.save_png) and \
            ((i + 1) % self.movie_every == 0 or last)
        drawn = bool(is_best or last or pdf_due or (i % self.every == 0))
        self._pdf_due_n += int(pdf_due)
        # a PDF due while a panel was still being drawn goes with the next panel drawn (_skip_pdf)
        pdf_want = bool(self.pdf_every) and drawn and (pdf_due or self._pdf_owed)
        calib = bool(self._calib_pending and record.phase == "seed" and self._calib_info is not None)
        if not (drawn or calib):
            # Nothing of this evaluation is drawn.  The annulus' data and the contrast preview
            # are for the panel, and the data is rebuilt from every record so far: 66 ms at
            # 5,000 evaluations, on the thread that sets a pipelined search's pace, for a
            # panel drawn one evaluation in --display-every.
            if movie_due:
                self._submit_progress_movie(runner.ia)
            return
        pp = self._panel_proc()
        if pp is not None:
            # the noise map only for a panel that goes out (a user's note of 2026-12-08)
            self._on_eval_remote(pp, runner, record, inj, i, cur_inj, cur_clean, is_best, last, pdf_want, movie_due,
                                 drawn, calib, cur_noise=(lambda: self._noise(runner, clean)) if drawn else None,
                                 forced=forced)
            return
        ad = self._data(runner)
        if calib:
            self._calib_pending = False
            self._guard(runner, "calibration panel", render_calibration, ad, self._calib_info,
                        os.path.join(self._ann_dir(runner.ia), "calibration_panel.png"), clean=cur_clean, inj=cur_inj,
                        sources=ad.sources[i], per_source=ad.per_source[i], clean_per_source=ad.clean_per_source[i],
                        cmap=self.cmap, target=tuple(runner.cfg.calibration.target))
        info = self._guard(runner, "contrast preview", _live_curve_info, cur_clean, ad, i)
        live, reason = info if info is not None else (None, "contrast preview raised (see log)")
        self._live_reason = None if live else f"eval {i + 1}: {reason}"
        if is_best and live:
            self._best_curve = live
        if not drawn:
            if movie_due:
                self._submit_progress_movie(runner.ia)
            return
        # The panel for the annulus' final evaluation is part of the result and always gets
        # drawn, and so does a forced PDF's.  Any other one is skipped when the render thread
        # is still busy, so the window's lag stays the cost of one panel instead of growing
        # with the run, and a PDF due with it goes with the next panel drawn.
        if not (last or forced or self._render_room()):
            self._skip_panel()
            if pdf_want:
                self._skip_pdf(runner)
            if movie_due:
                self._submit_progress_movie(runner.ia)
            return
        bimg = self._best_images(runner)
        brec = bimg.get("record")
        bi = brec.index if brec is not None and getattr(brec, "annulus", runner.ia) == runner.ia else ad.best()[0]
        fm = bimg.get("fm") or {}
        fm_img = fm.get("fm_image")
        if fm_img is None and inj is not None and getattr(inj, "fm_image", None) is not None:
            fm_img = inj.fm_image
        fm_src = [s.as_tuple() if hasattr(s, "as_tuple") else tuple(s) for s in (fm.get("sources") or [])] or None
        b_src = ad.sources[int(bi)] if 0 <= int(bi) < ad.n else []
        key = (runner.ia, int(bi), tuple(tuple(np.round(t, 6)) for t in b_src))
        if is_best or self._inj_model is None or getattr(self, "_inj_model_key", None) != key:
            b_img = bimg.get("inj")
            self._inj_model = injected_model_image(runner, b_src, None if b_img is None else np.shape(b_img))
            self._inj_model_key = key
        imgs = StepImages(fm_unavailable=getattr(self, "_fm_note", None) or _fm_wait_note(runner), cur_clean=cur_clean,
                          cur_inj=cur_inj, best_inj=bimg.get("inj"), best_clean=bimg.get("clean"),
                          best_index=int(bi), fm_image=fm_img, fm_sources=fm_src,
                          fm_label=f"KLIP-FM Preview (Best, Eval {int(bi) + 1})", inj_model=self._inj_model,
                          cur_noise=self._noise(runner, clean), best_noise=self._best_noise(runner),
                          **self._running_stitch(runner))
        elapsed = time.time() - runner.wall0 + runner.wall_prev
        # the clock was stamped at the top of this call, for every evaluation, panel or not
        et = self._eval_times[-50:]
        # the interval between two finished evaluations: the throughput, which sets both ETAs.
        # With several trials in flight it is not the time any one evaluation takes
        per = (et[-1] - et[0]) / (len(et) - 1) if len(et) >= 2 else np.nan
        last = et[-1] - et[-2] if len(et) >= 2 else np.nan
        eta, eta_full = self._eta_estimate(runner, ad, per)             # IDL rem_ann / rem
        png = os.path.join(self.run_dir, "steps", f"step{self._step:04d}.png") if self.save_png else None
        pdf = self._pdf_path(runner, i) if pdf_want else None
        curves = self._curves(runner, ad, live)
        label = "NEW BEST" if is_best else ""
        note = self._live_reason
        if png:
            self._paths.append(png); self._ann_frames.append(png)
            self._step += 1

        # step the landscape to the next partition for this panel.  Counting *panels* rather
        # than evaluations is what makes the cycle complete: with --display-every 10 and six
        # nights, keying on the evaluation index would visit only nights 1, 3 and 5 for ever.
        pid = self._next_corner_partition(ad)

        self._note_trial(record)        # its time so far: everything but drawing this panel
        timing = self._timing(runner, per)

        def _job(fig=None):
            render_step(ad, i, imgs, png, pdf, curves=curves, elapsed_s=elapsed, eta_s=eta, eta_full_s=eta_full,
                        cmap=self.cmap, dpi=self.dpi, fig=self._figure(), loop_s=per, last_s=last, step_label=label,
                        contrast_note=note, corner_partition=pid, timing=timing)
        # the step panel renders on a worker thread (Agg figure, ~2-4 s) so the evaluation loop
        # does not wait for it; the window shows each panel as soon as it is finished
        fut = self._submit_render(png, _job)
        if forced:
            self._forced_fut = fut
        if movie_due:
            self._submit_progress_movie(runner.ia)
        self._show_latest()

    def _movie_pool(self):
        """Movies get their own thread.

        Encoding a GIF of every frame so far takes far longer than drawing one panel and
        grows with the annulus.  Sharing the render thread meant that every ``movie_every``
        evaluations the live panel queued behind a whole movie rebuild -- and, once panels
        were gated on that thread being free, that the movie's own turn came round less
        often than asked.  Separating them keeps the window's latency the cost of one panel.
        """
        import concurrent.futures as cf
        if getattr(self, "_mex", None) is None:
            self._mex = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="klip-movie")
            self._movies: List[Any] = []
        return self._mex

    def _submit_progress_movie(self, ia: int) -> None:
        """Rebuild an annulus' progress movie from its frames so far, the calibration frames first.

        The movie, ``annulusNN/progress.gif`` and ``.mp4``, is made as the IDL predecessor makes it, by the
        panel process or on the movie thread, so neither the evaluation loop nor the live panel waits for
        it.  A rebuild asked while one is being made is dropped, since it would only repeat it.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.
        """
        frames = [p for p in getattr(self, "_calib_paths", []) if f"calib_ann{ia + 1:02d}_" in os.path.basename(p)] \
            + list(self._ann_frames)
        d = self._ann_dir(ia)
        pp = self._panel_proc()
        if pp is not None:
            if not pp.busy("movie"):                       # one still being made: this would repeat it
                d = os.path.abspath(d)                     # the process runs in a directory of its own
                pp.send({"op": "movie", "frames": [os.path.abspath(f) for f in frames],
                         "gif": os.path.join(d, "progress.gif"), "mp4": os.path.join(d, "progress.mp4"),
                         "hold_last": 4}, reply=True)
            return

        def _job():
            from .animate import make_movie
            os.makedirs(d, exist_ok=True)
            make_movie(frames, os.path.join(d, "progress.gif"), os.path.join(d, "progress.mp4"), intro=None,
                       intro_frames=0, hold_last=4)
        pool = self._movie_pool()
        self._movies = [f for f in self._movies if not f.done()]
        if self._movies:
            return              # one still encoding: this rebuild would only repeat it
        self._movies.append(pool.submit(_job))

    def on_validation_trial(self, runner, ia: int, ci: int, n_cand: int, e: int, t: int, n_valid: int,
                            inj, clean, sources, r, trials) -> None:
        """Draw a validation trial in the step panel, as the IDL predecessor's ``valid`` frames do.

        The trial's images go in the Test cells, and the candidate, the trial and the fresh sources in the
        title.  A trial is drawn when nothing is being drawn and skipped at once otherwise
        (:attr:`VALIDATION_GRACE`).  The annulus-done frame that follows is drawn regardless, so the result
        never goes without its panel.  The annulus' data is built once per validation
        (:meth:`_validation_data`), and the panel process builds its own (:meth:`_validation_remote`).

        Parameters
        ----------
        runner : Runner
            The runner.
        ia : int
            The annulus, counted from 0.
        ci : int
            The candidate, counted from 0.
        n_cand : int
            Number of candidates.
        e : int
            The candidate's evaluation.
        t : int
            The trial, counted from 0.
        n_valid : int
            Number of trials.
        inj : EvalImages or ndarray or None
            The trial's injected images.
        clean : EvalImages or ndarray or None
            Its clean images.
        sources : sequence
            Its sources.
        r : ScoreResult
            Its score.
        trials : sequence of float
            The candidate's trial scores so far.

        Notes
        -----
        The trials arrive back to back, ``n_top x n_valid`` of them, 48 in the README's first run, and every
        one used to be queued.  On a machine where a panel takes longer to draw than a trial takes to run,
        the window fell minutes behind (3.7 min on that run), the annulus then sat in ``_wait_renders``
        until the backlog had drained, and the annulus books were written while queued panels were still
        drawing.
        """
        pp = self._panel_proc()
        if pp is not None:
            self._validation_remote(pp, runner, ia, ci, n_cand, e, t, n_valid, inj, clean, sources, r, trials)
            return
        ad = self._validation_data(runner)
        if ad is None or ad.n == 0:
            return
        self._eta_mark(runner, "val")                # every trial, drawn or not: it is the ETA's clock
        if not self._render_room(self.VALIDATION_GRACE):
            self._skip_panel()
            return
        et = getattr(self, "_eval_times", [])[-50:]
        per = (et[-1] - et[0]) / (len(et) - 1) if len(et) >= 2 else np.nan
        trials_left = (n_cand - ci - 1) * n_valid + (n_valid - t - 1)
        eta, eta_full = self._eta_estimate(runner, ad, per, in_validation=True, trials_left=trials_left)
        ad.winner = None
        img_i = None if inj is None else getattr(inj, "image", inj)
        img_c = None if clean is None else getattr(clean, "image", clean)
        src = [s.as_tuple() if hasattr(s, "as_tuple") else tuple(s) for s in sources]
        ps = [None if not np.isfinite(v) else float(v) for v in getattr(r, "per_source", [])]
        rps = getattr(r, "raw_per_source", None)
        rps = None if rps is None else [None if not np.isfinite(v) else float(v) for v in rps]
        cps = getattr(r, "clean_per_source", None)
        cps = None if cps is None else [None if not np.isfinite(v) else float(v) for v in cps]
        done = [v for v in trials if v is not None and np.isfinite(v)]
        med = float(np.median(done)) if done else np.nan
        bimg = self._best_images(runner)
        # ``e`` is the candidate being validated; the best cells hold whatever image the
        # runner is keeping, which is a different evaluation for every candidate after the
        # first.  Circle that image's own injections rather than the candidate's.
        b_src = [s.as_tuple() if hasattr(s, "as_tuple") else tuple(s)
                 for s in (bimg.get("sources") or [])] or None
        imgs = StepImages(fm_unavailable=getattr(self, "_fm_note", None), cur_clean=img_c, cur_inj=img_i, best_inj=bimg.get("inj"), best_clean=bimg.get("clean"),
                          cur_noise=self._noise(runner, clean), best_noise=self._best_noise(runner),
                          best_index=int(e), best_sources=b_src,
                          best_labels=(None if b_src is None else
                                       (list(ad.per_source[bimg["record"].index])
                                        if bimg.get("record") is not None
                                        and 0 <= bimg["record"].index < ad.n else [None] * len(b_src))),
                          fm_image=(bimg.get("fm") or {}).get("fm_image"), inj_model=self._inj_model,
                          cur_label=f"Ann {ia + 1}/{ad.nann}  Valid {ci + 1}/{n_cand} Trial {t + 1}/{n_valid} (Eval {e + 1})",
                          cur_override={"sources": src, "per_source": ps, "raw_per_source": rps, "clean_per_source": cps,
                                        "score": float(getattr(r, "score", np.nan)), "raw": np.nan},
                          **self._running_stitch(runner))
        png = os.path.join(self.run_dir, "steps", f"step{self._step:04d}.png") if self.save_png else None
        if png:
            self._paths.append(png); self._ann_frames.append(png); self._step += 1
        curves = self._curves(runner, ad, None)
        label = f"VALIDATION  cand {ci + 1}/{n_cand}  trial {t + 1}/{n_valid}  median so far {med:.2f}" if done else \
            f"VALIDATION  cand {ci + 1}/{n_cand}  trial {t + 1}/{n_valid}"
        elapsed = time.time() - runner.wall0 + runner.wall_prev

        def _job():
            render_step(ad, int(e), imgs, png, None, curves=curves, elapsed_s=elapsed, eta_s=eta, eta_full_s=eta_full,
                        cmap=self.cmap, dpi=self.dpi, fig=self._figure(), loop_s=per, step_label=label)
        self._submit_render(png, _job)
        self._show_latest()

    def _validation_data(self, runner) -> Optional[AnnulusData]:
        """The annulus' data for the validation panels, built once per validation.  Validation
        adds no evaluations, and rebuilding the data from every record cost each trial 77 ms
        on the main thread at 10,000 evaluations (NEAR2), or a read of ``results.jsonl`` in a
        run resumed during its validation.  A new annulus or a new record builds it again."""
        hist = getattr(runner, "history", None)
        key = (int(getattr(runner, "ia", -1)), len(self._records), 0 if hist is None else len(hist))
        hit = getattr(self, "_val_data", None)
        if hit is not None and hit[0] == key:
            return hit[1]
        ad = self._guard(runner, "validation data", self._data, runner)
        self._val_data = None if ad is None else (key, ad)
        return ad

    def on_validation(self, runner, table: List[Dict[str, Any]], winner: Dict[str, Any]) -> None:
        self._val_data = None                      # the trials' copy, not needed past them
        ad = self._guard(runner, "validation data", self._data, runner)
        if ad is None:
            return
        inj = winner.get("inj")
        clean = winner.get("clean")
        src = [s.as_tuple() if hasattr(s, "as_tuple") else tuple(s) for s in winner.get("sources", [])]
        fresh = None
        if winner.get("election_score") is not None:
            fresh = (float(winner["score"]), float(winner["election_score"]), len(winner.get("rescore_trials") or []))
        self._val_args = dict(inj=None if inj is None else inj.image, clean=None if clean is None else clean.image,
                              sources=src, winner_eval=winner.get("eval_index"),
                              per_source=winner.get("per_source") or None, fresh=fresh,
                              final=winner.get("final_round"))
        self._guard(runner, "validation panel", render_validation, ad, table,
                    os.path.join(self._ann_dir(runner.ia), "validation_panel.png"), cmap=self.cmap, **self._val_args)

    def on_annulus_done(self, runner, result, winner: Dict[str, Any]) -> None:
        """Draw an annulus' books, sheets and last frame once it is done.

        The books and the products sheet are drawn (``annulusNN/products.pdf``), the validation panel again
        with the KLIP-FM response, and the annulus-done frame (``steps/stepNNNN.png`` and
        ``annulusNN/step_display_white.png``) with the validated winner in its best cells and the running
        stitch in its stitched cells.  That frame is kept for the run's last frame (:meth:`_final_frame`).
        When some of the annulus' step PDFs went without their panels, the log says how many were drawn
        (:meth:`_pdf_report`).

        Parameters
        ----------
        runner : Runner
            The runner.
        result : AnnulusResult
            The annulus' result.
        winner : dict
            The winner's record, with its KLIP-FM passes.
        """
        self._eta_mark(runner, "done")
        self._pdf_report(runner, result.annulus)
        ad = self._guard(runner, "annulus data", self._data, runner)
        if ad is None:
            return
        ad.winner = result.to_dict()
        ad.validation = result.validation_table
        d = self._ann_dir(result.annulus)
        self._books_start(runner, ad, d, result.annulus)
        self._guard(runner, "verify books", render_verify_books, self.run_dir, result.annulus)
        self._guard(runner, "products sheet", render_products_sheet, self.run_dir, result.annulus,
                    os.path.join(d, "products.pdf"))
        # the KLIP-FM passes (A §9.1) came after validation: redraw the validation panel with
        # the FM response image next to the winner thumbnails.  The model of the winner's own
        # injections when there is one (the sources of best_inj.fits), else the test spiral's.
        fm = winner.get("fm_inj") or winner.get("fm") or {}
        if fm.get("fm_image") is not None and getattr(self, "_val_args", None) and result.validation_table:
            self._guard(runner, "validation panel (FM)", render_validation, ad, result.validation_table,
                        os.path.join(d, "validation_panel.png"), cmap=self.cmap, fm=fm["fm_image"], **self._val_args)
        # final frame of the annulus with the validated winner marked and both curves
        if self.save_png and ad.n:
            bimg = self._best_images(runner)
            # the current-eval cells keep the LAST evaluated images (from the last on_eval)
            li = self._last_images if self._last_images.get("index") is not None else {}
            i = int(li["index"]) if li else ad.n - 1
            if not li:
                c_inj, c_clean = load_eval_images(self.run_dir, result.annulus, i)
                li = {"inj": c_inj, "clean": c_clean}
            # Whatever picture ends up in the best cells, the circles have to be ITS
            # injections.  Three different images can land here and only the middle one is
            # the evaluation the history holds at winner_index:
            #   * bimg["inj"]        -- kept by the runner, paired with bimg["sources"];
            #   * the eval images    -- winner_index's own injected pass;
            #   * best_inj.fits      -- the winner's COMMITTED trial, whose injections are the
            #                           fresh validation draw, not the search one.
            b_src = None
            if bimg.get("inj") is not None:
                b_src = [s.as_tuple() if hasattr(s, "as_tuple") else tuple(s)
                         for s in (bimg.get("sources") or [])] or None
            else:
                b_inj, b_clean = load_eval_images(self.run_dir, result.annulus, int(result.winner_index))
                if b_inj is None:                  # the committed trial, with the fresh sources
                    b_src = [tuple(s) for s in (getattr(result, "winner_sources", None) or [])] or None
                bimg = dict(bimg, inj=b_inj if b_inj is not None else _fits(os.path.join(d, "best_inj.fits")),
                            clean=b_clean if b_clean is not None else _fits(os.path.join(d, "best_clean.fits")))
            b_lab = None
            if b_src is not None:
                ps = list(bimg.get("per_source") or getattr(result, "per_source", None) or [])
                b_lab = ps if len(ps) == len(b_src) else [None] * len(b_src)
            fm_src = [s.as_tuple() if hasattr(s, "as_tuple") else tuple(s) for s in (fm.get("sources") or [])] or None
            # the injected-PSF and KLIP-FM squares show the injections of the picture in the
            # best cells: the committed trial's, which are validation's fresh draw, when the
            # runner kept that picture with its sources
            m_src = b_src if b_src is not None else (ad.sources[int(result.winner_index)]
                                                     if 0 <= int(result.winner_index) < ad.n else [])
            # the committed picture's sources: the runner kept their injected-PSF model
            inj_mdl = _fits(os.path.join(d, "best_inj_model.fits")) if b_src is not None else None
            if inj_mdl is None:
                inj_mdl = injected_model_image(runner, m_src,
                                               None if bimg.get("inj") is None else np.shape(bimg.get("inj")))
            imgs = StepImages(fm_unavailable=getattr(self, "_fm_note", None), cur_clean=li.get("clean"), cur_inj=li.get("inj"), best_inj=bimg.get("inj"),
                              best_clean=bimg.get("clean"), best_index=int(result.winner_index),
                              best_noise=self._best_noise(runner),
                              best_sources=b_src, best_labels=b_lab,
                              best_trial="validation trial" if result.validated else None,
                              note="annulus complete", fm_image=fm.get("fm_image"), fm_sources=fm_src,
                              fm_label=("KLIP-FM Model (Winner's Injections)" if winner.get("fm_inj")
                                        else "KLIP-FM Cross-Check (Winner, Test Spiral)"),
                              cur_label=f"Ann {result.annulus + 1}/{ad.nann}  Last Eval {i + 1}",
                              inj_model=inj_mdl, **self._running_stitch(runner))
            curves = self._curves(runner, ad, None, done=True)
            png = os.path.join(self.run_dir, "steps", f"step{self._step:04d}.png")
            # the run's time at the annulus' end, as the runner recorded it (annulus_done.json)
            el_done = getattr(runner, "done_wall_s", None)
            if el_done is None:
                el_done = time.time() - runner.wall0 + runner.wall_prev
            self._wait_renders()
            r = self._guard(runner, "final frame", render_step, ad, i, imgs, png, None, curves=curves,
                            elapsed_s=el_done, eta_s=0.0, cmap=self.cmap,
                            dpi=self.dpi, fig=self._figure(),
                            step_label="annulus done -- " + ("VALIDATED winner" if result.validated else "winner NOT validated"),
                            contrast_note="no validated curve for this annulus" if not curves else None)
            # the run's last frame redraws this one with the final stitch (on_finish)
            self._done_frame = (ad, i, imgs, curves, "no validated curve for this annulus" if not curves else None)
            if r is not None:
                self._paths.append(png); self._ann_frames.append(png)
                self._step += 1
                self._window_show(png=png, fig=self._figure() if self.show and not self.inline else None)
                if self.movie:
                    self._submit_progress_movie(result.annulus)     # final per-annulus progress movie
                self._guard(runner, "final frame (white)", render_step, ad, i, imgs,
                            os.path.join(d, "step_display_white.png"), None, curves=curves,
                            elapsed_s=el_done, eta_s=0.0, cmap=self.cmap,
                            dpi=self.dpi, fig=self._figure(), white=True,
                            step_label="annulus done -- " + ("VALIDATED winner" if result.validated else "winner NOT validated"),
                            contrast_note="no validated curve for this annulus" if not curves else None)

    def _books_start(self, runner, ad: AnnulusData, d: str, ia: int) -> None:
        """The ten annulus books of :mod:`klip_tpe.books`, drawn by a separate process from a
        snapshot of ``ad`` so that the next annulus does not wait for them, or here when no
        process can be started (or ``KLIP_TPE_BOOKS=inline`` asks for that)."""
        from . import books
        self._collect_books(runner)
        if books.in_background():
            try:
                self._books.append(books.start(ad, d, ia))
                return
            except Exception as exc:
                self._say(runner, f"annulus {ia + 1} books: no separate process ({exc!r}), drawing them here")
        self._books_report(runner, books.draw(ad, d))

    def _books_report(self, runner, statuses) -> None:
        for st in statuses:
            if not st.get("ok"):
                self._say(runner, f"{st['book']} failed: {st.get('error', '')}")

    def _collect_books(self, runner, wait: bool = False) -> None:
        """Report the books processes that have ended; with ``wait``, wait for all of them."""
        keep = []
        for job in getattr(self, "_books", None) or []:
            if not wait and not job.done():
                keep.append(job)
                continue
            if not job.done():
                self._say(runner, f"waiting for the annulus {job.ia + 1} books")
            res = self._guard(runner, f"annulus {job.ia + 1} books", job.finish)
            if res is not None:
                statuses, note = res
                self._books_report(runner, statuses)
                if note:
                    self._say(runner, note)
        self._books = keep

    def _final_frame(self, runner) -> None:
        """Draw the run's last frame, the last annulus-done frame with the final stitch.

        The stitched cells show ``klip_stitched.fits`` and ``klip_stitched_inj.fits``, named "Final Stitch"
        (:func:`_final_stitch_cells`), and the frame goes to ``steps/`` and into the movie.  Nothing is drawn
        without PNGs, an annulus-done frame or a final stitch.

        Parameters
        ----------
        runner : Runner
            The runner.
        """
        fr = getattr(self, "_done_frame", None)
        if not self.save_png or fr is None:
            return
        ad, i, imgs, curves, cnote = fr
        cells = _final_stitch_cells(self.run_dir, imgs)
        if cells is None:
            return
        png = os.path.join(self.run_dir, "steps", f"step{self._step:04d}.png")
        el = time.time() - runner.wall0 + runner.wall_prev
        r = self._guard(runner, "run's last frame", render_step, ad, i, cells, png, None, curves=curves,
                        elapsed_s=el, eta_s=0.0, cmap=self.cmap, dpi=self.dpi, fig=self._figure(),
                        step_label="run complete -- final stitch", contrast_note=cnote)
        if r is not None:
            self._paths.append(png)
            self._step += 1
            self._window_show(png=png, fig=self._figure() if self.show and not self.inline else None)

    # -- the final grid and the finished run (klip_tpe.final_display) -------------------------------
    #: the final grid's newest state not yet sent to be drawn
    _fg_state: Optional[Dict[str, Any]] = None
    #: the final grid's panel on the render thread, when there is no panel process
    _fg_fut = None

    def on_final_grid(self, runner, state: Dict[str, Any]) -> None:
        """Draw the final grid's panel, ``steps/final_grid.png``, after a step of the stage, and show it.

        The panel process draws it (:func:`klip_tpe.final_display.render_final_grid`), or the render thread
        without one.  One is drawn at a time: a state that comes while one is drawn waits, and a newer one
        replaces it, but the stage's last state is always drawn.  Before 2026-12-14 the window kept the last
        annulus' panel through the whole stage, hours on a NOMIC run (a user's note of that date).

        Parameters
        ----------
        runner : Runner
            The runner.
        state : dict
            The stage's state (:meth:`klip_tpe.final_grid.FinalGrid.snapshot`).

        Returns
        -------
        _fg_state : dict or None
            The state, until it is sent to be drawn.
        steps/final_grid.png : file
            The panel, from the panel process or the render thread.
        """
        if not self.save_png:
            return
        self._fg_state = dict(state)
        self._fg_draw(last=state.get("step") == "done")

    def _fg_draw(self, last: bool = False) -> None:
        """Send the final grid's newest state to be drawn, unless a panel of it is being drawn.

        Parameters
        ----------
        last : bool, default False
            Whether it is the stage's last state, which goes behind the one being drawn.

        Returns
        -------
        _fg_state : None
            Once the state is sent.
        """
        from .final_display import FINAL_GRID_PNG, render_final_grid
        st = self._fg_state
        if st is None:
            return
        png = os.path.join(self.run_dir, FINAL_GRID_PNG)
        title = self.title or os.path.basename(os.path.abspath(self.run_dir))
        pp = self._panel_proc()
        if pp is not None:
            if pp.busy("final_grid_panel") and not last:
                return
            self._fg_state = None
            pp.send({"op": "final_grid_panel", "st": st, "png": _abs(png), "title": title,
                     "box": self._window_box(png)}, reply=True)
            if self.show and not self.inline:
                self._arm_pump()
            return
        fut = self._fg_fut
        if fut is not None and not fut.done() and not last:
            return
        self._fg_state = None
        self._fg_fut = self._submit_render(png, render_final_grid, st, png, self._figure(), title)

    def _final_results(self, runner) -> None:
        """Draw the finished run's panel, ``steps/final_results.png``, and show it.

        It holds the final S/N map, the final contrast curve and each annulus' winner
        (:func:`klip_tpe.final_display.render_final_results`), read from the products the run has just
        written.  Nothing is drawn without PNGs.

        Parameters
        ----------
        runner : Runner
            The runner.

        Returns
        -------
        steps/final_results.png : file
            The panel.
        """
        if not self.save_png:
            return
        from .final_display import FINAL_PNG, final_state, render_final_results
        png = os.path.join(self.run_dir, FINAL_PNG)
        st = final_state(self.run_dir, pxscale=getattr(runner, "pxscale", None), fwhm=getattr(runner, "fwhm", None),
                         title=self.title)
        if self._guard(runner, "the finished run's panel", render_final_results, st, png, self._figure()) is not None:
            self._window_show(png=png, fig=self._figure() if self.show and not self.inline else None)

    def on_finish(self, runner) -> None:
        """Finish the display at the run's end.

        The panels being drawn are waited for, the run's last frame is drawn (:meth:`_final_frame`) and then
        the finished run's panel (:meth:`_final_results`), the books' processes are collected, and with
        ``movie`` the movie ``opt_steps.gif`` and ``.mp4`` is put together, the calibration frames first.

        Parameters
        ----------
        runner : Runner
            The runner.
        """
        self._wait_renders()
        self._final_frame(runner)
        self._final_results(runner)
        self._close_panels()
        self._collect_books(runner, wait=True)
        if not self.movie or not self._paths:
            return
        try:
            from .animate import make_movie
            intro = os.path.join(self.run_dir, "steps", "intro.png")
            frames = list(getattr(self, "_calib_paths", [])) + list(self._paths)   # IDL: calib frames lead the movie
            out = make_movie(frames, os.path.join(self.run_dir, "opt_steps.gif"),
                             os.path.join(self.run_dir, "opt_steps.mp4"), intro=intro if os.path.exists(intro) else None)
            self._say(runner, f"movie: {out}")
        except Exception as exc:
            self._say(runner, f"movie failed: {exc!r}")
        if getattr(self, "_rex", None) is not None:
            self._rex.shutdown(wait=True)
            self._rex = None
        self._fig = None
        try:
            from .parallel import IDLE_HOOKS
            for fn in (self._show_latest, self._intro_tick):
                if fn in IDLE_HOOKS:
                    IDLE_HOOKS.remove(fn)
        except Exception:
            pass
