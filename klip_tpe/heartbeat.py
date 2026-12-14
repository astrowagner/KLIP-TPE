"""Proof of life for a long run, ``heartbeat.json`` in the run directory.

A search runs for days on a machine doing other things, and its only record was ``results.jsonl``,
which advances once per finished evaluation.  That is a poor clock.  An evaluation on a busy machine
takes anything from six seconds to eight minutes (a 147-D RX J0534 evaluation ran 479 s while its
neighbors took 6 s, with four searches and a benchmark sharing the cores).  A run that has written
nothing for an hour is then either grinding through one slow reduction or dead, and its files cannot
tell the two apart.

So a daemon thread stamps this file every few seconds for as long as the process lives:

* a fresh file means the process is alive, whatever the rest of the directory shows,
* a stale file with the process still up means it is alive but stuck at the system level, swapping,
  stopped or deadlocked,
* a stale file without the process means it died, and ``klip-tpe resume`` carries on from the last
  checkpoint.

The thread is what makes the first true.  Stamps from the main loop would report only where the main
thread last reached, which is what goes quiet when a reduction is slow.

Beside the clock the file carries what the run is doing (``stage``, and when that stage started), so a
stale file also says where the run stopped, and a fresh one whether an hour in one stage is the
reduction or the display.  ``phase`` names the part of the run the stage belongs to, the search of
the annuli, the final grid, the final stitch and verify, or finished (:func:`phase_of`), and
``phase_t0`` when it began, which :func:`stage_line` reads for the live window and ``klip-tpe view``
(a user's note of 2026-12-14).  ``stall_after`` lets the run give a duration past which its stage is worth a
line in the log, scaled to what its own evaluations cost, since no fixed number fits both a 6 s
benchmark and a 479 s night stack.

Every write is guarded and atomic, so a reader never sees half a file, and nothing here can interrupt a
search.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from typing import Any, Dict, List, Optional

__all__ = ["Heartbeat", "FILENAME", "PERIOD", "PHASES", "read", "describe", "children", "phase_of", "stage_line"]

#: file written in the run directory
FILENAME = "heartbeat.json"

#: seconds between stamps.  Small enough that "fresh" means seconds, large enough that a
#: run on a network filesystem is not writing continuously.
PERIOD = 5.0

#: a heartbeat older than this is not proof of life (six missed stamps)
FRESH_FOR = 30.0

#: the parts of a run, in order, as :func:`phase_of` names them from a stage
PHASES = ("starting", "search", "final grid", "final stitch and verify", "finished")


def phase_of(stage: Optional[str]) -> str:
    """Return the part of the run a stage belongs to.

    Parameters
    ----------
    stage : str or None
        The stage, as the runner names it in ``heartbeat.json``.

    Returns
    -------
    phase : str
        One of :data:`PHASES`.  ``search`` covers each annulus' calibration, search, validation, contrast
        grid and hooks, ``final grid`` the final-image grid's steps, ``final stitch and verify`` the final
        products and the run's last frames, and ``starting`` the start and the liveness pre-flight.
    """
    s = str(stage or "").strip()
    if s == "finished":
        return "finished"
    if s.startswith("final grid"):
        return "final grid"
    if s.startswith("final"):
        return "final stitch and verify"
    if s.startswith("annulus"):
        return "search"
    return "starting"


class Heartbeat:
    """Stamp ``heartbeat.json`` in a run directory from a daemon thread.

    :meth:`stage` names what the run is doing and restarts the stage's clock, and :meth:`update` changes
    the details without restarting it.  Neither blocks and neither raises.

    Parameters
    ----------
    run_dir : str
        The run's directory.
    log : callable or None, default None
        Function that takes a line for the run's log, for the stall warning.
    period : float, default 5.0
        Seconds between two stamps, at least 0.2.
    """

    def __init__(self, run_dir: str, log=None, period: float = PERIOD):
        self.run_dir = run_dir
        self.path = os.path.join(run_dir, FILENAME)
        self.period = max(float(period), 0.2)
        self.log = log or (lambda s: None)
        self._lock = threading.Lock()
        now = time.time()
        self._state: Dict[str, Any] = {
            "pid": os.getpid(), "started": now, "stage": "starting", "stage_t0": now,
            "phase": "starting", "phase_t0": now, "annulus": None, "eval": None, "n_eval": None, "note": None,
        }
        self._stall_after: Optional[float] = None
        self._warned: float = 0.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -- lifecycle ---------------------------------------------------------------------
    def start(self) -> "Heartbeat":
        """Start stamping, once, a resumed run's heartbeat included.

        Returns
        -------
        hb : Heartbeat
            This heartbeat.
        _thread : threading.Thread or None
            The stamping thread, started, None where no thread could start.
        heartbeat.json : file
            Stamped at once, on the first start (:meth:`write`).
        """
        if self._thread is not None:
            return self
        self.write()
        t = threading.Thread(target=self._loop, name="klip-heartbeat", daemon=True)
        self._thread = t
        try:
            t.start()
        except Exception:                                    # pragma: no cover - no threads
            self._thread = None
        return self

    def stop(self, stage: Optional[str] = None) -> None:
        """Stamp a last time and stop.

        The file stays as the record of how the run ended, and a reader tells it from a live one by its stage
        and its age.

        Parameters
        ----------
        stage : str or None, default None
            The last stage, None to keep the stage the run stopped in, which is the one to read after a
            Ctrl-C or an exception.

        Returns
        -------
        _stop : threading.Event
            Set, which ends the thread's loop.
        _thread : None
            The thread, joined unless it is the one calling.
        _state : dict
            The stage given and its clock started (:meth:`stage`), unchanged when ``stage`` is None.
        heartbeat.json : file
            Stamped a last time.
        """
        self._stop.set()
        if stage is None:
            self.write()
        else:
            self.stage(stage)
        t, self._thread = self._thread, None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=self.period + 1.0)

    def _loop(self) -> None:
        """Stamp the file and look for a stall every ``period`` seconds until stopped.
        """
        while not self._stop.wait(self.period):
            self.write()
            self._check_stall()

    # -- what the run is doing ---------------------------------------------------------
    def stage(self, stage: str, write: bool = True, **kw: Any) -> None:
        """Name the current stage and restart its clock, and with it the stall warning.

        Parameters
        ----------
        stage : str
            What the run is doing.
        write : bool, default True
            Whether to write the file at once.  False leaves it to the thread's next stamp, at most
            ``period`` later, while the stall check sees the new stage at once.
        kw : dict
            Other details to record, such as ``annulus`` and ``eval``.

        Returns
        -------
        _state : dict
            The stage, its clock started now, and the details in ``kw``, with its ``phase``
            (:func:`phase_of`) and ``phase_t0``, the time the phase began, which a stage of the same phase
            keeps.
        _warned : float
            0, so the stall warning starts over.
        heartbeat.json : file
            Written at once when ``write`` is set (:meth:`write`).

        Notes
        -----
        ``write=False`` is for stages that change every step, one per evaluation or validation trial.
        Written each time, a fast run of about 1 s evaluations rewrote the file faster than a synced folder
        uploads it, and Dropbox made a "conflicted copy" every few seconds (115 in 20 minutes on H2K,
        2026-09-23).  Changes of phase still write at once.
        """
        with self._lock:
            now = time.time()
            self._state["stage"] = str(stage)
            self._state["stage_t0"] = now
            ph = phase_of(stage)
            if ph != self._state.get("phase"):
                self._state["phase"], self._state["phase_t0"] = ph, now
            self._state.update(kw)
            self._warned = 0.0
        if write:
            self.write()

    def update(self, **kw: Any) -> None:
        """Change the details without restarting the stage's clock.

        Parameters
        ----------
        kw : dict
            The details.

        Returns
        -------
        _state : dict
            The details in ``kw``, the stage and its clock as they were.
        """
        with self._lock:
            self._state.update(kw)

    def stall_after(self, seconds: Optional[float]) -> None:
        """Log a line once the current stage passes a duration, then at each doubling.

        Parameters
        ----------
        seconds : float or None
            The duration, None or not positive to turn the warning off.  Scale it to the run's own
            evaluation cost (:attr:`klip_tpe.runner.Runner.STALL_FACTOR`).

        Returns
        -------
        _stall_after : float or None
            The duration in seconds, None with the warning off.
        """
        with self._lock:
            s = None if seconds is None else float(seconds)
            self._stall_after = s if (s is not None and s > 0) else None

    # -- the file ----------------------------------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        """Return the state as the file holds it.

        Returns
        -------
        state : dict
            The state, with ``t``, ``stage_s`` (seconds in the stage) and ``elapsed_s`` (seconds since the
            start) added.
        """
        with self._lock:
            st = dict(self._state)
        st["t"] = time.time()
        st["stage_s"] = st["t"] - st.get("stage_t0", st["t"])
        st["elapsed_s"] = st["t"] - st.get("started", st["t"])
        return st

    def write(self) -> None:
        """Write the file atomically, never raising.

        A reader never sees a partial file, and a full disk or a vanished directory never touches the search.

        Returns
        -------
        path : file
            The heartbeat file, rewritten whole from :meth:`snapshot`.
        """
        st = self.snapshot()
        tmp = f"{self.path}.{os.getpid()}.tmp"
        try:
            with open(tmp, "w") as f:
                json.dump(st, f)
                f.write("\n")
            os.replace(tmp, self.path)
        except Exception:
            try:
                os.unlink(tmp)
            except Exception:
                pass

    def _check_stall(self) -> None:
        """Log a line when the current stage has run past its stall limit.

        The first line comes at ``stall_after`` and each next one once the stage's time has doubled since the
        last.  It says where the main thread is (:func:`main_thread_at`).  While it waits for the workers,
        the line names the process's children that have slept since the stage began, the way a pool worker
        forked beside the run's threads hangs.  Busy elsewhere, it names the place, and the children asleep
        are only waiting for work.  It all goes into ``heartbeat.json`` as ``stall``.  Standard output is
        flushed after it, since a line held in a buffer never reaches a log file while the run hangs (FLIP
        note, 2026-11-20).

        Returns
        -------
        heartbeat.json : file
            Written with the stall, when a line was logged.
        _warned : float
            The stage's seconds when a line was logged, which the next line waits to see doubled.
        _state : dict
            Its ``stall`` set to the stage, its seconds, the children and the main thread's place, when a line was
            logged.

        Notes
        -----
        Before 2026-12-01 the line named the sleeping children whatever the main thread did.  A NOMIC
        search's main process spent 5 min drawing the live display's injected model while its workers had
        finished, and the line blamed the workers (a user's note of 2026-12-01).
        """
        with self._lock:
            after, warned = self._stall_after, self._warned
            stage, t0 = self._state.get("stage"), self._state.get("stage_t0") or time.time()
        if not after:
            return
        s = time.time() - t0
        limit = after if not warned else warned * 2.0
        if s < limit:
            return
        main = main_thread_at()            # first: reading /proc can take a while on a busy process
        kids = children()
        with self._lock:
            self._warned = s
            self._state["stall"] = {"stage": stage, "seconds": round(s, 1), "expected_s": round(after / 8.0, 1),
                                    "children": kids, "main": main}
        idle = [k for k in kids if k["state"] in ("S", "D") and k["age_s"] >= 0.9 * s]
        n_idle = f"{len(idle)} child process{'es' * (len(idle) != 1)}"
        if main is not None and not main["waiting"]:
            where = ", called from ".join(main["calls"])
            said = (f"  The main thread is busy in {where}, not waiting for the workers"
                    + (f", so the {n_idle} asleep since the stage began {'have' if len(idle) != 1 else 'has'} "
                       f"had nothing to do." if idle else "."))
        else:
            said = ((f"  {n_idle} ({', '.join(str(k['pid']) for k in idle[:4])}) "
                     f"{'have' if len(idle) != 1 else 'has'} slept since the stage began, the way a pool worker "
                     f"forked beside the run's threads hangs." if idle else "")
                    + ("  The main thread is waiting for the workers." if main is not None else ""))
        self.log(f"  still in '{stage}' after {_dur(s)}, against about {_dur(after / 8.0)} usually.  The run "
                 f"is alive, since heartbeat.json is still being stamped." + said
                 + "  Fewer concurrent searches, or fewer workers each, is the usual cause.  Ctrl-C is safe "
                   "and resume is exact.")
        for stream in (sys.stdout, sys.stderr):           # a line held in a buffer never reaches a log file
            try:
                stream.flush()
            except Exception:
                pass
        self.write()


def main_thread_at() -> Optional[Dict[str, Any]]:
    """Return where the process's main thread is, read from another thread.

    Returns
    -------
    where : dict or None
        ``file`` (its path within klip-tpe, else its name), ``line`` and ``function`` of the main thread's
        innermost frame in klip-tpe's own code, or of its innermost frame when none is, ``calls``, the
        innermost three such frames as ``file:line (function)``, innermost first, and ``waiting``, True when
        the innermost one waits for the workers' results (:func:`klip_tpe.parallel.pump_wait`).  None from
        the main thread itself, or where its frames cannot be read.
    """
    main = threading.main_thread()
    if threading.current_thread() is main:
        return None
    try:
        frame = sys._current_frames().get(main.ident)
        if frame is None:
            return None
        stack = traceback.extract_stack(frame)
    except Exception:
        return None
    if not stack:
        return None
    pkg = os.path.dirname(os.path.abspath(__file__)) + os.sep
    ours = [fs for fs in stack if os.path.abspath(fs.filename).startswith(pkg)]
    def name(fs):
        path = os.path.abspath(fs.filename)
        return path[len(pkg):] if path.startswith(pkg) else os.path.basename(path)

    at = ours[-1] if ours else stack[-1]
    par = pkg + "parallel.py"
    # pump_wait itself, or the comprehension it waits in, a frame of its own before Python 3.12
    waiting = (os.path.abspath(at.filename) == par
               and any(os.path.abspath(fs.filename) == par and fs.name == "pump_wait" for fs in ours[-2:]))
    calls = [f"{name(fs)}:{int(fs.lineno or 0)} ({fs.name})" for fs in reversed((ours or stack[-1:])[-3:])]
    return {"file": name(at), "line": int(at.lineno or 0), "function": str(at.name), "calls": calls,
            "waiting": bool(waiting)}


def children(pid: Optional[int] = None) -> List[Dict[str, Any]]:
    """Return a process's children with their state and age, from ``/proc``.

    Parameters
    ----------
    pid : int or None, default None
        The process, None for this one.

    Returns
    -------
    kids : list of dict
        Each child's ``pid``, ``state`` (``/proc``'s letter, such as ``S`` for asleep) and ``age_s``
        (seconds since it started), empty where ``/proc`` is missing, as on macOS.
    """
    pid = os.getpid() if pid is None else int(pid)
    out: List[Dict[str, Any]] = []
    try:
        hz = float(os.sysconf("SC_CLK_TCK"))
        with open("/proc/uptime") as f:
            up = float(f.read().split()[0])
        pids = [int(d) for d in os.listdir("/proc") if d.isdigit()]
    except (OSError, ValueError, AttributeError):
        return out
    for k in pids:
        try:
            with open(f"/proc/{k}/stat") as f:
                st = f.read()
            rest = st[st.rindex(")") + 2:].split()
            if int(rest[1]) != pid:
                continue
            out.append({"pid": k, "state": rest[0], "age_s": round(up - int(rest[19]) / hz, 1)})
        except (OSError, ValueError, IndexError):
            continue
    return sorted(out, key=lambda d: d["pid"])


def _dur(s: float) -> str:
    """Return a duration as a short text.

    Parameters
    ----------
    s : float
        The duration, in seconds.

    Returns
    -------
    text : str
        Such as ``42s``, ``12m`` or ``3.4h``.
    """
    if s < 90:
        return f"{s:.0f}s"
    if s < 5400:
        return f"{s / 60:.0f}m"
    return f"{s / 3600:.1f}h"


def read(run_dir: str) -> Optional[Dict[str, Any]]:
    """Return a run's heartbeat, with its age and freshness.

    Parameters
    ----------
    run_dir : str
        The run's directory.

    Returns
    -------
    hb : dict or None
        The file's contents with ``age`` (seconds since its last stamp) and ``fresh`` (younger than
        30 s) added, None without a readable file, as for a run from before the heartbeat or one that
        never got as far as writing it.
    """
    p = os.path.join(run_dir, FILENAME)
    try:
        with open(p) as f:
            hb = json.load(f)
        if not isinstance(hb, dict):
            return None
    except Exception:
        return None
    t = hb.get("t")
    if not isinstance(t, (int, float)):
        try:
            t = os.path.getmtime(p)
        except OSError:
            return None
    hb["age"] = max(time.time() - float(t), 0.0)
    hb["fresh"] = hb["age"] < FRESH_FOR
    return hb


def stage_line(hb: Optional[Dict[str, Any]]) -> str:
    """Return what a run is doing as one line, its part of the run first.

    Within the final grid and the final stitch and verify the line gives the time since that part
    began, and the stage after it, such as ``final grid (2.3h so far): sweep 1 of 2, annulus 5: 267 of
    516 reductions (10 min)``.  Within the search it gives the annulus' stage, and a finished run the
    time it finished.  A heartbeat written before 2026-12-14 has no ``phase``, which the stage then gives
    (:func:`phase_of`).

    Parameters
    ----------
    hb : dict or None
        The heartbeat (:func:`read`).

    Returns
    -------
    line : str
        The line, empty without a heartbeat.
    """
    if not hb:
        return ""
    stage = str(hb.get("stage") or "")
    phase = str(hb.get("phase") or phase_of(stage))
    if phase == "finished":
        t = hb.get("t")
        if isinstance(t, (int, float)):
            return "finished " + time.strftime("%Y-%m-%d %H:%M", time.localtime(float(t)))
        return "finished"
    if phase == "search":
        return f"search: {stage}" if stage else "search"
    rest = stage
    for head in ("final grid", "final products", "starting"):
        if rest.startswith(head):
            rest = rest[len(head):].lstrip(": ").strip()
    age = float(hb.get("age") or 0.0)
    t0, now = hb.get("phase_t0"), hb.get("t")
    if isinstance(t0, (int, float)) and isinstance(now, (int, float)):
        return (f"{phase} ({_dur(max(float(now) - float(t0), 0.0) + age)} so far)" + (f": {rest}" if rest else ""))
    # an older heartbeat: the time in the step alone
    s = hb.get("stage_s")
    tail = f" ({_dur(float(s) + age)} in this step)" if isinstance(s, (int, float)) else ""
    return phase + (f": {rest}" if rest else "") + tail


def describe(hb: Optional[Dict[str, Any]]) -> str:
    """Return a heartbeat's stage and its time so far as one phrase.

    Parameters
    ----------
    hb : dict or None
        The heartbeat (:func:`read`).

    Returns
    -------
    text : str
        Such as ``search (12m)``, empty without a heartbeat.
    """
    if not hb:
        return ""
    stage = hb.get("stage") or "?"
    s = hb.get("stage_s")
    if isinstance(s, (int, float)):
        s = float(s) + (hb.get("age") or 0.0)
        return f"{stage} ({_dur(s)})"
    return str(stage)
