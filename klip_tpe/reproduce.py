"""Reproduce a run from its records (``klip-tpe reproduce``, :meth:`klip_tpe.runner.Runner.reproduce`).

A search with trials in flight under ``--batch auto``, under the automatic card share, or with its cards on
lanes of their own (``--gpu-place side``), follows a trajectory that depends on the machine's timing, so its
seed alone no longer gives the run.  Its records
do.  :class:`RecordedRun` reads them from a run directory and hands a new runner, in order:

* each annulus' calibration, as ``annulusNN/calibration.json`` recorded it,
* each search trial's configuration, its draws' positions, the cards' shares it went out with and, under
  whole trials and on the lanes of ``--gpu-place side``, the card or the CPU workers it went to, from
  ``results.jsonl``, in the history's order, and the re-calibrations where the run made them,
* the generator's state as each annulus' search ended, from ``rng_states.jsonl`` or, in a run made
  before that file, from the first validation candidate's ``annulusNN/val_cand01.pkl``, so the
  validation, the election and every stage after them draw what the run drew,
* each job a free card reduced outside the search under ``--gpu-place side``, from ``card_jobs.jsonl``,
  which goes to that card again.

Each score is checked against the record, and each annulus' winner against ``winner.json``, and
``reproduce_report.json`` in the new run directory keeps the comparison.  A run that was interrupted is
reproduced as far as its records go.
"""
from __future__ import annotations

import json
import os
import pickle
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: the file a run records the generator's state in at each stage that needs it for a reproduction
RNG_STATES = "rng_states.jsonl"

#: relative difference of two scores below which a reproduced score counts as the record's
SCORE_TOL = 1e-6

#: the file a run lists the jobs a free card reduced outside its search in (:meth:`RecordedRun.card_jobs_for`)
CARD_JOBS = "card_jobs.jsonl"


class RecordsEnd(Exception):
    """The records end here: the run was interrupted in this annulus' search."""


class RecordedTrial:
    """One recorded trial, as the optimizer would have proposed it.

    Parameters
    ----------
    rec : dict
        The trial's record from ``results.jsonl``.

    Attributes
    ----------
    x : ndarray
        Its vector.
    flags : dict
        ``phase``.
    card_shares : list of float or None
        The cards' shares it went out with, None for the run's share as set.
    index : int
        Its index in the annulus' history.
    """

    def __init__(self, rec: Dict[str, Any]):
        self.x = np.asarray(rec["x"], float)
        self.flags = {"phase": str(rec.get("phase", "tpe"))}
        cs = (rec.get("meta") or {}).get("card_shares")
        self.card_shares = [float(v) for v in cs] if isinstance(cs, list) and cs else None
        self.index = int(rec["index"])


def record_draws(rec: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
    """Return the positions of a record's draws, in order.

    Parameters
    ----------
    rec : dict
        A record from ``results.jsonl``.

    Returns
    -------
    draws : list of list of tuple
        Each draw's sources as ``(rho, theta)``, from ``meta['draw_sources']`` or, for a trial of one
        draw, its ``sources``.
    """
    ds = (rec.get("meta") or {}).get("draw_sources")
    if not ds:
        ds = [rec.get("sources") or []]
    return [[(float(s[0]), float(s[1])) for s in d] for d in ds]


def _slim(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Return what a reproduction reads of a record, so a run of many thousand trials is held lightly.

    Parameters
    ----------
    rec : dict
        A record from ``results.jsonl``.

    Returns
    -------
    rec : dict
        Its ``annulus``, ``index``, ``phase``, ``x``, ``score``, ``contrast`` and ``sources``, and of its
        ``meta`` the ``draw_sources``, ``card_shares`` and ``trial_card``.
    """
    meta = rec.get("meta") or {}
    out = {k: rec.get(k) for k in ("annulus", "index", "phase", "x", "score", "contrast", "sources")}
    out["meta"] = {k: meta[k] for k in ("draw_sources", "card_shares", "trial_card") if k in meta}
    return out


def same_trial(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """Return whether two records of one index hold the same trial.

    A second writer's repeat, or a resume's at a fixed ``--batch``, is the same trial with other times.  Under
    ``--batch auto`` or the cards' lanes a resume before 2026-12-11 could log another trial at the index, and the
    later record is the one in the run's history (a note from the GitHub agent of that date).  So the trial is
    judged by its point, its last draw's sources and its contrast, not by its score or its times.

    Parameters
    ----------
    a, b : dict
        The records.

    Returns
    -------
    same : bool
        Whether their ``x``, ``sources`` and ``contrast`` agree.
    """
    return all(a.get(k) == b.get(k) for k in ("x", "sources", "contrast"))


def starts_history(prev: Optional[Dict[str, Any]], rec: Dict[str, Any]) -> bool:
    """Return whether a record of an annulus starts a history, a search or a re-calibration's restart.

    A history starts at a record of index 0, unless the record just before it is of index 0 and holds the same
    trial (:func:`same_trial`).  That pair is a resume's repeat: a run stopped between its first record and the
    checkpoint after it, and the resume ran that trial again, which no run since 2026-12-11 leaves in its file
    (:meth:`klip_tpe.runner.Runner._set_aside_records`).  A re-calibration's restart has another contrast, and
    follows a record of a higher index (a note from the GitHub agent, 2026-12-12).

    Parameters
    ----------
    prev : dict or None
        The annulus' record just before, None for its first.
    rec : dict
        The record.

    Returns
    -------
    starts : bool
        Whether it starts a history.
    """
    if int(rec.get("index", -1)) != 0:
        return False
    return prev is None or int(prev.get("index", -1)) != 0 or not same_trial(prev, rec)


def count_repeats(recs: Sequence[Dict[str, Any]]) -> Tuple[int, int]:
    """Return how many of an annulus' records repeat an index of their history, and how many hold another trial.

    A history starts where :func:`starts_history` says, as :func:`_segments` splits them.

    Parameters
    ----------
    recs : sequence of dict
        The annulus' records, in the order written.

    Returns
    -------
    repeats : int
        The records whose index their history already had.
    differ : int
        Those whose trial is not the first record's of that index (:func:`same_trial`).
    """
    repeats = differ = 0
    first: Dict[int, Dict[str, Any]] = {}
    prev = None
    for r in recs:
        i = int(r.get("index", -1))
        if starts_history(prev, r):
            first = {}
        prev = r
        if i in first:
            repeats += 1
            differ += not same_trial(first[i], r)
        else:
            first[i] = r
    return repeats, differ


def _segments(recs: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Split an annulus' records into its histories, as a resume reads them.

    A history starts at each record of index 0, a re-calibration's restart, but for a resume's repeat of the
    record before it (:func:`starts_history`).  It holds the first record of each index, as
    :meth:`klip_tpe.runner.Runner._load_history_jsonl` keeps it: a resume before 2026-12-11 could log again a
    trial that a crash left past its checkpoint.  :class:`RecordedRun` notes how many repeats hold another trial
    (:func:`count_repeats`).

    Parameters
    ----------
    recs : sequence of dict
        The annulus' records, in the order written.

    Returns
    -------
    histories : list of list of dict
        Each history's records, by index.

    Raises
    ------
    ValueError
        If a history misses an index.
    """
    out: List[Dict[int, Dict[str, Any]]] = []
    prev = None
    for r in recs:
        i = int(r.get("index", -1))
        if starts_history(prev, r) or not out:
            out.append({})
        prev = r
        out[-1].setdefault(i, r)
    hist = []
    for d in out:
        idx = sorted(d)
        if idx != list(range(len(idx))):
            gone = sorted(set(range(max(idx) + 1)) - set(idx))[:5]
            raise ValueError(f"annulus {int(d[idx[0]]['annulus']) + 1}: results.jsonl misses evaluation(s) "
                             f"{', '.join(str(k + 1) for k in gone)} of a history")
        hist.append([d[i] for i in idx])
    return hist


def _same(a: Optional[float], b: Optional[float]) -> Tuple[bool, float]:
    """Return whether two scores agree to :data:`SCORE_TOL`, and their difference.

    Parameters
    ----------
    a : float or None
        The reproduced score, None for none.
    b : float or None
        The recorded one.

    Returns
    -------
    same : bool
        True when both are None, or both finite and within the tolerance.
    diff : float
        Their absolute difference, 0 for two None and inf for one.
    """
    fa = a is not None and np.isfinite(a)
    fb = b is not None and np.isfinite(b)
    if not fa and not fb:
        return True, 0.0
    if fa != fb:
        return False, float("inf")
    d = abs(float(a) - float(b))
    return d <= SCORE_TOL * max(1.0, abs(float(b))), d


class RecordedRun:
    """A run's records, handed to a reproducing runner in the order the run made them.

    Parameters
    ----------
    run_dir : str
        The run to reproduce.
    log : callable, default print
        Function that takes each line of the log.

    Raises
    ------
    FileNotFoundError
        If the run has no ``results.jsonl``.
    ValueError
        If ``results.jsonl`` misses records.
    """

    def __init__(self, run_dir: str, log=print):
        self.run_dir = str(run_dir)
        self.log = log
        path = os.path.join(self.run_dir, "results.jsonl")
        if not os.path.exists(path):
            raise FileNotFoundError(f"no results.jsonl in {self.run_dir}: nothing to reproduce")
        by: Dict[int, List[Dict[str, Any]]] = {}
        with open(path) as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue                      # half a line left by a crash
                by.setdefault(int(r["annulus"]), []).append(_slim(r))
        self.segments: Dict[int, List[List[Dict[str, Any]]]] = {ia: _segments(rs) for ia, rs in by.items()}
        repeats = {ia: count_repeats(rs) for ia, rs in by.items()}
        self.rng_states: Dict[Tuple[int, str], Dict[str, Any]] = {}
        p = os.path.join(self.run_dir, RNG_STATES)
        if os.path.exists(p):
            with open(p) as f:
                for ln in f:
                    try:
                        e = json.loads(ln)
                    except ValueError:
                        continue
                    self.rng_states.setdefault((int(e["annulus"]) - 1, str(e["stage"])), e["state"])
        # the jobs a free card reduced outside the search (--gpu-place side, since 2026-12-08), by tag, key and
        # partition
        self.card_jobs: Dict[Tuple[str, str, str], int] = {}
        p = os.path.join(self.run_dir, CARD_JOBS)
        if os.path.exists(p):
            with open(p) as f:
                for ln in f:
                    try:
                        e = json.loads(ln)
                        self.card_jobs[(str(e["tag"]), str(e["key"]), str(e["partition"]))] = int(e["card"])
                    except (ValueError, KeyError, TypeError):
                        continue                  # half a line left by a crash
        self.ia: Optional[int] = None
        self.seg = 0
        self.pos = 0
        self.checks: Dict[int, Dict[str, Any]] = {}
        self.winners: Dict[int, Dict[str, Any]] = {}
        self.notes: List[str] = []
        for ia, (n, d) in sorted(repeats.items()):
            if n:
                self.notes.append(f"annulus {ia + 1}: results.jsonl repeats {n} evaluation(s) of a history, {d} of "
                                  f"them another trial than the first record of its index, and the reproduction "
                                  f"follows the first")
                self.log("reproduce: " + self.notes[-1])
        #: whether the reproduction went through the whole run, which a runner sets at its end
        self.complete_run = False

    # -- what the run recorded ---------------------------------------------------------
    def annuli(self) -> List[int]:
        """Return the annuli the records hold, counted from 0."""
        return sorted(self.segments)

    def complete(self, ia: int) -> bool:
        """Return whether the run finished an annulus' search and validation (``winner.json``).

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.

        Returns
        -------
        complete : bool
            True when its ``winner.json`` is there.
        """
        return os.path.exists(os.path.join(self.run_dir, f"annulus{ia + 1:02d}", "winner.json"))

    def calibration(self, ia: int, k_default: int) -> Tuple[float, int, Dict[str, Any]]:
        """Return an annulus' calibration as the run recorded it.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.
        k_default : int
            The default number of KL modes, for a run that recorded none.

        Returns
        -------
        contrast : float
            The contrast of the annulus' first history, as its first record has it.
        k_default : int
            The default number of KL modes (``calibration.json``'s ``k_default``).
        info : dict
            ``calibration.json``, with ``reproduced_from``.

        Raises
        ------
        RecordsEnd
            If the records hold no trial of the annulus.
        """
        segs = self.segments.get(ia)
        if not segs:
            raise RecordsEnd(f"the run's records end before annulus {ia + 1}")
        info: Dict[str, Any] = {}
        p = os.path.join(self.run_dir, f"annulus{ia + 1:02d}", "calibration.json")
        try:
            with open(p) as f:
                info = dict(json.load(f))
        except (OSError, ValueError):
            self.notes.append(f"annulus {ia + 1}: no calibration.json, so the calibration comes from its records")
        kdef = int(info.get("k_default") or k_default)
        info["reproduced_from"] = self.run_dir
        return float(segs[0][0]["contrast"]), kdef, info

    def validation_rng(self, ia: int) -> Optional[Dict[str, Any]]:
        """Return the generator's state as an annulus' validation began, None where the run kept none.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.

        Returns
        -------
        state : dict or None
            From ``rng_states.jsonl``, else the first candidate's ``rng_before`` in
            ``annulusNN/val_cand01.pkl``.
        """
        st = self.rng_states.get((ia, "validation"))
        if st is not None:
            return st
        pk = os.path.join(self.run_dir, f"annulus{ia + 1:02d}", "val_cand01.pkl")
        try:
            with open(pk, "rb") as f:
                d = pickle.load(f)
        except Exception:                          # noqa: BLE001 - none to be had
            return None
        return d.get("rng_before") if isinstance(d, dict) else None

    # -- the search, trial by trial ----------------------------------------------------
    def start(self, ia: int) -> List[List[Tuple[float, float]]]:
        """Begin an annulus' search, its first history, and return every recorded draw of the annulus.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.

        Returns
        -------
        draws : list of list of tuple
            The positions of every draw of the annulus' records, history after history, in index order:
            what the runner's sampler hands out (:class:`klip_tpe.positions.ReplaySampler`).
        """
        self.ia, self.seg, self.pos = ia, 0, 0
        self.checks.setdefault(ia, {"n": 0, "same": 0, "exact": 0, "differ": [], "max_diff": 0.0,
                                    "x_differ": 0, "histories": len(self.segments.get(ia) or [])})
        return [d for seg in self.segments.get(ia) or [] for r in seg for d in record_draws(r)]

    def _seg(self) -> List[Dict[str, Any]]:
        segs = self.segments.get(self.ia) or []
        return segs[self.seg] if self.seg < len(segs) else []

    def take(self, k: int) -> List[RecordedTrial]:
        """Return the next ``k`` recorded trials of this history, fewer where it ends.

        Records of the seed and the re-seeded trial, which the runner evaluates itself, are passed over.

        Parameters
        ----------
        k : int
            Number of trials.

        Returns
        -------
        trials : list of RecordedTrial
            The trials.
        """
        seg, out = self._seg(), []
        while len(out) < k and self.pos < len(seg):
            r = seg[self.pos]
            self.pos += 1
            if str(r.get("phase")) in ("seed", "reseed"):
                continue
            out.append(RecordedTrial(r))
        return out

    def shares_for(self, index: int) -> Optional[List[float]]:
        """Return the cards' shares a trial of this history went out with, None for the run's as set.

        Parameters
        ----------
        index : int
            The trial's index in the annulus' history.

        Returns
        -------
        shares : list of float or None
            Its ``meta['card_shares']``.
        """
        seg = self._seg()
        if 0 <= index < len(seg):
            cs = (seg[index].get("meta") or {}).get("card_shares")
            return [float(v) for v in cs] if isinstance(cs, list) and cs else None
        return None

    def card_jobs_for(self, tag: str, key: str, partitions: Sequence[Any]) -> Optional[Dict[Any, int]]:
        """Return the partitions of a reduction whose jobs a free card reduced in the run, with the card.

        Outside the search a card with a worker free took jobs waiting for the CPU workers, and which it took
        depended on timing (:meth:`klip_tpe.runner.Runner._card_free_on`).  The run listed them in
        ``card_jobs.jsonl``, by their reduction's tag and key, and the reproduction sends each to its card again,
        so its images are the run's to the bit on the same card.  The file lists the jobs on the CPU workers too,
        as card -1, and a reduction made again after a resume lists where it ran the last time, which counts.

        Parameters
        ----------
        tag : str
            The reduction's tag.
        key : str
            Its key (:func:`klip_tpe.runner._reduction_key`).
        partitions : sequence
            Its partitions.

        Returns
        -------
        force : dict or None
            The card, counted from 0, by partition, None when the run's CPU workers reduced every one.
        """
        if not self.card_jobs:
            return None
        out = {pid: self.card_jobs[(str(tag), str(key), str(pid))] for pid in partitions
               if self.card_jobs.get((str(tag), str(key), str(pid)), -1) >= 0}
        return out or None

    def shares_for_tag(self, tag: str) -> Optional[List[float]]:
        """Return the cards' shares a trial of this history went out with, from its tag.

        Parameters
        ----------
        tag : str
            The trial's tag, ``aN_eM`` for the trial of index ``M - 1`` and ``aN_seed`` for the seed.

        Returns
        -------
        shares : list of float or None
            Its ``meta['card_shares']``, None for the run's share as set or a tag of no trial.
        """
        tail = str(tag).rsplit("_", 1)[-1]
        if tail == "seed":
            return self.shares_for(0)
        if tail.startswith("e") and tail[1:].isdigit():
            return self.shares_for(int(tail[1:]) - 1)
        return None

    def placement_for(self, index: int) -> Optional[Tuple[str, Optional[int]]]:
        """Return where a trial of this history went, as its record says.

        A whole trial records its card, or -1 for the CPU workers (``meta['trial_card']``), and so does a trial
        of the lanes (``--gpu-place side``), each wholly on its lane.  A record without one is a trial whose
        injected draws were shared out, the only placement before 2026-11-29, or one that met no card.

        Parameters
        ----------
        index : int
            The trial's index in the annulus' history.

        Returns
        -------
        placement : tuple of (str, int or None) or None
            ``("whole", card)`` or ``("split", None)``, None for an index of no trial.
        """
        seg = self._seg()
        if not 0 <= index < len(seg):
            return None
        k = (seg[index].get("meta") or {}).get("trial_card")
        return ("whole", int(k)) if k is not None else ("split", None)

    def placement_for_tag(self, tag: str) -> Optional[Tuple[str, Optional[int]]]:
        """Return where a trial of this history went, from its tag (:meth:`placement_for`).

        A run whose placement changed partway, as a resume can make it, sent its trials to places that its
        last placement does not give (a note from the GitHub agent, 2026-11-30).

        Parameters
        ----------
        tag : str
            The trial's tag, ``aN_eM`` for the trial of index ``M - 1`` and ``aN_seed`` for the seed.

        Returns
        -------
        placement : tuple of (str, int or None) or None
            ``("whole", card)`` or ``("split", None)``, None for a tag of no trial.
        """
        tail = str(tag).rsplit("_", 1)[-1]
        if tail == "seed":
            return self.placement_for(0)
        if tail.startswith("e") and tail[1:].isdigit():
            return self.placement_for(int(tail[1:]) - 1)
        return None

    def reset_after(self, index: int) -> Optional[float]:
        """Return the contrast the run restarted the annulus at after a trial, None where it went on.

        Parameters
        ----------
        index : int
            The trial's index in the annulus' history.

        Returns
        -------
        contrast : float or None
            The next history's contrast when the trial ends a history that a re-calibration restarted.
        """
        segs = self.segments.get(self.ia) or []
        seg = self._seg()
        if self.seg + 1 < len(segs) and seg and index == int(seg[-1]["index"]):
            return float(segs[self.seg + 1][0]["contrast"])
        return None

    def next_history(self) -> None:
        """Go on to the annulus' next history, after a re-calibration."""
        self.seg, self.pos = self.seg + 1, 0

    def search_done(self) -> bool:
        """Return whether every record of the annulus has been handed out."""
        segs = self.segments.get(self.ia) or []
        return self.seg >= len(segs) - 1 and self.pos >= len(self._seg())

    # -- the checks -----------------------------------------------------------------------
    def check(self, rec) -> None:
        """Check a reproduced trial against its record.

        Parameters
        ----------
        rec : EvalRecord
            The reproduced trial, its ``index`` set.
        """
        if self.ia is None:
            return
        seg = self._seg()
        i = int(rec.index)
        c = self.checks[self.ia]
        if not 0 <= i < len(seg):
            c["differ"].append({"index": i, "why": "not in the records"})
            return
        src = seg[i]
        c["n"] += 1
        same, d = _same(rec.score, src.get("score"))
        if same:
            c["same"] += 1
            if d == 0.0:
                c["exact"] += 1
        else:
            c["differ"].append({"history": self.seg + 1, "index": i, "score": rec.score, "recorded": src.get("score")})
        if np.isfinite(d):
            c["max_diff"] = max(c["max_diff"], d)
        if not np.allclose(np.asarray(rec.x, float), np.asarray(src["x"], float), rtol=0.0, atol=1e-12):
            c["x_differ"] += 1

    def check_annulus(self, ia: int, result) -> None:
        """Check an annulus' reproduced winner against the run's ``winner.json``.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.
        result : AnnulusResult
            The reproduced annulus.
        """
        w: Dict[str, Any] = {}
        try:
            with open(os.path.join(self.run_dir, f"annulus{ia + 1:02d}", "winner.json")) as f:
                w = json.load(f)
        except (OSError, ValueError):
            pass
        got = {"winner_index": int(result.winner_index), "winner_score": float(result.winner_score),
               "validated": bool(result.validated), "contrast": float(result.contrast)}
        rec = {k: w.get(k) for k in got}
        same_score, _ = _same(got["winner_score"], rec["winner_score"])
        self.winners[ia] = {"reproduced": got, "recorded": rec,
                            "same": bool(rec["winner_index"] == got["winner_index"] and same_score
                                         and rec["validated"] == got["validated"])}

    def report(self) -> Dict[str, Any]:
        """Return the comparison of the reproduction with the run's records.

        Returns
        -------
        report : dict
            ``source``, ``annuli`` (each annulus' trials checked, the same, to the bit, those that differ,
            the largest difference, and its winner reproduced and recorded), ``notes``, ``same`` and
            ``complete``, whether the records held the whole run.
        """
        ann = []
        for ia in sorted(set(self.checks) | set(self.winners)):
            c = dict(self.checks.get(ia) or {})
            ann.append(dict(c, annulus=ia + 1, winner=self.winners.get(ia)))
        same = all(not a.get("differ") and not a.get("x_differ") and (a["winner"] is None or a["winner"]["same"])
                   for a in ann)
        return {"source": self.run_dir, "annuli": ann, "notes": list(self.notes), "same": bool(same),
                "complete": bool(self.complete_run)}

    def lines(self) -> List[str]:
        """Return the comparison for the log, two lines an annulus, its trials and its winner, and one for the run."""
        rep = self.report()
        out = []
        for a in rep["annuli"]:
            n = int(a.get("n") or 0)
            line = (f"reproduce: annulus {a['annulus']}: {n} trials, {a.get('same', 0)} scores as recorded "
                    f"({a.get('exact', 0)} to the bit, largest difference {float(a.get('max_diff') or 0.0):.3g})")
            if a.get("differ"):
                line += f", {len(a['differ'])} differ (the first at eval {int(a['differ'][0]['index']) + 1})"
            if a.get("x_differ"):
                line += f", {a['x_differ']} configurations differ"
            out.append(line)
            w = a.get("winner")
            if w is not None:
                g, r = w["reproduced"], w["recorded"]
                ri = None if r["winner_index"] is None else int(r["winner_index"]) + 1
                out.append(f"reproduce: annulus {a['annulus']}: winner eval {g['winner_index'] + 1}, validated "
                           f"{g['winner_score']:.3f}" + (", as recorded" if w["same"] else
                                                         f", where the run elected eval {ri} at {r['winner_score']}"))
        out.append("reproduce: " + ("the run reproduced as recorded" if rep["same"] else
                                 "the reproduction differs from the records, see reproduce_report.json"))
        return out

    def write(self, out_dir: str) -> str:
        """Write ``reproduce_report.json`` into a run directory.

        Parameters
        ----------
        out_dir : str
            The reproduction's run directory.

        Returns
        -------
        path : str
            The file.
        """
        path = os.path.join(out_dir, "reproduce_report.json")
        with open(path, "w") as f:
            json.dump(self.report(), f, indent=1, default=float)
        return path
