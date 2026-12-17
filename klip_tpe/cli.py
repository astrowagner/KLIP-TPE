"""Command-line entry points of ``klip-tpe``.

Each command has its own ``--help``::

    klip-tpe near      --root <NEAR root> --nights 1 2 3 4 5 6 --run-dir runs/run_001 [...]
    klip-tpe generic   --cube <cube> --angles <angles> --psf <psf> --pxscale ... --lam ...
    klip-tpe resume    --run-dir runs/run_001 --root ...      (config comes from the checkpoint)
    klip-tpe extend    --run-dir runs/run_001 --root ... --n-iter 800 800 0   (new totals per annulus)
    klip-tpe fit-chain --run-dir runs/run_001 --root ... --chain chain.txt    (a line's node values)
    klip-tpe rereduce  --run-dir runs/run_001 --root ... --subtract-line nodes.txt   (other frames)
    klip-tpe rescore   --run-dir runs/run_001 --root ... --entrants-from runs/run_002
    klip-tpe replay    --root ... --idl-log optimize_tpe_results.txt --n 30
    klip-tpe compare   --root ... --idl-run <IDL run directory> --out compare
    klip-tpe testbed   --nseed 8 --noise 0.25                 (synthetic density-model comparison)
    klip-tpe plots     --run-dir runs/run_001
    klip-tpe render    --run-dir runs/run_001                 (every evaluation's panel, after the fact)
    klip-tpe runs                                             (the runs on record, and stopping strays)
    klip-tpe view      --run-dir last                         (a live window on a run)

``replay`` and ``compare`` read runs of the IDL predecessor.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple


def _near_objects(a, log=print):
    """Build the reducer, objective, sampler, guard and throughput of the instrument selected.

    ``--instrument near`` reads the NEAR campaign tree, and ``nomic``, ``generic`` and ``ales`` hand over
    to :func:`_nomic_objects`, :func:`_generic_objects` and :func:`_ales_objects`.  ``--rotate`` sets the
    rotation backend first.  The NEAR reducer takes the data edits (:func:`_subtract`), the threads per
    job, the card and the KLIP Gram mode before its workers start.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.
    log : callable, default print
        Function that takes each line of the log.

    Returns
    -------
    reducer : Reducer
        The reducer, its workers started.
    objective : Objective
        The objective.
    sampler : Sampler
        The source sampler.
    guard : callable or None
        The guard on the reference frames, None with ``--fast``.
    throughput : callable
        The coronagraph's transmission, from the PSF library, else the analytic one.
    a : argparse.Namespace
        Its ``workers`` resolved to a number (:func:`klip_tpe.parallel.resolve_workers`) and its ``declip_isolated``
        settled (:func:`_despike_for_run`).
    klip_tpe.klip._ROT : dict
        Its ``backend`` the library ``--rotate`` names, when given (:func:`klip_tpe.klip.set_rotation_backend`).

    Raises
    ------
    SystemExit
        If ``--root`` is missing, or ``--drop-frames`` or the north files do not fit the data.
    """
    if getattr(a, "rotate", None):
        # before the reducer and its workers: a new run records it, a resume takes its own
        from .klip import set_rotation_backend
        set_rotation_backend(a.rotate)
    _despike_for_run(a)
    if getattr(a, "instrument", "near") == "nomic":
        return _nomic_objects(a, log)
    if getattr(a, "instrument", "near") == "generic":
        return _generic_objects(a, log)
    if getattr(a, "instrument", "near") == "ales":
        return _ales_objects(a, log)
    if not a.root:
        raise SystemExit("--root is required for --instrument near / nomic / ales")
    from .instruments import near
    frames = slice(0, a.max_frames) if getattr(a, "max_frames", None) else None
    root = a.root[0] if isinstance(a.root, (list, tuple)) else a.root
    a.workers = _resolve_workers(a, log)
    try:
        red = near.make_reducer(root, a.nights, frames=frames, use_library=not a.no_library,
                                weighting=a.weighting, max_workers=a.workers, pool=a.pool, fast=a.fast, log=log,
                                n_min_ref=a.n_min_ref, backend=getattr(a, "backend", "klip"),
                                cube_name=getattr(a, "cube_name", None) or None,
                                drop_frames=_drop_frames(a) or None,
                                pxscale=getattr(a, "pxscale", None), psflib=getattr(a, "psflib", None),
                                north=getattr(a, "north", None) or "files")
    except near.DropFramesError as exc:
        raise SystemExit(f"--drop-frames: {exc}")
    except near.NorthFileError as exc:
        raise SystemExit(f"{exc}. --north files takes the north files as they are now, --north constant "
                         f"{near.NEAR.truenorth:g} deg for every frame; either one no longer reproduces the run")
    _set_inject_interp(red, a)
    _subtract(red, a, log)
    _set_threads_per_job(red, a)
    _set_card(red, a)
    _set_klip_gram(red, a, log)
    objective, sampler = near.default_config(red, clean_subtract=not a.no_clean_subtract,
                                             metric=getattr(a, "metric", "mawet"),
                                             known=[tuple(k) for k in (a.known or [])],
                                             forbidden_pa=_forbidden(a), pixel_mask=_line_mask(red, a, log),
                                             declip_isolated=_despike(a))
    guard = near.make_guard(red, n_min_ref=a.n_min_ref, ref_frac=a.ref_frac) if not a.fast else None
    red.start_workers()                    # logs the worker budget and the pool kind it got
    thr = None
    try:
        thr = near.N4Library(getattr(a, "psflib", None) or os.path.join(root, "psflib")).throughput
    except Exception:
        thr = near.analytic_throughput
    return red, objective, sampler, guard, thr


def _resolve_workers(a, log=print) -> int:
    """Return the worker budget the command line asks for, with room for each card's lane under ``--gpu-place side``.

    ``--workers auto`` is one thread per physical core (:func:`klip_tpe.parallel.resolve_workers`).  Under
    ``--gpu-place side`` with cards it leaves ``--threads-per-job`` threads, one CPU worker, for each card's lane,
    whose host steps and scoring run beside the CPU workers (a user's note of 2026-12-06).  On patrick's 96 cores
    at the default 2 threads a job, one card takes the budget from 96 threads, 48 workers, to 94 threads, 47
    workers.  The CPU workers' lane then keeps its pace with no card.  A number, ``all`` or ``-k`` is taken as
    given.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line, its cards settled by :func:`_card_for_run` where the command has them.
    log : callable, default print
        Function that takes each line of the log.

    Returns
    -------
    workers : int
        The budget, at least 1.
    """
    from .parallel import resolve_workers
    spec = getattr(a, "workers", "auto")
    n = resolve_workers(spec)
    share = getattr(a, "gpu_share", None)
    on = max(share) if isinstance(share, (list, tuple)) and share else share if isinstance(share, (int, float)) else 0
    if not (spec is None or str(spec).strip().lower() in ("", "auto")) or getattr(a, "gpu_place", None) != "side" \
            or not on or float(on) <= 0:
        return n
    dev = getattr(a, "gpu_device", None)
    cards = len(dev) if isinstance(dev, (list, tuple)) else 1
    per = max(int(getattr(a, "threads_per_job", 2) or 2), 1)
    cut = min(cards * per, n - 1)
    if cut <= 0:
        return n
    log(f"  --workers auto: {n - cut} of the {n} cores, {per} thread{'s' * (per != 1)} less for "
        + ("the card's lane" if cards == 1 else f"each of the {cards} cards' lanes")
        + " (--gpu-place side), so the CPU workers' lane keeps its pace")
    return n - cut


def _set_threads_per_job(red, a) -> None:
    """Set ``--threads-per-job`` and ``--job-thread-scale`` on a reducer, before its worker pool starts.

    The pool's size follows ``--threads-per-job``.  ``--job-thread-scale`` caps the threads of a job
    expected to take long, as a multiple of it (:meth:`klip_tpe.reducer.PartitionedReducer._plan`).

    Parameters
    ----------
    red : Reducer
        The reducer.
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    red : Reducer
        Its ``threads_per_job`` and ``job_thread_scale`` set, each at least 1.

    Raises
    ------
    SystemExit
        If ``--job-thread-scale`` is below 1.
    """
    if hasattr(red, "threads_per_job"):
        red.threads_per_job = max(int(getattr(a, "threads_per_job", 2) or 2), 1)
    scale = getattr(a, "job_thread_scale", None)
    if scale is None:
        return
    if int(scale) < 1:
        raise SystemExit(f"--job-thread-scale {scale}: it is at least 1, the most threads a job gets as a "
                         f"multiple of --threads-per-job")
    if hasattr(red, "job_thread_scale"):
        red.job_thread_scale = int(scale)


def _set_inject_interp(red, a) -> None:
    """Set ``--inject-interp`` as the default of every KLIP reducer, before the frames are edited.

    The run's reductions carry it in their parameters (``RunConfig.inject_interp``).  As a default it also
    reaches ``--subtract-sources`` and ``--inject-sources``, which edit the frames once before any
    reduction, and the workers, which keep the reducers they were forked with.

    Parameters
    ----------
    red : Reducer
        The reducer.
    a : argparse.Namespace
        The parsed command line.
    """
    interp = getattr(a, "inject_interp", None)
    if not interp:
        return
    subs = getattr(red, "reducers", None)
    for r in (list(subs.values()) if isinstance(subs, dict) and subs else [red]):
        d = getattr(r, "defaults", None)
        if isinstance(d, dict):
            d["inject_interp"] = str(interp)


def _set_klip_gram(red, a, log=print) -> None:
    """Set ``--klip-gram`` on every KLIP reducer, before the worker pool starts.

    The workers keep the reducers they were forked with.

    Parameters
    ----------
    red : Reducer
        The reducer.
    a : argparse.Namespace
        The parsed command line.
    log : callable, default print
        Function that takes each line of the log.
    """
    from .reducer import set_klip_gram
    mode = str(getattr(a, "klip_gram", None) or "target")
    if set_klip_gram(red, mode) and mode == "zone":
        log("  KLIP: each target's reference covariance read off one Gram matrix per zone, its "
            "projection made without forming the modes (--klip-gram zone, the same KLIP to "
            "float64 rounding, not to the bit)")


def _first_partition(red):
    """Return the first partition's reducer of a partitioned reducer, or the reducer itself.

    Parameters
    ----------
    red : Reducer
        The reducer.

    Returns
    -------
    reducer : Reducer
        The first partition's reducer, or ``red``.
    """
    subs = getattr(red, "reducers", None)
    return next(iter(subs.values())) if isinstance(subs, dict) and subs else red


def _sources_file(path: str, option: str = "--subtract-sources"):
    """Read the source list of ``--subtract-sources``, ``--inject-sources`` or ``--verify-sources``.

    All three take the sources' own contrasts, as they are or will be in the data.  A list whose
    contrasts are all negative is refused, since for ``--subtract-sources`` it is most likely the
    negatives written to take a line out by injection (``c = -a step / L``), which would double the
    line.  ``--verify-sources`` takes positive contrasts only.

    Parameters
    ----------
    path : str
        Path of the list.
    option : str, default "--subtract-sources"
        The option the list comes with, for the checks and the messages.

    Returns
    -------
    sources : list of Source
        The sources.

    Raises
    ------
    SystemExit
        If the file cannot be read, holds no sources or fails the option's check of the contrasts.
    """
    from .injection import read_sources
    try:
        lst = read_sources(path)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{option}: {exc}")
    if not lst:
        raise SystemExit(f"{option}: no sources in {path}")
    base = os.path.basename(path)
    if option == "--verify-sources":
        if any(not s.contrast > 0 for s in lst):
            raise SystemExit(f"--verify-sources: every source in {path} needs a positive contrast, the contrast it "
                             f"is injected at")
        return lst
    if all(s.contrast <= 0 for s in lst) and any(s.contrast < 0 for s in lst):
        if option == "--inject-sources":
            raise SystemExit(f"--inject-sources: every contrast in {path} is negative.  The option adds the sources "
                             f"with their own contrasts, as they will be in the data, so these would take light out "
                             f"of the frames.  To take sources out, give their own contrasts to --subtract-sources.")
        raise SystemExit(f"--subtract-sources: every contrast in {path} is negative.  The option takes the sources' "
                         f"own contrasts, as they are in the data (positive for a planet or a line), and subtracts "
                         f"them.  A list of the negatives to inject, written to take a line out by injection "
                         f"(c = -a step / L), has the opposite sign, and subtracting it would double the line.  If "
                         f"that is what {base} holds, flip its signs, e.g. awk '{{print $1, $2, -$3}}' {base}.  To "
                         f"add sources to the frames, give their own contrasts to --inject-sources.")
    return lst


def _subtract_request(red, a):
    """Return the sources to take out of the frames, and the notes for the record.

    On a command that types neither option they are what the checkpoint recorded
    (:func:`_data_edits_for_run`).  Otherwise they are the sources of ``--subtract-sources`` and the
    chain ``--subtract-line`` describes, built with the first partition's injection model
    (:func:`klip_tpe.chainfit.line_chain`).

    Parameters
    ----------
    red : Reducer
        The reducer.
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    sources : list of Source
        The sources to subtract.
    meta : dict
        The notes for the record, ``subtract_file`` and ``subtract_line``.

    Raises
    ------
    SystemExit
        If the line's file cannot be read.
    """
    restored = getattr(a, "_restored_sources", None)
    if restored is not None:
        return list(restored), dict(getattr(a, "_restored_meta", None) or {})
    src, meta = [], {}
    path = getattr(a, "subtract_sources", None)
    if path:
        src += _sources_file(path)
        meta["subtract_file"] = os.path.abspath(path) if os.path.exists(path) else str(path)
    lpath = getattr(a, "subtract_line", None)
    if lpath:
        from .chainfit import line_chain, read_line_nodes
        try:
            spec = read_line_nodes(lpath)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"--subtract-line: {exc}")
        first = _first_partition(red)
        src += line_chain(spec, first.model, first.pxscale, tuple(first.data.cube.shape[-2:]), fallback=first.fallback)
        meta["subtract_line"] = dict(spec, file=os.path.abspath(lpath))
    return src, meta


def _inject_request(a):
    """Return the sources to add to the frames, and the notes for the record.

    They are those of ``--inject-sources``, or the checkpoint's list on a command that does not type the
    option (:func:`_data_edits_for_run`).

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    sources : list of Source
        The sources to inject.
    meta : dict
        The notes for the record, ``inject_file``.
    """
    restored = getattr(a, "_restored_injected", None)
    if restored is not None:
        return list(restored), dict(getattr(a, "_restored_inject_meta", None) or {})
    path = getattr(a, "inject_sources", None)
    if not path:
        return [], {}
    return _sources_file(path, "--inject-sources"), {
        "inject_file": os.path.abspath(path) if os.path.exists(path) else str(path)}


def _subtract(red, a, log=print) -> None:
    """Apply ``--subtract-sources`` and ``--subtract-line``, then ``--inject-sources``, to a reducer just built.

    They go in before its worker processes start, and the reducer's ``data_edits`` records them.

    Parameters
    ----------
    red : Reducer
        The reducer.
    a : argparse.Namespace
        The parsed command line.
    log : callable, default print
        Function that takes each line of the log.

    Returns
    -------
    red : Reducer
        Its frames with the sources subtracted, then those added, each partition's reducer on the run's stamp
        normalization, and its ``data_edits`` given each edit's record.
    """
    from .reducer import _taken_text
    # the frames are edited with the run's stamp normalization (RunConfig.ee_aperture): the one typed,
    # else a run's own from its checkpoint (whole pixels for a run made before 2026-11-25), else exact
    ee = getattr(a, "ee_aperture", None) or getattr(a, "_run_ee_aperture", None) or "exact"
    subs = getattr(red, "reducers", None)
    for r in (list(subs.values()) if isinstance(subs, dict) and subs else [red]):
        if callable(getattr(r, "use_ee_aperture", None)):
            r.use_ee_aperture(ee)
    src, meta = _subtract_request(red, a)
    if src:
        n = red.subtract_sources(src)
        red.data_edits = dict(getattr(red, "data_edits", None) or {}, **meta)
        c = [s.contrast for s in src]
        log(f"  subtracted {n} source(s) from every partition's frames, once, at load: rho "
            f"{min(s.rho for s in src):.3f}-{max(s.rho for s in src):.3f}\", contrast {min(c):.3g} to {max(c):.3g}"
            + (" (the run's own list, from its checkpoint)" if getattr(a, "_restored_sources", None) is not None
               else ""))
        took = _taken_text(red)
        if took:
            log(f"    the fraction of their flux that left the frames, on a sample of frames: {took}")
    add, meta = _inject_request(a)
    if add:
        n = red.inject_sources(add)
        red.data_edits = dict(getattr(red, "data_edits", None) or {}, **meta)
        c = [s.contrast for s in add]
        log(f"  added {n} source(s) to every partition's frames, once, at load: rho "
            f"{min(s.rho for s in add):.3f}-{max(s.rho for s in add):.3f}\", contrast {min(c):.3g} to {max(c):.3g}"
            + (" (the run's own list, from its checkpoint)" if getattr(a, "_restored_injected", None) is not None
               else ""))
        took = _taken_text(red, "injected_kept")
        if took:
            log(f"    the fraction of their flux that reached the frames, on a sample of frames: {took}")


def _no_cube_name(a, what: str) -> None:
    """Refuse ``--cube-name`` on a command that reads its cubes another way.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.
    what : str
        The command or instrument, for the message.

    Raises
    ------
    SystemExit
        If ``--cube-name`` is given.
    """
    if getattr(a, "cube_name", None):
        raise SystemExit(f"--cube-name names the cube in each NEAR night's directory; {what} reads its cubes "
                         f"another way")


def _parse_drop_frames(values) -> dict:
    """Parse ``--drop-frames NIGHT:INDEX[,INDEX...]`` values into ``{"n4": [551], ...}``.

    ``n4:551`` and ``4:551`` both name frame 551 of night 4, counted from 0 in the night's cube, and the
    option may repeat.  ``none`` alone is the empty list, which drops nothing.

    Parameters
    ----------
    values : str or sequence of str
        The option's values.

    Returns
    -------
    frames : dict of str to list of int
        The sorted indices of each night, the nights in order.

    Raises
    ------
    SystemExit
        If a value is malformed, an index is negative, or ``none`` comes with frames.
    """
    out = {}
    nones = []
    for v in ([values] if isinstance(values, str) else (values or [])):
        s = str(v).strip()
        if s.lower() == "none":
            nones.append(s)
            continue
        night, sep, rest = s.partition(":")
        lab = night.strip().lower()
        lab = lab[1:] if lab.startswith("n") else lab
        if not sep or not lab.isdigit():
            raise SystemExit(f"--drop-frames {s}: give the night, a colon and the frames' indices, "
                             f"NIGHT:INDEX[,INDEX...], e.g. n4:551")
        try:
            idx = [int(x) for x in rest.split(",") if x.strip()]
        except ValueError:
            raise SystemExit(f"--drop-frames {s}: the frames are given by their indices, whole numbers, "
                             f"e.g. n4:551,552")
        if not idx:
            raise SystemExit(f"--drop-frames {s}: no frame index after the colon")
        if any(i < 0 for i in idx):
            raise SystemExit(f"--drop-frames {s}: the indices count from 0 in the night's cube")
        out.setdefault(f"n{int(lab)}", set()).update(idx)
    if nones and out:
        raise SystemExit("--drop-frames none drops nothing, and cannot go with a list of frames")
    return {k: sorted(out[k]) for k in sorted(out, key=lambda x: int(x[1:]))}


def _drop_frames(a):
    """Return ``--drop-frames`` on this command line, or the run's list restored in its place.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    frames : dict of str to list of int or None
        The frames, as :func:`_parse_drop_frames` gives them, None when the option is not given.
    """
    vals = getattr(a, "drop_frames", None)
    return None if not vals else _parse_drop_frames(vals)


def _drop_argv(d) -> list:
    """Return a ``dropped_frames`` record as ``--drop-frames`` values, ``["n4:551", ...]``.

    Parameters
    ----------
    d : dict
        The record.

    Returns
    -------
    values : list of str
        The values.
    """
    from .runner import _dropped
    return [f"{k}:{','.join(str(i) for i in v)}" for k, v in _dropped(d).items()]


def _no_drop_frames(a, what: str) -> None:
    """Refuse ``--drop-frames`` on a command that does not take it.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.
    what : str
        The command or instrument, for the message.

    Raises
    ------
    SystemExit
        If ``--drop-frames`` gives frames.
    """
    if _drop_frames(a):
        raise SystemExit(f"--drop-frames leaves frames out of a NEAR night at load, and {what} does not take it")


def _forbidden(a):
    """Return ``--forbidden-pa`` as a list of ``(pa_deg, halfwidth_deg)`` tuples.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    bands : list of tuple of 2 floats
        The bands of position angle where no source is injected, empty without the option.
    """
    return [tuple(b) for b in (getattr(a, "forbidden_pa", None) or [])]


def _line_mask(red, a, log=print):
    """Return ``--mask-line PA HALFWIDTH`` as a pixel mask, the strips kept out of the noise apertures.

    Parameters
    ----------
    red : Reducer
        The reducer.
    a : argparse.Namespace
        The parsed command line.
    log : callable, default print
        Function that takes each line of the log.

    Returns
    -------
    mask : ndarray of bool or None
        The mask of the reducer's frame, True to exclude, None without the option.
    """
    lines = [tuple(float(v) for v in b) for b in (getattr(a, "mask_line", None) or [])]
    if not lines:
        return None
    from .metrics import line_mask
    first = _first_partition(red)
    shape = tuple(first.data.cube.shape[-2:])
    m = line_mask(shape, lines, angle_convention=getattr(first, "angle_convention", "pa"))
    log(f"  noise apertures: {int(m.sum())} pixels along "
        + ", ".join(f"PA {pa:g} deg (+-{hw:g} px)" for pa, hw in lines) + " left out (--mask-line)")
    return m


def _constants_for_run(a) -> None:
    """Settle ``--pxscale``, ``--psflib`` and ``--north`` for a NEAR command on a run directory.

    Each is what this command line says, else what the run was made with (``run_setup.json``'s reducer
    ``provenance``), else, for a run made before 2026-11-01, which recorded none of them,
    ``NEAR.legacy_pxscale``, ``ROOT/psflib`` and the constant north.  A new run takes ``NEAR.pxscale``
    and the nights' north files.

    The constants decide where every source is injected and how every S/N is measured, so a resume, an
    extension, a re-reduction and a check reproduce the run only with its own.  A recorded library that
    is not on this machine is refused rather than replaced, and so is a recorded north file that is
    gone or has changed (when the reducer is built).

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line, changed in place.

    Returns
    -------
    a : argparse.Namespace
        Changed in place, its ``pxscale``, ``psflib`` and ``north`` settled.

    Raises
    ------
    SystemExit
        If the run was made with another instrument, or its PSF library is not on this machine.
    """
    import json
    from .instruments.near import NEAR
    if getattr(a, "instrument", "near") not in (None, "near"):
        return
    given = _explicit_dests(getattr(a, "_argv", None))
    run_dir = getattr(a, "run_dir", None)
    setup = os.path.join(run_dir, "run_setup.json") if run_dir else None
    existed = bool(setup and os.path.exists(setup))
    prov = None
    if existed:
        try:
            with open(setup) as f:
                prov = (json.load(f).get("reducer") or {}).get("provenance") or None
        except (OSError, ValueError):
            prov = None
    other = _run_instrument(run_dir) if existed else None
    if other not in (None, "near"):
        raise SystemExit(f"{os.path.basename(os.path.abspath(str(run_dir)))} was made with --instrument {other} "
                         f"(run_setup.json), not NEAR: give --instrument {other} and its data arguments")
    prov = prov if isinstance(prov, dict) and prov.get("instrument") == "NEAR" else None
    if "pxscale" not in given:
        if prov is not None and prov.get("pxscale") is not None:
            a.pxscale = float(prov["pxscale"])
        elif existed:
            a.pxscale = float(NEAR.legacy_pxscale)
            print(f"  --pxscale {a.pxscale:g}: the run predates the recorded scale (run_setup.json)")
        else:
            a.pxscale = None
    if "psflib" not in given:
        lib = (prov or {}).get("psflib")
        path = lib.get("path") if isinstance(lib, dict) else None
        if path and not os.path.isdir(path):
            raise SystemExit(f"the run was made with the PSF library {path}, which is not on this machine: "
                             f"give --psflib")
        a.psflib = path or None
    if "north" not in given:
        rec = (prov or {}).get("north")
        if isinstance(rec, dict) and rec:
            a.north = rec
        elif existed:
            a.north = "constant"
            print(f"  --north constant: the run predates per-frame north (run_setup.json), "
                  f"{NEAR.truenorth:g} deg for every frame")
        else:
            a.north = "files"
    if existed and ("pxscale" in given or "psflib" in given or "north" in given):
        print("  --pxscale / --psflib / --north given: this command may not reproduce the run")


def _idl_constants(a) -> None:
    """Set the constants of the IDL predecessor's ``reduce_near_2.pro`` for a command that mirrors one of its runs.

    Such commands are ``replay``, ``compare`` and a new ``near --from-idl-setup``.  The constants are
    0.0456"/px and a north of 36.5 degrees for every frame, unless typed, since the predecessor
    derotates by one north and has not taken the 2026 plate scale.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line, changed in place.

    Returns
    -------
    a : argparse.Namespace
        Changed in place, its ``pxscale`` and ``north`` the IDL's where not typed.
    """
    from .instruments.near import NEAR
    given = _explicit_dests(getattr(a, "_argv", None))
    if "pxscale" not in given:
        a.pxscale = float(NEAR.legacy_pxscale)
    if "north" not in given:
        a.north = "constant"
    print(f"  the IDL's constants: --pxscale {a.pxscale:g}, --north {a.north if isinstance(a.north, str) else 'as given'}")


def _recorded_despike(run_dir) -> Optional[bool]:
    """Return the despike rule a run was made with, from its ``run_setup.json``.

    Parameters
    ----------
    run_dir : str or None
        The run directory.

    Returns
    -------
    isolated : bool or None
        Whether the run's metric spares a core (``declip_isolated``, recorded only when on), None
        without a readable record of the run's metric.
    """
    import json
    path = os.path.join(str(run_dir), "run_setup.json") if run_dir else None
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            metric = (json.load(f).get("objective") or {}).get("metric")
    except (OSError, ValueError, AttributeError):
        return None
    return bool(metric.get("declip_isolated", False)) if isinstance(metric, dict) else None


def _despike(a) -> bool:
    """Return the despike rule :func:`_despike_for_run` settled, True for a namespace it never saw.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    isolated : bool
        Whether the metric spares a core.
    """
    v = getattr(a, "declip_isolated", None)
    return True if v is None else bool(v)


def _despike_for_run(a) -> None:
    """Settle ``--declip-isolated`` for a command.

    A new run spares a core unless ``--no-declip-isolated`` is typed, the default since a user's note of
    2026-11-28 (FLIP), and ``compare``, ``replay`` and ``--from-idl-setup`` despike as the IDL predecessor
    does unless ``--declip-isolated`` is typed.  A command on a run takes the run's own rule where none is
    typed.  ``resume``, ``extend``, ``reproduce`` and a run command on a check-pointed directory go on with
    the run's search, so they refuse a typed rule that differs.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line, changed in place.

    Returns
    -------
    a : argparse.Namespace
        Changed in place, its ``declip_isolated`` settled.

    Raises
    ------
    SystemExit
        If a command that goes on with a run's search is given another despike rule than the run's.
    """
    typed = getattr(a, "declip_isolated", None)
    func = getattr(a, "func", None)
    run_dir = getattr(a, "run_dir", None)
    rec = _recorded_despike(run_dir)
    if func is cmd_near:
        from .runner import checkpoint_candidates
        if not (run_dir and checkpoint_candidates(run_dir)):
            rec = None                     # a new run, whatever an earlier start left in the directory
    if rec is not None:
        goes_on = func in (cmd_resume, cmd_extend, cmd_reproduce, cmd_near)
        if goes_on and typed is not None and bool(typed) != rec:
            ours = "--declip-isolated" if rec else "--no-declip-isolated"
            raise SystemExit(f"{os.path.basename(os.path.abspath(str(run_dir)))} despikes with {ours} "
                             f"(run_setup.json), and its search goes on with that rule. A new run takes another")
        a.declip_isolated = rec if typed is None else bool(typed)
        return
    idl = func in (cmd_compare, cmd_replay) or bool(getattr(a, "from_idl_setup", None))
    a.declip_isolated = (not idl) if typed is None else bool(typed)


def _data_edits_for_run(a) -> None:
    """Settle the data edits of a command on a run directory that holds a checkpoint.

    They are ``--cube-name``, ``--drop-frames``, ``--subtract-sources`` and ``--inject-sources``.  A
    run's evaluations were made on particular frames, so a later command on it reduces the same ones.
    What the checkpoint recorded (``RunConfig.data_edits``) is used where an option is not typed, the
    sources restored as ``a._restored_sources`` and ``a._restored_injected``.  A typed value that
    differs from the record is refused rather than mixed in.  ``klip-tpe rereduce``, which only reads
    the run, uses :func:`_data_edits_for_rereduce`.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line, changed in place.

    Returns
    -------
    a : argparse.Namespace
        Changed in place, its ``cube_name`` and ``drop_frames`` the run's where not typed, ``_run_ee_aperture`` the
        run's stamp normalization, and ``_restored_sources``, ``_restored_meta``, ``_restored_injected`` and
        ``_restored_inject_meta`` the sources restored.

    Raises
    ------
    SystemExit
        If a typed option differs from the record.
    """
    run_dir = getattr(a, "run_dir", None)
    if not run_dir or not os.path.isdir(str(run_dir)):
        return
    from .runner import checkpoint_candidates, load_checkpoint
    if not checkpoint_candidates(run_dir):
        return
    st, _ = load_checkpoint(run_dir, log=lambda s: None)
    if st is None:
        return
    rec = dict((st.get("config") or {}).get("data_edits") or {})
    # the stamps' normalization the run's frames were edited with (RunConfig.ee_aperture)
    a._run_ee_aperture = str((st.get("config") or {}).get("ee_aperture") or "whole")
    given = _explicit_dests(getattr(a, "_argv", None))
    name = os.path.basename(os.path.abspath(run_dir))
    was_cube = rec.get("cube_name") or None
    if "cube_name" in given:
        if (a.cube_name or None) != was_cube:
            raise SystemExit(f"{name} was made on {was_cube or 'the default cube'}, and this command asks for "
                             f"--cube-name {a.cube_name}.  A resume cannot change the frames its evaluations were "
                             f"made on: leave the option out, or start a new run directory.")
    elif was_cube:
        a.cube_name = was_cube
        print(f"  --cube-name {was_cube}, as {name} was started (its checkpoint)")
    from .runner import _dropped, _dropped_text
    was_drop = _dropped(rec.get("dropped_frames"))
    if "drop_frames" in given:
        now = _parse_drop_frames(a.drop_frames)
        if now != was_drop:
            raise SystemExit(f"{name} was made with {_dropped_text(was_drop)}, and this command asks for "
                             f"{_dropped_text(now)} (--drop-frames {' '.join(a.drop_frames)}).  A resume cannot "
                             f"change the frames its evaluations were made on: leave the option out (the "
                             f"checkpoint's list is used), or start a new run directory.")
    else:
        a.drop_frames = _drop_argv(was_drop) or None
        if a.drop_frames:
            print(f"  --drop-frames {' '.join(a.drop_frames)}, as {name} was started (its checkpoint)")
    was = [[float(v) for v in s] for s in (rec.get("subtracted_sources") or [])]
    typed_src, typed_line = "subtract_sources" in given, "subtract_line" in given
    if typed_src and not typed_line:
        now = [list(s.as_tuple()) for s in _sources_file(a.subtract_sources)]
        if now != was:
            raise SystemExit(f"{name} was made with {len(was)} source(s) subtracted, and --subtract-sources "
                             f"{a.subtract_sources} lists {'others' if now and was else len(now)}.  A resume cannot "
                             f"change the frames its evaluations were made on: leave the option out (the "
                             f"checkpoint's list is used), or start a new run directory.")
    elif not typed_src and not typed_line and was:
        from .metrics import Source
        a._restored_sources = [Source(*s) for s in was]
        a._restored_meta = {k: rec[k] for k in ("subtract_file", "subtract_line") if rec.get(k)}
        print(f"  --subtract-sources: the {len(was)} source(s) {name} was started with (its checkpoint)")
    # a typed --subtract-line is built from the reducer's model, and the Runner compares the
    # result with the record before anything is reduced
    was_add = [[float(v) for v in s] for s in (rec.get("injected_sources") or [])]
    if "inject_sources" in given:
        now = [list(s.as_tuple()) for s in _sources_file(a.inject_sources, "--inject-sources")]
        if now != was_add:
            raise SystemExit(f"{name} was made with {len(was_add)} source(s) added, and --inject-sources "
                             f"{a.inject_sources} lists {'others' if now and was_add else len(now)}.  A resume "
                             f"cannot change the frames its evaluations were made on: leave the option out (the "
                             f"checkpoint's list is used), or start a new run directory.")
    elif was_add:
        from .metrics import Source
        a._restored_injected = [Source(*s) for s in was_add]
        a._restored_inject_meta = {k: rec[k] for k in ("inject_file",) if rec.get(k)}
        print(f"  --inject-sources: the {len(was_add)} source(s) {name} was started with (its checkpoint)")


def _data_edits_for_rereduce(a) -> None:
    """Settle the frames ``klip-tpe rereduce`` reduces a finished run's winners on.

    Each option is what this command line types, else what the run was made on (its checkpoint).  A
    typed ``--subtract-sources`` or ``--subtract-line`` replaces the run's subtraction as a whole, a
    typed ``--inject-sources`` its added sources, and a typed ``--drop-frames`` its dropped frames
    (``none`` for none).  Nothing is refused, since the run is only read.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line, changed in place.

    Returns
    -------
    a : argparse.Namespace
        Changed in place, each option not typed the run's, its sources restored as ``_restored_sources`` and
        ``_restored_injected`` with their records, and ``_run_ee_aperture`` the run's stamp normalization.
    """
    run_dir = getattr(a, "run_dir", None)
    rec = {}
    if run_dir and os.path.isdir(str(run_dir)):
        from .runner import checkpoint_candidates, load_checkpoint
        if checkpoint_candidates(run_dir):
            st, _ = load_checkpoint(run_dir, log=lambda s: None)
            rec = dict(((st or {}).get("config") or {}).get("data_edits") or {})
            if st:
                a._run_ee_aperture = str((st.get("config") or {}).get("ee_aperture") or "whole")
    from .metrics import Source
    given = _explicit_dests(getattr(a, "_argv", None))
    name = os.path.basename(os.path.abspath(str(run_dir or ".")))
    if "cube_name" not in given:
        a.cube_name = rec.get("cube_name") or None
        if a.cube_name:
            print(f"  --cube-name {a.cube_name}, as {name} was made (its checkpoint)")
    if "drop_frames" not in given:
        a.drop_frames = _drop_argv(rec.get("dropped_frames")) or None
        if a.drop_frames:
            print(f"  --drop-frames {' '.join(a.drop_frames)}, as {name} was made (its checkpoint)")
    if not ({"subtract_sources", "subtract_line"} & given):
        a.subtract_sources = a.subtract_line = None
        was = [[float(v) for v in s] for s in (rec.get("subtracted_sources") or [])]
        if was:
            a._restored_sources = [Source(*s) for s in was]
            a._restored_meta = {k: rec[k] for k in ("subtract_file", "subtract_line") if rec.get(k)}
            print(f"  --subtract-sources: the {len(was)} source(s) {name} was made with (its checkpoint)")
    else:
        for k in ("subtract_sources", "subtract_line"):
            if k not in given:
                setattr(a, k, None)
    if "inject_sources" not in given:
        a.inject_sources = None
        was_add = [[float(v) for v in s] for s in (rec.get("injected_sources") or [])]
        if was_add:
            a._restored_injected = [Source(*s) for s in was_add]
            a._restored_inject_meta = {k: rec[k] for k in ("inject_file",) if rec.get(k)}
            print(f"  --inject-sources: the {len(was_add)} source(s) {name} was made with (its checkpoint)")


_KLIP_GRAM_FILE = "klip_gram.json"


def _stitch_blend_for_run(a, r) -> None:
    """Apply ``--stitch-blend`` to a resumed run's configuration, for a command that only reads the run.

    Parameters
    ----------
    a : argparse.Namespace
        The command's arguments.  Without ``stitch_blend`` the run keeps the stitch it made.
    r : Runner
        The resumed run, whose ``cfg.stitch_blend`` changes in memory only.

    Returns
    -------
    r : Runner
        Its ``cfg.stitch_blend`` set to ``--stitch-blend``, in memory only, when given.
    """
    v = getattr(a, "stitch_blend", None)
    if v and str(v) != str(getattr(r.cfg, "stitch_blend", "weighted")):
        print(f"  stitch: --stitch-blend {v}, the run's own is {getattr(r.cfg, 'stitch_blend', 'weighted')}")
        r.cfg.stitch_blend = str(v)


def _nan_rule_args(p) -> None:
    """Add the NaN rules of a user's note of 2026-11-27, and the binning's rule for a short last bin, to a command
    that reads a finished run.

    They are ``--klip-nan-fit``, ``--nw-var``, ``--snr-noise``, ``--snr-min-coverage`` and ``--bin-tail``.
    ``--partition-combine`` comes with the data arguments.  Each defaults to the run's own.

    Parameters
    ----------
    p : argparse.ArgumentParser
        The command's parser (``rereduce``, ``elect``, ``rescore``).
    """
    p.add_argument("--klip-nan-fit", default=None, choices=["masked", "zero"],
                   help="how the command's KLIP fits treat NaN, as near --klip-nan-fit (default: the run's, zero for a "
                        "run made before 2026-11-28)")
    p.add_argument("--nw-var", default=None, choices=["data", "all"],
                   help="over which frames the noise-weighted combination takes each pixel's variance, as near "
                        "--nw-var (default: the run's, all for a run made before 2026-11-28)")
    p.add_argument("--snr-noise", default=None, choices=["on", "off"],
                   help="whether the command's S/N maps take each image's expected noise, as near --snr-noise "
                        "(default: the run's, off for a run made before 2026-11-28)")
    p.add_argument("--snr-min-coverage", type=float, default=None,
                   help="least fraction of the residual frames with data for an S/N map's pixel (default: the run's)")
    p.add_argument("--bin-tail", default=None, choices=["fold", "keep"],
                   help="what the command's binning does with a last bin of fewer than half --bin frames, as near "
                        "--bin-tail (default: the run's, keep for a run made before 2026-12-15)")


def _nan_rules_for_run(a, r) -> None:
    """Apply the NaN rules given to a resumed run's configuration, for a command that only reads the run.

    They are ``--partition-combine``, ``--klip-nan-fit``, ``--nw-var``, ``--snr-noise``, ``--snr-min-coverage``
    and ``--bin-tail``.  Without them the run keeps its own, so a run made before 2026-11-28 reduces as it did.
    With any, the reducer takes the new rules at once (``Runner._install_partition_combine``,
    ``Runner._install_nan_fit``, ``Runner._install_bin_tail``).

    Parameters
    ----------
    a : argparse.Namespace
        The command's arguments.
    r : Runner
        The resumed run, whose ``cfg`` changes in memory only.

    Returns
    -------
    r : Runner
        Its ``rules_given``, the rules given other than the run's own by their ``RunConfig`` field, which the
        final grid's fingerprint takes (:meth:`klip_tpe.final_grid.FinalGrid.fingerprint`, a review of
        2026-12-15).
    """
    changed = False
    given = dict(getattr(r, "rules_given", None) or {})
    for opt, key, conv in (("partition_combine", "partition_combine", str), ("klip_nan_fit", "klip_nan_fit", str),
                           ("nw_var", "nw_var", str), ("snr_noise", "snr_noise", lambda v: str(v) == "on"),
                           ("snr_min_coverage", "snr_min_coverage", float), ("bin_tail", "bin_tail", str)):
        v = getattr(a, opt, None)
        if v is None:
            continue
        new, old = conv(v), getattr(r.cfg, key, None)
        if new != old:
            print(f"  --{opt.replace('_', '-')} {v}, the run's own is {old}")
            setattr(r.cfg, key, new)
            given[key] = new
            changed = True
    if changed:
        r.rules_given = given
        r._install_partition_combine()
        r._install_nan_fit()
        r._install_bin_tail()


def _verify_position_for_run(a, r) -> None:
    """Apply ``--verify-position`` to a resumed run's configuration, for a command that only reads the run.

    Parameters
    ----------
    a : argparse.Namespace
        The command's arguments.  Without ``verify_position`` the run keeps where its verify read,
        ``"peak"`` for a run made before 2026-11-25.
    r : Runner
        The resumed run, whose ``cfg.verify_position`` changes in memory only.

    Returns
    -------
    r : Runner
        Its ``cfg.verify_position`` set to ``--verify-position``, in memory only, when given.
    """
    v = getattr(a, "verify_position", None)
    if v and str(v) != str(getattr(r.cfg, "verify_position", "peak")):
        print(f"  verify: --verify-position {v}, the run's own is {getattr(r.cfg, 'verify_position', 'peak')}")
        r.cfg.verify_position = str(v)


def _klip_gram_for_run(a, record: bool = True) -> None:
    """Settle ``--klip-gram`` for a command on a run directory.

    It is what this command line says, else what the run has been using (``<run>/klip_gram.json``),
    else ``target``.  The two modes give the same KLIP to float64 rounding but not to the bit, so a run
    keeps its mode across resumes, however they are typed.  A command line that changes it writes the
    new mode there with the time, and every later resume reads it back.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line, changed in place.
    record : bool, default True
        Whether a change is written to ``klip_gram.json``.  False keeps it for this command only.

    Returns
    -------
    a : argparse.Namespace
        Changed in place, its ``klip_gram`` settled.
    klip_gram.json : file
        The run's record of the mode, rewritten with the change and its time when this command line
        changes the mode and ``record`` is set.
    """
    import json
    import time
    run_dir = getattr(a, "run_dir", None)
    path = os.path.join(run_dir, _KLIP_GRAM_FILE) if run_dir else None
    rec = None
    if path and os.path.exists(path):
        try:
            with open(path) as f:
                rec = json.load(f)
        except (OSError, ValueError):
            rec = None
    was = str((rec or {}).get("klip_gram", "target"))
    if "klip_gram" not in _explicit_dests(getattr(a, "_argv", None)):
        a.klip_gram = was
        if rec is not None and was != "target":
            print(f"  --klip-gram {was}, as the run has been using since "
                  f"{(rec.get('history') or [{}])[-1].get('since', '?')} ({_KLIP_GRAM_FILE})")
        return
    if path is None or a.klip_gram == was:
        return
    if not record:
        print(f"  --klip-gram {a.klip_gram} for this command only (the run used {was}; not recorded)")
        return
    hist = list((rec or {}).get("history") or [])
    hist.append({"klip_gram": a.klip_gram, "since": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                 "previous": was})
    os.makedirs(run_dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"klip_gram": a.klip_gram, "history": hist}, f, indent=1)
    print(f"  --klip-gram {a.klip_gram} from now on (it was {was}), recorded in "
          f"{os.path.join(os.path.basename(run_dir), _KLIP_GRAM_FILE)} for every later resume")


_CARD_FILE = "card.json"

#: where ``--gpu-share auto`` starts each card's share, in percent.  On NEAR2 (patrick, 2026-11-15,
#: OpenCV rotation, 3 card workers) a fixed 12 never ran slower than 30 and halved the search's
#: time at small bins.  It was a fixed 30 before then.
AUTO_CARD_SHARE = 12.0

#: where ``--gpu-share auto`` starts each card's share of the trials under ``--gpu-place whole``, in
#: percent.  A model of NOMIC's Procyon_4 search at bin 1 put the best share at 85 to 95 %, and the
#: re-balances move it from here.
AUTO_TRIAL_SHARE = 50.0

#: trials between two re-balances of ``--gpu-share auto`` (``--gpu-adapt-every``)
AUTO_CARD_EVERY = 25


def _auto_card_share(place: str = "split") -> float:
    """Return where each card's share of ``--gpu-share auto`` starts.

    Parameters
    ----------
    place : {"split", "whole", "side"}, default "split"
        Where the search's trials go (``--gpu-place``).

    Returns
    -------
    share : float
        :data:`AUTO_TRIAL_SHARE` of the trials under ``"whole"``, and under ``"side"``, where the number only
        turns the card on, and :data:`AUTO_CARD_SHARE` of the injected draws under ``"split"``, where Linux
        shows a card and CuPy is installed (found, not imported, since the parent never loads CUDA), else 0.
    """
    import importlib.util
    from .parallel import card_present
    from .reducer import _gpu_card_factory
    try:
        cupy = importlib.util.find_spec("cupy") is not None
    except (ImportError, ValueError):
        cupy = False
    start = AUTO_TRIAL_SHARE if place in ("whole", "side") else AUTO_CARD_SHARE
    return start if card_present() and cupy and _gpu_card_factory() is not None else 0.0


def _batch_value(v):
    """Parse ``--batch`` as ``auto`` or a whole number from 1.

    Parameters
    ----------
    v : str or int
        The option's value.

    Returns
    -------
    batch : int or str
        The number, or ``"auto"``.

    Raises
    ------
    argparse.ArgumentTypeError
        If the value is neither.
    """
    if str(v).strip().lower() == "auto":
        return "auto"
    try:
        b = int(str(v).strip())
    except ValueError:
        b = 0
    if b < 1:
        raise argparse.ArgumentTypeError(f"{v!r}: a whole number from 1, or auto")
    return b


def _score_threads_value(v):
    """Parse ``--score-threads`` as a whole number from 0.

    Parameters
    ----------
    v : str or int
        The option's value.

    Returns
    -------
    n : int
        The most reduction threads scoring draws at once, 0 for no cap.

    Raises
    ------
    argparse.ArgumentTypeError
        If the value is not a whole number from 0.
    """
    try:
        n = int(str(v).strip())
    except ValueError:
        n = -1
    if n < 0:
        raise argparse.ArgumentTypeError(f"{v!r}: a whole number from 0, 0 for no cap")
    return n


def _batch_config(v) -> Dict[str, Any]:
    """Return the run configuration's trials in flight for ``--batch``.

    Parameters
    ----------
    v : str, int or None
        The option's value, None for a command without it, which keeps one trial at a time.

    Returns
    -------
    fields : dict
        ``batch`` and ``batch_auto`` (:class:`klip_tpe.runner.RunConfig`), ``auto`` starting at
        :data:`klip_tpe.runner.BATCH_AUTO_START`.
    """
    from .runner import BATCH_AUTO_START
    b = 1 if v is None else _batch_value(v)
    return {"batch": BATCH_AUTO_START, "batch_auto": True} if b == "auto" else {"batch": int(b), "batch_auto": False}


def _card_queue_value(v):
    """Parse ``--gpu-queue`` as ``auto`` or a number of trials.

    Parameters
    ----------
    v : str or int
        The option's value, or a value from ``card.json``.

    Returns
    -------
    queue : str or int
        ``"auto"``, or the number, at least 1.

    Raises
    ------
    SystemExit
        If the value is neither ``auto`` nor a whole number from 1.
    """
    if str(v).strip().lower() == "auto":
        return "auto"
    try:
        k = int(str(v).strip())
    except (TypeError, ValueError):
        raise SystemExit(f"--gpu-queue {v!r}: a whole number of trials from 1, or auto") from None
    if k < 1:
        raise SystemExit(f"--gpu-queue {v!r}: a whole number of trials from 1, or auto")
    return k


def _card_share_value(v):
    """Parse ``--gpu-share`` as ``auto``, a percentage, or a percentage per card.

    Parameters
    ----------
    v : str, float, list or None
        The option's value, or a value from ``card.json``.

    Returns
    -------
    share : float or list of float or None
        The percentage, one per card for a list such as ``12,8``, None for ``auto`` or no value.

    Raises
    ------
    SystemExit
        If a value is not a number from 0 to 100 or ``auto``.
    """
    if v is None or str(v).strip().lower() == "auto":
        return None
    items = list(v) if isinstance(v, (list, tuple)) else str(v).split(",") if isinstance(v, str) else [v]
    out = []
    for x in items:
        try:
            f = float(x)
        except (TypeError, ValueError):
            raise SystemExit(f"--gpu-share {v!r}: a percentage from 0 to 100, one per card, or auto")
        if not 0.0 <= f <= 100.0:
            raise SystemExit(f"--gpu-share {v!r}: a percentage from 0 to 100, one per card, or auto")
        out.append(f)
    if not out:
        raise SystemExit(f"--gpu-share {v!r}: a percentage from 0 to 100, one per card, or auto")
    return out[0] if len(out) == 1 and not isinstance(v, (list, tuple)) else out


def _card_count() -> int:
    """Return the number of NVIDIA cards Linux shows, by their ``/dev/nvidiaN`` files.

    Returns
    -------
    n : int
        The number, 0 elsewhere than Linux.
    """
    import glob
    import re
    if not sys.platform.startswith("linux"):
        return 0
    return len([p for p in glob.glob("/dev/nvidia*") if re.fullmatch(r"/dev/nvidia\d+", p)])


def _card_device_value(v):
    """Parse ``--gpu-device`` as one card, a list of cards, or ``all``.

    Parameters
    ----------
    v : str or None
        The option's value.

    Returns
    -------
    device : str or list of str or None
        The card, as ``CUDA_VISIBLE_DEVICES`` takes it, a list for several (``0,1``, or ``all``, every card
        Linux shows, by index), None for no value.

    Raises
    ------
    SystemExit
        If the value names no card, a card twice, or ``all`` on a machine that shows none.
    """
    if v is None:
        return None
    d = str(v).strip()
    if d.lower() == "all":
        n = _card_count()
        if n < 1:
            raise SystemExit("--gpu-device all: this machine shows no NVIDIA card")
        return [str(k) for k in range(n)] if n > 1 else "0"
    parts = [x.strip() for x in d.split(",")]
    if not d or any(not x for x in parts) or len(set(parts)) != len(parts):
        raise SystemExit(f"--gpu-device {v!r}: a card, or cards separated by commas, as CUDA_VISIBLE_DEVICES "
                         f"takes them (indices in CUDA's order, or UUIDs from nvidia-smi -L), or all")
    return parts if len(parts) > 1 else parts[0]


def _card_text(v) -> str:
    """Return a share or a device, one or one per card, as the command line gives it.

    Parameters
    ----------
    v : str, float, list or None
        The value.

    Returns
    -------
    text : str
        The text, such as ``auto``, ``12``, ``12,8`` or ``0,1``.
    """
    if isinstance(v, (list, tuple)):
        return ",".join(_card_text(x) for x in v)
    return f"{v:g}" if isinstance(v, (int, float)) else str(v)


def _card_for_run(a, record: bool = True) -> None:
    """Settle the cards' share, workers, rule, placement, queue and devices for a command that searches a run directory.

    Each of ``--gpu-share``, ``--gpu-adapt-every``, ``--gpu-workers``, ``--gpu-place``, ``--gpu-queue`` and
    ``--gpu-device`` is what this command line says, else what the run has been using (``<run>/card.json``),
    else ``auto``, 25 trials, 1 worker (:data:`klip_tpe.parallel.CARD_WORKERS`, 3 for a record without the
    number), ``side``, ``auto`` trials queued and the card ``CUDA_VISIBLE_DEVICES`` names, if any.  Under
    ``side`` each card has a lane of its own beside the CPU workers', which keeps ``--gpu-queue`` trials queued,
    from :data:`klip_tpe.parallel.CARD_QUEUE` up to :data:`klip_tpe.runner.CARD_QUEUE_MAX` as the card runs dry
    or has trials to spare under ``auto``, and the share only turns it on or off.  Otherwise ``auto`` starts each card
    at :data:`AUTO_TRIAL_SHARE` of the trials (``whole``) or :data:`AUTO_CARD_SHARE` of the injected draws
    (``split``) and re-balances every ``--gpu-adapt-every`` trials, and a number, or one per card, stays as
    set.  The shares, their rule and the placement decide which reductions the cards make, and a card's
    images differ from the CPU's at about 1e-5 of the noise, so a run keeps them, and its cards, across
    resumes, however they are typed.  A command line that changes one writes the new values there with the
    time.  One that turns ``auto`` on in a run at a number gives that number as ``gpu_share_before``, which
    the automatic share goes on from (:meth:`klip_tpe.runner.Runner._card_shares_resumed`).

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line, changed in place: ``gpu_share`` (where each card starts, a number or one
        per card), ``gpu_adapt`` (trials between re-balances, 0 for a fixed share), ``gpu_workers``,
        ``gpu_device`` (one card or a list), ``gpu_rule``, ``gpu_place``, ``gpu_queue``, ``gpu_moved``, whether
        this command line names the cards, and ``gpu_share_before``, the run's number when this command line
        turns ``auto`` on, else None.
    record : bool, default True
        Whether a change is written to ``card.json``.

    Returns
    -------
    a : argparse.Namespace
        Changed in place, its card settings settled as the entry above lists them.
    card.json : file
        The run's record of the cards, rewritten with the change and its time when this command line
        changes one and ``record`` is set.

    Raises
    ------
    SystemExit
        If ``--gpu-share`` is not ``auto`` or percentages, ``--gpu-device`` names no card, or the shares
        given are not one per card.

    Notes
    -----
    The rule is ``"trial"`` for a new record and ``"job"`` for a record written before 2026-11-15, which
    has none, so such a run picks its card's jobs as it did.  A command line that names ``--gpu-share``
    moves the run to ``"trial"``.  A record written before 2026-11-16 holds a number, so its run keeps a
    fixed share.  The placement is ``"side"`` for a new record (``"whole"`` from 2026-11-29 to 2026-12-06) and
    ``"split"`` for a record written before 2026-11-29, which has none.
    """
    import json
    import time
    run_dir = getattr(a, "run_dir", None)
    path = os.path.join(run_dir, _CARD_FILE) if run_dir else None
    rec = None
    if path and os.path.exists(path):
        try:
            with open(path) as f:
                rec = json.load(f)
        except (OSError, ValueError):
            rec = None
    if rec is not None and not isinstance(rec, dict):
        rec = None
    given = _explicit_dests(getattr(a, "_argv", None))
    if "gpu_share" in given:
        raw = _card_share_value(a.gpu_share)
    elif rec is not None:
        raw = _card_share_value(rec.get("gpu_share", 0.0) if rec.get("gpu_share") is not None else 0.0)
    else:
        raw = None
    auto = raw is None
    if "gpu_workers" in given and a.gpu_workers is not None:
        workers = max(int(a.gpu_workers), 1)
    elif rec is not None:
        workers = int(rec.get("gpu_workers", 3) or 3)     # a run keeps its number, 3 before 2026-11-29
    else:
        from .parallel import CARD_WORKERS
        workers = CARD_WORKERS
    if "gpu_adapt_every" in given and getattr(a, "gpu_adapt_every", None) is not None:
        every = max(int(a.gpu_adapt_every), 1)
    else:
        every = int((rec or {}).get("adapt_every") or AUTO_CARD_EVERY)
    env = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").strip() or None
    moved = "gpu_device" in given and getattr(a, "gpu_device", None) is not None
    if moved:
        device = _card_device_value(a.gpu_device)
    elif (rec or {}).get("gpu_device"):
        device = rec["gpu_device"]
        device = [str(x) for x in device] if isinstance(device, list) else str(device)
        if env is not None and not isinstance(device, list) and env != device:
            print(f"  --gpu-device {device}, as the run has been using ({_CARD_FILE}), not CUDA_VISIBLE_DEVICES={env}")
    else:
        device = env
    n_cards = len(device) if isinstance(device, list) else 1
    if "gpu_place" in given and getattr(a, "gpu_place", None):
        place = str(a.gpu_place)
    elif rec is not None:
        place = str(rec["place"]) if rec.get("place") in ("whole", "side") else "split"
    else:
        place = "side"
    if "gpu_queue" in given and getattr(a, "gpu_queue", None) is not None:
        queue = _card_queue_value(a.gpu_queue)
    elif (rec or {}).get("queue") is not None:
        queue = _card_queue_value(rec["queue"])       # a run keeps its own, a number before 2026-12-08
    else:
        queue = "auto"
    if auto:
        share = _auto_card_share(place)
    else:
        share = raw
        if isinstance(share, list) and len(share) != n_cards:
            raise SystemExit(f"--gpu-share {_card_text(share)}: {len(share)} shares for {n_cards} card(s) "
                             f"(--gpu-device {_card_text(device)})")
    was = None
    if rec is not None:
        rs = rec.get("gpu_share", 0.0)
        was = {"gpu_share": "auto" if str(rs).strip().lower() == "auto" else _card_share_value(rs or 0.0),
               "gpu_workers": int(rec.get("gpu_workers", 3) or 3), "gpu_device": rec.get("gpu_device"),
               "rule": str(rec.get("rule", "job")), "adapt_every": rec.get("adapt_every"),
               "place": str(rec["place"]) if rec.get("place") in ("whole", "side") else "split",
               "queue": rec.get("queue")}
    rule = "trial" if was is None or "gpu_share" in given else was["rule"]
    a.gpu_share, a.gpu_adapt, a.gpu_workers, a.gpu_device, a.gpu_rule, a.gpu_place, a.gpu_moved = (
        share, every if auto else 0, workers, device, rule, place, moved)
    a.gpu_queue = queue
    # a run at a number whose command line turns auto on goes on from that number, which a checkpoint saved
    # before 2026-12-06 does not hold: it kept the share of the run's last re-balance (a user's note of 2026-12-05)
    before = was["gpu_share"] if auto and was is not None and "gpu_share" in given else "auto"
    a.gpu_share_before = (None if before == "auto" or (max(before) if isinstance(before, list) else float(before)) <= 0
                          else before)
    now = {"gpu_share": "auto" if auto else share, "gpu_workers": workers, "gpu_device": device, "rule": rule,
           "adapt_every": every if auto else None, "place": place, "queue": queue if place == "side" else None}

    def opts(d):
        side = d.get("place") == "side"
        return (f"--gpu-share {_card_text(d['gpu_share'])}"
                + (f" --gpu-adapt-every {d['adapt_every']}"
                   if d.get("gpu_share") == "auto" and d.get("adapt_every") and not side else "")
                + f" --gpu-workers {d['gpu_workers']}"
                + f" --gpu-place {d.get('place') or 'split'}"
                + (f" --gpu-queue {d.get('queue') or 'auto'}" if side else "")
                + (f" --gpu-device {_card_text(d['gpu_device'])}" if d.get("gpu_device") else ""))
    job = ", each job picked by its own slot as before 2026-11-15" if rule == "job" and place == "split" else ""
    on = share if not isinstance(share, list) else max(share)
    keys = ("gpu_share", "gpu_workers", "rule", "adapt_every", "place", "queue")
    if was is not None and all(now[k] == was[k] for k in keys) and (device is None or device == was["gpu_device"]):
        if on > 0:
            print(f"  {opts(now)}, as the run has been using ({_CARD_FILE}){job}")
        return
    if path is None or not record or (was is None and on <= 0 and "gpu_share" not in given):
        return
    hist = list((rec or {}).get("history") or [])
    hist.append(dict({k: v for k, v in now.items() if v is not None}, since=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                     previous=was))
    out = {k: v for k, v in now.items() if v is not None}
    for k in ("gpu_name",):                  # what the cards said they are, kept by _card_came_up
        if (rec or {}).get(k):
            out[k] = rec[k]
    out["history"] = hist
    os.makedirs(run_dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    if on > 0 or was is not None:
        switch = ", each trial sending the card its share (it was job by job)" \
            if was is not None and was["rule"] != rule and place == "split" else job
        env_note = ", the card from CUDA_VISIBLE_DEVICES" \
            if device is not None and device == env and not moved and not (was or {}).get("gpu_device") else ""
        print(f"  {opts(now)}" + (f" from now on (it was {opts(was)})" if was is not None else "") + switch + env_note
              + f", recorded in {os.path.join(os.path.basename(run_dir), _CARD_FILE)} for every later resume")


def _card_came_up(path: str, moved: bool, info: dict, n_cards: int = 1):
    """Record a card's name in ``card.json`` as it comes up, and say when it is not the run's.

    The pool calls it once a card, from its result thread, with what the card's first worker reported at
    ``warm()`` and its ``card_index`` (``klip_tpe.parallel.CardSpec.on_ready``).

    Parameters
    ----------
    path : str
        The run's ``card.json``.
    moved : bool
        Whether this command line names the cards (``--gpu-device``), when another name than the record's
        is the one asked for.
    info : dict
        The card's report, ``name`` and ``card_index`` among it.
    n_cards : int, default 1
        Number of the run's cards.

    Returns
    -------
    line : str or None
        A line for the log when the card is not the one the run has been using, or the record changed.
    path : file
        ``card.json``, rewritten with the card's name when it had none for the card, or another and ``moved`` is
        set, with the change in its history.

    Notes
    -----
    It writes ``gpu_name`` into ``card.json`` the first time, a list with a name per card for several, and
    replaces a name when ``moved``.  Two cards of the same model have the same name, which the check cannot
    tell apart.
    """
    import json
    import time
    name = str((info or {}).get("name") or "").strip()
    k = int((info or {}).get("card_index") or 0)
    if not name or name == "numpy":
        return None
    try:
        with open(path) as f:
            rec = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(rec, dict):
        return None
    names = rec.get("gpu_name")
    if n_cards > 1:
        names = list(names) if isinstance(names, list) else [names] if names else []
        names = (names + [None] * n_cards)[:n_cards]
        old = names[k] if k < n_cards else None
    else:
        old = names if isinstance(names, str) else None
    who = "this" if n_cards == 1 else f"card {k}"
    if old == name:
        return None
    if old and not moved:
        return (f"  card{'' if n_cards == 1 else ' ' + str(k)}: {who} is {name}, but the run has been reducing on "
                f"{old} ({_CARD_FILE}).  --gpu-device picks the card, or names this one for the rest of the run")
    if n_cards > 1:
        names[k] = name
        rec["gpu_name"] = names
    else:
        rec["gpu_name"] = name
    if old:
        hist = list(rec.get("history") or [])
        hist.append({"gpu_name": rec["gpu_name"], "since": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                     "previous": {"gpu_name": old, "card": k}})
        rec["history"] = hist
    try:
        with open(path, "w") as f:
            json.dump(rec, f, indent=1)
    except OSError:
        return None
    return (f"  card{'' if n_cards == 1 else ' ' + str(k)}: now on {name} (it was {old}), recorded in {_CARD_FILE}"
            if old else None)


def _set_card(red, a) -> None:
    """Set the cards' shares, workers, rule, placement, devices and re-balance on a reducer, before its pool starts.

    A command that did not settle them for a run (:func:`_card_for_run`) gets no card.  With a run
    directory, the pool records each card's name in ``card.json`` as it comes up (:func:`_card_came_up`).

    Parameters
    ----------
    red : Reducer
        The reducer.
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    red : Reducer
        Its ``card_share``, ``card_workers``, ``card_rule``, ``card_place``, ``card_queue``, ``card_queue_auto``,
        ``card_adapt_every``, ``card_device``, ``card_shares_fixed_before`` and ``card_on_ready`` set, when it
        takes cards.
    """
    if not hasattr(red, "card_share"):
        return
    from .parallel import CARD_QUEUE
    share = getattr(a, "gpu_share", None)
    if isinstance(share, (list, tuple)):
        red.card_share = [float(v) for v in share]
    else:
        red.card_share = float(share) if isinstance(share, (int, float)) else 0.0
    settled = isinstance(share, (int, float, list, tuple))
    red.card_workers = max(int(getattr(a, "gpu_workers", None) or 1), 1)
    red.card_rule = str(getattr(a, "gpu_rule", None) or "trial")
    red.card_place = getattr(a, "gpu_place", None) if settled else None
    q = getattr(a, "gpu_queue", None)
    red.card_queue_auto = str(q).strip().lower() == "auto"
    red.card_queue = CARD_QUEUE if q is None or red.card_queue_auto else max(int(q), 1)
    red.card_adapt_every = int(getattr(a, "gpu_adapt", 0) or 0) if settled else 0
    dev = getattr(a, "gpu_device", None)
    red.card_device = None if dev is None or not settled else ([str(v) for v in dev] if isinstance(dev, (list, tuple))
                                                             else str(dev))
    before = getattr(a, "gpu_share_before", None) if settled else None
    n_cards = len(dev) if isinstance(dev, (list, tuple)) else 1
    red.card_shares_fixed_before = (None if not before else [float(v) for v in before]
                                    if isinstance(before, (list, tuple)) else [float(before)] * n_cards)
    run_dir = getattr(a, "run_dir", None)
    on = max(red.card_share) if isinstance(red.card_share, list) else red.card_share
    if on > 0 and run_dir and os.path.exists(os.path.join(run_dir, _CARD_FILE)):
        import functools
        red.card_on_ready = functools.partial(_card_came_up, os.path.join(run_dir, _CARD_FILE),
                                              bool(getattr(a, "gpu_moved", False)),
                                              n_cards=len(dev) if isinstance(dev, (list, tuple)) else 1)
    else:
        red.card_on_ready = None


def _generic_objects(a, log=print):
    """Build the reducer, objective, sampler and guard of plain registered cubes (``--cube``).

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.
    log : callable, default print
        Function that takes each line of the log.

    Returns
    -------
    reducer : Reducer
        The reducer.
    objective : Objective
        The objective.
    sampler : Sampler
        The source sampler.
    guard : callable or None
        The guard on the reference frames, None with ``--fast``.
    throughput : None
        No transmission, which this instrument does not give.
    a : argparse.Namespace
        Its ``workers`` resolved to a number (:func:`klip_tpe.parallel.resolve_workers`).

    Raises
    ------
    SystemExit
        If ``--cube``, ``--angles``, ``--pxscale`` or ``--lam`` is missing, a per-cube option gives
        another number of values than cubes, or ``--star-flux halo`` is given.
    """
    import os as _os
    from .instruments import generic
    if not a.cube or not a.angles or a.pxscale is None or a.lam is None:
        raise SystemExit("--instrument generic needs --cube, --angles, --pxscale and --lam")
    n = len(a.cube)
    def per(lst, what):
        if lst is None:
            return [None] * n
        if len(lst) == 1:
            return list(lst) * n
        if len(lst) != n:
            raise SystemExit(f"--{what}: give one value or one per --cube ({n})")
        return list(lst)
    angs, psfs, refs = per(a.angles, "angles"), per(a.psf, "psf"), per(a.ref_cube, "ref-cube")
    names = per(a.names, "names") if a.names else [_os.path.splitext(_os.path.basename(c))[0].replace(".fits", "") for c in a.cube]
    sflux = per(a.star_flux, "star-flux")
    a.workers = _resolve_workers(a, log)
    datasets, star_flux = {}, {}
    for c, ang, psf, ref, nm, sf in zip(a.cube, angs, psfs, refs, names, sflux):
        ds = generic.load_cube(c, ang, psf=psf, ref_cube=ref, name=nm, crop_half=a.crop_half,
                               center=tuple(a.center) if a.center else None, angle_sign=a.angle_sign,
                               tags=None if a.no_tags else "auto", wv_index=a.wv_index)
        datasets[nm] = ds
        if sf is not None:
            if str(sf).lower() == "halo":
                raise SystemExit(
                    "--star-flux halo has been removed.  Fitting an off-axis template to the "
                    "science halo was never valid on coronagraphic or occulted data, and on the "
                    "beta Pic AGPM sequence it returned fluxes 5-8x apart on two runs of the same "
                    "method.  Give a measured number, or leave --star-flux off and read the "
                    "contrast axis as template units.")
            star_flux[nm] = float(sf)
        log(f"  {nm}: {ds.cube.shape} frames, angles {ds.angles.min():.1f}..{ds.angles.max():.1f} deg"
            + (f", star flux {star_flux[nm]:.4g}" if nm in star_flux else ""))
    red = generic.make_reducer(datasets, pxscale=a.pxscale, lam_m=a.lam, diam_m=a.diam, fwhm_px=a.fwhm_px,
                               truenorth=a.truenorth, star_flux=star_flux or None, weighting=a.weighting,
                               max_workers=a.workers, pool=a.pool, fast=a.fast, n_min_ref=a.n_min_ref,
                               backend=getattr(a, "backend", "klip"), log=log)
    _no_cube_name(a, "--instrument generic")
    _no_drop_frames(a, "--instrument generic")
    _set_inject_interp(red, a)
    _subtract(red, a, log)
    _set_threads_per_job(red, a)
    _set_card(red, a)
    _set_klip_gram(red, a, log)
    pm = _line_mask(red, a, log)
    objective, sampler = generic.default_config(red, clean_subtract=not a.no_clean_subtract,
                                                known=[tuple(k) for k in (a.known or [])],
                                                metric=getattr(a, "metric", "mawet"), forbidden_pa=_forbidden(a),
                                                declip_isolated=_despike(a),
                                                **({} if pm is None else {"pixel_mask": pm}))
    guard = generic.make_guard(red, n_min_ref=a.n_min_ref, ref_frac=a.ref_frac,
                               bin_min=getattr(a, "bin_min", 1) or 1) if not a.fast else None
    return red, objective, sampler, guard, None


def _groups_spec(v):
    """Parse ``--groups``, which is none, auto, a list of JD split times or ``@file`` with one label per frame.

    Parameters
    ----------
    v : str, sequence of str or None
        The option's value.

    Returns
    -------
    groups : str, list of float, ndarray of int or None
        The keyword, the split times, the labels read from the file, or None without the option.
    """
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        if len(v) == 1:
            v = v[0]
        else:
            return [float(x) for x in v]
    v = str(v)
    if v.startswith("@"):
        import numpy as _np
        return _np.loadtxt(v[1:], dtype=int).ravel()
    try:
        return [float(v)] if v.lower() not in ("auto", "none", "off") else v
    except ValueError:
        return v


def _nomic_objects(a, log=print):
    """Build the reducer, objective, sampler and guard of pyNOMIC working directories.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.
    log : callable, default print
        Function that takes each line of the log.

    Returns
    -------
    reducer : Reducer
        The reducer.
    objective : Objective
        The objective.
    sampler : Sampler
        The source sampler.
    guard : callable or None
        The guard on the reference frames, None with ``--fast``.
    throughput : None
        No transmission, which this instrument does not give.
    a : argparse.Namespace
        Its ``workers`` resolved to a number (:func:`klip_tpe.parallel.resolve_workers`).
    """
    from .instruments import nomic
    objs = a.obj if isinstance(a.obj, (list, tuple)) else [a.obj]
    roots = a.root if isinstance(a.root, (list, tuple)) else [a.root]
    if len(roots) == 1 and len(objs) > 1:
        roots = roots * len(objs)
    a.workers = _resolve_workers(a, log)
    datasets = {}
    for root, obj in zip(roots, objs):
        datasets.update(nomic.load_pynomic(root, obj, frames=a.frames, binned=a.binned, crop_half=75 if a.crop_half is None else a.crop_half,
                                           parang_sign=a.parang_sign, pre_bin=a.pre_bin, log=log,
                                           max_frames=getattr(a, "max_frames", None),
                                           groups=_groups_spec(getattr(a, "groups", None)),
                                           group_min_frames=getattr(a, "group_min_frames", 20),
                                           group_smooth=getattr(a, "group_smooth", 100.0),
                                           name=obj if len(objs) > 1 else (a.name or obj)))
    red = nomic.make_reducer(datasets, weighting=a.weighting, max_workers=a.workers, pool=a.pool, fast=a.fast,
                             n_min_ref=a.n_min_ref, truenorth=a.truenorth, log=log,
                             fwhm_px=a.fwhm_px, diam_m=a.diam, psf=(a.psf[0] if a.psf else "airy"), r_ee_px=a.r_ee,
                             backend=getattr(a, "backend", "klip"))
    _no_cube_name(a, "--instrument nomic")
    _no_drop_frames(a, "--instrument nomic")
    _set_inject_interp(red, a)
    _subtract(red, a, log)
    _set_threads_per_job(red, a)
    _set_card(red, a)
    _set_klip_gram(red, a, log)
    objective, sampler = nomic.default_config(red, clean_subtract=not a.no_clean_subtract,
                                              metric=getattr(a, "metric", "mawet"),
                                              known=[tuple(k) for k in (a.known or [])],
                                              declip_isolated=_despike(a))
    guard = nomic.make_guard(red, n_min_ref=a.n_min_ref, ref_frac=a.ref_frac) if not a.fast else None
    return red, objective, sampler, guard, None


def _ales_objects(a, log=print):
    """Build the reducer, objective, sampler and guard of ALES integral-field cubes, wavelength groups as partitions.

    The cubes are a reduction's products under ``--root``, or a public data set in the release layout
    (``--ales-dataset``), one partition per night and group (:mod:`klip_tpe.instruments.ales`).

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.
    log : callable, default print
        Function that takes each line of the log.

    Returns
    -------
    reducer : Reducer
        The reducer.
    objective : Objective
        The objective.
    sampler : Sampler
        The source sampler.
    guard : callable or None
        The guard on the reference frames, None with ``--fast``.
    throughput : None
        No transmission, which this instrument does not give.
    a : argparse.Namespace
        Its ``workers`` resolved to a number (:func:`klip_tpe.parallel.resolve_workers`).

    Raises
    ------
    SystemExit
        If neither ``--root`` nor ``--ales-dataset`` is given, ``--ales-reflib`` lacks ``--ales-ref``,
        ``--ales-ref`` comes with a data set, or the data set is unknown or not in the release layout.
    """
    from .instruments import ales
    dataset = getattr(a, "ales_dataset", None)
    if not a.root and not dataset:
        raise SystemExit("--instrument ales needs --root, the reduction's products directory, or --ales-dataset NAME")
    a.workers = _resolve_workers(a, log)
    reflib = bool(getattr(a, "ales_reflib", False))
    if reflib and not a.ales_ref:
        raise SystemExit("--ales-reflib needs the reference star: --ales-ref NAME")
    if dataset:
        from . import datasets as _datasets
        if a.ales_ref:
            raise SystemExit(f"--ales-ref: the data set {dataset} carries no reference star")
        try:
            files = _datasets.fetch(dataset)
        except KeyError as exc:
            raise SystemExit(f"--ales-dataset: {exc.args[0]}")
        if not ales.release_nights(files):
            raise SystemExit(f"--ales-dataset {dataset} is not an ALES data set in the release layout")
        datasets, lam_m, fwhm_px, table = ales.load_release(
            files, nights=getattr(a, "ales_nights", None), only=a.ales_only, pxscale=a.pxscale, diam_m=a.diam,
            angle_offset=a.ales_angle_offset, angle_sign=a.angle_sign, tags=None if a.no_tags else "auto",
            tag_r_in=a.ales_tag_r_in, log=log)
        px = float(next(iter(datasets.values())).meta["provenance"]["pxscale"])
    else:
        root = a.root[0] if isinstance(a.root, (list, tuple)) else a.root
        c0, c1 = (int(a.ales_channels[0]), int(a.ales_channels[1])) if a.ales_channels else (ales.ALES.c0, ales.ALES.c1)
        px = a.pxscale if a.pxscale is not None else ales.ALES.pxscale
        datasets, lam_m, fwhm_px, table = ales.load_ales(
            root, a.ales_target, ref=a.ales_ref, c0=c0, c1=c1, ngrp=a.ales_groups, only=a.ales_only,
            pxscale=px, diam_m=a.diam, angle_offset=a.ales_angle_offset, angle_sign=a.angle_sign,
            tags=None if a.no_tags else "auto", tag_r_in=a.ales_tag_r_in, cache=a.ales_cache,
            ref_bin=int(getattr(a, "ales_ref_bin", 5) or 1), log=log)
    if a.fwhm_px:
        fwhm_px = {k: float(a.fwhm_px) for k in fwhm_px}
    red = ales.make_reducer(datasets, lam_m, fwhm_px, pxscale=px, diam_m=a.diam,
                            ee_radius_px=a.r_ee if a.r_ee else 3.0, representative=a.ales_representative,
                            weighting=a.weighting, max_workers=a.workers, pool=a.pool, fast=a.fast,
                            n_min_ref=a.n_min_ref, backend=getattr(a, "backend", "klip"), table=table,
                            reflib=reflib, reflib_science=getattr(a, "ales_reflib_science", "all") or "all",
                            sdi=bool(getattr(a, "ales_sdi", False)), sdi_cap=int(getattr(a, "ales_sdi_cap", 100) or 100),
                            sdi_lenders=getattr(a, "ales_sdi_lenders", "all") or "all", log=log)
    _no_cube_name(a, "--instrument ales")
    _no_drop_frames(a, "--instrument ales")
    _set_inject_interp(red, a)
    _subtract(red, a, log)
    _set_threads_per_job(red, a)
    _set_card(red, a)
    _set_klip_gram(red, a, log)
    pm = _line_mask(red, a, log)
    objective, sampler = ales.default_config(red, clean_subtract=not a.no_clean_subtract,
                                             known=[tuple(k) for k in (a.known or [])],
                                             forbidden_pa=_forbidden(a),
                                             metric=getattr(a, "metric", "mawet"),
                                             declip_isolated=_despike(a),
                                             **({} if pm is None else {"pixel_mask": pm}))
    guard = None
    if not a.fast:
        guard = ales.make_guard(red, max_excluded=None if a.ales_max_excluded < 0 else a.ales_max_excluded,
                                prefer_m=a.ales_prefer_um * 1e-6, n_min_ref=a.n_min_ref, ref_frac=a.ref_frac,
                                frame_selection=not getattr(a, "no_framesel", False),   # resume has no --no-framesel
                                bin_min=getattr(a, "bin_min", 1) or 1)
    return red, objective, sampler, guard, None


def _add_near_args(p):
    """Add the options that build a command's reducer, from its instrument and data, to its parser.

    Parameters
    ----------
    p : argparse.ArgumentParser
        The command's parser.
    """
    p.add_argument("--instrument", default="near", choices=["near", "nomic", "generic", "ales"],
                   help="near: NEAR campaign tree under --root; nomic: pyNOMIC working directory under --root; "
                        "generic: any registered cube (--cube/--angles/--psf ...); "
                        "ales: an LBTI/ALES reduction's products under --root, wavelength groups as partitions")
    p.add_argument("--root", nargs="+", default=None,
                   help="NEAR: data root. nomic: pyNOMIC working directory (one per --obj, or one for all). "
                        "generic: optional base directory for the run directory. "
                        "ales: the reduction's products directory, read only (the run goes to --run-dir), or --ales-dataset")
    gg = p.add_argument_group("generic cubes (--instrument generic / klip-tpe generic)")
    gg.add_argument("--cube", nargs="+", default=None, help="registered cube(s), (n, ny, nx) FITS; one per partition")
    gg.add_argument("--angles", nargs="+", default=None, help="derotation angles FITS (one per cube; CCW to North-up)")
    gg.add_argument("--psf", nargs="+", default=None,
                    help="generic: off-axis PSF template FITS (one, or one per cube); nomic: airy (default) | frame | gaussian")
    gg.add_argument("--ref-cube", nargs="+", default=None, help="PSF-reference cube(s) for RDI/ARDI (one per cube)")
    gg.add_argument("--names", nargs="+", default=None, help="partition names (default: cube file stems)")
    gg.add_argument("--star-flux", nargs="+", default=None,
                    help="star flux per cube, in the science frames' own units and in the "
                         "template's normalization aperture; omit it and the contrast axis is "
                         "in template units")
    gg.add_argument("--pxscale", type=float, default=None,
                    help="arcsec / px. generic: the cubes' scale. near: the plate scale the pixel constants follow "
                         "(lambda/D, the FWHM). A new run takes 0.0445, the scale of the 2026 astrometry. A run keeps "
                         "the scale it was made with (run_setup.json), and one made before 2026-11-01, which did not "
                         "record it, 0.0456")
    gg.add_argument("--lam", type=float, default=None, help="wavelength (m)")
    gg.add_argument("--diam", type=float, default=8.4, help="aperture diameter (m) for lambda/D")
    gg.add_argument("--angle-sign", type=float, default=1.0, help="-1 flips the derotation-angle sign")
    gg.add_argument("--crop-half", type=int, default=None,
                    help="crop to 2h+1 px around --center (generic default: full frame; nomic default: 75)")
    gg.add_argument("--center", type=float, nargs=2, default=None, help="star pixel (x y); default: array center")
    gg.add_argument("--wv-index", type=int, default=None, help="channel of a 4-d IFS cube")
    gg.add_argument("--no-tags", action="store_true", help="no data-derived frame-quality tags (no frame selection)")
    gg.add_argument("--forbidden-pa", type=float, nargs=2, action="append", metavar=("PA", "HALFWIDTH"),
                    help="near / generic / ales: no injection within HALFWIDTH deg of position angle PA "
                         "(a known companion's azimuth, a disk, a line through the star); may repeat")
    gg.add_argument("--mask-line", type=float, nargs=2, action="append", metavar=("PA", "HALFWIDTH"),
                    help="near / generic / ales: leave the pixels within HALFWIDTH px of the line through the "
                         "star at position angle PA (both sides) out of the noise apertures; may repeat. Pair "
                         "it with --forbidden-pa on the same PA and PA+180, so injections stay off it too")
    ga = p.add_argument_group("LBTI/ALES (--instrument ales)")
    ga.add_argument("--ales-dataset", default=None, metavar="NAME",
                    help="a public ALES data set in the release layout, downloaded once into $KLIP_TPE_DATA "
                         "(klip_tpe.datasets: lbti_ales_mwc758), one partition per night and wavelength group, "
                         "in place of --root")
    ga.add_argument("--ales-nights", nargs="+", default=None, metavar="NIGHT",
                    help="with --ales-dataset: the nights to load, as dates (20191114) or labels (n1), all by default")
    ga.add_argument("--ales-target", default="TARGET", metavar="NAME",
                    help="prefix of the product files under --root (NAME_cube_cen_clean.fits ...; default TARGET)")
    ga.add_argument("--ales-ref", default=None, metavar="NAME",
                    help="reference star whose products sit beside the target's (e.g. REF): its group means "
                         "become each group's RDI library (default: none, RDI off)")
    ga.add_argument("--ales-reflib", action="store_true",
                    help="search the reference star as a library: nkeep_psfref, the reference means most "
                         "correlated with each target frame, searched from 0 (plain ADI, to the bit) to the "
                         "whole pool, on top of the ADI references (needs --ales-ref)")
    ga.add_argument("--ales-ref-bin", type=int, default=5, metavar="N",
                    help="the reference star's frames in consecutive means of N before anything else "
                         "(default 5; 1 = every frame)")
    ga.add_argument("--ales-reflib-science", default="all", choices=["all", "searched"],
                    help="the science pool of the searched library: every frame the ADI rule admits "
                         "(default) or a searched count too, nkeep_altroll, whose 0 is pure RDI")
    ga.add_argument("--ales-sdi", action="store_true",
                    help="ADI, SDI and RDI in one KLIP step: the other groups' frames, rescaled to each group's "
                         "wavelength, join its library as a pool; nkeep_sdi (the rows most correlated with each target "
                         "frame among those the displacement rule admits) is searched from 0 (no SDI) to --ales-sdi-cap. "
                         "A reference star given (--ales-ref) is the library's third pool, searched. nkeep_sdi = "
                         "nkeep_psfref = 0 is plain ADI, to the bit")
    ga.add_argument("--ales-sdi-cap", type=int, default=100, metavar="N",
                    help="most-correlated SDI rows a target frame may take, the top of nkeep_sdi (default 100; the "
                         "per-target cost grows with the square of the basis)")
    ga.add_argument("--ales-sdi-lenders", default="all", choices=["all", "selected"],
                    help="which groups lend SDI rows: every group, excluded ones too (default), or only the groups "
                         "the configuration includes")
    ga.add_argument("--ales-groups", type=int, default=20, metavar="N",
                    help="wavelength groups over the usable channels, equally spaced in ln(lambda) (default 20; "
                         "15 = one R = 40 resolution element each)")
    ga.add_argument("--ales-channels", type=int, nargs=2, default=None, metavar=("C0", "C1"),
                    help="first and last usable channel, inclusive (default 6 88)")
    ga.add_argument("--ales-only", nargs="+", default=None, metavar="gNN",
                    help="load these groups only (checks and short runs)")
    ga.add_argument("--ales-max-excluded", type=int, default=10, metavar="N",
                    help="the group flags may switch off at most N groups; a proposal past that has groups "
                         "switched back on, nearest --ales-prefer-um first (default 10; -1 = no bound)")
    ga.add_argument("--ales-prefer-um", type=float, default=3.7, metavar="UM",
                    help="wavelength the group bound restores groups towards (default 3.7)")
    ga.add_argument("--ales-representative", default=None, metavar="gNN",
                    help="the group whose FWHM and matched filter stand for the combined image "
                         "(default: the group at the mean wavelength)")
    ga.add_argument("--ales-angle-offset", type=float, default=180.0, metavar="DEG",
                    help="added to LBT_PARA once: the derotation is CCW by LBT_PARA + this (default 180)")
    ga.add_argument("--ales-tag-r-in", type=float, default=2.0, metavar="PX",
                    help="inner radius of the frame-quality tags' annulus (default 2 spaxels: the star's "
                         "core and halo; 6, the generic default, is background-dominated here)")
    ga.add_argument("--ales-cache", default=None, metavar="DIR",
                    help="directory for the group cubes as .npy, written once and read back after "
                         "(a group mean reads the whole cube, which may sit on a slow volume)")
    ga.add_argument("--ales-selection", default="binary", choices=["binary", "two_slot"],
                    help="group flags: one 0/1 dimension per group (default) or --max-drop drop slots")
    p.add_argument("--nights", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    p.add_argument("--backend", default="klip", choices=["klip", "pyklip", "vip"],
                   help="PSF-subtraction engine: built-in annular KLIP (default), pyKLIP or VIP (must be installed)")
    p.add_argument("--rotate", default=None, choices=["auto", "scipy", "opencv"],
                   help="the library a new run rotates its frames with: auto (default, or KLIP_TPE_ROTATE): OpenCV 5 "
                        "when installed, about 5x faster, else scipy.  A resumed run keeps the one it recorded")
    g = p.add_argument_group("pyNOMIC (--instrument nomic)")
    g.add_argument("--obj", nargs="+", default=None, help="pyNOMIC object name(s) (the <obj>_NOMIC_*.npz prefix)")
    g.add_argument("--frames", default="masked", help="frame directory under the working dir (masked | aligned)")
    g.add_argument("--binned", action="store_true", help="use pyNOMIC's <obj>_NOMIC_binned_evaluated.npz frames")
    g.add_argument("--pre-bin", type=int, default=1, help="mean-bin every N frames at load time (memory)")
    g.add_argument("--parang-sign", type=float, default=1.0, help="-1 flips the parallactic-angle sign")
    g.add_argument("--truenorth", type=float, default=0.0)
    g.add_argument("--fwhm-px", type=float, default=None, help="override the FWHM (default: Airy fit / 1.028 l/D)")
    g.add_argument("--name", default=None, help="partition-name prefix (default: --obj)")
    g.add_argument("--r-ee", type=float, default=None, help="core radius (px) for the frame PSF normalization (1.5 l/D)")
    g.add_argument("--groups", nargs="+", default=None,
                   help="image groups as partitions: 'auto' (pyNOMIC's star-position split), JD split times, "
                        "or @file with one integer label per frame; default: no grouping (partitions = chop states)")
    g.add_argument("--group-min-frames", type=int, default=20, help="groups with fewer frames are left out")
    g.add_argument("--group-smooth", type=float, default=100.0, help="smoothing kernel (frames) of the auto split")
    p.add_argument("--max-frames", type=int, default=None, help="use only the first N frames per night (tests)")
    p.add_argument("--workers", default="auto",
                   help="worker budget, the threads the jobs running together may use: 'auto' (default) = one per "
                        "physical core, less --threads-per-job for each card's lane under --gpu-place side, "
                        "'all' = every logical CPU (hardware threads included; 'auto' before 2026-10-27), an "
                        "integer pins it, -k = one per physical core less k")
    p.add_argument("--pool", default="auto", choices=["auto", "processes", "threads"],
                   help="how the budget is spent: forked worker processes (default; the IDL bridges) or threads")
    p.add_argument("--threads-per-job", type=int, default=2,
                   help="threads per partition job on average (default 2, 4 before 2026-10-27). The pool gets "
                        "workers / threads-per-job processes, never fewer than min(workers, 2 x partitions). A job "
                        "expected to take long gets up to --job-thread-scale times as many and a light one 1")
    p.add_argument("--job-thread-scale", type=int, default=None,
                   help="most threads a job expected to take long gets, as a multiple of --threads-per-job "
                        "(default 4). The jobs running together can then hold well over --workers threads. On a "
                        "machine other users share, 2 or 1 holds the load nearer --workers. The images do not "
                        "depend on it")
    p.add_argument("--gpu-share", default=None,
                   help="whether each card (an NVIDIA GPU, through klip_tpe.gpu_reducer) takes part, under "
                        "--gpu-place side, where any number above 0 turns it on. Under whole, the percentage of "
                        "the search's trials each card reduces, the rest on the CPU workers, or of their injected "
                        "draws under split. 'auto' (the default for a new run, where Linux shows a card and the "
                        "module is there, else 0): start at 50 of the trials (12 of the draws under split) and "
                        "re-balance every --gpu-adapt-every trials from the work the cards and the CPU workers do "
                        "a second at full load, the jobs weighed by their estimated cost, so that they keep pace "
                        "(under split: from the jobs, so that they finish the trials' jobs together). A number, "
                        "or one per card (12,8), stays as set. A run keeps its share, and each trial's, across "
                        "resumes (card.json, the checkpoint)")
    p.add_argument("--gpu-place", choices=("side", "whole", "split"), default=None,
                   help="where the search's trials go with a card. 'side' (the default for a new run): each card "
                        "a lane of its own beside the CPU workers', keeping --gpu-queue trials queued and asking "
                        "for its next as it scores one, from every trial scored so far, so the CPU workers' "
                        "trials go out and come in as they would with no card, and a run with a card is never "
                        "slower than the CPU alone. Outside the search the card takes a job waiting for the CPU "
                        "workers whenever it has a worker free, the validation's and the final grid's among them, "
                        "and the CPU workers back up what it still holds once they run out of work (since "
                        "2026-12-08, card_jobs.jsonl). "
                        "'whole' (the default from 2026-11-29 to 2026-12-06): each trial, clean reduction and all, "
                        "to one card or to the CPU workers, by the share and the hash of the trial's tag. 'split': "
                        "each trial sends a card its share of its injected draws, lowest hash of the evaluation, "
                        "the draw and the night first, and its clean reduction stays on the CPU, as runs started "
                        "before 2026-11-29 do. A run keeps its placement across resumes (card.json, the "
                        "checkpoint), and a change starts the automatic share again")
    p.add_argument("--gpu-queue", default=None,
                   help="trials each card's lane keeps queued under --gpu-place side. 'auto' (the default for a "
                        "new run): start at 2, one on the card and one waiting, and every 25 trials queue one more "
                        "when the card sat idle with nothing of its own to do 10 %% of the time or more, up to 8, "
                        "and one fewer when it was idle 2 %% or less with a trial and a half's jobs to spare. A "
                        "number stays "
                        "as set (2 before 2026-12-08). A run keeps its setting (card.json)")
    p.add_argument("--gpu-adapt-every", type=int, default=None,
                   help="trials between two re-balances of --gpu-share auto under --gpu-place whole or split "
                        "(default 25)")
    p.add_argument("--gpu-workers", type=int, default=None,
                   help="worker processes on each card (default 1, 3 before 2026-11-29, and a run keeps its "
                        "number). Without MPS the card runs their kernels in turns, so a second worker only "
                        "overlaps a job's host steps, which can pay at large bins. At bin 1 one worker was "
                        "fastest, and each worker holds 1/N of the card's memory")
    p.add_argument("--gpu-device", default=None,
                   help="the card the card workers use, as CUDA_VISIBLE_DEVICES takes it: an index in CUDA's "
                        "order or a UUID (nvidia-smi -L). Several, as 0,1, or 'all' use every card named, each "
                        "with its own workers and share. Default: what the run has been using (card.json), "
                        "else CUDA_VISIBLE_DEVICES, which is then recorded, so a resume keeps the card")
    p.add_argument("--weighting", default="equal", choices=["equal", "sqrt_texp"])
    p.add_argument("--partition-combine", choices=("coverage", "inverse_variance", "scalar"), default=None,
                   help="how the partitions' images are combined (RunConfig.partition_combine). 'coverage' "
                        "(the default for new runs) weights each partition at each pixel by the fraction of "
                        "its residual frames with data there, so a partition's coverage edge draws no line "
                        "and frames without NaN combine as before, but where a turn brings in a frame's corner. "
                        "'inverse_variance' weights it by its frames there over its noise per frame, which also "
                        "weights partitions without NaN and can favor an over-subtracted one. 'scalar' takes "
                        "one weight per partition, as runs made before 2026-11-28 do. --weighting multiplies "
                        "in. A resumed run keeps its own, and rereduce, elect and rescore take it for their "
                        "reductions")
    p.add_argument("--fast", action="store_true", help="single-basis KLIP (angsep/anglemax not searched)")
    p.add_argument("--klip-gram", default="target", choices=["target", "zone"],
                   help="how the per-target KLIP forms each target's reference covariance. 'target' "
                        "(default) works from its references' pixels and forms all modes. 'zone' reads "
                        "it off one Gram matrix per zone and projects the target without forming the "
                        "modes, the same KLIP to float64 rounding but not to the bit, and about twice "
                        "as fast per target at small bins. A run keeps the mode it was started or "
                        "last resumed with (its klip_gram.json) unless this is given")
    p.add_argument("--no-library", action="store_true")
    p.add_argument("--no-clean-subtract", action="store_true")
    p.add_argument("--ladder-pair", action="store_true",
                   help="two-source annulus: use the pre-2026-09-05 two-rung radial ladder instead of "
                        "both sources at the annulus' area-weighted mid radius (only to reproduce older IDL runs)")
    p.add_argument("--n-min-ref", type=int, default=10)
    p.add_argument("--ref-frac", type=float, default=0.95)
    p.add_argument("--bin-min", type=int, default=1, metavar="N",
                   help="generic / ales: floor of the temporal bin, as a projection (MinBinGuard): a draw below "
                        "it is evaluated at N frames per bin. Cost, not correctness: on a long sequence bin 1 "
                        "costs tens of times more than bin 5 (default 1 = no floor)")
    p.add_argument("--bin-max", type=int, default=None, metavar="N",
                   help="generic / ales: top of the searched temporal-bin range, frames per bin (default: ales 30, "
                        "generic nframes / 8). A winner sitting on it (distance_to_bounds bin = 0) wants it higher")
    p.add_argument("--known", type=float, nargs=2, action="append", metavar=("RHO", "PA"))
    p.add_argument("--psflib", default=None, metavar="DIR",
                   help="near: the PSF library's directory (default ROOT/psflib), e.g. psflib_v2. Recorded in "
                        "run_setup.json and kept on resume, extend and rereduce when not typed")
    p.add_argument("--north", default=None, choices=["files", "constant"],
                   help="near: each frame's true north at derotation and in the injection azimuth. files (a new "
                        "run's default): each night's AB_truenorth_clean.txt, one number per frame, where there "
                        "is one, else 36.5 deg. constant: 36.5 deg for every frame. Recorded in run_setup.json "
                        "with each file's SHA-1. resume, extend and rereduce keep the run's own and refuse a "
                        "recorded file that is gone or has changed. A run made before 2026-11-01 used 36.5")
    p.add_argument("--cube-name", default=None, metavar="NAME",
                   help="near: the cube read in each night's directory (default AB_cube_skysub_cen_clean.fits, "
                        "or AB_cube_crop150.fits where only that is there), e.g. a reduction's "
                        "AB_cube_skysub_cen_clean_abline.fits. Recorded in the run's checkpoint, and kept on "
                        "resume and extend when not typed")
    p.add_argument("--drop-frames", action="append", default=None, metavar="NIGHT:INDEX[,INDEX...]",
                   help="near: frames left out of a night at load, before the frame tags, the frame cut, binning "
                        "and the injections see them: the night (n4 or 4), a colon and the frames' indices in the "
                        "night's cube, counted from 0, e.g. n4:551. It may repeat, and 'none' drops nothing (on "
                        "rereduce, in place of the run's list). Recorded in the run's checkpoint, and kept on "
                        "resume and extend when not typed")
    p.add_argument("--subtract-sources", default=None, metavar="FILE",
                   help="point sources taken out of every frame once, at load: one per line, rho (arcsec), PA "
                        "(deg) and contrast, each injected with the negative of its contrast by the injection "
                        "code, so placement, true north, center, flux unit and throughput are a draw's. Every "
                        "reduction sees the edited frames, the KLIP-FM model cube does not. Recorded in the "
                        "run's checkpoint, and kept on resume and extend when not typed")
    p.add_argument("--subtract-line", default=None, metavar="FILE",
                   help="a line through the star taken out of every frame once, at load, from a node file: 'pa', "
                        "'step' (px) and optional 'rho_max' lines, then |s| (arcsec) with the ridge's peak contrast "
                        "on each half-line. The chain is a source every step px from the first node to rho_max "
                        "(default the crop edge), each at a(s) step / L, with L the injection PSF's line integral; "
                        "as --subtract-sources otherwise (klip-tpe fit-chain --line-nodes writes such a file)")
    p.add_argument("--inject-sources", default=None, metavar="FILE",
                   help="point sources added to every frame once, at load, after any subtraction: one per line, "
                        "rho (arcsec), PA (deg) and contrast, by the code a draw's injection uses, e.g. planets "
                        "put on a line to see what its subtraction does to them. Every reduction sees them, the "
                        "KLIP-FM model cube does not. Recorded in the run's checkpoint, and kept on resume and "
                        "extend when not typed")
    p.add_argument("--metric", default="mawet", choices=["mawet", "fmmf"],
                   help="detection metric: 'mawet' (default) filters with the injection PSF; "
                        "'fmmf' forward-models that PSF through each configuration's own subtraction "
                        "and filters with the result (klip_tpe.fmmf)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--declip-isolated", dest="declip_isolated", action="store_true", default=None,
                   help="the despike before the matched filter spares a pixel whose neighbors stand out with it, "
                        "such as an undersampled core, and still replaces a hot pixel (the default for a new run). "
                        "A command on a run takes the run's own rule, and resume, extend and reproduce refuse "
                        "another")
    g.add_argument("--no-declip-isolated", dest="declip_isolated", action="store_false", default=None,
                   help="despike as the IDL predecessor does, as runs made before 2026-11-29 did (the default "
                        "of compare, replay and --from-idl-setup)")


def _protocol_args(p):
    """Add the run-protocol options of a new run to a parser.

    They cover the adaptive annuli (A §3.1, ``--opt-width``), the scan modes (§5.9), the products (§9)
    and the verification hooks (C).

    Parameters
    ----------
    p : argparse.ArgumentParser
        The command's parser.
    """
    p.add_argument("--opt-width", action="store_true",
                   help="adaptive annuli: --ann-edges gives the first inner edge; 'width' becomes a searched dim")
    p.add_argument("--width-range", type=float, nargs=2, default=[15.0, 30.0], metavar=("W0", "W1"))
    p.add_argument("--r-cap", type=float, default=70.0, help="outer radius cap (px) for --opt-width")
    p.add_argument("--k-mode", default="search", choices=["search", "scan_rescore", "scan"],
                   help="search: k_klip searched; scan/scan_rescore: per-eval k-scan (k not searched)")
    p.add_argument("--k-scan-max", type=int, default=30)
    p.add_argument("--stitch-every", type=int, default=10, help="running-stitch cadence (evals); 0 = annulus end only")
    p.add_argument("--verify", dest="verify", action="store_true", default=False,
                   help="klip_tpe.verify report + limit curve after each annulus")
    p.add_argument("--no-verify", dest="verify", action="store_false")
    p.add_argument("--verify-n-boot", type=int, default=100)
    p.add_argument("--param-verify", dest="param_verify", action="store_true", default=None,
                   help="parameter-ensemble persistence stage (default: on when per-night blocks exist)")
    p.add_argument("--no-param-verify", dest="param_verify", action="store_false")
    p.add_argument("--n-remeasure", type=int, default=1, metavar="N",
                   help="score each trial as the MEAN of N independent injection draws (default 1). "
                        "The objective's per-draw scatter is ~0.9 S/N on typical data, so N=3 divides "
                        "it by sqrt(3) and roughly halves the optimism of the reported best; see docs/BUDGET.md")
    p.add_argument("--score-floor", default=None, metavar="S",
                   help="the lowest score a trial takes (default 0). A trial's score is the mean of its draws, and a "
                        "mean below the floor is recorded as the floor, with the mean beside it. The draws keep "
                        "their own scores, and the calibration and the validation are not floored. TPE ranks the "
                        "trials, so a floor of 0 changes the search only where most trials score below 0. off sets "
                        "no floor, as before 2026-11-01 and with --from-idl-setup")
    p.add_argument("--verify-snr", default=None, choices=["search", "idl"],
                   help="how the verify, the candidate search and param_verify measure (default search: with the "
                        "search's own S/N under the run's rules, and every ring and map without the pixel mask). idl "
                        "measures as before 2026-11-01, with the IDL verify's S/N (a Gaussian kernel, no despike or "
                        "radial band) and the pixel mask in the search's rings alone, as --from-idl-setup does")
    p.add_argument("--ee-aperture", default=None, choices=["exact", "whole"],
                   help="how the injection models normalize their stamps in their aperture (default exact: each "
                        "pixel by its area inside, as the star's flux is measured, so a source carries the flux its "
                        "contrast asks for). whole sums the pixels whose centers lie inside, as runs made before "
                        "2026-11-25 do. It matters only for a model normalized inside a radius (--r-ee, a PSF "
                        "library)")
    p.add_argument("--klip-eig-cut", default=None, choices=["relative", "absolute"],
                   help="the eigenvalue cut of the KL modes (default relative: only the eigenvalues at or below the "
                        "round-off floor of the decomposition are dropped, whatever the data's units). absolute drops "
                        "those below 1e-6, as the IDL predecessor and runs made before 2026-11-25 do, under which "
                        "frames of small values, such as a cube in units of the star's peak, lose modes")
    p.add_argument("--klip-nan-fit", default=None, choices=["masked", "zero"],
                   help="how the KLIP fit treats NaN in the frames (default masked: each target, zone by zone, on the "
                        "pixels where it and every one of its references hold data, the zone's other pixels NaN for "
                        "it). zero takes NaN as 0, as runs made before 2026-11-28 do, which gives a reference's NaN "
                        "edge a step to 0 in the basis. Frames without NaN get the same fit either way")
    p.add_argument("--snr-noise", default=None, choices=["on", "off"],
                   help="whether the S/N maps divide each image by its expected noise from the residual frames' counts "
                        "before the matched filter (default on: the annuli' best_noise.fits, the stitches' "
                        "klip_stitched_noise.fits, the tile-wise maps and the live display). off takes one noise per "
                        "radius alone, as runs made before 2026-11-28 do, which reads false features where few frames "
                        "hold data")
    p.add_argument("--snr-min-coverage", type=float, default=None,
                   help="least fraction of the residual frames that must hold data at a pixel for the S/N maps to give "
                        "it a value (default 0.05, RunConfig.snr_min_coverage)")
    p.add_argument("--nw-var", default=None, choices=["data", "all"],
                   help="over which frames the noise-weighted combination takes each pixel's variance (default "
                        "data: the frames that hold data at the pixel, when the frames hold NaN). all takes it over "
                        "every frame with NaN as 0, as runs made before 2026-11-28 do, which weights up the edge "
                        "pixels of frames that cover a pixel in part. Frames without NaN combine the same either way")
    p.add_argument("--frame-crop", default=None, choices=["on", "off"],
                   help="whether each reduction works on frames cropped to what its zone needs, centered on the "
                        "star by whole pixels, and puts its images back in the full frame (default on). Inside the "
                        "zone the images are the full frames' to float precision under the scipy rotation. off "
                        "reduces on the full frames, as runs made before 2026-12-01 do. A resume keeps the run's own")
    p.add_argument("--bin-tail", default=None, choices=["fold", "keep"],
                   help="what the binning does with a last bin of fewer than half --bin frames (default fold: into "
                        "the bin before it where their span of parallactic angle stays within the bin's limit, else "
                        "the two bins' frames shared evenly between them). keep leaves them a bin of their own, a "
                        "noisier frame in every target's model, as the IDL predecessor, --from-idl-setup and runs "
                        "made before 2026-12-15 do. A resume keeps the run's own")
    p.add_argument("--verify-position", default=None, choices=["given", "peak"],
                   help="where the verify, the final grid and the candidate search read a source (default given: a "
                        "known companion or an injection at its given position, so its FAP holds, and a candidate "
                        "the blind search found at its peak within FWHM/2, with its FAP over the field from "
                        "random-field theory). peak reads every source at its peak within 1.5 px and corrects the "
                        "field by the count of resolution elements, as the IDL predecessor and runs made before "
                        "2026-11-25 do. --verify-snr idl implies peak")
    p.add_argument("--fmmf-fm-apertures", action="store_true", default=False,
                   help="with --metric fmmf, each noise aperture takes a forward model of its own, from a "
                        "forward-model pass with a source alone there, and a sample between two apertures their two "
                        "models weighted by azimuth, the template a source there has where the PSF is not round "
                        "about the star. For the noise of the source's own filter, turning its template (the "
                        "default) is exact where the noise is round about the star, this where the noise changes "
                        "as the PSF does. It costs a pass per aperture, about 2 pi r / FWHM per source, on every "
                        "image the metric scores (default off)")
    p.add_argument("--n-sources", type=int, nargs="+", default=None, metavar="N",
                   help="injected sources per annulus, the last value repeating (default: klip-tpe's rule "
                        "by the annulus' outer edge, and 0 asks for the rule in that annulus). The cap that "
                        "keeps each source's noise ring clean still applies, and the log says when it binds")
    p.add_argument("--min-r-fwhm", type=float, default=1.5, metavar="X",
                   help="no injection inside X FWHM of the star, in every stage (default 1.5). On NEAR "
                        "1.0 FWHM is 1.0 lambda/D to half a percent")
    p.add_argument("--n-pv", type=int, default=20)
    p.add_argument("--pv-divmin", type=float, default=0.05)
    p.add_argument("--candidates", action="store_true", help="blind candidate search on the running/final stitch")
    p.add_argument("--write-setup-files", dest="write_setup_files", action="store_true", default=True)
    p.add_argument("--no-setup-files", dest="write_setup_files", action="store_false")
    p.add_argument("--legacy-stitch", action="store_true", help="equal-weight stitch, no contrast-curve seam trim")
    p.add_argument("--batch", type=_batch_value, default="auto",
                   help="trials in flight at once. 'auto' (the default for a new run) starts at 16 and adjusts "
                        "the number every 25 trials between 8 and 64, from how long the main thread waited for "
                        "the oldest trial and how idle the workers were, and the trajectory then depends on the "
                        "machine's timing (klip-tpe reproduce reproduces such a run from its records). A number "
                        "stays as set, 1 for one trial at a time. TPE proposes from a posterior a few trials "
                        "old, which changes the search's trajectory. A run keeps its batch across resumes, and "
                        "klip-tpe resume --batch changes it")
    p.add_argument("--batch-mode", choices=("pipeline", "sync"), default=None,
                   help="with --batch: send the next proposal as soon as the oldest trial is in "
                        "(pipeline, the default), or propose whole batches from one posterior and wait "
                        "for all of a batch (sync)")
    p.add_argument("--score-threads", type=_score_threads_value, default=None, metavar="N",
                   help="with trials in flight on parallel workers, the most reduction threads that score their "
                        "draws at once (default 0, no cap). Where the trials are cheap, many threads scoring at "
                        "once keep the main thread waiting for the interpreter before it can propose the next "
                        "trial. A cap changes no score, and the log's main-process lines show the threads' wait "
                        "for a slot. klip-tpe resume --score-threads changes it")
    p.add_argument("--edge-padding", choices=("between", "all"), default=None,
                   help="pad annulus edges only where two annuli meet (between, the default) or on every edge "
                        "including the innermost and outermost (all, as the IDL does)")
    _stitch_args(p)
    p.add_argument("--display", dest="display", action="store_true", default=True,
                   help="live display: per-eval step panels, books, progress movie (default on)")
    p.add_argument("--no-display", dest="display", action="store_false")
    p.add_argument("--display-every", type=int, default=1, help="render cadence in evaluations")
    p.add_argument("--pdf-every", type=int, default=10,
                   help="write annulusNN/eval_NNNN_panel.pdf every N evaluations and at each annulus' last (0 = none, "
                        "forced ones included). One due while a panel is being drawn goes with the next panel drawn, "
                        "so the run never waits for them. klip-tpe render --pdf-every N draws them all afterwards")
    p.add_argument("--pdf-force-every", type=int, default=200, metavar="N",
                   help="draw the step PDF every N evaluations even while another panel is being drawn, as each "
                        "annulus' last always is, so a run faster than its PDFs still has those (0 = none forced). "
                        "One waits for the panel being drawn, and the next is forced only once it is drawn")
    p.add_argument("--movie-every", type=int, default=None,
                   help="rebuild annulusNN/progress.gif + .mp4 every N evaluations (default: --pdf-every; 0 = annulus end only)")
    p.add_argument("--show", nargs="?", const="window", default=False,
                   help="live panel on screen: --show (a matplotlib window), --show inline (update a Jupyter output "
                        "cell in place), --show auto (inline inside a notebook, window otherwise)")
    p.add_argument("--aliens", action="store_true", help="play the IDL launch movie during the first calibration (+ intro.gif)")
    p.add_argument("--window-scale", type=float, default=1.0,
                   help="live window size as a fraction of the 1850x990 panel (1.0 = the IDL window, 1:1 pixels), "
                        "shrunk to fit a smaller screen; the window keeps this size")
    p.add_argument("--stitch-scale", choices=["radial", "tile", "one"], default=None,
                   help="how the stitched image cells are scaled: radial (the default) puts the stitch's noise on one "
                        "power law in radius, tile divides each annulus by its own sigma, one draws one stretch; "
                        "the S/N cells are the stitch's own")
    p.add_argument("--no-fm-curve", dest="fm_curve", action="store_false", default=True,
                   help="skip the KLIP-FM cross-check curve after each annulus (A 9.1)")
    p.add_argument("--fm-preview", dest="fm_preview", action="store_true", default=True,
                   help="live KLIP-FM preview at each new best (A 9.3, one extra reduction per new best, made in "
                        "the background during a search on parallel workers). Default on")
    p.add_argument("--no-fm-preview", dest="fm_preview", action="store_false")
    live = p.add_mutually_exclusive_group()
    live.add_argument("--no-liveness-check", dest="liveness_check", action="store_const", const="off",
                      default="warn",
                      help="skip the pre-flight that moves each searched reduction dimension alone and warns "
                           "when one changes nothing (klip_tpe.liveness; ~1 + ndim reductions, new runs only)")
    live.add_argument("--strict-liveness", dest="liveness_check", action="store_const", const="strict",
                      help="stop before the first evaluation when the pre-flight finds a dimension that "
                           "changes nothing, instead of warning")


def _stitch_args(p, rerun: bool = False):
    """Add ``--stitch-blend``, ``--stitch-injections`` and ``--overlap-pads`` to a parser.

    Parameters
    ----------
    p : argparse.ArgumentParser
        The command's parser.
    rerun : bool, default False
        Whether the command is ``rereduce``, whose defaults are what the run did, rather than a new run
        (``near``, ``generic``).
    """
    was = ("the run's, all for a run made since 2026-11-03 and own before" if rerun else "all")
    p.add_argument("--stitch-blend", choices=("mosaic", "own", "weighted"), default=None,
                   help="how the stitch treats an edge two annuli share. mosaic: a 2 px band on each side, each "
                        "pixel weighted by each annulus' response to a point source over its noise variance there, "
                        "the responses measured at the end by injecting sources across the band (the radio linear "
                        "mosaic). own: each pixel from the annulus whose tile holds it, as pyKLIP and VIP assign "
                        "pixels to zones. weighted: the band blended by 1/sigma^2 per annulus, which can give the "
                        "last 2 px of a tile to a neighbor that keeps none of a source there (default: "
                        + ("the run's: weighted for a run made before 2026-11-25, own for one made to 2026-11-27)"
                           if rerun else "mosaic)"))
    p.add_argument("--stitch-injections", choices=("all", "own"), default=None,
                   help="what the final stitch's injected images hold. all: each annulus' winner reduced once "
                        "more with every annulus' validation sources, so the final verify measures each source on "
                        "the injected twin of the stitch, whichever tiles its footprint takes. own: each annulus' "
                        f"validated image, with its own sources only (default: {was})")
    pads = p.add_mutually_exclusive_group()
    pads.add_argument("--overlap-pads", dest="overlap_pads", action="store_const", const=True, default=None,
                      help="pad the stitch's tile edges between overlapping annuli (--ann-extra), as runs saved "
                           "before 2026-11-03 did" + (" (default: the run's pads)" if rerun else
                                                      ". Such an edge lies inside both zones, and by default the "
                                                      "tiles meet sharply there"))
    pads.add_argument("--no-overlap-pads", dest="overlap_pads", action="store_const", const=False,
                      help="no pads between overlapping annuli, the default for a new run"
                           + (". For a run that had them, the stitch is then not the run's" if rerun else ""))


def _n_sources(a):
    """Return ``--n-sources`` as ``RunConfig.n_sources``, one count or one per annulus.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    n_sources : int, list of int or None
        The count, the counts per annulus, or None without the option.

    Raises
    ------
    SystemExit
        If a count is negative.
    """
    ns = getattr(a, "n_sources", None)
    if ns is None:
        return None
    if any(int(v) < 0 for v in ns):
        raise SystemExit(f"--n-sources takes counts of 0 or more (0 = the rule), not {' '.join(map(str, ns))}")
    return int(ns[0]) if len(ns) == 1 else [int(v) for v in ns]


def _min_r_fwhm(a):
    """Return ``--min-r-fwhm`` as ``RunConfig.min_r_fwhm``.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    min_r_fwhm : float or None
        The radius, in FWHM, None without the option.

    Raises
    ------
    SystemExit
        If it is negative.
    """
    v = getattr(a, "min_r_fwhm", None)
    if v is None:
        return None
    if not v >= 0:
        raise SystemExit(f"--min-r-fwhm takes 0 or more FWHM, not {v}")
    return float(v)


def _contrast_grid_config(a):
    """Return ``RunConfig.contrast_grid`` from the ``--contrast-grid`` and ``--cg-*`` options.

    Without ``--contrast-grid`` the mode is :class:`~klip_tpe.contrast_grid.ContrastGridConfig`'s
    default, the grid.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    config : ContrastGridConfig
        The configuration.
    """
    from .contrast_grid import ContrastGridConfig
    mode = getattr(a, "contrast_grid", None)
    return ContrastGridConfig(**({"mode": mode} if mode else {}), n_pa=int(getattr(a, "cg_pa", 12)),
                              n_samples=int(getattr(a, "cg_samples", 96)),
                              sep_step_fwhm=float(getattr(a, "cg_step", 1.0)),
                              target_snr=float(getattr(a, "cg_target", 5.0)),
                              precision=float(getattr(a, "cg_precision", 0.1)),
                              snr=getattr(a, "cg_snr", "aperture") or "aperture",
                              aperture=getattr(a, "cg_aperture", "exact") or "exact",
                              sidelobe=getattr(a, "cg_sidelobe", "off") or "off",
                              sidelobe_fwhm=float(getattr(a, "cg_sidelobe_fwhm", 2.0)))


def _final_grid_config(a):
    """Return ``RunConfig.final_grid`` from the ``--final-grid`` and ``--fg-*`` options.

    Without ``--final-grid`` the mode is :class:`~klip_tpe.final_grid.FinalGridConfig`'s default, on.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    config : FinalGridConfig
        The configuration.

    Raises
    ------
    SystemExit
        If a setting is out of range.
    """
    from .final_grid import FinalGridConfig
    mode = getattr(a, "final_grid", None)
    fc = FinalGridConfig(**({"mode": mode} if mode else {}), n_pa=int(getattr(a, "fg_pa", 12)),
                         sep_step_fwhm=float(getattr(a, "fg_step", 1.0)),
                         cover_fwhm=float(getattr(a, "fg_cover", 0.5)), z=float(getattr(a, "fg_z", 2.0)),
                         sweeps=int(getattr(a, "fg_sweeps", 2)), finalists=int(getattr(a, "fg_finalists", 0)),
                         entrants_from=[os.path.abspath(p) for p in getattr(a, "fg_entrants_from", None) or []],
                         curve_snr=getattr(a, "fg_curve", "grid") or "grid")
    try:
        fc.check()
    except ValueError as exc:
        raise SystemExit(f"--final-grid: {exc}") from None
    return fc


def _ann_extra(a) -> list:
    """Return ``--ann-extra IN:OUT ...`` as ``[[inner, outer], ...]``, in pixels.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    annuli : list of list of 2 floats
        The extra annuli, empty without the option.

    Raises
    ------
    SystemExit
        If an annulus is not ``IN:OUT``.
    """
    out = []
    for item in getattr(a, "ann_extra", None) or []:
        parts = str(item).replace(",", ":").split(":")
        try:
            lo, hi = (float(v) for v in parts)
        except ValueError:
            raise SystemExit(f"--ann-extra {item}: each annulus is IN:OUT in px, e.g. 6.85:16.16") from None
        out.append([lo, hi])
    return out


def _score_floor(text):
    """Parse ``--score-floor S`` as ``RunConfig.score_floor``.

    Parameters
    ----------
    text : str
        The option's value, a number or ``off``.

    Returns
    -------
    floor : float or None
        The floor, None for ``off``.

    Raises
    ------
    SystemExit
        If the value is not a finite number or ``off``.
    """
    t = str(text).strip().lower()
    if t in ("off", "none"):
        return None
    try:
        v = float(t)
    except ValueError:
        raise SystemExit(f"--score-floor takes a number or off, not {text}") from None
    if not math.isfinite(v):
        raise SystemExit(f"--score-floor takes a finite number or off, not {text}")
    return v


def _protocol_config(a) -> dict:
    """Return the ``RunConfig`` keywords the run-protocol options set.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    kwargs : dict
        The keywords, the optional ones only where their option is given.
    """
    ns = _n_sources(a)
    rmin = _min_r_fwhm(a)
    extra = _ann_extra(a)
    sf = getattr(a, "score_floor", None)
    return dict(contrast_grid=_contrast_grid_config(a), final_grid=_final_grid_config(a), opt_width=a.opt_width,
                width_range=tuple(a.width_range), r_cap=a.r_cap, k_mode=a.k_mode,
                k_scan_max=a.k_scan_max, stitch_every=a.stitch_every, verify=a.verify, verify_n_boot=a.verify_n_boot,
                param_verify=a.param_verify, n_pv=a.n_pv, pv_divmin=a.pv_divmin, candidates=a.candidates,
                n_remeasure=max(int(getattr(a, "n_remeasure", 1) or 1), 1),
                write_setup_files=a.write_setup_files, legacy_stitch=a.legacy_stitch,
                partition_weighting=a.weighting, fm_curve=a.fm_curve, fm_preview=a.fm_preview,
                **({"partition_combine": a.partition_combine} if getattr(a, "partition_combine", None) else {}),
                **({"sidelobes": a.sidelobes} if getattr(a, "sidelobes", None) else {}),
                pair_area_midpoint=not getattr(a, "ladder_pair", False),
                liveness_check=getattr(a, "liveness_check", "warn"),
                **_batch_config(getattr(a, "batch", None)),
                **({"batch_mode": a.batch_mode} if getattr(a, "batch_mode", None) else {}),
                **({"score_threads": int(a.score_threads)} if getattr(a, "score_threads", None) else {}),
                **({"tpe_density": a.tpe_density} if getattr(a, "tpe_density", None) else {}),
                **({"edge_padding": a.edge_padding} if getattr(a, "edge_padding", None) else {}),
                **({"n_sources": ns} if ns is not None else {}),
                **({"min_r_fwhm": rmin} if rmin is not None else {}),
                **({"min_coverage": float(a.min_coverage)} if getattr(a, "min_coverage", None) is not None else {}),
                **({"inject_interp": a.inject_interp} if getattr(a, "inject_interp", None) else {}),
                **({"ann_extra": extra} if extra else {}),
                **({"score_floor": _score_floor(sf)} if sf is not None else {}),
                **({"verify_snr": a.verify_snr} if getattr(a, "verify_snr", None) else {}),
                **({"verify_position": a.verify_position} if getattr(a, "verify_position", None) else {}),
                **({"klip_eig_cut": a.klip_eig_cut} if getattr(a, "klip_eig_cut", None) else {}),
                **({"klip_nan_fit": a.klip_nan_fit} if getattr(a, "klip_nan_fit", None) else {}),
                **({"nw_var": a.nw_var} if getattr(a, "nw_var", None) else {}),
                **({"frame_crop": a.frame_crop == "on"} if getattr(a, "frame_crop", None) else {}),
                **({"bin_tail": a.bin_tail} if getattr(a, "bin_tail", None) else {}),
                **({"snr_noise": a.snr_noise == "on"} if getattr(a, "snr_noise", None) else {}),
                **({"snr_min_coverage": float(a.snr_min_coverage)} if getattr(a, "snr_min_coverage", None) is not None
                   else {}),
                **({"ee_aperture": a.ee_aperture} if getattr(a, "ee_aperture", None) else {}),
                **({"fmmf_fm_apertures": True} if getattr(a, "fmmf_fm_apertures", False) else {}),
                **({"stitch_injections": a.stitch_injections} if getattr(a, "stitch_injections", None) else {}),
                **({"stitch_blend": a.stitch_blend} if getattr(a, "stitch_blend", None) else {}),
                **({"stitch_overlap_pads": bool(a.overlap_pads)} if getattr(a, "overlap_pads", None) is not None
                   else {}))


def build_near_space(red, a):
    """Build the search space of the instrument selected, with the protocol's adjustments.

    ``--opt-width`` adds a searched ``width`` dimension, and the scan modes drop the ``k_klip``
    dimensions, k coming from the k-scan.  ``--mean-sub`` pins the KLIP's mean setting or, with
    "search", searches it.  An ALES space has one block shared by every group, whatever
    ``--global-block`` says.

    Parameters
    ----------
    red : Reducer
        The reducer.
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    space : SearchSpace
        The search space.

    Raises
    ------
    SystemExit
        If ``--mean-sub`` asks for a mean setting with ``--backend`` other than the built-in KLIP, whose
        setting it is.
    """
    from .instruments import near
    ms = getattr(a, "mean_sub", None)
    if ms not in (None, "none") and getattr(a, "backend", "klip") != "klip":
        raise SystemExit(f"--mean-sub {ms}: a setting of the built-in KLIP, which --backend {a.backend} does not "
                         f"take (it subtracts the means its own way)")
    if getattr(a, "instrument", "near") == "generic":
        from .instruments import generic
        has_tags = all(r.frame_tags() for r in red.reducers.values())
        bmax = getattr(a, "bin_max", None)
        return generic.make_space(red, per_night=not a.global_block, k_klip_max=a.k_max,
                                  opt_framesel=has_tags and not a.no_framesel, search_angles=not a.fast,
                                  selection=None if a.no_selection else "two_slot", max_drop=getattr(a, "max_drop", 2),
                                  width_range=tuple(a.width_range) if a.opt_width else None,
                                  search_k=a.k_mode not in ("scan", "scan_rescore"),
                                  mean_sub=getattr(a, "mean_sub", None),
                                  **({"bin_range": (1, int(bmax))} if bmax else {}))
    if getattr(a, "instrument", "near") == "ales":
        from .instruments import ales
        has_tags = all(r.frame_tags() for r in red.reducers.values())
        # one block shared by every group (per_night=False), whatever --global-block says
        return ales.make_space(red, k_klip_max=a.k_max, opt_framesel=has_tags and not a.no_framesel,
                               search_angles=not a.fast, bin_range=(1, int(getattr(a, "bin_max", None) or 30)),
                               selection=None if a.no_selection else a.ales_selection,
                               max_drop=a.ales_max_excluded if a.ales_selection == "two_slot" and a.ales_max_excluded > 0
                               else getattr(a, "max_drop", 2),
                               width_range=tuple(a.width_range) if a.opt_width else None,
                               search_k=a.k_mode not in ("scan", "scan_rescore"),
                               mean_sub=getattr(a, "mean_sub", None))
    return near.make_space(red, per_night=not a.global_block, k_klip_max=a.k_max,
                           opt_framesel=not a.no_framesel, search_angles=not a.fast,
                           selection=None if a.no_selection else "two_slot", max_drop=getattr(a, "max_drop", 2),
                           width_range=tuple(a.width_range) if a.opt_width else None,
                           search_k=a.k_mode not in ("scan", "scan_rescore"),
                           mean_sub=getattr(a, "mean_sub", None))


def _default_run_dir(a) -> str:
    """Return a new run's directory, in the IDL predecessor's layout ``<root>/comb/opt/run_YYYYMMDD_HHMMSS``.

    Generic cubes take ``<root>/run_...``, or ``runs/run_...`` without ``--root``, and ALES takes
    ``runs/run_...``, since its ``--root`` stays as it is.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    run_dir : str
        The directory, named by the time.
    """
    root = a.root[0] if isinstance(a.root, (list, tuple)) else a.root
    if getattr(a, "instrument", "near") == "generic":
        return os.path.join(root or "runs", time.strftime("run_%Y%m%d_%H%M%S"))
    if getattr(a, "instrument", "near") == "ales":
        # --root is the reduction's products directory, which stays as it is
        return os.path.join("runs", time.strftime("run_%Y%m%d_%H%M%S"))
    return os.path.join(root, "comb", "opt", time.strftime("run_%Y%m%d_%H%M%S"))


def cmd_near(a):
    """Run ``klip-tpe near``, which starts a run, or goes on with one on a directory that holds a checkpoint.

    With ``--from-idl-setup`` it mirrors a run of the IDL predecessor: its nights, annulus, budget,
    contrast, validation and TPE settings.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    a : argparse.Namespace
        Its ``run_dir`` the default when none was typed, and its ``nights`` the IDL setup's with
        ``--from-idl-setup``.
    run_dir : directory
        The run, started or gone on with (:meth:`klip_tpe.runner.Runner.run`).

    Raises
    ------
    SystemExit
        If ``--ann-extra`` does not fit the annuli.
    """
    from .runner import CalibrationConfig, RunConfig, Runner, ValidationConfig
    if not a.run_dir:
        a.run_dir = _default_run_dir(a)
        print(f"run directory: {a.run_dir}")
    # the command line given to main(), where a script gave one, rather than the script's own
    _register(a.run_dir, None if getattr(a, "_argv", None) is None else [sys.argv[0]] + [str(t) for t in a._argv])
    _klip_gram_for_run(a)
    _card_for_run(a)
    _data_edits_for_run(a)                 # a near command on a check-pointed directory resumes it
    _constants_for_run(a)
    if getattr(a, "from_idl_setup", None) and not os.path.exists(os.path.join(a.run_dir, "run_setup.json")):
        _idl_constants(a)
    if getattr(a, "from_idl_setup", None):
        # mirror a run of the IDL predecessor: nights, annulus, budget, contrast, validation and TPE settings
        from .idl_compare import matched_run_config
        cfg, info = matched_run_config(a.from_idl_setup, seed=a.seed, **_protocol_config(a))
        # the IDL predecessor's validation rules unless asked otherwise
        if getattr(a, "n_rescore", None) is not None:
            cfg.validation.n_rescore = int(a.n_rescore)
        if getattr(a, "validation_dedup", None):
            cfg.validation.dedup = a.validation_dedup
        if getattr(a, "n_final", 0):
            cfg.validation.n_final, cfg.validation.n_final_draws = int(a.n_final), int(a.n_final_draws)
        if info["nights"] and a.nights == [1, 2, 3, 4, 5, 6]:
            a.nights = info["nights"]
        print(f"matched IDL setup {a.from_idl_setup}: nights {a.nights}, ann_edges {cfg.ann_edges}, "
              f"n_iter {cfg.n_iter}, n_init {cfg.n_init}, forced contrast {cfg.calibration.forced}, "
              f"n_top/n_valid {cfg.validation.n_top}/{cfg.validation.n_valid}, blocks {cfg.blocks}, pbest {cfg.pbest}")
        red, objective, sampler, guard, thr = _near_objects(a)
        space = build_near_space(red, a)
        space.project = guard
        r = Runner(red, space, objective, sampler, cfg, a.run_dir, throughput_fn=thr, callbacks=_callbacks(a))
        r.run()
        return
    edges = list(a.ann_edges[:1]) if a.opt_width else list(a.ann_edges)
    if _ann_extra(a):
        # the annuli are checked before the data are loaded
        try:
            RunConfig(ann_edges=edges, ann_extra=_ann_extra(a), opt_width=a.opt_width).tiles
        except ValueError as exc:
            raise SystemExit(f"--ann-extra: {exc}") from None
    red, objective, sampler, guard, thr = _near_objects(a)
    space = build_near_space(red, a)
    space.project = guard
    cfg = RunConfig(ann_edges=edges, n_iter=a.n_iter, n_init=a.n_init, search_mode=a.mode,
                    seed=a.seed, contrast0=a.contrast0, blocks=a.blocks, bench_tag=a.tag,
                    calibration=CalibrationConfig(forced=a.use_contrast, ceiling=a.cmax_cal),
                    validation=ValidationConfig(n_top=a.n_top, n_valid=a.n_valid,
                                                n_rescore=getattr(a, "n_rescore", None),
                                                dedup=getattr(a, "validation_dedup", None) or "image",
                                                n_final=int(getattr(a, "n_final", 0) or 0),
                                                n_final_draws=int(getattr(a, "n_final_draws", 200) or 200)),
                    **_protocol_config(a))
    r = Runner(red, space, objective, sampler, cfg, a.run_dir, throughput_fn=thr, callbacks=_callbacks(a))
    r.run()


def _callbacks(a):
    """Return the run's callbacks, the live display unless it is turned off.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    callbacks : list
        The :class:`~klip_tpe.display.LiveDisplay`, or nothing with ``--no-display``.
    """
    if not getattr(a, "display", True):
        return []
    from .display import LiveDisplay
    return [LiveDisplay(a.run_dir, every=a.display_every, pdf_every=a.pdf_every, show=getattr(a, "show", False),
                        aliens=getattr(a, "aliens", False), window_scale=getattr(a, "window_scale", 1.0),
                        movie_every=getattr(a, "movie_every", None), stitch_scale=getattr(a, "stitch_scale", None),
                        pdf_force_every=getattr(a, "pdf_force_every", 200))]


def latest_run_dir(root: str) -> str:
    """Return the newest ``run_*`` directory under ``<root>/comb/opt``, by name and so by start time.

    Parameters
    ----------
    root : str
        The data root.

    Returns
    -------
    run_dir : str
        The directory.

    Raises
    ------
    SystemExit
        If there is none.
    """
    d = os.path.join(root, "comb", "opt")
    runs = sorted(x for x in (os.listdir(d) if os.path.isdir(d) else []) if x.startswith("run_")
                  and os.path.isdir(os.path.join(d, x)))
    if not runs:
        raise SystemExit(f"no run_* directory under {d}")
    return os.path.join(d, runs[-1])


def _resolve_run_dir(a) -> str:
    """Resolve ``--run-dir``, ``last``, ``latest`` or ``newest`` naming the newest run under ``<root>/comb/opt``.

    Anything else is taken as it is.  The run record has had its say by then (:func:`_fill_from_registry`),
    so reaching here with nothing to go on means there is no run to resume, which it says rather than
    failing on a None path.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line, changed in place.

    Returns
    -------
    run_dir : str
        The run directory.
    a : argparse.Namespace
        Its ``run_dir`` the newest run's, when it named one by ``last``, ``latest`` or ``newest``.

    Raises
    ------
    SystemExit
        If ``last`` comes without ``--root``, or no run lies under it.
    """
    if str(a.run_dir).strip().lower() in ("last", "latest", "newest"):
        root = a.root[0] if isinstance(a.root, (list, tuple)) else a.root
        if not root:
            raise SystemExit(
                "no run to resume: nothing is on record, and no --root was given to look under.\n"
                "  klip-tpe runs --root <data root>     list the runs there\n"
                "  klip-tpe resume --run-dir <dir>      resume one by name\n"
                "Runs started from this version onwards record their own configuration, so a\n"
                "bare  klip-tpe resume  will work from then on.")
        a.run_dir = latest_run_dir(root)
        print(f"resuming the latest run: {a.run_dir}")
    return a.run_dir


def _register(run_dir, argv=None) -> None:
    """Put a run on the record, which ``klip-tpe runs`` lists and a bare ``klip-tpe resume`` restarts.

    A failure is ignored.

    Parameters
    ----------
    run_dir : str
        The run directory.
    argv : sequence of str or None, default None
        The command line recorded in place of this one.  A resume passes the complete command line it
        resolved to, since recording ``klip-tpe resume --show`` would leave the next resume an entry
        with no data root.

    Returns
    -------
    runs.jsonl : file
        The run registry (:func:`klip_tpe.registry.registry_path`), with a line for this run appended.
    """
    try:
        from .registry import register
        register(run_dir, argv=argv)
    except Exception:
        pass


def _explicit_dests(argv=None) -> set:
    """Return the options typed on a command line, by their ``dest`` names.

    argparse fills in defaults, so ``a.nights == [1..6]`` cannot tell the default from a user who typed
    it, and preferring the default over the value a run was started with would resume a three-night run
    as a six-night one.  Parsing again with every default suppressed leaves only what was given.

    Parameters
    ----------
    argv : sequence of str or None, default None
        The command line, without the program's name.  None takes ``sys.argv``.

    Returns
    -------
    dests : set of str
        The options typed, empty when the line does not parse.
    """
    import argparse as _ap
    import copy as _copy
    try:
        ap = _build_parser()
        for act in ap._actions:
            act.default = _ap.SUPPRESS
        for sp in [x for act in ap._actions if isinstance(act, _ap._SubParsersAction)
                   for x in act.choices.values()]:
            for act in sp._actions:
                act.default = _ap.SUPPRESS
        ns = ap.parse_args(_copy.copy(argv) if argv is not None else None)
        return set(vars(ns))
    except Exception:
        return set()


def _record_command(argv, names) -> Optional[Tuple[str, List[str]]]:
    """Return a recorded command line's subcommand and the arguments after it.

    A run started through a wrapper records the wrapper's command line, such as ``linked.py --link bin filter
    -- resume ...``, so the subcommand is the first argument when it is one, else the first after a ``--``,
    else the first one anywhere (a user's note of 2026-11-30).

    Parameters
    ----------
    argv : sequence of str
        The command line, the program's name first.
    names : collection of str
        The subcommands.

    Returns
    -------
    command : tuple of (str, list of str) or None
        The subcommand and the arguments after it, None when the line names none.
    """
    toks = [str(t) for t in list(argv)[1:]]
    if toks and toks[0] in names:
        return toks[0], toks[1:]
    if "--" in toks:
        after = toks[toks.index("--") + 1:]
        if after and after[0] in names:
            return after[0], after[1:]
    for i, t in enumerate(toks):
        if t in names:
            return t, toks[i + 1:]
    return None


def _subcommands() -> set:
    """Return the names of klip-tpe's subcommands.

    Returns
    -------
    names : set of str
        The subcommands, as the parser takes them.
    """
    import argparse as _ap
    return {n for act in _build_parser()._actions if isinstance(act, _ap._SubParsersAction) for n in act.choices}


def _without_run_dir(tokens) -> List[str]:
    """Return a recorded command line's arguments without its ``--run-dir``.

    Parameters
    ----------
    tokens : sequence of str
        The arguments after the subcommand.

    Returns
    -------
    rest : list of str
        The same arguments, less ``--run-dir DIR`` and ``--run-dir=DIR``.
    """
    rest, skip = [], False
    for tok in tokens:
        if skip:
            skip = False
            continue
        if tok == "--run-dir":
            skip = True
            continue
        if tok.startswith("--run-dir="):
            continue
        rest.append(tok)
    return rest


def _recorded_data_args(run_dir):
    """Return the command line that made a run, as the parser reads it, from the run registry.

    The newest entry of the run that names its data (``--root`` or ``--cube``) is read again as the
    subcommand that wrote it, as :func:`_fill_from_registry` reads it.

    Parameters
    ----------
    run_dir : str
        The run directory.

    Returns
    -------
    args : argparse.Namespace or None
        The recorded command line, None when the registry holds none that names the data.
    """
    import contextlib
    import io
    from .registry import records_for
    names = _subcommands()
    for rec in records_for(os.path.abspath(str(run_dir))):
        found = _record_command(rec.get("argv") or [], names)
        if found is None:
            continue
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                ns, _ = _build_parser().parse_known_args([found[0], "--run-dir", str(run_dir)]
                                                         + _without_run_dir(found[1]))
        except SystemExit:                         # a line this version's parser refuses
            continue
        if getattr(ns, "root", None) or getattr(ns, "cube", None):
            return ns
    return None


def _file_sha1(path: str) -> str:
    """Return the SHA-1 of a file's bytes, read 4 MB at a time.

    Parameters
    ----------
    path : str
        Path of the file.

    Returns
    -------
    digest : str
        The hex digest.
    """
    import hashlib
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


#: the options that name a run's data, files or directories (:func:`_data_inputs`)
DATA_INPUT_OPTIONS = ("root", "cube", "angles", "psf", "ref_cube")


def _data_inputs(a) -> List[Dict[str, Any]]:
    """Return the data a command that reads a finished run reduces, each file with its SHA-1.

    ``klip-tpe rereduce`` on files other than the run's said it reduced "the default frames", the words for
    frames without edits, whatever files they came from (a user's note of 2026-12-14).  The run's own
    command line, where the registry holds it (:func:`_recorded_data_args`), tells the files that are the
    run's from those that are not.  A NEAR night's north file goes into the reducer's provenance on its own.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line, its run directory resolved.

    Returns
    -------
    inputs : list of dict
        One per file or directory of :data:`DATA_INPUT_OPTIONS`: ``option``, ``path``, ``sha1`` (None
        for a directory), ``given`` (typed on this command line, rather than restored from the run's
        record) and ``run_record`` (True when the run's command line names the same path under that
        option, False when it names others, None without a record).  A word such as ``--psf airy`` is
        not a file and is left out.
    """
    given = _explicit_dests(getattr(a, "_argv", None))
    rec = _recorded_data_args(a.run_dir) if getattr(a, "run_dir", None) else None

    def paths(v) -> List[str]:
        return [os.path.abspath(os.path.expanduser(str(x))) for x in ([v] if isinstance(v, str) else (v or []))]
    out: List[Dict[str, Any]] = []
    for dest in DATA_INPUT_OPTIONS:
        ran = set(paths(getattr(rec, dest, None))) if rec is not None else None
        for path in paths(getattr(a, dest, None)):
            if os.path.isfile(path):
                sha = _file_sha1(path)
            elif os.path.isdir(path):
                sha = None
            else:
                continue
            out.append({"option": "--" + dest.replace("_", "-"), "path": path, "sha1": sha, "given": dest in given,
                        "run_record": None if ran is None else path in ran})
    return out


def _fill_from_registry(a, argv=None) -> None:
    """Make ``klip-tpe resume`` work with no arguments, from the command line the run recorded when it started.

    The data root and the rest of what the reducer needs come from the newest record of the run that
    carries a data root, each option only where this command line does not type it.
    ``a._record_argv`` gets the complete command line this resume runs, for the record.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line, changed in place.
    argv : sequence of str or None, default None
        This command line, for :func:`_explicit_dests`.

    Returns
    -------
    a : argparse.Namespace
        Changed in place, each option restored from the record and ``_record_argv`` set to the command
        line this resume runs.

    Raises
    ------
    SystemExit
        If the run is still running.
    """
    from .registry import known_runs
    import shlex
    need_root = not getattr(a, "root", None)
    want = str(getattr(a, "run_dir", "last") or "last").strip().lower()
    if not need_root and want not in ("last", "latest", "newest"):
        return
    runs = known_runs(root=(a.root[0] if isinstance(a.root, (list, tuple)) else a.root))
    if want in ("last", "latest", "newest"):
        cand = [r for r in runs if r.get("argv") and r["exists"]] or [r for r in runs if r["exists"]]
        if not cand:
            return
        rec = cand[0]
        a.run_dir = rec["run_dir"]
    else:
        rec = next((r for r in runs if r["run_dir"] == os.path.abspath(a.run_dir)), None)
        if rec is None:
            return
    from .registry import lock_holder
    held = lock_holder(rec["run_dir"])
    if held is not None or rec["state"] in ("running", "stalled"):
        why = ("its lock is held" + (f" by pid {held}" if held else "") if held is not None else
               f"{len(rec['pids'])} process(es) run it")
        age = "" if rec.get("age") is None else f", last wrote {rec['age']:.0f}s ago"
        raise SystemExit(
            f"{os.path.basename(rec['run_dir'])} is still running ({why}{age}).\n"
            f"Resuming it now would put two writers on the same directory.\n"
            f"  klip-tpe runs                      see what is running\n"
            f"  klip-tpe runs --stop {rec['run_dir']}   stop it first")
    if not need_root:
        return
    # The newest entry is not always the useful one: a resume that took its root from here
    # records only what was typed, so a run resumed twice would inherit an entry with no
    # root in it.  Walk back until one carries the data root, preferring the newest that
    # does -- a run restarted against moved data must still resume against the new location.
    from .registry import records_for
    import contextlib
    import io
    prev = unknown = None
    head = "near"
    rest: list = []
    names = _subcommands()
    for cand_rec in records_for(rec["run_dir"]) or ([rec] if rec.get("argv") else []):
        found = _record_command(cand_rec.get("argv") or [], names)
        if found is None:
            continue
        try:
            rest = _without_run_dir(found[1])          # the subcommand's arguments, less the run directory
            # re-read it as the subcommand that created the run: a `near` command line
            # carries options `resume` does not define, and parse_known_args tolerates
            # flags that have since been renamed or removed.  A line that still fails says
            # so on stderr, which the probe keeps quiet
            head = found[0]
            with contextlib.redirect_stderr(io.StringIO()):
                cand, unk = _build_parser().parse_known_args([head, "--run-dir", a.run_dir] + rest)
        except SystemExit:
            continue
        except Exception:
            continue
        if getattr(cand, "root", None):
            prev, unknown = cand, unk
            break
    if prev is None:
        return
    if unknown:
        print("  (ignoring options this version no longer has: "
              + " ".join(unknown[:6]) + (" ..." if len(unknown) > 6 else "") + ")")
    # what this resume should itself put on the record: the complete command line it is
    # actually running, so the history stops degrading with every resume
    a._record_argv = [sys.argv[0], head, "--run-dir", a.run_dir] + rest
    given = _explicit_dests(argv)
    restored = []
    for k in ("root", "nights", "instrument", "obj", "name", "binned", "frames",
              "crop_half", "parang_sign", "pre_bin", "cube", "angles", "psf",
              "pxscale", "lam", "diam", "ref_cube", "names", "star_flux",
              "workers", "pool", "known", "no_library", "fast", "n_min_ref",
              "truenorth", "fwhm_px", "metric", "backend", "forbidden_pa", "r_ee", "angle_sign",
              "no_tags", "ales_target", "ales_ref", "ales_groups", "ales_channels", "ales_only",
              "ales_max_excluded", "ales_prefer_um", "ales_representative", "ales_angle_offset",
              "ales_tag_r_in", "ales_cache", "ales_selection", "ales_reflib", "ales_ref_bin",
              "ales_reflib_science", "ales_sdi", "ales_sdi_cap", "ales_sdi_lenders", "bin_min", "bin_max",
              "ales_dataset", "ales_nights", "cube_name", "subtract_sources", "subtract_line", "inject_sources",
              "mask_line", "drop_frames"):
        if k in given:                     # the user said so on this command line
            continue
        v = getattr(prev, k, None)
        if v is None or v == getattr(a, k, None):
            continue
        setattr(a, k, v)
        restored.append(k)
    if restored:
        print("  restored from the record: "
              + ", ".join(f"--{k.replace('_', '-')} {getattr(a, k)}" for k in restored[:6])
              + (" ..." if len(restored) > 6 else ""))
    print(f"resume: {a.run_dir}")


def cmd_runs(a):
    """Run ``klip-tpe runs``, which lists the runs on record and stops those asked.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.
    """
    from .registry import format_table, known_runs, stop_run
    root = a.root[0] if isinstance(a.root, (list, tuple)) else a.root
    runs = known_runs(root=root)
    targets = []
    if a.stop_all:
        targets = [r for r in runs if r["pids"]]
    elif a.stop_stale:
        targets = [r for r in runs if r["state"] == "orphaned"]
    elif a.stop:
        # a path stops that run alone, and a bare name the one run of that name, never runs of the same
        # name in other folders
        from .registry import runs_named
        for x in a.stop:
            hit = runs_named(x, runs)
            if not hit:
                print(f"  {x}: no such run on record")
            elif len(hit) > 1:
                print(f"  {x}: {len(hit)} runs have that name, so none was stopped.  Give the path of the one "
                      f"to stop:")
                for r in hit:
                    print(f"    klip-tpe runs --stop {r['run_dir']}   ({r['state']}, {len(r['pids'])} process(es))")
            else:
                targets += [r for r in hit if r not in targets]
    if targets:
        print(f"stopping {len(targets)} run(s):")
        for r in targets:
            stop_run(r["run_dir"])
        runs = known_runs(root=root)
    print(format_table(runs))


def cmd_resume(a):
    """Run ``klip-tpe resume``, which restarts a run from its checkpoint.

    A failure to read the run record does not stop the resume, but a run still running does.  ``--batch``
    changes the trials in flight from here on (:meth:`klip_tpe.runner.Runner.set_batch`), ``--fm-preview``
    or ``--no-fm-preview`` the KLIP-FM preview at each new best (:meth:`klip_tpe.runner.Runner.set_fm_preview`),
    and ``--score-threads`` the most reduction threads scoring draws at once
    (:meth:`klip_tpe.runner.Runner.set_score_threads`).

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.
    """
    from .runner import Runner
    try:
        _fill_from_registry(a, getattr(a, "_argv", None))
    except SystemExit:
        raise                      # "that run is still going" is a real refusal
    except Exception as exc:       # bookkeeping must never stand between you and a resume
        print(f"  (could not read the run record: {exc!r}; carrying on with what was given)")
    _resolve_run_dir(a)
    # record the command line this resume resolved to, not the one that was typed, so the
    # next resume inherits an entry that still carries the data root
    _register(a.run_dir, getattr(a, "_record_argv", None))
    _klip_gram_for_run(a)
    _card_for_run(a)
    _data_edits_for_run(a)
    _constants_for_run(a)
    red, objective, sampler, guard, thr = _near_objects(a)
    r = Runner.resume(a.run_dir, red, objective, sampler, project=guard, throughput_fn=thr)
    if getattr(a, "batch", None) is not None:
        r.set_batch(a.batch)
    if getattr(a, "fm_preview", None) is not None:
        r.set_fm_preview(a.fm_preview)
    if getattr(a, "score_threads", None) is not None:
        r.set_score_threads(a.score_threads)
    r.callbacks = _callbacks(a)
    r.run()


def cmd_reproduce(a):
    """Run ``klip-tpe reproduce``, which reproduces a run from its records into a directory of its own.

    The data arguments come from the run's record, as for ``resume``, and so do its cards (``card.json``),
    which nothing here writes to.  Each search trial's configuration, draws and cards' shares, each
    annulus' calibration and re-calibrations, and the generator's state at each validation come from the
    run's files (:meth:`klip_tpe.runner.Runner.reproduce`).  The log and ``reproduce_report.json`` say how each
    score and each winner compare with the records.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    a : argparse.Namespace
        Its settings restored from the run's records, and its ``run_dir`` the reproduction's.
    out : directory
        The reproduction, with ``reproduce_report.json`` (:meth:`klip_tpe.runner.Runner.reproduce`).

    Raises
    ------
    SystemExit
        If the run cannot be reproduced, or the output directory holds a run.
    """
    from .runner import Runner
    try:
        _fill_from_registry(a, getattr(a, "_argv", None))
    except SystemExit:
        raise
    except Exception as exc:       # the record is a convenience here too
        print(f"  (could not read the run record, {exc!r}, so the command line's arguments are taken as they are)")
    _resolve_run_dir(a)
    src = os.path.abspath(a.run_dir)
    out = os.path.abspath(a.out) if a.out else src.rstrip(os.sep) + "_reproduced"
    _klip_gram_for_run(a, record=False)
    _card_for_run(a, record=False)
    _data_edits_for_run(a)
    _constants_for_run(a)
    red, objective, sampler, guard, thr = _near_objects(a)
    if hasattr(red, "card_on_ready"):
        red.card_on_ready = None              # the run's card.json is only read
    try:
        r = Runner.reproduce(src, out, red, objective, sampler, project=guard, throughput_fn=thr, batch=a.batch)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(f"reproduce: {exc}")
    a.run_dir = out
    r.callbacks = _callbacks(a)
    r.run()
    print(f"reproduce: {out}, compared with the records in {os.path.join(out, 'reproduce_report.json')}")


def cmd_extend(a):
    """Run ``klip-tpe extend``, which reopens a run with new totals of evaluations per annulus.

    A total of 0 or less leaves its annulus untouched, one at most the annulus' count re-validates it
    only, and a larger one goes on with its search.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.
    """
    from .runner import Runner
    _resolve_run_dir(a)
    _klip_gram_for_run(a)
    _card_for_run(a)
    _data_edits_for_run(a)
    _constants_for_run(a)
    red, objective, sampler, guard, thr = _near_objects(a)
    Runner.extend(a.run_dir, red, objective, sampler, a.n_iter, project=guard, throughput_fn=thr)


def cmd_fit_chain(a):
    """Run ``klip-tpe fit-chain``, which fits a chain of point sources to a finished run's final image.

    The chain's node values, a line through the star from ``--chain`` or ``--line-nodes``, are fitted
    through the run's winners (:mod:`klip_tpe.chainfit`) and written to ``--out``, by default beside
    the run.  With
    ``--per-night`` each night gets its own amplitude of the fitted chain.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Raises
    ------
    SystemExit
        If both or neither of ``--chain`` and ``--line-nodes`` are given, a file cannot be read, or the
        fit fails.
    """
    from .chainfit import fit_chain, fit_per_night, line_basis, read_chain, read_line_nodes
    from .runner import Runner
    try:
        _fill_from_registry(a, getattr(a, "_argv", None))
    except SystemExit:
        raise
    except Exception as exc:
        print(f"  (could not read the run record: {exc!r}; carrying on with what was given)")
    _resolve_run_dir(a)
    _klip_gram_for_run(a, record=False)    # the run directory is only read
    _data_edits_for_run(a)
    _constants_for_run(a)
    if bool(a.chain) == bool(a.line_nodes):
        raise SystemExit("fit-chain needs one of --chain FILE and --line-nodes FILE")
    spec = None
    if a.chain:
        try:
            labels, nodes = read_chain(a.chain)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"--chain: {exc}")
    else:
        try:
            spec = read_line_nodes(a.line_nodes)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"--line-nodes: {exc}")
    red, objective, sampler, guard, thr = _near_objects(a)
    if spec is not None:
        first = _first_partition(red)
        labels, nodes = line_basis(spec, first.model, first.pxscale, tuple(first.data.cube.shape[-2:]),
                                   fallback=first.fallback)
    line_pa = a.line_pa if a.line_pa is not None else (spec["pa"] if spec is not None else None)
    r = Runner.resume(a.run_dir, red, objective, sampler, project=guard, throughput_fn=thr)
    masks = [(m[0], m[1], m[2] if m[2] > 0 else None) for m in (a.mask or [])]
    rho_range = tuple(a.rho_range) if getattr(a, "rho_range", None) else None
    out = a.out or os.path.abspath(a.run_dir).rstrip(os.sep) + "_chainfit"
    try:
        fit_chain(r, nodes, labels, line_pa=line_pa, halfwidth_px=a.halfwidth, masks=masks,
                  mask_known=not a.no_mask_known, candidate_tiers=a.mask_candidates or "", out_dir=out,
                  line_spec=spec, rho_range=rho_range)
        if a.per_night:
            from .injection import read_sources
            print("  one amplitude per night for the fitted chain:")
            fit_per_night(r, read_sources(os.path.join(out, "chain_fitted.txt")), line_pa=line_pa,
                          halfwidth_px=a.halfwidth, masks=masks, mask_known=not a.no_mask_known, out_dir=out,
                          rho_range=rho_range)
    except ValueError as exc:
        raise SystemExit(f"fit-chain: {exc}")


def cmd_rereduce(a):
    """Run ``klip-tpe rereduce``, which reduces a finished run's winners again on other frames, beside the run.

    The frames may have a line subtracted or planets added (:func:`_data_edits_for_rereduce`).  The
    final stitch at the run's weights, its S/N map and the final verify follow
    (:meth:`klip_tpe.runner.Runner.rereduce`), and ``--base-winners`` takes other configurations as the
    winners of some annuli.  The data files read go on the record with their SHA-1 (:func:`_data_inputs`).

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Raises
    ------
    SystemExit
        If ``--base-winners`` cannot be read, ``--out`` already holds a re-reduction without
        ``--overwrite``, or the re-reduction fails.
    """
    from .runner import Runner
    try:
        _fill_from_registry(a, getattr(a, "_argv", None))
    except SystemExit:
        raise
    except Exception as exc:
        print(f"  (could not read the run record: {exc!r}; carrying on with what was given)")
    _resolve_run_dir(a)
    _klip_gram_for_run(a, record=False)    # the run directory is only read
    _data_edits_for_rereduce(a)
    _constants_for_run(a)
    vs = _sources_file(a.verify_sources, "--verify-sources") if a.verify_sources else None
    winners = None
    if getattr(a, "base_winners", None):
        from .refine import read_picks, resolve_picks
        try:
            picks = read_picks(a.base_winners, a.run_dir, one_per_annulus=True)
            winners = {p.annulus: e for p, e in resolve_picks(a.run_dir, picks)}
        except (OSError, ValueError) as exc:
            raise SystemExit(f"rereduce: --base-winners: {exc}")
    tail = "_composite" if winners else "_rereduce"
    out = os.path.abspath(a.out or (os.path.abspath(a.run_dir).rstrip(os.sep) + tail))
    if os.path.exists(os.path.join(out, "rereduce.json")) and not a.overwrite:
        raise SystemExit(f"{out} already holds a re-reduction (rereduce.json): give --out another directory, or "
                         f"--overwrite")
    red, objective, sampler, guard, thr = _near_objects(a)
    r = Runner.resume(a.run_dir, red, objective, sampler, project=guard, throughput_fn=thr, same_frames=False)
    if getattr(a, "verify_snr", None):
        # the re-reduction's verify, in place of the run's own (the run directory is only read)
        print(f"  verify: --verify-snr {a.verify_snr}, the run's own is {r.cfg.verify_snr}")
        r.cfg.verify_snr = a.verify_snr
    _stitch_blend_for_run(a, r)
    _verify_position_for_run(a, r)
    _nan_rules_for_run(a, r)
    try:
        r.rereduce(out, verify_sources=vs, verify=not a.no_verify,
                   stitch_injections=getattr(a, "stitch_injections", None),
                   overlap_pads=getattr(a, "overlap_pads", None), winners=winners, inputs=_data_inputs(a))
    except ValueError as exc:
        raise SystemExit(f"rereduce: {exc}")


def cmd_rescore(a):
    """Run ``klip-tpe rescore``, which scores candidates for annuli of a finished run on its stitch.

    The other annuli stay at the run's winners, and the candidates of other runs of the same setup
    enter too (:func:`klip_tpe.refine.rescore`).  The runs are only read, and the log also goes to
    ``rescore.log`` in ``--out``.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    rescore.log : file
        The log, appended in ``--out``, beside the re-score's reports (:func:`klip_tpe.refine.rescore`).

    Raises
    ------
    SystemExit
        If a picks file cannot be read or the re-score fails.
    """
    from .refine import parse_annuli, rescore
    from .runner import Runner
    try:
        _fill_from_registry(a, getattr(a, "_argv", None))
    except SystemExit:
        raise
    except Exception as exc:
        print(f"  (could not read the run record: {exc!r}; carrying on with what was given)")
    _resolve_run_dir(a)
    _klip_gram_for_run(a, record=False)    # the run directory is only read
    _data_edits_for_rereduce(a)
    _constants_for_run(a)
    out = os.path.abspath(a.out or (os.path.abspath(a.run_dir).rstrip(os.sep) + "_rescore"))
    red, objective, sampler, guard, thr = _near_objects(a)
    r = Runner.resume(a.run_dir, red, objective, sampler, project=guard, throughput_fn=thr, same_frames=False)
    if getattr(a, "verify_snr", None):
        print(f"  verify: --verify-snr {a.verify_snr}, the run's own is {r.cfg.verify_snr}")
        r.cfg.verify_snr = a.verify_snr
    _stitch_blend_for_run(a, r)
    _verify_position_for_run(a, r)
    _nan_rules_for_run(a, r)
    logf = None
    if not a.plan:
        os.makedirs(out, exist_ok=True)
        logf = open(os.path.join(out, "rescore.log"), "a")

    def log(msg: str) -> None:
        print(msg, flush=True)
        if logf is not None:
            logf.write(msg + "\n")
            logf.flush()

    try:
        from .refine import read_picks
        known = list(a.entrants_from or [])
        bw = cand = None
        if getattr(a, "base_winners", None):
            bw = read_picks(a.base_winners, a.run_dir, known, r.cfg.nann, one_per_annulus=True)
        if getattr(a, "candidates", None):
            cand = read_picks(a.candidates, a.run_dir, known, r.cfg.nann)
        rescore(r, a.entrants_from or [], out, annuli=parse_annuli(a.annuli, r.cfg.nann), n_draws=a.draws,
                top=a.top, seed=a.seed, target=(float(a.target[0]), float(a.target[1])), n_cal=a.n_cal,
                window=a.window, overlap_pads=a.overlap_pads, plan=a.plan, card=a.card,
                sources_per_tile=a.sources_per_tile, clear_fwhm=a.clear_fwhm, base_winners=bw, candidates=cand,
                draws_from=getattr(a, "draws_from", None), tiles=getattr(a, "tiles", None), log=log)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"rescore: {exc}")
    finally:
        if logf is not None:
            logf.close()


def cmd_elect(a):
    """Run ``klip-tpe elect``, the final-image grid on a finished run.

    Each annulus' finalists, the run's own and those of other runs of the same setup, are elected again
    on single injections measured on the run's stitch (:func:`klip_tpe.final_grid.run_final_grid`), and
    the elected winners' final products and curve go to ``--out`` (:func:`klip_tpe.final_grid.elect_products`).
    ``--overlap-pads`` and ``--no-overlap-pads`` set the stitch the election, the curve and the products
    read, and ``--stitch-injections`` the products' injected reductions, as ``rereduce`` takes them.  The
    runs are only read, and the log also goes to ``elect.log`` in ``--out``.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    elect.log : file
        The log, appended in ``--out``, beside the elected winners' products and curve.

    Raises
    ------
    SystemExit
        If a setting is out of range or the stage fails.
    """
    from .final_grid import FinalGridConfig, elect_products, run_final_grid, run_weights
    from .runner import Runner
    try:
        _fill_from_registry(a, getattr(a, "_argv", None))
    except SystemExit:
        raise
    except Exception as exc:
        print(f"  (could not read the run record: {exc!r}; carrying on with what was given)")
    _resolve_run_dir(a)
    _klip_gram_for_run(a, record=False)    # the run directory is only read
    _data_edits_for_rereduce(a)
    _constants_for_run(a)
    out = os.path.abspath(a.out or (os.path.abspath(a.run_dir).rstrip(os.sep) + "_elect"))
    fc = FinalGridConfig(mode="on", n_pa=a.pa, sep_step_fwhm=a.step, cover_fwhm=a.cover, z=a.z, sweeps=a.sweeps,
                         finalists=a.finalists, target=(float(a.target[0]), float(a.target[1])), n_cal=a.n_cal,
                         curve_snr=a.curve)
    try:
        fc.check()
    except ValueError as exc:
        raise SystemExit(f"elect: {exc}") from None
    red, objective, sampler, guard, thr = _near_objects(a)
    r = Runner.resume(a.run_dir, red, objective, sampler, project=guard, throughput_fn=thr, same_frames=False)
    _stitch_blend_for_run(a, r)
    _verify_position_for_run(a, r)
    _nan_rules_for_run(a, r)
    logf = None
    if not a.plan:
        os.makedirs(out, exist_ok=True)
        logf = open(os.path.join(out, "elect.log"), "a")

    def log(msg: str) -> None:
        print(msg, flush=True)
        if logf is not None:
            logf.write(msg + "\n")
            logf.flush()

    try:
        pads = getattr(a, "overlap_pads", None)
        rec = run_final_grid(r, out, config=fc, entrant_runs=a.entrants_from or [],
                             weights=run_weights(r.run_dir, r.cfg.nann), window=a.window, plan=a.plan, card=a.card,
                             overlap_pads=pads, log=log)
        if not a.plan and not a.no_products:
            elect_products(r, rec, out, log=log, overlap_pads=pads,
                           stitch_injections=getattr(a, "stitch_injections", None))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"elect: {exc}")
    finally:
        if logf is not None:
            logf.close()


def _set_params(items) -> Dict[str, Any]:
    """Read ``--set KEY=VALUE`` items into reduction parameters.

    A value reads as an int, a float, true or false, none, or else as text.

    Parameters
    ----------
    items : sequence of str
        The items, each ``KEY=VALUE``.

    Returns
    -------
    params : dict
        The parameters, in the order given.

    Raises
    ------
    ValueError
        If an item has no ``=`` or an empty key.
    """
    out: Dict[str, Any] = {}
    for item in items:
        key, eq, val = str(item).partition("=")
        key, val = key.strip(), val.strip()
        if not eq or not key:
            raise ValueError(f"--set {item!r}: give KEY=VALUE")
        low = val.lower()
        if low in ("true", "false"):
            out[key] = low == "true"
        elif low in ("none", "null"):
            out[key] = None
        else:
            try:
                out[key] = int(val)
            except ValueError:
                try:
                    out[key] = float(val)
                except ValueError:
                    out[key] = val
    return out


def cmd_extract(a):
    """Run ``klip-tpe extract``, a known companion's position and contrast, with uncertainties, from a finished run.

    The run's runner is resumed as ``elect`` resumes it, and :func:`klip_tpe.extract.extract_companion`
    fits the companion, with the elected winner of the annulus that holds it unless ``--annulus`` or
    ``--config`` names another configuration.  What it finds goes to ``--out``
    (:func:`klip_tpe.extract.write_extract`), and the log to ``extract.log`` there.  The run is only read.
    The live dashboard (:class:`klip_tpe.extract_display.ExtractDisplay`) draws into ``steps/`` there
    unless ``--no-display`` is given.  ``--render DIR`` draws the dashboard of a finished extraction instead
    (:func:`klip_tpe.extract_display.render_saved`), with no fit.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Returns
    -------
    extract.log : file
        The log, appended in ``--out``, beside the extraction's files (:func:`klip_tpe.extract.write_extract`).

    Raises
    ------
    SystemExit
        If a setting is out of range or missing, the run's frames had a source near the start taken out,
        ``--render`` names no extraction, or the step fails.
    """
    from .extract import ExtractConfig, extract_companion, write_extract
    from .runner import Runner
    if a.render:
        from .extract_display import render_saved
        if not os.path.exists(os.path.join(a.render, "extract_summary.json")):
            raise SystemExit(f"extract: {a.render} holds no finished extraction (no extract_summary.json)")
        render_saved(a.render, every=a.display_every or 10, reference=a.reference, log=print)
        return
    if a.rho is None or a.pa is None or a.contrast is None:
        raise SystemExit("extract: --rho, --pa and --contrast are required, but with --render")
    try:
        _fill_from_registry(a, getattr(a, "_argv", None))
    except SystemExit:
        raise
    except Exception as exc:
        print(f"  (could not read the run record: {exc!r}, carrying on with what was given)")
    _resolve_run_dir(a)
    _klip_gram_for_run(a, record=False)    # the run directory is only read
    _data_edits_for_rereduce(a)
    _constants_for_run(a)
    cfg = ExtractConfig(box_rho_as=a.box_rho, box_pa_deg=a.box_pa, box_contrast=(float(a.box_contrast[0]),
                        float(a.box_contrast[1])), patch_fwhm=a.patch, n_init=a.n_init, n_iter=a.n_iter,
                        gamma=a.gamma, ncand=a.ncand, explore_frac=a.explore, best_frac=a.best_frac, nref=a.nref,
                        n_fakes=a.fakes, fake_iter=a.fake_iter, per_group=not a.no_groups,
                        group_positions=a.group_positions, group_iter=a.group_iter, group_box=a.group_box,
                        group_fake_iter=a.group_fake_iter, inject_interp=a.extract_interp, seed=a.seed)
    try:
        cfg.check()
        overrides = _set_params(getattr(a, "set_params", None) or [])
    except ValueError as exc:
        raise SystemExit(f"extract: {exc}") from None
    if not (a.rho > 0 and a.contrast > 0):
        raise SystemExit("extract: --rho and --contrast must be positive")
    if getattr(a, "subtract_sources", None):
        for src in _sources_file(a.subtract_sources):
            d_as = math.hypot(src.rho * math.cos(math.radians(src.theta)) - a.rho * math.cos(math.radians(a.pa)),
                              src.rho * math.sin(math.radians(src.theta)) - a.rho * math.sin(math.radians(a.pa)))
            if d_as < 0.5 * a.rho and d_as < 0.5:
                raise SystemExit(f"extract: the run's frames had a source at rho {src.rho:g}\", pa {src.theta:g} deg "
                                 f"taken out (--subtract-sources {a.subtract_sources}), {d_as:.3f}\" from the start.  "
                                 f"Give --subtract-sources a list without it to fit it.")
    label = a.label or "companion"
    base = os.path.abspath(a.run_dir).rstrip(os.sep)
    out = os.path.abspath(a.out or (base + "_extract" + (f"_{a.label}" if a.label else "")))
    red, objective, sampler, guard, thr = _near_objects(a)
    r = Runner.resume(a.run_dir, red, objective, sampler, project=guard, throughput_fn=thr, same_frames=False)
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "extract.log"), "a")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    r.log = log                            # the run's own log is only read
    disp = None
    if a.display:
        from .extract_display import ExtractDisplay
        from .injection import injected_model
        from .metrics import Source

        def psf_fn(rho, pa, shape, red=r.reducer, interp=cfg.inject_interp):
            return injected_model(red, [Source(float(rho), float(pa), 1.0)], shape, interp=interp)

        disp = ExtractDisplay(out, label=label, every=a.display_every or 1, reference=a.reference, psf_fn=psf_fn,
                              log=log)
    try:
        found = extract_companion(r, a.rho, a.pa, a.contrast, annulus=None if a.annulus is None else a.annulus - 1,
                                  evaluation=a.config, config=cfg, params=overrides or None, log=log, progress=disp)
        files = write_extract(found, out, label=label)
        with open(files["summary_txt"]) as f:
            log(f.read().rstrip())
        log(f"extract: wrote {len(files)} files to {out}")
    except ValueError as exc:
        raise SystemExit(f"extract: {exc}") from None
    finally:
        if disp is not None:
            disp.close()
        logf.close()


def cmd_replay(a):
    """Run ``klip-tpe replay``, which reduces again a sample of the evaluations in the IDL predecessor's log.

    The ``--n`` evaluations are spread over the log by score, and each is scored through the Python
    objective.  The results go to ``replay.json`` in the run directory, with a summary printed.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.
    """
    import numpy as np
    from .idl_replay import read_idl_log, replay, summarize
    from .instruments import near
    from .runner import CalibrationConfig, RunConfig, Runner
    _idl_constants(a)
    red, objective, sampler, guard, thr = _near_objects(a)
    log = read_idl_log(a.idl_log)
    space = near.make_space(red, k_klip_max=a.k_max, anglemax_hi=a.anglemax_hi)
    if space.names != log.names:
        print("WARNING: space names differ from the IDL log header; mapping by name where possible")
    cfg = RunConfig(ann_edges=a.ann_edges, n_iter=1, n_init=1, seed=a.seed, contrast0=a.contrast,
                    calibration=CalibrationConfig(forced=[a.contrast]),
                    edge_padding="all", bin_tail="keep")      # the IDL predecessor's zones and bins
    r = Runner(red, space, objective, sampler, cfg, a.run_dir, throughput_fn=thr, log=lambda s: None)
    r.contrast = a.contrast
    fin = np.flatnonzero(np.isfinite(log.score))
    o = fin[np.argsort(log.score[fin])]
    pick = sorted(set(int(i) for i in list(o[np.linspace(0, len(o) - 1, a.n).astype(int)])))
    res = replay(r, log, pick, out_path=os.path.join(a.run_dir, "replay.json"), n_repeat=a.repeat)
    print(json.dumps(summarize(res), indent=1))


def cmd_testbed(a):
    """Run ``klip-tpe testbed``, which compares the TPE density models on a synthetic problem.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.  The results go to ``--out`` as JSON when it is given.

    Returns
    -------
    out : file
        The results as JSON at ``--out``, when it is given.
    """
    from .testbed import compare_density_models
    out = compare_density_models(nblock=a.nblock, bdim=a.bdim, n_iter=a.n_iter, n_init=a.n_init, nseed=a.nseed,
                                 noise=a.noise, ridge=a.ridge, transposed=a.transposed, pbest=a.pbest)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


def cmd_plots(a):
    """Run ``klip-tpe plots``, which draws and saves a run's plots (:func:`klip_tpe.plots.plot_all`).

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.
    """
    from .plots import plot_all
    figs = plot_all(a.run_dir, save=True)
    print("wrote", ", ".join(sorted(figs)))


def cmd_render(a):
    """Run ``klip-tpe render``, which draws every evaluation's panel after the fact.

    The live display skips a panel whenever the last one is still being drawn, so the window shows the
    present instead of falling behind, and says so with a pointer here.  The run's log
    and its per-evaluation crops hold everything a panel needs, so the complete set can be drawn
    afterwards.  It goes into its own directory, ``steps_rebuilt`` by default, because the live
    ``steps/`` also holds the calibration and validation frames this cannot redraw, and renumbering
    over them would leave the two sets interleaved.  With ``--with-data`` each frame's injected-PSF
    model is drawn from the run's frames (:func:`_injected_model_fn`), and a movie follows unless
    ``--no-movie``.  ``--pdf-every`` writes the step PDFs too, which the live display skips while a
    panel is being drawn.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Raises
    ------
    SystemExit
        If the run directory does not exist.
    """
    from .display import render_steps
    if not os.path.isdir(a.run_dir):
        raise SystemExit(f"no run directory {a.run_dir}")
    out = a.out or os.path.join(a.run_dir, "steps_rebuilt")
    annuli = None if not a.annulus else [int(k) - 1 for k in a.annulus]
    fn = _injected_model_fn(a) if getattr(a, "with_data", False) else None
    pdf_every = max(int(getattr(a, "pdf_every", 0) or 0), 0)
    t0 = time.time()
    paths = render_steps(a.run_dir, annuli=annuli, every=a.every, dpi=a.dpi, out_dir=out,
                         movie=not a.no_movie, movie_dir=out, inj_model_fn=fn,
                         stitch_scale=getattr(a, "stitch_scale", None), pdf_every=pdf_every)
    print(f"wrote {len(paths)} panels to {out}")
    if pdf_every:
        import glob
        pdfs = [f for f in glob.glob(os.path.join(out, "annulus*", "eval_*_panel.pdf")) if os.path.getmtime(f) >= t0 - 1]
        print(f"wrote {len(pdfs)} step PDFs to {os.path.join(out, 'annulusNN')}")
    gif = os.path.join(out, "opt_steps.gif")
    if not a.no_movie and paths and os.path.exists(gif):
        print(f"movie: {gif}")


#: run_setup.json's reducer name -> the CLI's --instrument
_RUN_INSTRUMENTS = {"near": "near", "ales": "ales", "nomic": "nomic", "generic": "generic"}


def _run_setup_reducer(run_dir) -> Dict[str, Any]:
    """Return ``run_setup.json``'s reducer record of a run directory.

    Parameters
    ----------
    run_dir : str
        The run directory.

    Returns
    -------
    record : dict
        The record, empty when the file is missing or unreadable.
    """
    import json
    try:
        with open(os.path.join(str(run_dir), "run_setup.json")) as f:
            return dict(json.load(f).get("reducer") or {})
    except (OSError, ValueError, TypeError):
        return {}


def _run_instrument(run_dir) -> Optional[str]:
    """Return the ``--instrument`` a run was made with, from its ``run_setup.json``.

    Parameters
    ----------
    run_dir : str
        The run directory.

    Returns
    -------
    instrument : str or None
        The instrument, from the reducer's name, else its provenance, None when the record does not say.
    """
    rec = _run_setup_reducer(run_dir)
    name = str(rec.get("name") or "").lower()
    if name in _RUN_INSTRUMENTS:
        return _RUN_INSTRUMENTS[name]
    inst = str(((rec.get("provenance") or {}).get("instrument")) or "").lower()
    return inst if inst in _RUN_INSTRUMENTS else None


def _injected_model_fn(a):
    """Return the injected-PSF model of ``render --with-data``, built on the run's reducer.

    The reducer is built from the data arguments as ``rereduce`` builds it, the ones left out filled
    from the run's record.  The instrument, the plate scale and the rotation library are the run's, from
    ``run_setup.json``.  The command refuses rather than take another instrument's defaults, and so does
    a run whose data arguments were never recorded (one started from a script), which the Python entry
    draws instead (:func:`klip_tpe.display.render_steps` with ``reducer=``).

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line, changed in place.

    Returns
    -------
    model_fn : callable
        Function ``fn(sources, shape)``, the injected-PSF model of ``sources``
        (:func:`klip_tpe.injection.injected_model`).
    a : argparse.Namespace
        Changed in place, its ``instrument`` and ``pxscale`` the run's where not typed, its ``rotate`` None, and its
        data edits and constants settled.
    klip_tpe.klip._ROT : dict
        Its ``backend`` the run's library (:func:`klip_tpe.klip.set_rotation_backend`).

    Raises
    ------
    SystemExit
        If the instrument is unknown or not the run's, the reducer cannot be built, or its plate scale
        is not the run's.

    Notes
    -----
    The refusal dates from a user's note of 2026-11-10.
    """
    from .injection import injected_model
    try:
        _fill_from_registry(a, getattr(a, "_argv", None))
    except SystemExit:
        raise
    except Exception as exc:
        print(f"  (could not read the run record: {exc!r}; carrying on with what was given)")
    given = _explicit_dests(getattr(a, "_argv", None))
    rec = _run_setup_reducer(a.run_dir)
    inst = _run_instrument(a.run_dir)
    script = ("this run did not record the data arguments it was made with (a run started from a script). "
              "Give them here, or draw from Python with the reducer the script built: "
              "klip_tpe.display.render_steps(run_dir, reducer=red, out_dir=...)")
    if "instrument" in given:
        if inst is not None and inst != a.instrument:
            raise SystemExit(f"render --with-data: the run was made with --instrument {inst} (run_setup.json), "
                             f"not {a.instrument}")
    elif inst is None:
        raise SystemExit("render --with-data: run_setup.json does not say which instrument made this run: give "
                         "--instrument and the data arguments, or " + script.split(". ", 1)[1])
    elif inst != getattr(a, "instrument", None):
        print(f"  --instrument {inst}, as run_setup.json records")
        a.instrument = inst
    px = rec.get("pxscale")
    if "pxscale" not in given and px is not None and a.instrument != "near":
        a.pxscale = float(px)                # NEAR's comes from its provenance (_constants_for_run)
    # the run's rotation library (RunConfig.rotation; scipy for a run recorded before it)
    from .klip import set_rotation_backend
    try:
        with open(os.path.join(str(a.run_dir), "run_setup.json")) as f:
            rot = (json.load(f).get("config") or {}).get("rotation")
    except (OSError, ValueError, TypeError):
        rot = None
    a.rotate = None                          # _near_objects is not to choose another
    set_rotation_backend(rot or "scipy")
    _klip_gram_for_run(a, record=False)    # the run directory is only read
    _data_edits_for_rereduce(a)
    _constants_for_run(a)
    try:
        red = _near_objects(a)[0]
    except SystemExit as exc:
        raise SystemExit(f"render --with-data: {exc}\n  {script}")
    if px is not None and abs(float(red.pxscale) - float(px)) > 1e-9 * max(abs(float(px)), 1.0):
        raise SystemExit(f"render --with-data: the reducer built here has {red.pxscale:g}\"/px, the run "
                         f"{float(px):g}\"/px (run_setup.json): its injected PSF would be drawn at another scale")
    print("  the run's frames loaded: each frame's injected-PSF model drawn from them")
    return lambda sources, shape: injected_model(red, sources, shape)


def cmd_compare(a):
    """Run ``klip-tpe compare``, which replays an IDL predecessor run's evaluations through the Python objective.

    The run may still be running.  Its new evaluations are synced
    (:class:`klip_tpe.idl_compare.LiveComparison`) into ``compare.txt`` in ``--out``, and the statistics
    of the agreement are printed.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.
    """
    from .idl_compare import LiveComparison
    from .runner import CalibrationConfig, RunConfig, Runner, ValidationConfig
    if getattr(a, "instrument", "near") in (None, "near"):
        _idl_constants(a)
    red, objective, sampler, guard, thr = _near_objects(a)
    space = build_near_space(red, a)
    space.project = guard
    cfg = RunConfig(ann_edges=list(a.ann_edges), n_iter=1, n_init=1, seed=a.seed, contrast0=a.contrast,
                    calibration=CalibrationConfig(forced=[a.contrast]), validation=ValidationConfig(n_top=1, n_valid=1),
                    fm_curve=False, save_fits=False, write_setup_files=False, param_verify=False,
                    edge_padding="all", bin_tail="keep")  # the IDL predecessor pads every zone edge, keeps a short bin
    r = Runner(red, space, objective, sampler, cfg, os.path.join(a.out, "_runner"), throughput_fn=thr,
               log=lambda s: None)
    r.contrast = a.contrast
    lc = LiveComparison(a.idl_run, r, a.out, annulus=a.annulus, n_repeat=a.repeat)
    if a.contrast_from_idl:
        pass                                            # LiveComparison already took it from run_setup.txt
    else:
        lc.contrast = a.contrast
        r.contrast = a.contrast
    n = lc.sync(max_new=a.max_new, stride=a.stride, offset=a.stride_offset)
    print(f"compared {n} new evaluations ({len(lc.rows)} total) -> {a.out}/compare.txt")
    st = lc.stats()
    if "pearson" in st:
        print(f"pearson {st['pearson']:.3f}  spearman {st['spearman']:.3f}  PY = {st['slope']:.3f} IDL + {st['offset']:.3f}"
              f"  median PY/IDL {st['median_ratio']:.3f}  top10 overlap {st.get('top10_overlap', float('nan')):.2f}")


def _add_run_args(p):
    """Add the search and protocol options shared by ``near`` and ``generic`` to a parser.

    Parameters
    ----------
    p : argparse.ArgumentParser
        The command's parser.
    """
    p.add_argument("--run-dir", default=None,
                   help="output directory (default: <root>/comb/opt/run_YYYYMMDD_HHMMSS, the IDL layout; "
                        "generic and ales: ./runs/run_...)")
    p.add_argument("--ann-edges", type=float, nargs="+", default=[0.0, 20.0])
    p.add_argument("--ann-extra", nargs="+", default=None, metavar="IN:OUT",
                   help="annuli beside those of --ann-edges, each IN:OUT px, which may overlap them, e.g. 6.85:16.16 "
                        "16.16:25.47. All are numbered by center and searched, validated and verified over their own "
                        "zones. Where annuli overlap, the stitch takes each radius from the annulus with the nearest "
                        "center (their tiles, in final_results.json and klip_stitched_params.txt). The per-annulus "
                        "lists of --n-iter, --n-init, --n-sources and --use-contrast follow the numbering by center. "
                        "The first three repeat their last entry past their end, and an annulus past the end of "
                        "--use-contrast is calibrated")
    p.add_argument("--n-iter", type=int, nargs="+", default=[200])
    p.add_argument("--n-init", type=int, nargs="+", default=[50])
    p.add_argument("--mode", default="tpe", choices=["tpe", "random", "grid"])
    # The CLI default follows RunConfig.blocks and the TPE class.  It said "partitions" until
    # 2026-10-08, a month after the package default moved to univariate (IDL addendum 2), so
    # any `klip-tpe near` / `generic` call without --blocks ran block-multivariate densities.
    p.add_argument("--blocks", default="univariate",
                   help="TPE density model: univariate (default; the IDL reference) | partitions | full")
    p.add_argument("--tpe-density", default=None, choices=["binned", "exact"],
                   help="how a TPE proposal sums its univariate densities. binned (the default) gathers the samples "
                        "on a grid, at the same cost at any history. exact sums over every sample, at a cost that "
                        "grows with the history. They give the same proposal but where two candidates differ by "
                        "less than the grid's error, 1e-5 of a density typically")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--contrast0", type=float, default=3e-5)
    p.add_argument("--use-contrast", type=float, nargs="+", default=None,
                   help="forced contrast per annulus, in the annuli's order (by center with --ann-extra). 0 calibrates "
                        "that annulus, and so does every annulus past the end of the list. Unlike --n-iter, the list "
                        "does not repeat its last entry"),
    p.add_argument("--cmax-cal", type=float, default=None)
    p.add_argument("--k-max", type=int, default=None)
    p.add_argument("--n-top", type=int, default=3)
    p.add_argument("--n-valid", type=int, default=8)
    p.add_argument("--n-rescore", type=int, default=None, metavar="N",
                   help="fresh trials for the elected winner, whose median is then its validated score "
                        "(default --n-valid, 0 with --from-idl-setup). The election picks the largest of noisy "
                        "medians, so the winner's median on its own draws is high. A lone candidate is not "
                        "re-scored. 0 reports the election's median, as the IDL does")
    p.add_argument("--validation-dedup", default=None, choices=["image", "vector"],
                   help="how validation candidates must differ. With image (the default) a configuration whose "
                        "clean image equals an earlier candidate's is skipped for the next. With vector (the "
                        "default with --from-idl-setup) only the parameter vectors must differ, as in the IDL")
    p.add_argument("--n-final", type=int, default=0, metavar="K",
                   help="a final round for a sharper election (default 0, off). The K candidates with the largest "
                        "validated medians are scored on --n-final-draws common draws, the same injections for "
                        "each, and the largest median there is elected. On common draws the candidates' scores "
                        "move together, so their medians' differences scatter far less than on draws of their "
                        "own. The run's own random draws are untouched. A run with the final-image grid on "
                        "(--final-grid, the default) leaves it to that stage, whose election replaces it")
    p.add_argument("--n-final-draws", type=int, default=200, metavar="M",
                   help="common draws of the final round (default 200)")
    p.add_argument("--contrast-grid", default=None, choices=["grid", "random", "off"],
                   help="the contrast curve after validation (default grid). One injected source per reduction at "
                        "the winner config, on a grid of separations and position angles (grid) or at random "
                        "positions (random), each iterated on its contrast to the target S/N. The noise rings leave "
                        "out the source, the known companions and their ADI sidelobes. off skips it")
    p.add_argument("--cg-pa", type=int, default=12, metavar="N", help="position angles per separation (default 12)")
    p.add_argument("--cg-samples", type=int, default=96, metavar="N",
                   help="positions with --contrast-grid random (default 96)")
    p.add_argument("--cg-step", type=float, default=1.0, metavar="FWHM",
                   help="separation step of the grid in FWHM (default 1)")
    p.add_argument("--cg-target", type=float, default=5.0, metavar="SNR", help="target S/N of the grid (default 5)")
    p.add_argument("--cg-precision", type=float, default=0.1, metavar="F",
                   help="how close to the target a position must come, as a fraction of it (default 0.1)")
    p.add_argument("--cg-snr", default="aperture", choices=["aperture", "matched"],
                   help="the grid's S/N: the IDL contrast generators' aperture photometry at the injected position "
                        "(aperture, the default) or the run's matched-filter Mawet S/N (matched)")
    p.add_argument("--cg-aperture", default="exact", choices=["exact", "whole"],
                   help="how the grid's aperture S/N sums an aperture: each pixel by its exact area inside it, as "
                        "the IDL contrast generators' aper /exact (exact, the default), or the whole pixels whose "
                        "centers lie inside, as runs made before 2026-11-25 do (whole), whose count moves with the "
                        "sub-pixel position")
    p.add_argument("--cg-sidelobe", default="off", choices=["off", "rotation", "fixed"],
                   help="the grid's noise ring. off (the default) skips the apertures within 1.5 FWHM of the source "
                        "and the known companions, as the IDL contrast generators skip the source and the aperture "
                        "each side. rotation also leaves out the arc the field rotation sweeps, capped by anglemax and "
                        "never under --cg-sidelobe-fwhm of arc, and fixed that width alone")
    p.add_argument("--cg-sidelobe-fwhm", type=float, default=2.0, metavar="FWHM",
                   help="the sidelobes' least half-width, in FWHM of arc (default 2)")
    p.add_argument("--final-grid", default=None, choices=["on", "off"],
                   help="the final-image grid after the searches (default on). Each annulus' finalists, the "
                        "configurations its validation scored, are elected again on single injections measured "
                        "on the stitch with the other annuli at their current winners, and the elected winners' "
                        "curve on a second grid becomes the run's contrast_curve.txt. It replaces --n-final")
    p.add_argument("--fg-pa", type=int, default=12, metavar="N",
                   help="position angles per separation of the final grid (default 12)")
    p.add_argument("--fg-step", type=float, default=1.0, metavar="FWHM",
                   help="the widest radial band of a tile per separation of the final grid, in FWHM (default 1). "
                        "Each tile has an odd number of separations, at least 3")
    p.add_argument("--fg-cover", type=float, default=0.5, metavar="FWHM",
                   help="how far beyond an annulus' part of the stitch a point still counts toward its election, "
                        "in FWHM (default 0.5)")
    p.add_argument("--fg-z", type=float, default=2.0, metavar="Z",
                   help="how many standard errors a finalist's mean paired gain must exceed to replace the "
                        "winner (default 2)")
    p.add_argument("--fg-sweeps", type=int, default=2, metavar="N",
                   help="sweeps of the election at most, inner to outer and back (default 2)")
    p.add_argument("--fg-finalists", type=int, default=0, metavar="N",
                   help="each run's finalists per annulus, its winner and its best by validated score (default 0, "
                        "every configuration its validation scored)")
    p.add_argument("--fg-entrants-from", nargs="*", default=[], metavar="RUN",
                   help="other finished runs of the same frames, annuli and search space whose finalists enter the "
                        "final grid too")
    p.add_argument("--fg-curve", default="grid", choices=["grid", "path_a", "off"],
                   help="how the final grid's curve is read: the contrast grid's S/N (grid, the default, the IDL "
                        "predecessor's aperture photometry unless --cg-snr says otherwise), the stitched verify's "
                        "(path_a), or no curve (off)")
    p.add_argument("--min-coverage", type=float, default=None, metavar="F",
                   help="for frames that hold NaN, such as beyond a detector's edge: the fewest of the frames, as a "
                        "fraction, that must hold data at a position for a source to be injected there and for the "
                        "noise to sample it (default 0.5, RunConfig.min_coverage). The run writes coverage.fits")
    p.add_argument("--inject-interp", default=None, choices=["linear", "cubic", "quintic"],
                   help="how each injected stamp goes to its sub-pixel position: linear, the IDL predecessor's "
                        "bilinear fshift, which spreads the stamp so an injected source has 6 to 9 %% less peak than "
                        "a real one at a FWHM of 2.5 to 3 px, or a cubic or quintic spline (default the reducer's, "
                        "linear, RunConfig.inject_interp, which a resume keeps)")
    p.add_argument("--sidelobes", default=None, choices=["farthest", "clean", "off"],
                   help="the noise rings of the search, calibration, validation, verify and candidates. off (the "
                        "default) skips the apertures within 1.5 FWHM of each injected source and known companion, "
                        "as every run before 2026-10-31 and the IDL did. farthest and clean also leave out the ADI "
                        "sidelobes of the sources and companions, +/- the data's PA coverage, and the source count "
                        "keeps 4 apertures outside them. Where fewer than 4 are left, farthest takes the 4 farthest "
                        "from the source and clean the clean reduction's ring. On NEAR this left 1 to 3 apertures "
                        "inside 0.93\" and one source a draw. The contrast grid has its own ring (--cg-sidelobe)")
    p.add_argument("--global-block", action="store_true", help="one parameter block for all nights")
    p.add_argument("--no-framesel", action="store_true")
    p.add_argument("--mean-sub", default=None, choices=["none", "spatial", "temporal", "both", "search"],
                   help="the KLIP's mean subtraction before the projection: none (the default, as every run before "
                        "2026-12-17 and the IDL predecessor), spatial (each frame's mean over the zone), temporal (the "
                        "references' mean frame) or both. search makes it a parameter of each block, one of the four, "
                        "searched with the rest. A resume keeps the run's own")
    p.add_argument("--no-selection", action="store_true", help="no drop1/drop2 night-selection dims")
    p.add_argument("--max-drop", type=int, default=2,
                   help="drop slots of the partition selection (2 = IDL drop1/drop2; more for nights x groups)")
    p.add_argument("--tag", default="none")
    p.add_argument("--from-idl-setup", default=None, metavar="RUN_SETUP_TXT",
                   help="mirror an IDL run's settings (annulus, budget, contrast, validation, TPE) for a matched Python run")
    _protocol_args(p)
    p.set_defaults(func=cmd_near)



def cmd_view(a):
    """Run ``klip-tpe view``, a live window on a run, running or finished, in a process of its own.

    The window shows the run's newest panel, the final grid's and the finished run's after the search, and
    under it what the run is doing (:func:`klip_tpe.viewer.view`).

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line.

    Raises
    ------
    SystemExit
        Always, with the viewer's exit status.
    """
    from .viewer import view
    raise SystemExit(view(run_dir=a.run_dir, root=a.root, interval=a.interval,
                          scale=a.window_scale, once=a.once))


class _Version(argparse.Action):
    """Action of ``--version``, which prints one unwrapped line, where argparse's own wraps a long path.

    Parameters
    ----------
    option_strings : sequence of str
        The option's strings.
    dest : str, default argparse.SUPPRESS
        The option's destination, none.
    default : object, default argparse.SUPPRESS
        The option's default, none.
    help : str or None, default None
        The option's help.
    """

    def __init__(self, option_strings, dest=argparse.SUPPRESS, default=argparse.SUPPRESS, help=None):
        super().__init__(option_strings=option_strings, dest=dest, default=default, nargs=0, help=help)

    def __call__(self, parser, namespace, values, option_string=None):
        """Print the version (:func:`klip_tpe.version.describe`) and exit.

        Parameters
        ----------
        parser : argparse.ArgumentParser
            The parser.
        namespace : argparse.Namespace
            The namespace, unused.
        values : object
            The values, none.
        option_string : str or None, default None
            The option string, unused.
        """
        from .version import describe
        print(describe())
        parser.exit()


def _build_parser():
    """Build the parser of ``klip-tpe`` and its commands.

    Returns
    -------
    parser : argparse.ArgumentParser
        The parser, each command's ``func`` its ``cmd_*`` function.
    """
    ap = argparse.ArgumentParser(prog="klip-tpe", description="KLIP-TPE reduction-parameter optimizer")
    ap.add_argument("--version", action=_Version,
                    help="print the version, the git commit and where klip_tpe is imported from")
    sub = ap.add_subparsers(dest="cmd", required=True)

    for cmd, hlp in (("near", "run the optimizer on NEAR / pyNOMIC data (--instrument)"),
                     ("generic", "run the optimizer on any registered cube (--cube --angles --psf ...)")):
        p = sub.add_parser(cmd, help=hlp)
        _add_near_args(p)
        if cmd == "generic":
            p.set_defaults(instrument="generic")
        _add_run_args(p)
    p = sub.add_parser("compare", help="replay a (running) IDL run's evaluations through the Python objective")
    _add_near_args(p)
    p.add_argument("--idl-run", required=True, help="IDL run directory (optimize_tpe_results.txt + run_setup.txt)")
    p.add_argument("--out", required=True, help="output directory (incremental: re-run to pick up new IDL evals)")
    p.add_argument("--annulus", type=int, default=1)
    p.add_argument("--ann-edges", type=float, nargs="+", default=[0.0, 20.0])
    p.add_argument("--contrast", type=float, default=6e-5)
    p.add_argument("--contrast-from-idl", action="store_true", default=True)
    p.add_argument("--max-new", type=int, default=None, help="replay at most N new IDL evaluations this call")
    p.add_argument("--stride", type=int, default=1, help="replay every N-th IDL iteration only")
    p.add_argument("--stride-offset", type=int, default=1)
    p.add_argument("--repeat", type=int, default=1, help="Python re-scores per configuration (fresh azimuths)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k-max", type=int, default=100)
    p.add_argument("--global-block", action="store_true")
    p.add_argument("--no-framesel", action="store_true")
    p.add_argument("--no-selection", action="store_true")
    p.add_argument("--opt-width", action="store_true", default=False)
    p.add_argument("--width-range", type=float, nargs=2, default=[15.0, 30.0])
    p.add_argument("--k-mode", default="search")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("resume", help="resume a run from its checkpoint (search config comes from the checkpoint)")
    _add_near_args(p)
    p.add_argument("--run-dir", default="last",
                   help="run directory, or 'last' (default) for the newest run_* under <root>/comb/opt")
    p.add_argument("--batch", type=_batch_value, default=None,
                   help="change the trials in flight from here on: a number, or auto (adjusted every 25 trials "
                        "between 8 and 64, starting from the run's number). Default: the run's own. A change goes "
                        "to the log and to batch.jsonl, and the checkpoint keeps it")
    p.add_argument("--fm-preview", dest="fm_preview", action="store_const", const=True, default=None,
                   help="turn the live KLIP-FM preview at each new best on from here on (A 9.3, one more reduction "
                        "a new best, made in the background during a search). Default: the run's own. A change "
                        "goes to the log, and the checkpoint keeps it")
    p.add_argument("--no-fm-preview", dest="fm_preview", action="store_const", const=False,
                   help="turn it off from here on")
    p.add_argument("--score-threads", type=_score_threads_value, default=None, metavar="N",
                   help="change the most reduction threads that score draws at once from here on, 0 for no cap. "
                        "Default: the run's own. A change goes to the log, and the checkpoint keeps it")
    p.add_argument("--display", dest="display", action="store_true", default=True)
    p.add_argument("--no-display", dest="display", action="store_false")
    p.add_argument("--display-every", type=int, default=1)
    p.add_argument("--pdf-every", type=int, default=10)
    p.add_argument("--pdf-force-every", type=int, default=200)
    p.add_argument("--movie-every", type=int, default=None)
    p.add_argument("--show", nargs="?", const="window", default=False)
    p.add_argument("--aliens", action="store_true")
    p.add_argument("--window-scale", type=float, default=1.0)
    p.add_argument("--stitch-scale", choices=["radial", "tile", "one"], default=None,
                   help="how the stitched image cells are scaled (as for the run commands)")
    p.set_defaults(func=cmd_resume)

    p = sub.add_parser("reproduce", help="reproduce a run from its records into a directory of its own: its "
                                      "proposals, draws, cards and decisions, each score checked against the "
                                      "record")
    _add_near_args(p)
    p.add_argument("--run-dir", default="last",
                   help="the run to reproduce, or 'last' (default) for the newest on record")
    p.add_argument("--out", default=None, help="the reproduction's run directory (default <run-dir>_reproduced)")
    p.add_argument("--batch", type=int, default=None,
                   help="trials in flight while reproducing, which changes no result (default: the run's last)")
    p.add_argument("--display", dest="display", action="store_true", default=True)
    p.add_argument("--no-display", dest="display", action="store_false")
    p.add_argument("--display-every", type=int, default=1)
    p.add_argument("--pdf-every", type=int, default=10)
    p.add_argument("--pdf-force-every", type=int, default=200)
    p.add_argument("--movie-every", type=int, default=None)
    p.add_argument("--show", nargs="?", const="window", default=False)
    p.add_argument("--aliens", action="store_true")
    p.add_argument("--window-scale", type=float, default=1.0)
    p.add_argument("--stitch-scale", choices=["radial", "tile", "one"], default=None,
                   help="how the stitched image cells are scaled (as for the run commands)")
    p.set_defaults(func=cmd_reproduce)

    p = sub.add_parser("extend", help="reopen a run with new per-annulus totals (<=0 untouched, "
                                      "<=existing re-validate only, >existing continue the search)")
    _add_near_args(p)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--n-iter", type=int, nargs="+", required=True, help="new total evaluations per annulus")
    p.set_defaults(func=cmd_extend)

    p = sub.add_parser("fit-chain", help="fit the node values of a chain of point sources (a line through the "
                                         "star) to a finished run's final image, through its winners with KLIP-FM")
    _add_near_args(p)
    p.add_argument("--run-dir", default="last", help="the finished run (default: the newest on record)")
    p.add_argument("--chain", default=None, metavar="FILE",
                   help="one source per line: rho (arcsec), PA (deg), contrast per unit node value, and a node "
                        "label; a source shared by two nodes is on two lines. Without labels the whole chain is "
                        "one node and the fit scales it")
    p.add_argument("--line-nodes", default=None, metavar="FILE",
                   help="in place of --chain: a node file (as --subtract-line reads), one basis per node and "
                        "half-line, piecewise linear and held at the last node to rho_max; the fitted ridge "
                        "contrasts go to line_fitted.txt, ready for --subtract-line")
    p.add_argument("--per-night", action="store_true",
                   help="then one amplitude per night for the fitted chain, its shape held fixed (per_night.json)")
    p.add_argument("--line-pa", type=float, default=None, metavar="PA",
                   help="PA of the line the fit region follows (default: the chain's own line)")
    p.add_argument("--halfwidth", type=float, default=12.0, metavar="PX",
                   help="fit the pixels within PX of the line (default 12)")
    p.add_argument("--rho-range", type=float, nargs=2, default=None, metavar=("RMIN", "RMAX"),
                   help="fit only the pixels RMIN-RMAX arcsec from the star, e.g. 0.95 3.07 (default: the run's "
                        "annuli)")
    p.add_argument("--mask", type=float, nargs=3, action="append", metavar=("RHO", "PA", "RADIUS"),
                   help="leave a circle out of the fit and the noise: RHO (arcsec), PA (deg), RADIUS (px; 0 for "
                        "1.5 FWHM); may repeat")
    p.add_argument("--mask-candidates", default="", metavar="TIERS",
                   help="also leave out the run's candidates (cand/candidates.txt) of these tiers, e.g. A or AB. "
                        "The line's own peaks can be listed as candidates, so name only tiers that are not it")
    p.add_argument("--no-mask-known", action="store_true", help="keep the run's known sources in the fit")
    p.add_argument("--out", default=None, metavar="DIR",
                   help="output directory (default <run>_chainfit beside the run, which is left as it is)")
    p.set_defaults(func=cmd_fit_chain)

    p = sub.add_parser("rereduce", help="a finished run's winners reduced again on other frames (a line "
                                        "subtracted, planets added), stitched with the run's weights, with the "
                                        "S/N map and the final verify, beside the run")
    _add_near_args(p)
    p.add_argument("--run-dir", default="last", help="the finished run (default: the newest on record)")
    p.add_argument("--verify-sources", default=None, metavar="FILE",
                   help="the final verify's injections: one per line, rho (arcsec), PA (deg) and contrast, all of "
                        "them in every annulus' injected reduction (default: the winners' validation injections, "
                        "as the run stitched them, see --stitch-injections)")
    _stitch_args(p, rerun=True)
    _nan_rule_args(p)
    p.add_argument("--no-verify", action="store_true", help="the stitch and its S/N map only")
    p.add_argument("--verify-snr", default=None, choices=["search", "idl"],
                   help="how the verify and the S/N map measure (default: as the run did, idl for a run saved "
                        "before 2026-11-01). search: the search's own S/N under the run's rules and the pixel mask "
                        "in every ring and map. idl: the IDL verify's S/N and no mask outside the search")
    p.add_argument("--verify-position", default=None, choices=["given", "peak"],
                   help="where the verify reads a source (default: as the run did, peak for a run made before "
                        "2026-11-25). given: each injection and known companion at its position. peak: at the "
                        "peak within 1.5 px, as the IDL predecessor")
    p.add_argument("--base-winners", default=None, metavar="FILE",
                   help="a composite: each listed annulus reduces another configuration in place of the run's "
                        "winner.  One per line: the annulus (from 1), the run (a directory, or a run beside this "
                        "one) and the evaluation (from 0, as rescore.json counts).  The run's verify injections, "
                        "weights, tiles and pads stay")
    p.add_argument("--out", default=None, metavar="DIR",
                   help="output directory (default <run>_rereduce beside the run, which is left as it is, or "
                        "<run>_composite with --base-winners)")
    p.add_argument("--overwrite", action="store_true", help="write over an earlier re-reduction in --out")
    p.set_defaults(func=cmd_rereduce)

    p = sub.add_parser("rescore", help="candidates for annuli of a finished run (its own and other runs' winners and "
                                       "validation entrants) scored on its stitch, the other annuli at its winners, "
                                       "on common draws: the first piece of refine")
    _add_near_args(p)
    p.add_argument("--run-dir", default="last", help="the base run, whose stitch and winners the candidates are "
                                                     "scored in (default: the newest on record)")
    p.add_argument("--entrants-from", nargs="*", default=[], metavar="RUN",
                   help="other finished runs of the same frames, annuli and search space, whose candidates enter "
                        "too (the base run's always do)")
    p.add_argument("--annuli", default="all", help="the annuli to score, 1-based: 1-7, 2,3,5 or all (default all)")
    p.add_argument("--draws", type=int, default=None,
                   help="common draws per annulus (default 50, or all of --draws-from's)")
    p.add_argument("--tiles", default=None, choices=["apart", "together"],
                   help="apart: each tile's sources reduced and stitched on their own and measured there, at the "
                        "contrast set with them alone (the default for a new directory).  together: all of a draw's "
                        "sources in each reduction, as re-scores before 2026-11-11 did.  A directory started before "
                        "keeps its own, and with --draws-from the default is that re-score's")
    p.add_argument("--base-winners", default=None, metavar="FILE",
                   help="a composite base: each listed annulus' base winner is another configuration, for the "
                        "stitch, the neighbors' reductions and the paired differences, and the base run's own winner "
                        "enters as a candidate.  One per line: the annulus (from 1), the run (a directory, the base "
                        "run, a run of --entrants-from or a run beside the base run) and the evaluation (from 0, as "
                        "rescore.json counts)")
    p.add_argument("--candidates", default=None, metavar="FILE",
                   help="only these candidates enter (lines as --base-winners), with each annulus' base winner. An "
                        "annulus without a line scores its base winner alone")
    p.add_argument("--draws-from", default=None, metavar="DIR",
                   help="an earlier re-score of the same base run: its draws, their rule and its contrasts, without "
                        "a calibration, its first --draws of each annulus.  Each annulus' base winner is then "
                        "compared with DIR's, draw for draw and tile by tile")
    p.add_argument("--top", type=int, default=0,
                   help="each run's best N configurations of its history also enter (default 0: the winners and the "
                        "validation's entrants)")
    p.add_argument("--target", type=float, nargs=2, default=[5.0, 8.0], metavar=("LO", "HI"),
                   help="the median S/N the base winners should read on the stitch at each tile's contrast "
                        "(default 5 8)")
    p.add_argument("--n-cal", type=int, default=8, help="draws per step of each tile's contrast calibration "
                                                        "(default 8)")
    p.add_argument("--seed", type=int, default=1, help="seed of the draws (default 1)")
    p.add_argument("--sources-per-tile", type=int, default=None, metavar="N",
                   help="at most N sources in each tile of a draw (default: the run's number in each tile)")
    p.add_argument("--clear-fwhm", type=float, default=None, metavar="F",
                   help="the distance between the tiles' sources, in FWHM (default: the run's sampler's, 2).  "
                        "Without either option, an annulus whose draws find no place falls back to 1.5 FWHM, then "
                        "to one source in each neighbor's tile")
    p.add_argument("--window", type=int, default=None,
                   help="reductions in flight (default: enough to fill the reducer's workers)")
    pads = p.add_mutually_exclusive_group()
    pads.add_argument("--overlap-pads", dest="overlap_pads", action="store_const", const=True, default=None,
                      help="pad the stitch's tile edges between overlapping annuli (default: the base run's pads)")
    pads.add_argument("--no-overlap-pads", dest="overlap_pads", action="store_const", const=False,
                      help="no pads between overlapping annuli, as rereduce --no-overlap-pads")
    p.add_argument("--stitch-blend", choices=("mosaic", "own", "weighted"), default=None,
                   help="how the stitch treats an edge two annuli share, as rereduce --stitch-blend (default: the "
                        "base run's: weighted for a run made before 2026-11-25, own for one made to 2026-11-27)")
    _nan_rule_args(p)
    p.add_argument("--verify-snr", default=None, choices=["search", "idl"],
                   help="how each source is measured (default: as the base run's verify)")
    p.add_argument("--verify-position", default=None, choices=["given", "peak"],
                   help="where each source is read, as rereduce --verify-position (default: as the base run's "
                        "verify, peak for a run made before 2026-11-25)")
    p.add_argument("--out", default=None, metavar="DIR",
                   help="output directory (default <run>_rescore beside the run).  A re-score started again on "
                        "the same directory resumes")
    p.add_argument("--card", action="store_true",
                   help="the injected reductions may go to the card workers, as the search's draws do (default: "
                        "the CPU workers, as rereduce)")
    p.add_argument("--plan", action="store_true", help="count the candidates and the reductions, reduce nothing")
    p.set_defaults(func=cmd_rescore)

    p = sub.add_parser("elect", help="the final-image grid on a finished run: each annulus' finalists, its own "
                                     "and other runs', elected again on single injections measured on its stitch, "
                                     "and the elected winners' contrast curve")
    _add_near_args(p)
    p.add_argument("--run-dir", default="last", help="the finished run (default: the newest on record)")
    p.add_argument("--entrants-from", nargs="*", default=[], metavar="RUN",
                   help="other finished runs of the same frames, annuli and search space, whose finalists enter "
                        "too (the run's own always do)")
    p.add_argument("--out", default=None, metavar="DIR",
                   help="output directory (default <run>_elect beside the run).  An election started again on the "
                        "same directory resumes")
    p.add_argument("--pa", type=int, default=12, metavar="N", help="position angles per separation (default 12)")
    p.add_argument("--step", type=float, default=1.0, metavar="FWHM",
                   help="the widest radial band of a tile per separation, in FWHM (default 1)")
    p.add_argument("--cover", type=float, default=0.5, metavar="FWHM",
                   help="how far beyond an annulus' part of the stitch a point still counts toward its election, "
                        "in FWHM (default 0.5)")
    p.add_argument("--z", type=float, default=2.0,
                   help="how many standard errors a finalist's mean paired gain must exceed to replace the "
                        "winner (default 2)")
    p.add_argument("--sweeps", type=int, default=2, help="sweeps of the election at most (default 2)")
    p.add_argument("--finalists", type=int, default=0, metavar="N",
                   help="each run's finalists per annulus, its winner and its best by validated score (default 0, "
                        "every configuration its validation scored)")
    p.add_argument("--target", type=float, nargs=2, default=[5.0, 8.0], metavar=("LO", "HI"),
                   help="the median S/N the starting winners should read on each tile's calibration points "
                        "(default 5 8)")
    p.add_argument("--n-cal", type=int, default=12, help="points of each tile's calibration (default 12)")
    p.add_argument("--curve", default="grid", choices=["grid", "path_a", "off"],
                   help="how the curve is read: the contrast grid's S/N (grid, the default), the stitched "
                        "verify's (path_a), or no curve (off)")
    p.add_argument("--verify-position", default=None, choices=["given", "peak"],
                   help="where the grid's points and the verify read a source, as rereduce --verify-position "
                        "(default: as the run did, peak for a run made before 2026-11-25)")
    _stitch_args(p, rerun=True)
    _nan_rule_args(p)
    p.add_argument("--window", type=int, default=None,
                   help="reductions in flight (default: enough to fill the reducer's workers)")
    p.add_argument("--card", action="store_true",
                   help="the injected reductions may go to the card workers, as the search's draws do (default: "
                        "the CPU workers)")
    p.add_argument("--no-products", action="store_true",
                   help="the election and the curve alone, without the elected winners' stitch, verify and "
                        "contrast_curve.txt")
    p.add_argument("--plan", action="store_true", help="count the finalists, points and reductions, reduce nothing")
    p.set_defaults(func=cmd_elect)
    p = sub.add_parser("extract", help="a known companion's position and contrast, with uncertainties, from a "
                                       "finished run: a TPE search of its negative injection, profile scans and a "
                                       "recovery check (docs/EXTRACT.md)")
    _add_near_args(p)
    p.add_argument("--run-dir", default="last", help="the finished run (default: the newest on record)")
    p.add_argument("--rho", type=float, default=None, metavar="AS",
                   help="the companion's starting separation, in arcsec (required but with --render)")
    p.add_argument("--pa", type=float, default=None, metavar="DEG",
                   help="its starting position angle, in degrees East of North (required but with --render)")
    p.add_argument("--contrast", type=float, default=None,
                   help="its starting contrast, in the injection model's flux unit (required but with --render)")
    p.add_argument("--annulus", type=int, default=None, metavar="N",
                   help="the annulus whose configuration reduces, counted from 1 (default: the one that holds --rho)")
    p.add_argument("--config", type=int, default=None, metavar="EVAL",
                   help="the evaluation of that annulus whose configuration reduces, numbered as the run's log "
                        "numbers it (default: the annulus' elected winner)")
    p.add_argument("--out", default=None, metavar="DIR",
                   help="output directory (default <run>_extract beside the run, <run>_extract_LABEL with --label)")
    p.add_argument("--label", default=None, help="the companion's name, for the summary and the default directory")
    p.add_argument("--box-rho", type=float, default=None, metavar="AS",
                   help="half-width of the search box in separation, in arcsec (default 0.5 FWHM)")
    p.add_argument("--box-pa", type=float, default=None, metavar="DEG",
                   help="half-width of the box in angle, in degrees (default 0.5 FWHM along the arc)")
    p.add_argument("--box-contrast", type=float, nargs=2, default=[0.5, 2.0], metavar=("LO", "HI"),
                   help="the box in contrast, as factors on --contrast (default 0.5 2)")
    p.add_argument("--patch", type=float, default=2.0, metavar="FWHM",
                   help="radius of the patch the residual is read in, in FWHM (default 2)")
    p.add_argument("--n-iter", type=int, default=1000, metavar="N", help="trials of the search (default 1000)")
    p.add_argument("--n-init", type=int, default=100, metavar="N", help="random trials first (default 100)")
    p.add_argument("--gamma", type=float, default=0.15,
                   help="fraction of the trials the TPE takes as good (default 0.15)")
    p.add_argument("--ncand", type=int, default=24, metavar="N", help="candidates per TPE proposal (default 24)")
    p.add_argument("--explore", type=float, default=0.15,
                   help="fraction of the guided trials drawn at random instead (default 0.15)")
    p.add_argument("--best-frac", type=float, default=0.4,
                   help="fraction of the trials, the best, that the quadratic is fitted to (default 0.4)")
    p.add_argument("--nref", type=int, default=5, metavar="N",
                   help="profile scans of 4 N + 1 points per parameter, below 3 for none (default 5)")
    p.add_argument("--fakes", type=int, default=5, metavar="N",
                   help="fake sources of the recovery check, 0 for none (default 5)")
    p.add_argument("--fake-iter", type=int, default=None, metavar="N",
                   help="trials of each fake source's fit (default --n-iter)")
    p.add_argument("--no-groups", action="store_true",
                   help="skip each partition's contrast with the position held")
    p.add_argument("--group-positions", action="store_true",
                   help="also fit each partition's own position and contrast, with its profiles and fakes: a "
                        "chromatic check of the position")
    p.add_argument("--group-iter", type=int, default=300, metavar="N",
                   help="trials of each partition's position fit (default 300)")
    p.add_argument("--group-box", type=float, default=0.5, metavar="F",
                   help="each partition's box, as a fraction of the combined fit's in separation and angle "
                        "(default 0.5)")
    p.add_argument("--group-fake-iter", type=int, default=None, metavar="N",
                   help="trials of each fake source's fit in a partition (default --group-iter)")
    p.add_argument("--seed", type=int, default=None, help="seed of the random draws")
    p.add_argument("--inject-interp", dest="extract_interp", default="cubic", choices=["cubic", "quintic", "linear"],
                   help="how the negatives and the fakes go to their sub-pixel positions: cubic, a cubic spline "
                        "(default), quintic, a spline of order 5, or linear, the run's bilinear fshift, which spreads "
                        "each stamp and fits a real companion 6 to 9 %% high at a FWHM of 2.5 to 3 px")
    p.add_argument("--set", dest="set_params", action="append", default=[], metavar="KEY=VALUE",
                   help="a reduction parameter that overrides the configuration's in every partition, recorded in "
                        "the summary's configuration line, such as --set nkeep_altroll=0 for a searched library's "
                        "RDI point.  Repeat it for more")
    p.add_argument("--display", dest="display", action="store_true", default=True,
                   help="draw the live dashboard into <out>/steps, for klip-tpe view --run-dir <out> (default)")
    p.add_argument("--no-display", dest="display", action="store_false", help="no live dashboard")
    p.add_argument("--display-every", type=int, default=None, metavar="N",
                   help="trials between two panels (default 1, a panel skipped while the last is drawn, and 10 "
                        "with --render)")
    p.add_argument("--reference", type=float, nargs=2, default=None, metavar=("RHO", "PA"),
                   help="a reference position, in arcsec and degrees, drawn on the panels as a green circle")
    p.add_argument("--render", default=None, metavar="DIR",
                   help="draw the dashboard's panels afterwards from the finished extraction in DIR, without a fit")
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("replay", help="re-score configurations from an IDL optimize_tpe_results.txt")
    _add_near_args(p)
    p.add_argument("--idl-log", required=True)
    p.add_argument("--run-dir", default="replay_run")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--contrast", type=float, default=6e-5)
    p.add_argument("--ann-edges", type=float, nargs="+", default=[0.0, 20.0])
    p.add_argument("--k-max", type=int, default=100)
    p.add_argument("--anglemax-hi", type=float, default=154.0)
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("testbed", help="synthetic density-model comparison (univariate / block / full)")
    p.add_argument("--nblock", type=int, default=6)
    p.add_argument("--bdim", type=int, default=9)
    p.add_argument("--n-iter", type=int, default=400)
    p.add_argument("--n-init", type=int, default=50)
    p.add_argument("--nseed", type=int, default=8)
    p.add_argument("--noise", type=float, default=0.25)
    p.add_argument("--ridge", type=float, default=0.40)
    p.add_argument("--pbest", type=float, default=0.5)
    p.add_argument("--transposed", action="store_true")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_testbed)

    p = sub.add_parser("plots", help="diagnostic plots for a run directory")
    p.add_argument("--run-dir", required=True)
    p.set_defaults(func=cmd_plots)

    p = sub.add_parser("render", help="draw every evaluation's panel after the fact, including the ones the "
                                      "live display skipped (from the run's log and saved crops)")
    _add_near_args(p)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--every", type=int, default=1,
                   help="every Nth evaluation of each annulus (its last is always drawn)")
    p.add_argument("--pdf-every", type=int, default=0, metavar="N",
                   help="also every Nth evaluation's panel, and each annulus' last, as "
                        "<out>/annulusNN/eval_NNNN_panel.pdf: the step PDFs a run's --pdf-every asks for, which "
                        "the live display skips while a panel is being drawn (default 0: none)")
    p.add_argument("--annulus", type=int, nargs="+", default=None, help="only these annuli (1-based)")
    p.add_argument("--dpi", type=int, default=100, help="text scale of the panel; 100 = the live panel's")
    p.add_argument("--out", default=None,
                   help="output directory (default <run-dir>/steps_rebuilt; the live steps/ and "
                        "opt_steps.gif are left as they are)")
    p.add_argument("--no-movie", action="store_true", help="skip <out>/opt_steps.gif")
    p.add_argument("--stitch-scale", choices=["radial", "tile", "one"], default=None,
                   help="how the stitched image cells are scaled (as for the run commands)")
    p.add_argument("--with-data", action="store_true",
                   help="load the run's frames, from the data arguments as rereduce takes them (the ones left out "
                        "filled from the run's record), to draw each frame's injected-PSF model, as the live "
                        "frames did.  Without it the frames draw the one the run saved at each annulus' end "
                        "(runs since 2026-11-10)")
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("runs", help="what runs exist, which are actually running, and stop the strays")
    p.add_argument("--root", nargs="?", default=None,
                   help="also look for run directories under this data root")
    p.add_argument("--stop", nargs="+", metavar="RUN",
                   help="stop these runs: a run directory stops that run alone, and a name the one run of that "
                        "name (runs of the same name in other folders are listed instead, for a path)")
    p.add_argument("--stop-stale", action="store_true",
                   help="stop runs that still have processes but stopped writing long ago")
    p.add_argument("--stop-all", action="store_true", help="stop every run that has processes")
    p.set_defaults(func=cmd_runs)

    p = sub.add_parser("view", help="live window for a running (or finished) run -- a separate "
                                    "process, so it cannot be starved by the optimizer")
    p.add_argument("--run-dir", default="last",
                   help="run directory, a run name under <root>/comb/opt, or 'last' (default)")
    p.add_argument("--root", default=None, help="data root, to resolve --run-dir last")
    p.add_argument("--interval", type=float, default=1.0, help="refresh period (s)")
    p.add_argument("--window-scale", type=float, default=1.0)
    p.add_argument("--once", action="store_true",
                   help="print what the run is doing and exit, without a window: its stage from heartbeat.json "
                        "(search, final grid with its step and progress, final stitch and verify, finished), "
                        "and the final grid's progress")
    p.set_defaults(func=cmd_view)

    return ap


def main(argv=None):
    """Parse a command line and run its command.

    Parameters
    ----------
    argv : sequence of str or None, default None
        The command line, without the program's name.  None takes ``sys.argv``.
    """
    a = _build_parser().parse_args(argv)
    a._argv = argv
    a.func(a)


if __name__ == "__main__":
    main()
