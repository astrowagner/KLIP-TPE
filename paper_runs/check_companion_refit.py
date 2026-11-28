#!/usr/bin/env python3
"""Fit a paper companion again by negative injection, with the bilinear or a spline placement.

The paper's companion contrasts come from ``paper_runs/collect.py``: in the annulus that holds
the companion, ``companion_fm`` fits a negative copy of the injection template in the run's
seeded default reduction (``klip_tpe.companion.fit_negative_companion``, contrast and position).
Those fits placed the negative source by bilinear interpolation, which broadens it and biases the
fitted contrast high. This script makes the same fit with the current code, on the same frames
and in the same reduction, with the placement of the command line, so that the two placements
can be compared on the paper's own data.

It builds the reducer, search space, objective and sampler with ``collect.build``, takes the
seeded default of the companion's annulus as ``collect.collect`` does, and calls
``collect.companion_fm`` with ``fit_position=True``. Nothing is written into the run
directories: the runner gets a scratch folder.

Usage::

    KLIP_TPE_DATA=/path/to/data PYTHONDONTWRITEBYTECODE=1 \\
        python3 check_companion_refit.py --code /path/to/klip-tpe --runs /path/to/paper_runs \\
        --scratch /path/to/scratch --interp cubic --out companion_refit.jsonl A2
    python3 check_companion_refit.py --summarize companion_refit.jsonl

``--code`` is a klip-tpe checkout that holds ``klip_tpe/`` and ``paper_runs/run_demos.py`` and
``collect.py``. ``--runs`` holds the run directories (``A2_betapic`` and so on) with their
``final_results.json`` and ``run_setup.json``.

Output: one JSON line per fit appended to ``--out``: the stage, the placement, the fitted
contrast of each partition, the fitted position, the share of the stamp's energy the fit removes,
the companion's forward-model S/N, and the published contrast the paper compares with. With
``--winner`` the companion's S/N in the annulus' elected winner is added, which is the second
number of the last column of the paper's Table 2.
"""
import argparse
import json
import os
import sys
import time
from dataclasses import replace


def legacy_settings(run_config_class, setup):
    """Return the RunConfig settings a paper run needs beyond those collect.py passes.

    The package's commit e1c91d9 (2026-10-11) gave ``RunConfig`` the field ``edge_padding`` with
    the default "between", which pads a reduction zone only on an edge that two annuli share. The
    paper's runs were saved before the field existed and padded every edge, which the package
    calls "all" and restores when it resumes such a run. ``collect.py`` builds a new ``RunConfig``
    and does not, so without this setting the innermost and outermost annuli are reduced in
    another zone than the run's.

    Parameters
    ----------
    run_config_class : type
        ``klip_tpe.RunConfig`` of the checkout in use.
    setup : dict
        The "config" block of the run's ``run_setup.json``.

    Returns
    -------
    dict
        Keyword arguments for ``RunConfig``: "edge_padding" as the run recorded it, or "all" for
        a run that predates the field. Empty for a checkout that predates the field.
    """
    import dataclasses

    if "edge_padding" in {f.name for f in dataclasses.fields(run_config_class)}:
        return {"edge_padding": setup.get("edge_padding", "all")}
    return {}


def refit(stage, interp, scratch, winner=False, log=print):
    """Fit the companion of one paper stage in its seeded default reduction.

    Parameters
    ----------
    stage : str
        The paper's stage as ``collect.TARGETS`` names it: "A2" (beta Pic), "C" (HD 95086),
        "D2" or "D2K" (HIP 65426 with NIRCam, pyKLIP or the built-in engine).
    interp : {"linear", "cubic", "quintic"}
        Placement of the negative source. "linear" leaves the run configuration's
        ``inject_interp`` unset, as in the paper's runs, which gives the bilinear placement.
    scratch : str
        Folder the runner may write to.
    winner : bool, default False
        If True, also measure the companion in the annulus' elected winner, at the position and
        from the contrast the default's fit gave, as ``collect.collect`` does.
    log : callable, default print
        Function that takes a line of progress.

    Returns
    -------
    dict
        The stage, the placement, the annulus, "contrast" (one fitted contrast per partition),
        "rho_as" and "pa_deg" (the fitted position), "removed_fraction" per partition, "snr" (the
        forward-model S/N), "published" (the contrast the paper compares with) and "seconds". With
        ``winner`` also "winner_snr" and "winner_contrast".
    """
    import numpy as np

    import collect as C
    from klip_tpe import RunConfig, ValidationConfig
    from klip_tpe.runner import Runner

    t0 = time.time()
    d, tag, planet = C.TARGETS[stage]
    run = os.path.join(C.OUT, d)
    with open(os.path.join(run, "final_results.json")) as f:
        fr = json.load(f)
    with open(os.path.join(run, "run_setup.json")) as f:
        setup_all = json.load(f)
    setup = setup_all["config"]
    run_params = (setup_all.get("space") or {}).get("params")
    red, space, obj, samp = C.build(stage)
    seeded = dict(setup.get("defaults") or {})
    k_flat = int(seeded.get("k_klip", 10) or 10)
    c_guess = float(C.ANCHOR.get(tag, (1e-4,))[0])
    for a in fr["annuli"]:
        ia, rin, rout = a["annulus"], a["inrad"], a["outrad"]
        if not rin * red.pxscale <= planet[0] <= rout * red.pxscale:
            continue
        k_seed = int(a.get("k_default") or k_flat)
        cfg = RunConfig(ann_edges=list(setup.get("ann_edges") or [rin, rout]), n_iter=1, n_init=1, seed=99 + ia,
                        n_sources=int(setup.get("n_sources", 3)), defaults=dict(seeded),
                        validation=ValidationConfig(n_top=1, n_valid=1),
                        save_fits=False, save_eval_images=False, write_setup_files=False, subtract_known=[],
                    **legacy_settings(RunConfig, setup))
        if interp != "linear":
            cfg = replace(cfg, inject_interp=interp)
        runner0 = Runner(red, space, obj, samp, cfg, scratch, log=lambda s: None)
        runner0.ia = ia
        runner0.contrast = a["contrast"]
        x0 = runner0._project(runner0._default_vector(k_seed), is_random=False)
        cfg0 = space.decode(x0)
        fm = C.companion_fm(runner0, cfg0, red, obj, planet[0], planet[1], c_guess, fit_position=True, log=log)
        out = {"stage": stage, "interp": interp, "annulus": int(ia), "k_seed": k_seed,
               "contrast": {str(k): float(v) for k, v in fm["contrast"].items()},
               "removed_fraction": {str(k): float(v) for k, v in fm["removed_fraction"].items()},
               "rho_as": float(fm["rho_as"]), "pa_deg": float(fm["pa_deg"]), "snr": float(fm["snr"]),
               "published": c_guess, "fwhm_px": float(red.fwhm)}
        if winner and a.get("winner_x") is not None:
            x_win = (C.run_vector(a["winner_x"], run_params, space) if run_params
                     else np.asarray(a["winner_x"], float))
            fmw = C.companion_fm(runner0, space.decode(x_win), red, obj, fm["rho_as"], fm["pa_deg"],
                                 float(np.median(list(fm["contrast"].values()))), log=log)
            out["winner_snr"] = float(fmw["snr"])
            out["winner_contrast"] = {str(k): float(v) for k, v in fmw["contrast"].items()}
        out["seconds"] = round(time.time() - t0, 1)
        return out
    raise SystemExit(f"{stage}: no annulus of {run} holds the companion at {planet[0]} arcsec")


def summarize(path):
    """Print the fits of a results file, and the bilinear fit over the spline fit of each partition.

    Parameters
    ----------
    path : str
        The JSON-lines file that the fits were appended to.

    Returns
    -------
    None
        The table goes to standard output.
    """
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    last = {}
    for r in rows:
        last[(r["stage"], r["interp"])] = r
    for (stage, interp), r in sorted(last.items()):
        for part, c in r["contrast"].items():
            print(f"{stage:4s} {interp:7s} partition {part:8s} contrast {c:.4e}  over published {c / r['published']:.3f}"
                  f"  removes {100 * r['removed_fraction'][part]:.1f}%  at {r['rho_as']:.4f} arcsec, PA {r['pa_deg']:.2f}"
                  f"  (FWHM {r['fwhm_px']:.2f} px)")
        tail = f" -> {r['winner_snr']:.1f} in the winner" if "winner_snr" in r else ""
        print(f"{stage:4s} {interp:7s} companion S/N {r['snr']:.1f} in the seeded default{tail}")
    for stage in sorted({k[0] for k in last}):
        if (stage, "linear") not in last:
            continue
        for other in ("cubic", "quintic"):
            if (stage, other) not in last:
                continue
            for part, c in last[(stage, "linear")]["contrast"].items():
                c2 = last[(stage, other)]["contrast"].get(part)
                if c2:
                    print(f"{stage:4s} partition {part:8s} bilinear over {other}: {c / c2:.3f}")


def main():
    """Fit the stages of the command line with one placement, or summarize a results file.

    Returns
    -------
    int
        0 when every stage was fitted or the file summarized.  Each fit is appended to ``--out``
        as one JSON line and printed.
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("stages", nargs="*", help="A2, C, D2 and/or D2K")
    ap.add_argument("--code", default=None, help="the klip-tpe checkout to run")
    ap.add_argument("--runs", default=None, help="folder holding the run directories")
    ap.add_argument("--scratch", default=None, help="folder the runner may write to")
    ap.add_argument("--interp", default="linear", choices=("linear", "cubic", "quintic"),
                    help="placement of the negative source (default linear, the paper's)")
    ap.add_argument("--winner", action="store_true", help="also measure the companion in the elected winner")
    ap.add_argument("--out", default=None, help="JSON-lines file to append the fits to")
    ap.add_argument("--summarize", default=None, help="print the table of this results file and exit")
    a = ap.parse_args()
    if a.summarize:
        summarize(a.summarize)
        return 0
    if not (a.stages and a.code and a.runs and a.scratch and a.out):
        ap.error("stages, --code, --runs, --scratch and --out are required for a fit")
    code = os.path.abspath(os.path.expanduser(a.code))
    sys.path.insert(0, os.path.join(code, "paper_runs"))
    sys.path.insert(0, code)
    os.environ["RUNS_DIR"] = os.path.abspath(os.path.expanduser(a.runs))
    import klip_tpe
    if not os.path.abspath(klip_tpe.__file__).startswith(code + os.sep):
        raise SystemExit(f"klip_tpe was imported from {klip_tpe.__file__}, not from {code}")
    for st in a.stages:
        scratch = os.path.join(os.path.abspath(os.path.expanduser(a.scratch)), f"refit_{st}_{a.interp}")
        os.makedirs(scratch, exist_ok=True)
        r = refit(st, a.interp, scratch, winner=a.winner)
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
