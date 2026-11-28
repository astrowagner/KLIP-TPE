#!/usr/bin/env python3
"""Measure what the metric's despike does to the S/N of injected sources in a paper run.

The detection metric replaces every pixel more than six robust standard deviations from the
median of its 3 x 3 neighborhood before the matched filter. The package's notes of 2026-11-22 say
that at NIRCam's sampling (2.3 px per FWHM) the rule takes part of a source's core, and that the
injected sources of the HIP 65426 searches kept 0.47 to 0.94 of their S/N. This script measures
that on a paper run: it injects sources as the run's validation does, reduces the seeded default
and the elected winner of each annulus, and reads every source's S/N with three versions of the
metric: the run's (the default despike), the core-sparing despike (``declip_isolated=True``, where
the checkout has it) and no despike (``declip_nsig=None``).

Usage::

    KLIP_TPE_DATA=/path/to/data PYTHONDONTWRITEBYTECODE=1 \\
        python3 check_despike_nircam.py --code /path/to/klip-tpe --runs /path/to/paper_runs \\
        --scratch /path/to/scratch --annulus 0 --draws 8 --out despike.jsonl D2K
    python3 check_despike_nircam.py --summarize despike.jsonl

``--code`` is a klip-tpe checkout that holds ``klip_tpe/`` and ``paper_runs/run_demos.py`` and
``collect.py``. ``--runs`` holds the run directories with their ``final_results.json`` and
``run_setup.json``. Nothing is written into them.

Output: one JSON line per annulus appended to ``--out``, with the S/N of every injected source
under each metric for each configuration, and with ``--summarize`` the ratios of the run's S/N to
the other two and the winner's gain over the seeded default under each metric.
"""
import argparse
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np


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


def measure(stage, annulus, n_draws, scratch):
    """Read injected sources' S/N with and without the despike in one annulus of a paper run.

    Parameters
    ----------
    stage : str
        The paper's stage as ``collect.TARGETS`` names it, for example "D2K" or "D2".
    annulus : int
        Index of the annulus, from 0.
    n_draws : int
        Number of injection draws. Each draw places the run's number of sources at fresh
        positions and is reduced once per configuration.
    scratch : str
        Folder the runner may write to.

    Returns
    -------
    dict
        The stage, the annulus, its contrast, and under "snr" for each configuration ("default",
        "winner") and each metric ("run", "none" and, where the checkout has the core-sparing rule,
        "isolated") the list of S/N values, one per injected source and draw, in the same order.
    """
    import collect as C
    from klip_tpe import RunConfig, ValidationConfig
    from klip_tpe.runner import Runner

    t0 = time.time()
    d, _, _ = C.TARGETS[stage]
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
    sub = [tuple(float(v) for v in t) for t in (setup.get("subtract_known") or [])]
    a = next(x for x in fr["annuli"] if int(x["annulus"]) == int(annulus))
    ia, rin, rout, contrast = a["annulus"], a["inrad"], a["outrad"], a["contrast"]
    k_seed = int(a.get("k_default") or k_flat)
    cfg = RunConfig(ann_edges=list(setup.get("ann_edges") or [rin, rout]), n_iter=1, n_init=1, seed=99 + ia,
                    n_sources=int(setup.get("n_sources", 3)), defaults=dict(seeded),
                    validation=ValidationConfig(n_top=1, n_valid=1),
                    save_fits=False, save_eval_images=False, write_setup_files=False, subtract_known=list(sub),
                    **legacy_settings(RunConfig, setup))
    runner = Runner(red, space, obj, samp, cfg, scratch, log=lambda s: None)
    runner.ia = ia
    runner.contrast = contrast
    n_run = len(a.get("winner_sources") or [])
    if n_run:
        runner._nsrc_cache[ia] = n_run
    x0 = runner._project(runner._default_vector(k_seed), is_random=False)
    x_win = C.run_vector(a["winner_x"], run_params, space) if run_params else np.asarray(a["winner_x"], float)
    m_run = obj.metric
    metrics = {"run": m_run, "none": replace(m_run, declip_nsig=None)}
    if hasattr(m_run, "declip_isolated"):  # the core-sparing rule came with the package's commit 5feefd0
        metrics["isolated"] = replace(m_run, declip_isolated=True)
    snr = {c: {m: [] for m in metrics} for c in ("default", "winner")}
    rlo, rhi = runner._band(ia, space.decode(x0))
    for _ in range(n_draws):
        src = samp.sample(runner._nsrc(ia), rlo, rhi, runner.rng, contrast)
        rhos, thetas = [s.rho for s in src], [s.theta for s in src]
        for name, x in (("default", x0), ("winner", x_win)):
            img = np.asarray(runner._reduce(space.decode(x), src, tag="despike_check").image, float)
            for mname, m in metrics.items():
                snr[name][mname].extend(float(v) for v in m.per_source(img, None, rhos, thetas))
    return {"stage": stage, "annulus": int(ia), "inrad_as": rin * red.pxscale, "outrad_as": rout * red.pxscale,
            "contrast": float(contrast), "n_draws": n_draws, "n_sources": int(runner._nsrc(ia)),
            "fwhm_px": float(red.fwhm), "run_declip_nsig": m_run.declip_nsig,
            "run_declip_isolated": bool(getattr(m_run, "declip_isolated", False)), "snr": snr,
            "seconds": round(time.time() - t0, 1)}


def summarize(path):
    """Print, for every annulus and configuration, the run's S/N over the S/N of the other metrics.

    Parameters
    ----------
    path : str
        The JSON-lines file that the measurements were appended to.

    Returns
    -------
    None
        The table goes to standard output.
    """
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    allr = []
    for r in rows:
        for cname, s in r["snr"].items():
            run = np.array(s["run"], float)
            line = (f"{r['stage']:4s} annulus {r['annulus'] + 1} ({r['inrad_as']:.2f}-{r['outrad_as']:.2f} arcsec) "
                    f"{cname:8s} median S/N {np.median(run):6.2f} (run)")
            for other in ("isolated", "none"):
                if other not in s:
                    continue
                o = np.array(s[other], float)
                ok = np.isfinite(run) & np.isfinite(o) & (o > 0)
                q = run[ok] / o[ok]
                line += (f" | over {other}: median {np.median(q):.2f}, range {q.min():.2f}-{q.max():.2f}"
                         f" ({np.median(o[ok]):.2f})")
                if other == "none":
                    allr.extend(q.tolist())
            print(line + f"  n {len(run)}")
    print("\nWinner over seeded default on the same draws, under each metric (a draw's score is the median")
    print("S/N of its sources; the gain is the ratio of the medians over the draws)")
    for r in rows:
        ns = int(r["n_sources"])
        line = f"{r['stage']:4s} annulus {r['annulus'] + 1} ({r['n_draws']} draws)"
        for mname in ("run", "isolated", "none"):
            if mname not in r["snr"]["default"]:
                continue
            d = np.median(np.array(r["snr"]["default"][mname], float).reshape(-1, ns), axis=1)
            w = np.median(np.array(r["snr"]["winner"][mname], float).reshape(-1, ns), axis=1)
            line += f" | {mname}: {np.median(d):.2f} -> {np.median(w):.2f}, gain {np.median(w) / np.median(d):.2f}, ahead on {int((w > d).sum())}/{len(d)}"
        print(line)
    if allr:
        q = np.array(allr)
        print(f"all sources, run over none: median {np.median(q):.2f}, 16th-84th {np.percentile(q, 16):.2f}-"
              f"{np.percentile(q, 84):.2f}, range {q.min():.2f}-{q.max():.2f}, n {len(q)}")


def main():
    """Measure one annulus of the stages of the command line, or summarize a results file.

    Returns
    -------
    int
        0 when every stage was measured or the file summarized.  Each measurement is appended to
        ``--out`` as one JSON line.
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("stages", nargs="*", help="D2K, D2 or another stage of collect.TARGETS")
    ap.add_argument("--code", default=None, help="the klip-tpe checkout to run")
    ap.add_argument("--runs", default=None, help="folder holding the run directories")
    ap.add_argument("--scratch", default=None, help="folder the runner may write to")
    ap.add_argument("--annulus", type=int, default=0, help="index of the annulus, from 0 (default 0)")
    ap.add_argument("--draws", type=int, default=8, help="number of injection draws (default 8)")
    ap.add_argument("--out", default=None, help="JSON-lines file to append the measurements to")
    ap.add_argument("--summarize", default=None, help="print the table of this results file and exit")
    a = ap.parse_args()
    if a.summarize:
        summarize(a.summarize)
        return 0
    if not (a.stages and a.code and a.runs and a.scratch and a.out):
        ap.error("stages, --code, --runs, --scratch and --out are required for a measurement")
    code = os.path.abspath(os.path.expanduser(a.code))
    sys.path.insert(0, os.path.join(code, "paper_runs"))
    sys.path.insert(0, code)
    os.environ["RUNS_DIR"] = os.path.abspath(os.path.expanduser(a.runs))
    import klip_tpe
    if not os.path.abspath(klip_tpe.__file__).startswith(code + os.sep):
        raise SystemExit(f"klip_tpe was imported from {klip_tpe.__file__}, not from {code}")
    for st in a.stages:
        scratch = os.path.join(os.path.abspath(os.path.expanduser(a.scratch)), f"despike_{st}_{a.annulus}")
        os.makedirs(scratch, exist_ok=True)
        r = measure(st, a.annulus, a.draws, scratch)
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        print(f"{st} annulus {a.annulus + 1}: {r['seconds']} s, {len(r['snr']['default']['run'])} sources")
    return 0


if __name__ == "__main__":
    sys.exit(main())
