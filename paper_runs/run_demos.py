#!/usr/bin/env python
"""Paper-quality runs of klip-tpe on the three public data sets + the search benchmark.

    python run_demos.py A      # beta Pic, 3 annuli, single partition
    python run_demos.py B      # beta Pic split into 4 time groups (partition selection)
    python run_demos.py C      # HD 95086 IRDIS K1+K2, 2 annuli
    python run_demos.py D      # HIP 65426 NIRCam F444W, pyKLIP: searched mode + maxnumbasis
    python run_demos.py DK     # the same on the built-in engine: searched nkeep_altroll / nkeep_psfref
    python run_demos.py D2     # D with HIP 65426 b taken out of the frames first (the paper's NIRCam run)
    python run_demos.py D2K    # ... on the built-in engine (both fit b once: hip65426b_negfc)
    python run_demos.py E      # benchmark: TPE / random / grid at matched budget (beta Pic)
    python run_demos.py G2     # the same benchmark on HD 95086  (SPHERE K1+K2, 20-D)
    python run_demos.py H2     # the same benchmark on HIP 65426 (JWST 2 rolls), pyKLIP
    python run_demos.py H2K    # ... on the built-in engine
    python run_demos.py H3     # H2 with HIP 65426 b taken out of the frames (the paper's NIRCam benchmark)
    python run_demos.py H3K    # ... on the built-in engine, with the grid arm

``WORKERS=6 python run_demos.py G2`` caps the core budget; the default is every core.
``NITER=1000 python run_demos.py A2`` raises every annulus to at least that many
evaluations (``BENCH_NITER`` for the benchmark stages, ``ITER_SCALE`` to multiply each
stage's own budget); see :func:`budget`.  ``long_run.sh`` drives all of them at once.

Everything lands in ``<this folder>/<name>/``, or ``$RUNS_DIR/<name>/`` when set --
``RUNS_DIR=~/klip_tpe_runs/paper python run_demos.py H2K`` -- which is the place for it when
this folder is synced (Dropbox): see :data:`OUT`.  collect.py, figs.py, rerun_paper.sh and
long_run.sh follow the same variable.
"""
import json
import os
import sys
import time

import numpy as np
from astropy.io import fits

from klip_tpe import (CalibrationConfig, Param, RunConfig, Runner, ValidationConfig, datasets)
from klip_tpe.instruments import generic
from klip_tpe.reducer import Dataset

#: Where every stage directory goes -- and so collect.py's summary.json and figs.py's
#: The NACO and SPHERE runs and benchmarks of the paper were made while the metric flattened
#: by default (radial-profile subtraction); klip-tpe 17a32d2 (2026-09-22) turned the default
#: off.  Pinned here, so a stage re-run today scores on the metric its paper numbers used:
#: the 2026-09-25 re-run of E2's grid arm took the new default beside TPE and random arms
#: that had flattened, and had to be run again.  The JWST stages were made after the change
#: and pin False.
FLATTEN_GROUND = True

#: Every stage of the paper was made while the instruments' builders despiked as the IDL predecessor
#: does.  On 2026-11-29 klip-tpe turned the builders' default to the despike that spares a core
#: (``declip_isolated``).  Pinned here, so a stage re-run today scores on the metric its paper numbers
#: used.
DECLIP_ISOLATED = False

#: And while a search told apart the configurations that reduce identically (the high-pass widths of one
#: boxcar, a ``k_klip`` past the references).  ``RunConfig.fold_equivalent`` folds them since 2026-11-29,
#: which changes a search's trajectory, so the stages pin the search they ran.
FOLD_EQUIVALENT = False

#: figures, which read this same OUT: this folder, or ``$RUNS_DIR`` when it is set
#: (rerun_paper.sh and long_run.sh read it too).  Point it outside a synced folder:
#: Dropbox cannot keep up with a fast search's rewrites and files "conflicted copies" of
#: them by the hundred, and once handed a stale checkpoint the real name (2026-09-23).
OUT = os.path.abspath(os.path.expanduser(os.environ.get("RUNS_DIR", "").strip()
                                         or os.path.dirname(os.path.abspath(__file__))))
os.makedirs(OUT, exist_ok=True)
BP = (0.452, 211.9)          # beta Pic b

#: beta Pic's debris disk, as azimuthal wedges (centre PA, half-width) in degrees.
#: Measured on the default reduction of this cube rather than taken from the literature: the
#: azimuthal excess across the 8-22 px annulus peaks at PA 28-38 and 208-222, which is the
#: catalogued near-edge-on axis.  +/-20 deg covers both lobes.
#:
#: What it is worth, measured on the same reduction, so the paper can say so: the disk bands
#: carry about +0.2 sigma of median excess over the rest of the ring, and cutting them costs
#: ~22% of the noise apertures.  At the innermost injection radius (12.7 px) the disk does
#: supply 26% of the ring scatter -- but comparable excesses sit at PA 244, 354 and 92, which
#: are speckles and stay.  The cut is defensible because the disk is known in advance and a
#: speckle is not; it is not a cure for the azimuthal structure in this field.
BP_DISK = [(29.0, 20.0), (209.0, 20.0)]


def bp_disk(reducer=None, shape=None):
    """``(forbidden_pa, pixel_mask)`` for beta Pic, or ``((), None)`` when DISK_CUT=0.

    Both halves or neither: injections that avoid a disk which still inflates the ring sigma
    are measured against a noise level nothing is scoring them at.
    """
    if os.environ.get("DISK_CUT", "1").strip() in ("0", "off", "no", ""):
        return (), None
    from klip_tpe.metrics import pa_wedge_mask
    if shape is None and reducer is not None:
        r0 = next(iter(reducer.reducers.values()))
        shape = r0.data.cube.shape[-2:]
    return BP_DISK, (None if shape is None else pa_wedge_mask(tuple(shape), BP_DISK))
HD = (0.62, 145.0)           # HD 95086 b
HIP = (0.826, 150.2)         # HIP 65426 b


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def show_mode():
    """The live-window mode for this stage, from ``$SHOW`` (default ``window``; ``0`` off).

    Every stage here already built a ``LiveDisplay`` -- but without ``show=``, which writes
    the panels to ``steps/`` and opens nothing.  That is indistinguishable from a broken
    display, and it is the same mistake the RX J0534 driver made.  The benchmarks had no
    display at all; they get one too, and because the window lives on the LiveDisplay class
    it is a single window that follows whichever slot is running rather than one per slot.
    """
    v = os.environ.get("SHOW", "window").strip() or "window"
    return None if v in ("0", "off", "no", "none", "") else v


def _display(d, **kw):
    from klip_tpe.display import LiveDisplay
    kw.setdefault("every", 10)
    return LiveDisplay(d, pdf_every=0, movie=False, dpi=100, show=show_mode(), **kw)


def budget(n_iter, n_init, bench=False):
    """Evaluation budget for a stage, with the environment allowed to raise it.

    The budgets written into the stages below are the ones the 2026-09 paper draft used,
    and on the convergence traces (Figures~5 and~12) the running best is still climbing at
    the end of several of them -- a search reported at a budget it has not converged at
    understates every strategy, and understates the guided one most, since that is the one
    still finding things.  Rather than edit the numbers in place and lose the record of
    what the draft ran, the stages ask here and the environment decides:

      ``NITER``        per-annulus floor for the science stages (``BENCH_NITER`` for the
                       four benchmark stages); the stage runs at least this many.
      ``ITER_SCALE``   multiply each stage's own budget (so the relative weighting of a
                       wide outer annulus against a narrow inner one is preserved).

    Both may be set; the larger wins per annulus.  ``n_init`` follows at each annulus'
    own warm-up fraction -- a longer search with the original 80 random draws would spend
    a smaller fraction of its budget on the warm-up and change what is being compared.
    Unset, everything returns exactly what the stage asked for, so a plain
    ``python3 run_demos.py A2`` still reproduces the draft.
    """
    scale = float(os.environ.get("ITER_SCALE", "1") or 1)
    floor = int(os.environ.get("BENCH_NITER" if bench else "NITER", "0") or 0)
    scalar = not isinstance(n_iter, (list, tuple))
    its = [n_iter] if scalar else list(n_iter)
    ins = [n_init] * len(its) if not isinstance(n_init, (list, tuple)) else list(n_init)
    out_it, out_in = [], []
    for it, ini in zip(its, ins):
        new = max(floor, int(round(it * scale)))
        out_it.append(new)
        out_in.append(max(20, int(round(ini * new / float(it)))))
    if (out_it != its or out_in != ins):
        log(f"  budget: n_iter {its} -> {out_it}, n_init {ins} -> {out_in}"
            f"  (ITER_SCALE={scale}, {'BENCH_NITER' if bench else 'NITER'}={floor})")
    return (out_it[0], out_in[0]) if scalar else (out_it, out_in)


def workers():
    """The core budget for this stage, from ``$WORKERS`` (``rerun_paper.sh`` exports it).

    Every reducer here used to say ``max_workers=workers()``, which means *every core on the
    machine*.  ``rerun_paper.sh`` has always exported WORKERS and nothing has ever read it,
    so ``WORKERS=4 ./rerun_paper.sh bench`` ran on all 32 -- which is only correct when the
    stage is the only thing on the machine, and it never is: four searches at 32 workers
    each took single reductions from 6 s to 729 s and killed one run outright.
    """
    w = os.environ.get("WORKERS", "auto").strip() or "auto"
    return w if w in ("auto", "max", "all") else int(w)


# ---------------------------------------------------------------- beta Pic
def betapic_dataset(groups=1):
    f = datasets.fetch("naco_betapic", quiet=True)
    inst = datasets.INSTRUMENT["naco_betapic"]
    ds = generic.load_cube(f["cube"], f["angles"], psf=f["psf"], name="betapic")
    # The distributed template is NORMALISED (flux 1.000000000 inside r = 2.000 px), so its
    # own sum -- 4.349, what star_flux=None would use -- is not beta Pic's brightness and
    # leaves the axis 9.4e5 from a contrast.  datasets.PHOTOMETRY carries VIP's published
    # starphot for this very cube, in that same aperture; converting it to the template's
    # normalisation gives 3.327e6, and beta Pic b then measures dL' = 7.79 against Absil et
    # al. (2013)'s 8.01 +/- 0.16 from these same data (scripts/check_betapic_contrast.py).
    # The halo fit that used to stand here was invalid on coronagraphic data and returned
    # fluxes 5.28x and 8.04x apart on runs A2 and B2.
    p = datasets.PHOTOMETRY["naco_betapic"]
    sf = generic.star_flux_from_aperture_photometry(ds.meta["psf"], p["starphot"], p["aperture_px"])
    if groups <= 1:
        return {"betapic": ds}, sf, inst
    n = ds.cube.shape[0]
    edges = np.linspace(0, n, groups + 1).astype(int)
    out = {}
    for k in range(groups):
        sl = slice(edges[k], edges[k + 1])
        out[f"g{k + 1}"] = Dataset(ds.cube[sl], ds.angles[sl],
                                   {kk: v[sl] for kk, v in (ds.tags or {}).items()} or None,
                                   texp=float(edges[k + 1] - edges[k]), name=f"g{k + 1}",
                                   meta=dict(ds.meta))
    return out, sf, inst


def run_A():
    dsets, sf, inst = betapic_dataset(1)
    red = generic.make_reducer(dsets, star_flux=sf, max_workers=workers(), log=log, **inst)
    space = generic.make_space(red, k_klip_max=30)
    space.project = generic.make_guard(red, k_max=30)
    fpa, pmask = bp_disk(red)
    obj, samp = generic.default_config(red, known=[BP], forbidden_pa=fpa, pixel_mask=pmask,
                                       flatten=FLATTEN_GROUND, declip_isolated=DECLIP_ISOLATED)
    n_iter, n_init = budget([400, 300, 300], [80, 60, 60])
    cfg = RunConfig(fold_equivalent=FOLD_EQUIVALENT,
                    ann_edges=[8, 16, 26, 40], n_iter=n_iter, n_init=n_init, seed=11,
                    validation=ValidationConfig(n_top=3, n_valid=5), n_sources=3,
                    calibration=CalibrationConfig(target=(4.0, 6.0), aim=5.0, n_remeasure=3),
                    defaults={"k_klip": 10}, fm_curve=True, verify=True, param_verify=True,
                    save_eval_images=False)
    d = os.path.join(OUT, "A_betapic")
    Runner(red, space, obj, samp, cfg, d, log=log,
           callbacks=[_display(d)]).run()


def run_A2():
    """Run A with annulus edges that keep beta Pic b (16.6 px) well inside one annulus
    rather than on a seam, so the real companion is an honest independent check."""
    dsets, sf, inst = betapic_dataset(1)
    red = generic.make_reducer(dsets, star_flux=sf, max_workers=workers(), log=log, **inst)
    space = generic.make_space(red, k_klip_max=30)
    space.project = generic.make_guard(red, k_max=30)
    fpa, pmask = bp_disk(red)
    obj, samp = generic.default_config(red, known=[BP], forbidden_pa=fpa, pixel_mask=pmask,
                                       flatten=FLATTEN_GROUND, declip_isolated=DECLIP_ISOLATED)
    n_iter, n_init = budget([400, 300, 300], [80, 60, 60])
    cfg = RunConfig(fold_equivalent=FOLD_EQUIVALENT,
                    ann_edges=[6, 12, 24, 40], n_iter=n_iter, n_init=n_init, seed=11,
                    validation=ValidationConfig(n_top=3, n_valid=5), n_sources=3,
                    calibration=CalibrationConfig(target=(4.0, 6.0), aim=5.0, n_remeasure=3),
                    defaults={"k_klip": 10}, fm_curve=True, verify=True, param_verify=True,
                    save_eval_images=False)
    d = os.path.join(OUT, "A2_betapic")
    Runner(red, space, obj, samp, cfg, d, log=log,
           callbacks=[_display(d)]).run()


def run_B():
    dsets, sf, inst = betapic_dataset(4)
    red = generic.make_reducer(dsets, star_flux=sf, max_workers=workers(), log=log,
                               partition_label="group", **inst)
    space = generic.make_space(red, k_klip_max=12, max_drop=2)
    space.project = generic.make_guard(red, k_max=12, n_min_ref=5)
    fpa, pmask = bp_disk(red)
    obj, samp = generic.default_config(red, known=[BP], forbidden_pa=fpa, pixel_mask=pmask,
                                       flatten=FLATTEN_GROUND, declip_isolated=DECLIP_ISOLATED)
    n_iter, n_init = budget(400, 80)
    cfg = RunConfig(fold_equivalent=FOLD_EQUIVALENT,
                    ann_edges=[8, 22], n_iter=n_iter, n_init=n_init, seed=12, n_sources=3,
                    validation=ValidationConfig(n_top=3, n_valid=5),
                    calibration=CalibrationConfig(target=(4.0, 6.0), aim=5.0, n_remeasure=3),
                    defaults={"k_klip": 5}, fm_curve=True, save_eval_images=False)
    d = os.path.join(OUT, os.environ.get("B_DIR", "B_betapic_groups"))
    Runner(red, space, obj, samp, cfg, d, log=log,
           callbacks=[_display(d)]).run()


# ---------------------------------------------------------------- HD 95086
def hd95086_objects():
    files = datasets.fetch("sphere_hd95086", quiet=True)
    inst = datasets.INSTRUMENT["sphere_hd95086"]
    ang = fits.getdata(files["angles"])
    dsets, sf, lam = {}, {}, {}
    # The flux frames are ALREADY on the science frames' scale in this distribution: the DIT
    # ratio and the ND transmission went in when the products were made.  Applying
    # dit_science/dit_flux/nd_transmission here as well over-counted the star by 1347x and
    # moved the whole contrast axis of runs C and G2 with it.  See tutorial 02 for the
    # arithmetic against HD 95086 b's published contrast.
    for b in ("K1", "K2"):
        ds = generic.load_cube(files[f"cube_{b}"], ang, psf=files[f"psf_{b}"], name=b)
        dsets[b] = ds
        p = ds.meta["psf"]
        sf[b] = float(p[p > 0].sum())
        lam[b] = inst["lam_m"] if b == "K1" else inst["lam_m_K2"]
    red = generic.make_reducer(dsets, pxscale=inst["pxscale"], lam_m=lam, diam_m=inst["diam_m"],
                               star_flux=sf, max_workers=workers(), log=log, partition_label="channel")
    return red


def run_C():
    red = hd95086_objects()
    space = generic.make_space(red, k_klip_max=30)
    space.project = generic.make_guard(red, k_max=30)
    obj, samp = generic.default_config(red, known=[HD], flatten=FLATTEN_GROUND,
                                       declip_isolated=DECLIP_ISOLATED)
    n_iter, n_init = budget([350, 300], [70, 60])
    cfg = RunConfig(fold_equivalent=FOLD_EQUIVALENT,
                    ann_edges=[20, 45, 75], n_iter=n_iter, n_init=n_init, seed=13, n_sources=3,
                    validation=ValidationConfig(n_top=3, n_valid=5),
                    calibration=CalibrationConfig(target=(4.0, 6.0), aim=5.0, n_remeasure=3),
                    defaults={"k_klip": 10}, fm_curve=True, verify=True, save_eval_images=False)
    d = os.path.join(OUT, "C_hd95086")
    Runner(red, space, obj, samp, cfg, d, log=log,
           callbacks=[_display(d)]).run()


# ---------------------------------------------------------------- HIP 65426 (JWST)
def hip65426_objects(partition="all", engine="pyklip", library=True):
    """Reducer for the ERS 1386 F444W rolls, on an absolute contrast axis.

    ``engine`` picks the PSF subtraction and, with it, what the searched reference library
    is (``library=True``): ``'pyklip'`` searches pyKLIP's own correlation ranking -- ``mode``
    (ADI / RDI / ADI+RDI, default RDI) and ``maxnumbasis`` (most-correlated frames kept per
    target and sector); ``'klip'`` is the built-in annular KLIP with ``nkeep_altroll`` /
    ``nkeep_psfref``, one count per pool.  (Between 2026-09-22 and 09-23 the nkeep counts
    were installed on pyKLIP, which ignored them -- see the CHANGELOG.)  ``library=False``
    installs neither, for rebuilding a run that searched neither.

    The star cannot be measured off these frames -- HIP 65426 and the reference star phi Cen
    are both behind MASK335R in every exposure -- so both the flux scale and the star's
    position are imported.  ``datasets.PHOTOMETRY['hip65426_f444w']`` carries them with their
    provenance and the check that pins them; ``docs/FLUX_CALIBRATION.md`` has the reasoning,
    including why the occulter's T(rho) is deliberately NOT part of the star flux.

    ``partition='all'`` (default since 2026-09-17): both rolls in ONE partition, so that
    pyKLIP's searched ``mode`` means something.  A partition is reduced on its own; with one
    per roll every frame in it shared a PA, so ADI had no reference frames and ADI+RDI was
    RDI -- the other roll was never in the basis, and on top of that pyKLIP at movement 0
    put each frame in its OWN basis (fixed in the backend).  Runs D and H2 before this date
    "elected RDI" against two modes that could not work.  With both rolls together, at the
    seeded default k = 10: injected S/N 6.2 ADI, 6.9 RDI, 7.2 ADI+RDI -- a real choice.
    ``partition='roll'`` keeps the old per-roll layout (one k block per roll, RDI only in
    effect).
    """
    import glob
    from klip_tpe import stpsf_psf
    from klip_tpe.backends import spaceklip as sk
    D = os.path.expanduser("~/.klip_tpe/data/jwst_hip65426")
    files = sorted(glob.glob(os.path.join(D, "jw*calints.fits")))
    phot = datasets.PHOTOMETRY["hip65426_f444w"]
    dsets, info = sk.load_calints(files, science_target="HIP65426", partition=partition,
                                  star_center=tuple(phot["star_center"]), log=log)
    # Off-axis PSF of the actual mask on a ladder of separations, with the mask throughput
    # measured from the same grid.  A Gaussian is the wrong shape AND the wrong scale here:
    # it needs contrast 40 to reach the peak the real PSF reaches at 320.
    #
    # STPSF itself is only needed when the grid is NOT cached -- offaxis_grid and
    # unocculted_ee both check the cache before importing it -- so a machine whose Python is
    # too old for STPSF (it wants >= 3.10) can still run this from a copied cache.  Point
    # KLIP_TPE_DATA at the directory that holds `stpsf_cache/`.  There is deliberately no
    # fallback: without the grid this path used GaussianPSF(star_flux=1.0) and called raw
    # detector units a contrast, which is how run D shipped an axis 2.3e5 off.
    try:
        grid = stpsf_psf.offaxis_grid("NIRCam", info["filter"] or "F444W", image_mask="MASK335R",
                                      seps_as=np.arange(0.2, 3.01, 0.2), stamp_px=41, nlambda=3,
                                      log=log)
        # one flux for each normalization aperture of the stamps (RunConfig.ee_aperture): the
        # encircled energy about the PSF for new runs, about the image's middle for runs made
        # before 2026-11-25, which keep their whole pixels
        sf = stpsf_psf.star_flux_pair(
            grid, phot["flux_density_jy"], info["pixar_sr"], bunit=info["bunit"] or "MJy/sr",
            optics_transmission=phot["optics_transmission"], log=log)
    except ImportError as exc:
        raise RuntimeError(
            f"runs D and H2 need the STPSF off-axis grid and it is not in the cache "
            f"({stpsf_psf.cache_dir()}).  Either install STPSF and its data files "
            f"(pip install stpsf, Python >= 3.10, STPSF_PATH=<stpsf-data>) or copy a cached "
            f"grid there and set KLIP_TPE_DATA.  See docs/FLUX_CALIBRATION.md.  ({exc})"
        ) from exc
    model = stpsf_psf.library(grid, star_flux=sf)
    red = sk.make_reducer(dsets, injection_model=model, mode="RDI" if engine == "pyklip" else "ADI+RDI",
                          backend=engine, max_workers=workers(), log=log)
    # The searched library, in each engine's own terms.  This sequence has 2 science frames
    # per roll and 18 phi Cen frames: on pyKLIP, maxnumbasis runs 1-20 over the union and mode
    # picks the pools; on the built-in engine the counts run [0, 2] (the other roll) and
    # [0, 18], their sum floored at 2 by ReferenceLibraryGuard.
    if library and partition == "all" and len(red.reducers) == 1:
        r0 = next(iter(red.reducers.values()))
        nref = 0 if r0.data.ref_cube is None else int(np.shape(r0.data.ref_cube)[0])
        part = np.round(np.asarray(r0.data.angles, float), 1).astype(str)
        if nref >= 2 and np.unique(part).size >= 2:
            if engine == "klip":
                r0.set_reference_library(partition=part, ref_group="psfref", n_min_ref=2, metric="cc")
                log(f"  library: searched -- nkeep_altroll over {part.size} science frames in "
                    f"{np.unique(part).size} rolls, nkeep_psfref over {nref} reference frames")
            else:
                r0.set_native_library(partition=part, default_mode="RDI")
                log(f"  library: pyKLIP's own ranking searched -- mode (default RDI) and "
                    f"maxnumbasis over {r0._native_lib['n_alt']} other-roll + {nref} reference frames")
    return red


#: The head-to-head: each NIRCam stage on both engines, into its own directory.  (The old
#: D_hip65426 is a valid mode-only pyKLIP run from 2026-09-20; H2_bench_jwst's newest slots
#: searched the dead nkeep counts and should be superseded or ignored.)
ENGINE_DIRS = {"D": {"pyklip": "D_hip65426_pyklip", "klip": "D_hip65426_klip"},
               # D with HIP 65426 b taken out of the frames first (RunConfig.subtract_known)
               "D2": {"pyklip": "D2_hip65426_pyklip_sub", "klip": "D2_hip65426_klip_sub"},
               "H2": {"pyklip": "H2_bench_jwst_pyklip", "klip": "H2_bench_jwst_klip"},
               # H2 on D2's objective: HIP 65426 b subtracted
               "H3": {"pyklip": "H3_bench_jwst_pyklip_sub", "klip": "H3_bench_jwst_klip_sub"}}

#: Where the negative-fake-companion fit of HIP 65426 b is kept, so both engines (and a
#: re-run) subtract the same values.
NEGFC_HIP = os.path.join(OUT, "_negfc", "hip65426b.json")


def hip65426b_negfc(refit=False):
    """HIP 65426 b on this axis -- position and contrast -- fitted once by the negative-fake-
    companion method (klip_tpe.companion) in pyKLIP's seeded default over run D's inner
    annulus.  That default is RDI: its reference library is the reference star, which does
    not hold the companion, so the reduction is linear in the companion's flux and the fit is
    unbiased.  (Fitted in a basis built from the other roll -- ADI, which holds the companion
    -- the contrast comes out ~15% higher, because it absorbs that configuration's own
    subtraction of a bright source.)  Both engines use one injection model, so one fit
    serves both.

    Why subtract at all: in runs D and DK the companion's light, spread by the reduction over
    its KLIP sector, set the metric's ring scatter at 5-14x the companion-free value across
    the inner annulus and ~2x at 2.2", far beyond the 1.5-FWHM known-source exclusion.  The
    searches optimized that: with the companion removed, their winners are no better than
    the seeded default (outer annulus) or worse (inner)."""
    if os.path.exists(NEGFC_HIP) and not refit:
        with open(NEGFC_HIP) as f:
            return json.load(f)
    from klip_tpe.companion import fit_negative_companion
    red = hip65426_objects(engine="pyklip")
    space = generic.make_space(red, k_klip_max=18, search_angles=False)
    space.project = generic.make_guard(red, k_max=18, n_min_ref=4)
    obj, samp = generic.default_config(red, known=[HIP], flatten=False, declip_isolated=DECLIP_ISOLATED)
    cfg = RunConfig(fold_equivalent=FOLD_EQUIVALENT,
                    ann_edges=[6, 20, 45], n_iter=1, n_init=1, seed=14, n_sources=2, defaults={"k_klip": 10},
                    validation=ValidationConfig(n_top=1, n_valid=1), save_fits=False, save_eval_images=False,
                    write_setup_files=False, fm_curve=False)
    runner = Runner(red, space, obj, samp, cfg, os.path.join(OUT, "_negfc", "_runner"), log=lambda s: None)
    runner.ia, runner.contrast = 0, 1e-4
    c0 = space.decode(runner._project(runner._default_vector(10), is_random=False))
    if c0.params.get("mode") != "RDI":
        raise SystemExit(f"HIP 65426 b must be fitted in an RDI basis, got mode {c0.params.get('mode')!r}")
    log(f"fitting HIP 65426 b by negative injection in pyKLIP's seeded default "
        f"({ {k: c0.params[k] for k in ('mode', 'maxnumbasis', 'k_klip', 'filter')} }), zone 6-20 px")
    fit = fit_negative_companion(lambda s: np.asarray(runner._reduce(c0, s, tag="negfc").image, float),
                                 HIP[0], HIP[1], 3.3e-4, red.fwhm, red.pxscale,
                                 angle_convention=red.angle_convention, log=log)
    fit.update(engine="pyklip", zone_px=[6, 20],
               config={k: (v if isinstance(v, str) else float(v)) for k, v in c0.params.items()},
               date=time.strftime("%Y-%m-%d"))
    os.makedirs(os.path.dirname(NEGFC_HIP), exist_ok=True)
    with open(NEGFC_HIP, "w") as f:
        json.dump(fit, f, indent=1)
    return fit


def preflight(runner, what):
    """Refuse to start a search with a dimension that changes nothing (klip_tpe.liveness)."""
    from klip_tpe.liveness import check_live_dimensions, dead_dimensions
    log(f"{what}: liveness pre-flight, moving each searched dimension alone")
    dead = dead_dimensions(check_live_dimensions(runner, log=log))
    if dead:
        raise SystemExit(f"{what}: searched dimension(s) that change nothing: {dead} -- not starting")


def run_D(engine="pyklip", subtract=False):
    """``subtract=True`` is stage D2 / D2K: the same search with HIP 65426 b taken out of the
    frames before every reduction (hip65426b_negfc), into its own directory."""
    extra, key = {}, "D"
    if subtract:
        f = hip65426b_negfc()
        extra["subtract_known"] = [(float(f["rho"]), float(f["pa"]), float(f["contrast"]))]
        key = "D2"
        log(f"D2 ({engine}): subtracting HIP 65426 b, contrast {f['contrast']:.4e} at "
            f"{f['rho']:.4f}\" PA {f['pa']:.2f} ({NEGFC_HIP})")
    red = hip65426_objects(engine=engine)
    # The library comes with the reducer: `mode` + `maxnumbasis` on pyKLIP, nkeep_altroll /
    # nkeep_psfref on the built-in engine.
    space = generic.make_space(red, k_klip_max=18, search_angles=False)
    space.project = generic.make_guard(red, k_max=18, n_min_ref=4)
    obj, samp = generic.default_config(red, known=[HIP], flatten=False, declip_isolated=DECLIP_ISOLATED)
    n_iter, n_init = budget([200, 150], [40, 30])
    # 2, not 4: NIRCam's coronagraphic field is small enough that four sources at one
    # contrast perturb the KLIP basis each other sees.  The Mawet ring still holds 9 clean
    # apertures at 4 (measured on this run's own stitch), so it is mutual contamination
    # that sets this, not ring starvation -- n_sources_rule's packing cap would allow 4.
    cfg = RunConfig(fold_equivalent=FOLD_EQUIVALENT,
                    ann_edges=[6, 20, 45], n_iter=n_iter, n_init=n_init, seed=14, n_sources=2,
                    validation=ValidationConfig(n_top=3, n_valid=5),
                    calibration=CalibrationConfig(target=(4.0, 6.0), aim=5.0, n_remeasure=3),
                    # each trial scored as the mean of 3 fresh source draws, as MIRI does.
                    # NIRCam reductions are ~2.2 s (MIRI is 22.6), so this is the cheap end of
                    # the trade that on MIRI took the objective's sd from 0.84 to 0.48.
                    n_remeasure=3,
                    defaults={"k_klip": 10}, fm_curve=False, save_eval_images=False, **extra)
    d = os.path.join(OUT, ENGINE_DIRS[key][engine])
    runner = Runner(red, space, obj, samp, cfg, d, log=log, callbacks=[_display(d)])
    preflight(runner, f"{key} ({engine})")
    runner.run()


# ---------------------------------------------------------------- benchmark
def run_E():
    from klip_tpe.bench import run_benchmark
    dsets, sf, inst = betapic_dataset(1)
    red = generic.make_reducer(dsets, star_flux=sf, max_workers=workers(), log=lambda s: None, **inst)
    fpa, pmask = bp_disk(red)
    obj, samp = generic.default_config(red, known=[BP], forbidden_pa=fpa, pixel_mask=pmask,
                                       flatten=FLATTEN_GROUND, declip_isolated=DECLIP_ISOLATED)

    def make_runner(mode, seed, run_dir):
        space = generic.make_space(red, k_klip_max=30)
        space.project = generic.make_guard(red, k_max=30)
        cfg = RunConfig(fold_equivalent=FOLD_EQUIVALENT,
                        ann_edges=[8, 22], n_iter=300, n_init=60, seed=seed, search_mode=mode, n_sources=3,
                        validation=ValidationConfig(n_top=3, n_valid=5),
                        calibration=CalibrationConfig(forced=[3.0e-4]),    # measured on the current axis, see run_E2
                        defaults={"k_klip": 10}, fm_curve=False, save_fits=False, save_eval_images=False,
                        write_setup_files=False)
        return Runner(red, space, obj, samp, cfg, run_dir, log=lambda s: None)

    run_benchmark(make_runner, modes=bench_modes(("tpe", "random", "grid")), seeds=(0, 1, 2, 3, 4),
                  n_iter=300, n_init=60, out_dir=os.path.join(OUT, "E_bench"), log=log)


def run_F():
    """The same benchmark at HIGH dimension: the 4-group beta Pic split (38 searched
    dimensions with the two partition-exclusion slots), TPE vs random only -- a coarse
    grid is not a meaningful strategy in 38 dimensions."""
    from klip_tpe.bench import run_benchmark
    dsets, sf, inst = betapic_dataset(4)
    red = generic.make_reducer(dsets, star_flux=sf, max_workers=workers(), log=lambda s: None,
                               partition_label="group", **inst)
    fpa, pmask = bp_disk(red)
    obj, samp = generic.default_config(red, known=[BP], forbidden_pa=fpa, pixel_mask=pmask,
                                       flatten=FLATTEN_GROUND, declip_isolated=DECLIP_ISOLATED)

    def make_runner(mode, seed, run_dir):
        space = generic.make_space(red, k_klip_max=12, max_drop=2)
        space.project = generic.make_guard(red, k_max=12, n_min_ref=5)
        cfg = RunConfig(fold_equivalent=FOLD_EQUIVALENT,
                        ann_edges=[8, 22], n_iter=300, n_init=60, seed=seed, search_mode=mode,
                        n_sources=3, validation=ValidationConfig(n_top=3, n_valid=5),
                        calibration=CalibrationConfig(forced=[3.0e-4]),    # measured on the current axis, see run_F2
                        defaults={"k_klip": 5}, fm_curve=False, save_fits=False,
                        save_eval_images=False, write_setup_files=False)
        return Runner(red, space, obj, samp, cfg, run_dir, log=lambda s: None)

    run_benchmark(make_runner, modes=bench_modes(("tpe", "random")), seeds=(0, 1, 2, 3, 4),
                  n_iter=300, n_init=60, out_dir=os.path.join(OUT, "F_bench_highdim"), log=log)


def _forced_list(forced, ann_edges):
    """``CalibrationConfig.forced`` is per annulus, so a multi-annulus bench needs one
    contrast per annulus.  A scalar means "this one everywhere", which is right for the
    single-annulus benches and wrong the moment a bench grows a second annulus: the
    calibrated contrast is a property of the zone, not of the target."""
    nann = max(len(ann_edges) - 1, 1)
    vals = list(forced) if isinstance(forced, (list, tuple)) else [forced] * nann
    if len(vals) != nann:
        raise ValueError(f"{len(vals)} forced contrast(s) for {nann} annuli: give one each")
    return vals


def bench_modes(default):
    """The benchmark arms to run, overridable with ``$BENCH_MODES``.

    One arm at a time is what a re-run needs.  ``run_benchmark`` skips finished slots and
    resumes check-pointed ones -- right for relaunching after an interruption, and exactly
    wrong when one arm has to be recomputed because its sampler changed.  Retire that arm
    first (``scripts/supersede_bench_mode.py``), then name it here, and the other arms keep
    their tag and stay comparable instead of being recomputed for nothing.
    """
    env = os.environ.get("BENCH_MODES", "").replace(",", " ").split()
    if not env:
        return tuple(default)
    bad = [m for m in env if m not in default]
    if bad:
        raise SystemExit(f"BENCH_MODES={bad} not in this stage's arms {tuple(default)}")
    print(f"  (BENCH_MODES={' '.join(env)}: running {len(env)} of {len(default)} arms)")
    return tuple(env)


def _bench_hi(tag, groups, modes, k_max, max_drop, defaults, forced, ann_edges, out, seeds=range(8),
              n_iter=800, n_init=80, n_top=8, n_valid=15, make_red=None, known=None, n_sources=3,
              add_params=None, search_angles=True, n_min_ref=5, n_remeasure=1, preflight_check=False,
              flatten=None, subtract=None):
    """The benchmark again, with enough statistical power to settle it.

    Run F reported TPE behind random after validation (9.34 +/- 0.57 vs 9.64 +/- 0.53,
    paired -0.30 +/- 0.14) and the first reading was that it had not searched long enough.
    The traces say otherwise: TPE's running best had plateaued by ~eval 180 (+0.04 over the
    last 100) while *random* was still climbing (+0.44, one seed's best at eval 290), so the
    budget was short for random, not for TPE.

    What was actually short was the validation.  A single validated score carries a
    trial-to-trial sd of 1.39; with 5 trials that is +/-0.62 per candidate, twice the
    difference being reported, and across the 3 candidates per seed the rank correlation
    between search score and validated score was +0.00 (TPE) and -0.50 (random) -- the
    search score barely predicted the validated one at all.  So this run gives random a
    budget it can finish (800), keeps the same for TPE, triples the validated candidates
    and triples the trials each, and adds three more seeds to the paired test.
    """
    from klip_tpe.bench import run_benchmark
    if make_red is None:                      # the default subject: beta Pic, as runs E2/F2
        def make_red():
            dsets, sf, inst = betapic_dataset(groups)
            return generic.make_reducer(dsets, star_flux=sf, max_workers=workers(), log=lambda s: None,
                                        partition_label="group" if groups > 1 else "dataset", **inst)
    n_iter, n_init = budget(n_iter, n_init, bench=True)
    red = make_red()
    kn = list(known if known is not None else [BP])
    fpa, pmask = bp_disk(red) if kn == [BP] else ((), None)     # only beta Pic has the disk
    obj, samp = generic.default_config(red, known=kn, forbidden_pa=fpa, pixel_mask=pmask,
                                       declip_isolated=DECLIP_ISOLATED,
                                       **({} if flatten is None else {"flatten": flatten}))

    def make_runner(mode, seed, run_dir):
        # max_drop=None: leave make_space's own default, which is what the matching science
        # run used -- the benchmark should search the problem that run actually solved
        kw = {} if max_drop is None else {"max_drop": max_drop}
        space = generic.make_space(red, k_klip_max=k_max, search_angles=search_angles, **kw)
        for pr in (add_params or ()):
            space.add(pr())
        space.project = generic.make_guard(red, k_max=k_max, n_min_ref=n_min_ref)
        cfg = RunConfig(fold_equivalent=FOLD_EQUIVALENT,
                        ann_edges=ann_edges, n_iter=n_iter, n_init=n_init, seed=seed, search_mode=mode,
                        n_sources=n_sources, validation=ValidationConfig(n_top=n_top, n_valid=n_valid),
                        calibration=CalibrationConfig(forced=_forced_list(forced, ann_edges)),
                        defaults=defaults, n_remeasure=n_remeasure,
                        fm_curve=False, save_fits=False, save_eval_images=False, write_setup_files=False,
                        # known companions taken out of every reduction (RunConfig.subtract_known)
                        subtract_known=[tuple(float(v) for v in t) for t in (subtract or [])])
        # a display per slot, all blitting into the one shared window (see LiveDisplay._win):
        # a benchmark is the run you most want to watch and the one that had no window at all
        cbs = [_display(run_dir, every=25)] if show_mode() else []
        return Runner(red, space, obj, samp, cfg, run_dir, log=lambda s: None, callbacks=cbs)

    # reuse the batch already in this directory, so relaunching after an interruption
    # resumes the check-pointed slots instead of starting a fresh batch beside them
    d = os.path.join(OUT, out)
    if preflight_check:
        preflight(make_runner("tpe", 0, os.path.join(d, "_liveness")), tag)
    tag_file = os.path.join(d, "bench_tag.txt")
    tag = open(tag_file).read().strip() if os.path.exists(tag_file) else None
    if tag:
        log(f"resuming batch {tag} in {out}")
    run_benchmark(make_runner, modes=bench_modes(modes), seeds=tuple(seeds), n_iter=n_iter, n_init=n_init,
                  bench_tag=tag, out_dir=d, log=log)


def run_B2():
    """The beta Pic 4-group run, into its own directory.

    This was only ever reachable as ``B_DIR=B2_betapic_groups python3 run_demos.py B``,
    which is how a rerun driver asking for "B2" got a KeyError.  The paper's table names it
    B2, so it is a stage like the rest.
    """
    os.environ.setdefault("B_DIR", "B2_betapic_groups")
    run_B()


def run_F2():
    """Run F at 800 evaluations, 8 validated candidates x 15 trials, 8 seeds (38-D)."""
    # 3.0e-4 is MEASURED on the current beta Pic flux axis (scripts/calibrate_bench_contrast.py
    # F2: median S/N 4.47 at the default config, k_default 2).  It replaces 2.087e-3, "run B's
    # calibration" -- a number from before ff20c4b moved star_flux from the template's own sum
    # (4.3491) to VIP's published 3.3268e6.  On today's axis 2.087e-3 injects a 168-count peak,
    # a source nearly three times brighter than beta Pic b, and every configuration detects it.
    _bench_hi("F2", 4, ("tpe", "random"), 12, 2, {"k_klip": 5}, 3.0e-4, [8, 22], "F2_bench_highdim",
              flatten=FLATTEN_GROUND)


def run_E2():
    """Run E at the same power (9-D), so the two dimensionalities stay comparable."""
    # 3.0e-4, measured the same way (E2: median S/N 4.21, k_default 3); it replaces 1.31e-3,
    # "the contrast run A calibrated" on the pre-ff20c4b axis, which today injects a 105-count
    # peak -- about twice beta Pic b.  The archived E2_bench / F2_bench_highdim results were
    # produced on the old axis: their optimisation is valid (every configuration saw the same
    # injections) but their contrast labels are not comparable with anything measured now.
    _bench_hi("E2", 1, ("tpe", "random", "grid"), 30, 0, {"k_klip": 10}, 3.0e-4, [8, 22], "E2_bench",
              flatten=FLATTEN_GROUND)


# -- the same benchmark on the other two data sets --------------------------------------
#
# E2 and F2 are both beta Pic, and beta Pic has a bright, near-edge-on debris disk running
# straight through the [8, 22] px annulus they search.  The injected sources sit on a ring
# that contains disk flux, so the noise term of every S/N in those two runs is measured
# against a field that is not empty.
#
# That is a caveat on the *absolute* numbers, not on the comparison.  A seed fixes the
# injection RADII for the annulus and seeds the whole run, and every mode runs the same
# seeds, so tpe seed 0 and random seed 0 start from an identical seeded default -- visible in
# the bench summary, where those scores agree to four decimals.  The position ANGLES rotate
# per evaluation in both arms, as the reference does, so the disk's contribution is a
# common-mode term in both and largely cancels in the paired difference.
#
# Still, one target is one target.  G2 and H2 put the same protocol on two fields with no
# scattered-light disk in them, and in doing so give the benchmark a dimensionality ladder
# (9, 11, 20, 38) across three instruments and both ground and space, so "does TPE beat
# random?" can be answered as a trend rather than as an anecdote.
def run_G2():
    """HD 95086, SPHERE/IRDIS K1+K2 (20-D): two channels, no disk in scattered light.

    Configured as run C's first annulus -- same space, same k cap, and C's own calibrated
    contrast -- so the benchmark searches the problem the science run actually solved.
    """
    # 7.946e-6 is run C's annulus-1 calibration ON THE ABSOLUTE AXIS.  It replaces a forced
    # 5.899e-9, which was that same calibration read out of C_hd95086/annulus01 (written
    # 2026-09-13) two days BEFORE the star-flux fix of ff20c4b (2026-09-15) -- the one whose
    # own message says it "moved the contrast axis of tutorial 02 and paper runs C and G2".
    # hd95086_objects was fixed there and this constant was not, so the two disagreed by the
    # full 1347.0246 = dit_science/dit_flux/nd_transmission over-count.  A contrast of
    # 5.899e-9 puts the injection peak at 2.4e-4 counts in a cube whose pixels reach 5.8e+02:
    # below the float32 quantum, so the fakes were being rounded away before KLIP saw them
    # (reducer.py raises the RuntimeWarning that says so).  Run C itself still has to be
    # redone for the same reason -- its calibration.json predates the fix as well.
    # Two annuli, not one.  G2 used to take only C's FIRST annulus, [20, 45] px = 0.245-0.551",
    # and HD 95086 b is at 0.620" = 50.6 px -- 5.6 px (1.26 FWHM) beyond the outer edge.  So
    # the one benchmark on a field with a real companion never looked at it, while E2/F2
    # (beta Pic b at 16.6 px in [8, 22]) and H2 (HIP 65426 b at 13.2 px in [6, 20]) both do.
    # C's own split, [20, 45, 75], puts it inside annulus 2 but only 1.26 FWHM in, still on
    # the boundary.  [20, 36, 66] centres it instead -- 3.3 FWHM from the inner edge and 3.5
    # from the outer -- and keeps annulus 2 at C's 30 px width so one forced contrast stays
    # appropriate across the zone.
    #
    # Moving an edge invalidates C's calibrated contrasts, because the contrast that puts the
    # default configuration at median S/N 5 depends on the radii the sources are injected at.
    # These two were MEASURED for these zones by scripts/calibrate_bench_contrast.py, which runs
    # Runner.calibrate -- the same code path the science runs use: 1.112e-5 -> S/N 5.70
    # (k_default 2) and 4.773e-6 -> S/N 5.21 (k_default 4), both inside the (4, 6) target.
    # That script's control reproduces run C on C's own zones, 6.58 and 6.95 against C's
    # recorded 5.88 and 5.40.
    _bench_hi("G2", 1, ("tpe", "random"), 30, None, {"k_klip": 10}, (1.112e-5, 4.773e-6),
              [20, 36, 66], "G2_bench_sphere",
              make_red=hd95086_objects, known=[HD], n_sources=3, n_min_ref=10, flatten=FLATTEN_GROUND)


def run_H2(engine="pyklip"):
    """HIP 65426, JWST/NIRCam F444W: both rolls in one partition, a searched library.

    The other end of the range from beta Pic -- space, two frames per roll, a searched
    ADI/RDI/ADI+RDI mode, and a field with no disk at all.  Angles are not searched (run D
    does not search them either: with two frames per roll there is nothing to select on).
    """
    # 2.022e-04 is the calibrated contrast for this annulus on the ABSOLUTE axis, measured by
    # scripts/calibrate_bench_contrast.py H2 on 2026-09-17 (median S/N 4.74 at the default
    # configuration, k-scan optimum 4) -- both rolls in one partition, DQ-filled frames,
    # optics_transmission = 1, star centre (149.65, 172.96).  It replaces 1.637e-04 (the
    # same measurement with one partition per roll, where mode was degenerate) and, before
    # that, 2.324e-04, which was measured on frames the old sigma-clip repair had median-filtered
    # (the whole PSF, companion included) against a 0.561 "optics transmission" that only
    # existed to hide that; and before it a forced 5.270e1 -- a "contrast" of 52.7, the
    # raw-detector-units axis of flux_unit = 1.0.  See docs/FLUX_CALIBRATION.md.
    _bench_hi("H2" if engine == "pyklip" else "H2K", 1, ("tpe", "random"), 18, None, {"k_klip": 10}, 2.022e-04,
              [6, 20], ENGINE_DIRS["H2"][engine],
              make_red=lambda: hip65426_objects(engine=engine), known=[HIP], n_sources=2,
              search_angles=False, n_min_ref=2 if engine == "klip" else 4, preflight_check=True,
              flatten=False,
              # 3 draws per trial, averaged.  A benchmark exists to separate TPE from random,
              # and on MIRI a single draw scatters with sd 0.84 against a ~6 range -- most of
              # what such a benchmark measures is that noise.  NIRCam reductions are ~2.2 s, so
              # 16 slots x 800 evals goes from ~8 h to ~24 h.  This batch is already
              # incomparable to E2/F2/G2 (space, radprof, library, source count), so nothing
              # further is lost by also fixing what it measures.
              n_remeasure=3,
              # the library comes with the reducer (mode + maxnumbasis on pyKLIP, the two
              # counts on the built-in engine).  n_min_ref: the angular reference census on
              # pyKLIP (4, as before), the floor on the counts' SUM on the built-in engine (2).
              )


#: H3's injection contrast on the ABSOLUTE axis, with HIP 65426 b subtracted: measured by
#: ``scripts/calibrate_bench_contrast.py H3`` on 2026-09-27 (pyKLIP, seeded default: mode RDI,
#: k = 10; median S/N 4.59 over the 6-20 px zone) and used on both engines, as H2's 2.022e-04
#: was (the built-in engine's seeded default gives median S/N 4.92 at it).  H2's number does
#: not carry over: b's light set the ring scatter there, and without it a source 13x fainter
#: reaches the same S/N.
H3_CONTRAST = 1.497e-05


def run_H3(engine="pyklip"):
    """H2 on D2's objective: HIP 65426 b taken out of every reduction first.

    H2 and H2K kept b in the frames, excluded only from the peak search; its light, spread
    over its KLIP sector, set the ring scatter across most of the 6-20 px zone (run_demos.
    hip65426b_negfc), so what they compared the strategies on was mostly how well a
    configuration suppressed b.  H2K's scores also came from the searched-library cache that
    handed one reduction another's frames (fixed 2026-09-27).  Everything else is H2's:
    space, guard, budget, seeds, validation, three draws per trial.  The built-in engine
    carries the grid arm, as H2K did.
    """
    if H3_CONTRAST is None:
        raise SystemExit("H3_CONTRAST is not set: run scripts/calibrate_bench_contrast.py H3 first")
    f = hip65426b_negfc()
    sub = [(float(f["rho"]), float(f["pa"]), float(f["contrast"]))]
    log(f"H3 ({engine}): subtracting HIP 65426 b, contrast {f['contrast']:.4e} at "
        f"{f['rho']:.4f}\" PA {f['pa']:.2f}; injections at {H3_CONTRAST:.4e}")
    _bench_hi("H3" if engine == "pyklip" else "H3K", 1,
              ("tpe", "random") if engine == "pyklip" else ("tpe", "random", "grid"),
              18, None, {"k_klip": 10}, H3_CONTRAST, [6, 20], ENGINE_DIRS["H3"][engine],
              make_red=lambda: hip65426_objects(engine=engine), known=[HIP], n_sources=2,
              search_angles=False, n_min_ref=2 if engine == "klip" else 4, preflight_check=True,
              flatten=False, n_remeasure=3, subtract=sub)


if __name__ == "__main__":
    which = sys.argv[1].upper() if len(sys.argv) > 1 else "A"
    t0 = time.time()
    {"A": run_A, "A2": run_A2, "B": run_B, "B2": run_B2, "C": run_C, "D": run_D,
     "DK": lambda: run_D("klip"),
     "D2": lambda: run_D("pyklip", subtract=True), "D2K": lambda: run_D("klip", subtract=True),
     "NEGFC": lambda: hip65426b_negfc(refit=True),
     "E": run_E, "F": run_F, "E2": run_E2, "F2": run_F2,
     "G2": run_G2, "H2": run_H2, "H2K": lambda: run_H2("klip"),
     "H3": run_H3, "H3K": lambda: run_H3("klip")}[which]()
    log(f"{which} done in {(time.time() - t0) / 60:.1f} min")
