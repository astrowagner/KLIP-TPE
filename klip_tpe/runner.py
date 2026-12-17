"""The run protocol: per annulus **calibrate -> search -> validate -> products**,
with a checkpoint after every evaluation (written at most every
``Runner.CHECKPOINT_EVERY_S``) and crash-resume as a first-class
feature (``config lives in the checkpoint``: ``Runner.resume`` takes the run
directory and the un-serialisable objects -- reducer, objective, sampler -- and
nothing else, so a resumed run can never silently mix configurations).

Outputs in ``run_dir``::

    run_setup.txt / run_setup.json   full configuration, search space, defaults
    results.txt                      one row per evaluation (IDL-compatible layout)
    results.jsonl                    one JSON record per evaluation (positions, per-source S/N ...)
    checkpoint.json                  search state (taken every evaluation, written at most every 10 s and
                                     on any exit; atomic and fsynced, so it survives a machine crash;
                                     resume also reads a sync client's copies of it)
    checkpoint.prev.json             the save before the newest (a crash mid-write leaves one of the two)
    annulusNN/                       calibration log, validation table, winner record, FITS products,
                                     evalNNNN_setup.txt / calibNNNN_setup.txt / valid_candNN_setup.txt /
                                     final_setup.txt, verify_report.txt, verify_curve.txt, param_verify/
    klip_stitched_running*.fits      equal-weight running stitch (every ``stitch_every`` evals)
    klip_stitched[_inj|_snr|_snr_inj].fits, klip_stitched_nights[_inj].fits.gz,
    klip_stitched_params.txt, contrast_curve.txt, verify_curve.txt, cand/
    final_results.json               validated winners of every annulus (+ stitch weights)

Protocol extensions over the plain loop (see the IDL spec, notes A/C):

* ``Runner.extend`` (A §7.3) -- reopen a finished/interrupted run with new per-annulus
  budgets: validate-only or continue the search with the contrast frozen.
* ``opt_width`` (A §3.1) -- greedy adaptive annuli: ``width`` is a searched dim, the
  winner's outer edge commits the next annulus' inner edge until ``r_cap``.
* ``k_mode='scan'`` (A §5.9 b/d) -- legacy k-scan per eval with ``near2m_pnkpick`` for
  partitioned reducers (per-partition k by greedy coordinate ascent).
* verification hooks (C) -- ``verify`` / ``param_verify`` / ``candidates`` after each
  annulus and on the final stitch; every hook is exception-guarded.
"""
from __future__ import annotations

import collections
import contextlib
import glob
import gzip
import hashlib
import io
import json
import os
import pickle
import shutil
import threading
import time
import warnings
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import __version__, durable
from .heartbeat import Heartbeat, _dur
from .liveness import liveness_mode
from .metrics import (Objective, Source, mawet_peak_snr, nanmedian_even, radprof, source_xy,
                      star_center)
from .contrast_grid import ContrastGridConfig
from .final_grid import FinalGridConfig
from .optimizers import GridSearch, History, Optimizer, RandomSearch, TPE
from .positions import PositionSampler, n_sources_rule
from .reducer import COMBINE_MODES, EvalImages, PartitionedReducer, Reducer, ReductionRequest
from .space import Config, SearchSpace

__all__ = ["RunConfig", "CalibrationConfig", "ValidationConfig", "EvalRecord", "AnnulusResult", "Runner", "RunCallback",
           "load_checkpoint", "checkpoint_candidates"]

SCAN_MODES = ("scan", "scan_rescore")

_UNSYNCED_LOCK = threading.Lock()      # guards Runner._unsynced


# ----------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------
def _from_dict_filtered(cls, d: Optional[Dict[str, Any]]):
    """Build a dataclass from a dict, ignoring unknown keys (forward/backward
    compatible checkpoints)."""
    d = dict(d or {})
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class CalibrationConfig:
    """Injection-contrast calibration (trial 0).

    target
        acceptable window for the default config's median S/N; ``aim`` is the value
        the contrast is rescaled toward (``fac = aim / S/N`` clipped to ``step_clip``).
    forced
        per-annulus list; an entry > 0 bypasses calibration for that annulus.  An entry of 0,
        and every annulus past the end of the list, is calibrated.  Unlike ``n_iter``, the list
        does not repeat its last entry.
    ceiling
        upper bound on the calibrated contrast (``cmax_cal``); None = off.
    n_remeasure
        fresh-position measurements per trial (median taken).
    scan_k
        pick the default config's k by a k-scan once (needs ``supports_kscan``).
    overrides
        parameter overrides during calibration only (e.g. ``{'bin': 64}``).
    recal_check / recal_ntop / recal_budget
        re-calibration revisit: after ``recal_check`` search evaluations, if the median
        of the top ``recal_ntop`` scores is outside ``target`` the contrast is rescaled
        and the annulus search restarted (at most ``recal_budget`` times).
    warm_start_previous
        start the calibration of annulus i from annulus i-1's contrast.
    max_contrast
        hard ceiling on the injection contrast, the one IDL's ``cmax_cal`` was for, on by
        default: a source brighter than a tenth of the star is not a high-contrast
        injection.  Without it a default configuration whose S/N does not follow the
        injected flux walks the contrast up by x10 a trial for ever -- run A2's [6, 12] px
        annulus (three sources 4 FWHM apart on a 9-px ring, every reference frame holding
        the source) scored S/N 0-1 from 3e-5 to 76 and the search then ran at contrast
        4.6e+03, a planet 4,600 times its star.  At the cap the k-scan is asked whether any
        k detects the sources (at that radius k = 1 does, at S/N 7-9) and the walk starts
        again there; failing that the contrast stays AT the cap, the annulus is marked
        ``uncalibrated`` in ``calibration.json`` and the log says so, and the search runs
        anyway -- a default configuration that cannot see an injection is a statement about
        the default, not about the problem, and finding a configuration that can is the
        whole point.  ``None`` removes the ceiling (and with it the k rescue).
    """

    target: Tuple[float, float] = (4.0, 6.0)
    aim: float = 5.0
    max_trials: int = 8
    step_clip: Tuple[float, float] = (0.1, 10.0)
    forced: Optional[List[float]] = None
    ceiling: Optional[float] = None
    n_remeasure: int = 2
    scan_k: bool = True
    overrides: Dict[str, Any] = field(default_factory=dict)
    recal_check: int = 10
    recal_ntop: int = 5
    recal_budget: int = 4
    warm_start_previous: bool = False
    max_contrast: Optional[float] = 0.1


@dataclass
class ValidationConfig:
    n_top: int = 3
    n_valid: int = 8
    distinct_tol: float = 1e-4
    commit: str = "median_trial"
    #: how two candidates count as the same.  With ``"image"`` a configuration whose clean
    #: reduction equals an earlier candidate's, bit for bit, is skipped for the next in the
    #: search's order.  Parameters that cannot change the reduction (a deselected night's,
    #: frame cuts with no frame between them, an even high-pass width, which runs as the next
    #: odd one) made two parameter vectors distinct.  In NEAR2's run_20261027_222223 the 25
    #: candidates of an annulus were 7 to 20 distinct reductions.  ``"vector"`` compares the
    #: parameter vectors only (``distinct_tol``), as the IDL does and as runs saved before
    #: 2026-10-28 resume.
    dedup: str = "image"
    #: how deep in the search's order ``"image"`` looks, in units of ``n_top``
    dedup_depth: int = 8
    #: fresh trials for the elected winner, whose median is then its validated score.  The
    #: election picks the largest of noisy medians, so the elected one is high on its own
    #: draws (in NEAR2 by 0.22 S/N on average, up to 0.94).  The median of fresh draws is not.
    #: The election's median stays as ``AnnulusResult.election_score``.  A lone candidate's
    #: median was not selected on, and it stands.  None means ``n_valid``.  0 reports the
    #: election's median, as the IDL does and as runs saved before 2026-10-28 resume.
    n_rescore: Optional[int] = None
    #: a final round for a sharper election.  The ``n_final`` candidates with the largest
    #: medians are scored on ``n_final_draws`` common draws, the same injections for each, and
    #: the largest median there is elected.  With 0 or 1 the first round elects.  The first
    #: round's medians are each on their own ``n_valid`` draws and scatter by a few tenths of
    #: S/N, about as far as the top candidates lie apart.  On common draws the candidates'
    #: scores move together, so their differences scatter far less.  In NEAR2's
    #: run_20261027_222223 the list held a better reduction than the elected one in four of
    #: seven annuli, by 1 to 3 %.
    n_final: int = 0
    n_final_draws: int = 200


#: The default ``RunConfig.sidelobes`` of a new run: ``"off"``, the rings of every run before
#: 2026-10-31 and of the IDL, again since 2026-11-01.  The rule (``"farthest"``) left NEAR's
#: rings 1 to 3 apertures inside 0.93" and one source a draw, and tripled a draw's scatter on
#: MWC 758 (Kevin Wagner, 2026-11-01).  The test suite sets it from
#: ``KLIP_TPE_TEST_SIDELOBES`` (tests/conftest.py, ``"off"`` by default), and a test of the
#: sidelobe rings asks for them.
_SIDELOBES_DEFAULT = {"mode": "off"}


@dataclass
class RunConfig:
    """Everything that defines a run except the data objects.

    New protocol fields (all default to the pre-existing behavior):

    opt_width / width_range / r_cap
        adaptive annuli (A §3.1): ``ann_edges`` holds the first inner edge only, the
        space carries a searched integer ``width`` dim, each eval reduces
        ``[inrad, min(inrad + width, r_cap)]`` with the sources at the zone mid-radius,
        and the winner's outer edge becomes the next annulus' inner edge.
    k_mode
        ``search`` (k searched), ``scan_rescore`` (per-eval k-scan, one common k) or
        ``scan`` (per-eval k-scan; partitioned reducers pick per-partition k with
        ``near2m_pnkpick``); both scan modes re-score honestly at fresh positions.
    stitch_every
        running-stitch cadence in evaluations (0 = only at annulus end).
    write_setup_files
        write the IDL-style ``evalNNNN_setup.txt`` family.
    verify / verify_n_boot
        ``klip_tpe.verify`` on the winner's per-partition stacks after each annulus
        (``verify_report.txt``) plus the per-eval limit curve (``verify_curve.txt``).
    param_verify / n_pv / pv_divmin
        parameter-ensemble persistence stage (``annulusNN/param_verify/``); ``None`` =
        on when the space has partitions.
    candidates / cand_snrmin / cand_verify_top
        blind candidate search on the running and final stitches (``cand/``).
    legacy_stitch
        equal-weight final stitch and no seam trim of the contrast curve.
    edge_padding
        where annulus edges are padded.  ``"between"`` (the default, and unlike the IDL):
        only an edge shared by two annuli.  The reduction zone there takes the reducer's
        ``zone_pad``, the stitch tile 2 px and a seam re-run 3 px, while the run's
        innermost inner edge and outermost outer edge are reduced and stitched as given.
        ``"all"`` pads every edge, as the IDL does.  A run saved before this field existed
        resumes with ``"all"``, so its evaluations stay comparable.
    ee_aperture
        how the injection models' stamps are normalized in their aperture
        (:meth:`klip_tpe.injection.LibraryPSF.set_ee_aperture`).  ``"exact"`` (the default) sums each
        pixel by its area inside, as the star's flux is measured
        (:func:`~klip_tpe.instruments.generic.star_flux_from_aperture_photometry`,
        :func:`~klip_tpe.stpsf_psf.unocculted_ee`), so an injected source carries the flux its contrast
        asks for.  ``"whole"`` sums the pixels whose centers lie inside, as runs saved before
        2026-11-25 do, and resume with.  Every request carries it, as ``inject_interp``.
    sampler_fallback
        whether a draw of injections that breaks the sampler's rules at every try is placed again one
        source at a time, each clear of the rules (:attr:`klip_tpe.positions.PositionSampler.fallback`).
        Evenly spaced sources cannot all miss sectors that lie a multiple of their spacing apart, and
        such a draw was injected as it was, silently.  A run saved before 2026-11-25 resumes with
        False, so its draws reproduce.  The log counts both kinds of draw at each annulus' end.
    klip_eig_cut
        the eigenvalue cut of the KL modes (:attr:`klip_tpe.klip.KLIPParams.eig_tol`).
        ``"relative"`` (the default) drops only the modes whose eigenvalue lies at or below the
        round-off floor of the decomposition, ``m eps lam_max``, so a cube in any units keeps the
        modes asked for.  ``"absolute"`` drops those below 1e-6, the IDL predecessor's cut, under
        which frames of small values lose modes.  A run saved before 2026-11-25 resumes with
        ``"absolute"``, so its reductions reproduce.
    klip_nan_fit
        how the KLIP fit treats NaN in the frames (:attr:`klip_tpe.klip.KLIPParams.nan_fit`).
        ``"masked"`` (the default since 2026-11-28, a user's note of 2026-11-27) fits each target,
        zone by zone, on the pixels where it and every one of its references hold data, and leaves the
        zone's other pixels NaN for it.  ``"zero"`` takes NaN as 0, which gives a reference's NaN edge a
        step to 0 in the basis and a target pixel outside some references' data a biased model.
        Frames without NaN get the same fit either way.  A run saved before 2026-11-28 resumes with
        ``"zero"``.  Every request carries it.
    frame_crop
        whether each reduction works on frames cropped to what its zone needs, centered on the star by whole
        pixels, and puts its images back in the full frame (:func:`klip_tpe.reducer.frame_crop_window`, a
        user's note of 2026-11-30).  Inside the zone the images are the full frames' to float precision under
        the scipy rotation, and under OpenCV as close to scipy's as the full frames' or closer.  Outside the
        zone both are NaN.
        True for a new run.  A run saved before 2026-12-01 resumes, and is reproduced, with the full frames.
        Every request carries it.
    bin_tail
        what the binning does with the frames left at the end, a last bin of fewer than half ``bin`` frames
        (:func:`klip_tpe.klip.bin_groups`).  ``"fold"`` (the default since 2026-12-15) puts them into the bin
        before it, where their span of parallactic angle stays within the bin's limit, and else shares the
        two bins' frames evenly between them, where each stays within it.  ``"keep"`` leaves
        them a bin of their own, a noisier frame that enters every target's model as a reference, as the IDL
        predecessor does.  On NOMIC's Procyon_4 frames a last bin of 4 frames beside 24 of 16 nearly doubled
        the large-scale structure of an annulus' image (a user's note of 2026-12-14).  A run saved before
        2026-12-15 resumes, and is reproduced, with ``"keep"``.  Every request carries it, and the guards and
        the fold of ``k_klip`` count the bins under it.
    snr_noise
        whether the S/N maps divide each image by its expected noise before the matched filter
        (:func:`klip_tpe.reducer.expected_noise`, :func:`klip_tpe.products.snr_map`'s ``noise``), the
        annuli' (``best_noise.fits``) and the stitches' (``klip_stitched_noise.fits``), the tile-wise maps and
        the live display's.  With frames that cover a radius in part, one noise per radius from the
        well-covered pixels was applied to every pixel, and the thinly covered ones read false 5 sigma
        features (a user's note of 2026-11-27).  True since 2026-11-28, and a run saved before resumes with
        False.
    snr_min_coverage
        least fraction of the residual frames that must hold data at a pixel for the noise map to give it a
        noise; the S/N maps leave the pixels below blank (default 0.05).
    nw_var
        over which frames the noise-weighted combination takes each pixel's variance
        (:func:`klip_tpe.klip.nw_ang_comb`'s ``nan_var``).  ``"data"`` (the default since 2026-11-28, a
        user's note of 2026-11-27) takes it over the frames that hold data at the pixel where the residual
        frames lack data inside the reduction zone, whose own edge does not count (a user's note of
        2026-11-28).  ``"all"`` takes it over every frame with NaN as 0, which comes out about f times too
        small where a fraction f of the frames hold data, so those frames' edge pixels were weighted up.
        A zone whose residual frames hold no NaN combines the same way either way, whatever NaN the frames
        hold elsewhere, unless it reaches past the frame's inscribed circle.  A run saved before 2026-11-28
        resumes with ``"all"``.  Every request carries it.
    verify_position
        where the verify, the stitched verify, the tile verify, the final grid's readings, the
        contrast grid's matched S/N and the candidate search read a source.  ``"given"`` (the default): a known companion or an injection
        at its given position, so its small-sample FAP holds, and a candidate the blind search found
        at the matched filter's peak within FWHM/2, with its FAP over the field from random-field
        theory (:func:`klip_tpe.verify.field_fap`).  ``"peak"``: every source at the peak within
        1.5 px and the field-wide FAP ``1 - (1 - p)^N_resel``, as the IDL predecessor and runs saved
        before 2026-11-25 measured, whose FAPs are reached 1.6 to 4.6 times as often as they say.  A
        run saved before 2026-11-25 resumes with ``"peak"``.
    stitch_blend
        how the stitch treats an edge two annuli share.  ``"mosaic"`` (the default): a 2 px band on
        each side of the edge, each pixel weighted by each annulus' response to a point source over its
        noise variance there, ``T(r)/sigma(r)^2``, the radio linear mosaic's weights
        (:meth:`Runner._mosaic_seams`, :func:`klip_tpe.stitch.seam_weight_maps`).  The responses are
        measured at the end of the run by injecting a source across the band
        (``mosaic_angles``, ``mosaic_contrast_factor``), so an annulus that keeps little of a source
        near its edge gets little weight there whatever its noise.  ``"own"``: each pixel from the
        annulus whose tile holds it, a pixel exactly on the edge from the outer annulus, as the KLIP
        codes pyKLIP and VIP assign pixels to zones.  ``"weighted"``: the band blended by one weight
        per annulus, ``1/sigma^2`` of its median noise, which gives the band to the quieter annulus
        even where its configuration keeps almost none of a source.  The running stitch blends a
        padded band with equal weights.  A run saved before 2026-11-25 resumes with ``"weighted"``,
        the stitch it made, and a run saved with ``"own"`` keeps it.
    mosaic_angles
        under ``stitch_blend = "mosaic"``, the number of angles each response is measured at, at each
        radius of a seam's band in 0.5 px steps.  8 by default, angles that break the sampler's rules
        (known companions, forbidden sectors, the mask) left out.  Fewer than 3 leave that seam to
        equal weights.
    mosaic_contrast_factor
        under ``stitch_blend = "mosaic"``, the contrast the responses are measured at, in units of the
        geometric mean of the two annuli' contrasts for S/N 5 (each annulus' calibrated contrast scaled
        by the calibration's aim over its winner's score).  2 by default, a source of S/N about 10 at
        the seam, faint enough for the reduction to stay linear in it.
    stitch_overlap_pads
        whether the stitch pads a tile edge between two overlapping annuli
        (``ann_extra``).  Such an edge lies inside both zones, so there is no zone edge to
        blend over, and a pad would give the sources inside it partly to the neighbor's
        image.  False (the default): the tiles meet sharply there, and the pads stay where
        annuli only meet.  A run saved before 2026-11-03 resumes with True, the pads it
        stitched with.
    stitch_injections
        what the final stitch's injected images hold.  ``"all"`` (the default): each
        annulus' winner is reduced once more at the end with every annulus' validation
        sources, so the injected stitch is the injected twin of the clean one and the final
        verify measures each source on it whichever tiles its footprint takes.  ``"own"``:
        each annulus' validated injected image, with its own sources only, as a run saved
        before 2026-11-03 resumes.  The annuli' own ``best_inj.fits`` are never changed.
    tpe_density
        how a TPE proposal sums its univariate densities (:func:`klip_tpe.optimizers.tpe_propose`).
        ``"binned"`` (the default): over a grid the samples are gathered on, which costs the same
        at any history.  ``"exact"``: over every sample, which grows with the history (0.075 s at
        10,000 trials of a 56-D space in the sandbox, against 0.017 s binned).  The two give the
        same proposal but where two candidates' scores differ by less than the grid's error,
        within 1e-4 of each density and 1e-5 typically.  A run saved before 2026-11-17 resumes
        with ``"exact"``, its own.
    batch / batch_mode
        ``batch > 1`` keeps that many trials in flight.  ``"pipeline"`` (the default): when
        the oldest trial is in, the next proposal is asked from the history so far and goes
        out, so ``batch`` trials are always reducing.  ``"sync"``: the optimizer proposes
        ``batch`` trials from one posterior and the next batch waits for all of them.  Either
        way the history is appended in index order and a seed gives one trajectory, but not
        the trajectory of ``batch = 1``.  A run saved before ``batch_mode`` existed resumes
        with ``"sync"``.  The k-scan modes always use ``"sync"``.
    partition_weighting
        ``'equal'`` | ``'sqrt_texp'`` pass-through to a :class:`PartitionedReducer`.
    partition_combine
        How a :class:`PartitionedReducer` combines its partitions' images
        (:func:`klip_tpe.reducer.pixel_weights`).  ``"coverage"`` (the default since 2026-11-28, a user's
        note of 2026-11-27) weights each partition at each pixel by the fraction of its residual frames
        with data there, so a partition's coverage edge, where few of its frames reach, no longer draws a
        line in frames that hold NaN.  Frames without NaN combine as before.  ``"inverse_variance"``
        weights it by its frames there over its noise per frame, which also weights partitions without
        NaN by their frames and noise, and up-weights an over-subtracted partition (the IDL predecessor's
        ``near2m_pnweights``).  ``"scalar"`` takes one weight per partition, as runs saved before do.
        ``partition_weighting`` multiplies in.
    fm_curve
        KLIP-FM cross-check curve (A §9.1): after validation one clean forward-model
        pass at the winner config on the golden-angle test spiral -> ``AnnulusResult.
        fm_curve``, ``annulusNN/best_fm.fits`` and a ``# KLIP-FM`` section in the
        contrast-curve files.  Needs ``reducer.supports_fm``; skipped in the scan modes.
        A second pass models the winner's own injections, the ones in ``best_inj.fits``
        (``annulusNN/best_fm_inj.fits``), for the finished annulus's KLIP-FM panel.
    sidelobes
        ``"off"`` (the default again since 2026-11-01): every noise ring skips the apertures
        within 1.5 FWHM of an injected source or known companion, as every run before
        2026-10-31 and the IDL did.  ``"farthest"`` and ``"clean"`` (the default from 2026-10-31
        to 2026-11-01) also leave out the ADI sidelobes of every injected source and known
        companion, ``+/- the data's PA coverage`` and never less than 2 FWHM of arc
        (:class:`~klip_tpe.metrics.Sidelobes`), in the search, calibration, validation and the
        contrast grid.  Where fewer than 4 apertures remain, ``"farthest"`` takes the 4 or more
        farthest from the source and ``"clean"`` measures the noise on the clean reduction's
        ring through the source.  The source count is then capped so that every source keeps 4
        apertures outside all the arcs, and no source sits in another's arc.  The verify (Path
        A, the subsets, the STIM annulus, the solved contrasts) and the candidate search take
        the same arcs, with the farthest fallback and then the other sources' arcs let in
        (:func:`klip_tpe.verify.ring_snr`), and the S/N maps leave out the known companions'
        arcs.  On NEAR, with 154 deg of rotation, the rule left 1 to 3 apertures inside 0.93"
        and one source a draw, and on MWC 758 it tripled a draw's scatter.  With ``"off"`` the
        contrast grid takes its own rings (:class:`~klip_tpe.contrast_grid.ContrastGridConfig`,
        the IDL contrast generators' by default).  A run resumes with the rings it was saved
        with, ``"off"`` for one saved before 2026-10-31.
    fm_one_at_a_time
        the cross-check's test sources each on a forward-model pass of their own, so that
        no source's response is read through another's self-subtraction lobes.  A
        reduction per source instead of one.  Off by default (the IDL's single pass).
    fm_preview
        the §9.3 live preview: at every new search best one extra clean FM pass at
        that eval's config with its own sources (``best_images['fm']``, shown by the
        display).  On by default.  It costs a reduction per new best.
    contrast_grid
        the injection-recovery contrast curve after validation
        (:mod:`klip_tpe.contrast_grid`): one injected source per reduction over a grid of
        separations and position angles at the winner config, each iterated to S/N 5 ->
        ``AnnulusResult.grid_curve``, ``annulusNN/contrast_grid.json`` and ``.txt``, and the
        main curve of the run-level ``contrast_curve.txt``.  A run saved before it existed
        resumes without it.
    final_grid
        the final-image grid after the searches (:mod:`klip_tpe.final_grid`), which elects each
        annulus' winner again among its finalists on single injections measured on the stitch,
        the other annuli at their current winners, and makes the elected winners' curve on a
        second grid the main curve of the run-level ``contrast_curve.txt``.  It replaces the
        validation's final round.  On by default, off for a run saved before it existed and for
        ``opt_width`` and k-scan runs.
    """

    ann_edges: List[float] = field(default_factory=lambda: [11.0, 44.0])   # px
    #: annuli beside those of ``ann_edges``, ``[[inner, outer], ...]`` px, that may overlap them
    #: (:attr:`zones`, :attr:`tiles`)
    ann_extra: List[List[float]] = field(default_factory=list)
    n_iter: Any = 200                     # int or per-annulus list (total evaluations incl. seed)
    n_init: Any = 40                      # int or per-annulus list (random warm-up rows incl. seed)
    search_mode: str = "tpe"              # tpe | random | grid
    gamma: float = 0.25
    ncand: int = 48
    prior_weight: float = 0.25
    bw_floor: float = 0.08
    pbest: float = 0.0                    # best-anchored candidates; harmful under objective noise (addendum 2) -- keep 0
    p_local: float = 0.15
    n_elite: int = 5
    explore_frac: float = 0.15
    blocks: Any = "univariate"          # TPE density model: univariate (reference) | partitions | full | [[names], ...]
    tpe_density: str = "binned"           # how a TPE proposal sums its univariate densities: binned | exact
    warmstart_tie: Optional[bool] = None  # None -> True if partitions
    link_params: List[str] = field(default_factory=lambda: ["bin", "filter"])
    grid_axes: Optional[List[str]] = None
    seed: Optional[int] = None
    contrast0: float = 3e-5
    n_sources: Any = None                 # None / 0 -> per-annulus rule; an int everywhere; a list per annulus (0 / None entries -> the rule)
    #: No injection inside this many FWHM of the star, in every stage (search, calibration,
    #: validation, param_verify, products): it sets ``min_r_fwhm`` on the run's one sampler,
    #: here and on a resume.  None leaves the sampler's own floor (``PositionSampler``: 1.5).
    #: On NEAR 1.0 FWHM is 1.0 lambda/D to half a percent, and the AGPM reaches 0.9 lambda/D.
    min_r_fwhm: Optional[float] = None
    #: Fresh-position measurements per SEARCH trial, averaged into one score (1 = the IDL's
    #: single draw).  Not to be confused with ``CalibrationConfig.n_remeasure``, which is the
    #: same idea applied to the calibration trials and the k-scan only.
    #:
    #: The objective's only stochastic input is the azimuth anchor of the injected sources,
    #: and it is not a small effect: on HIP 65426 F1140C, repeated evaluations of *identical*
    #: configurations scatter with sd 0.84 against a total useful range of 0.86-7.11.  A
    #: search that cannot tell 0.84 of S/N apart is ranking noise for much of its budget.
    #: Averaging 3 draws measured 0.48 -- a factor 1.74, i.e. the sqrt(3) an independent
    #: draw predicts, which is itself the evidence that the draws are independent.
    #:
    #: The MEAN, not the median: on the same data median-of-3 reached only 0.68, because the
    #: residuals are mildly left-skewed (-0.85) with no excess kurtosis (-0.03) -- there are
    #: no heavy tails for a median to earn its efficiency back on.
    #:
    #: Costs n + 1 reductions per trial against 2 for a single draw (the clean image depends
    #: on the configuration alone and is reduced once; the later draws run in pairs), so at
    #: fixed wall clock it buys ranking fidelity with trials: about twice the time per trial
    #: at n = 3.  Raising the source count is the cheaper lever where the noise ring allows it,
    #: since one reduction serves every source; a fresh draw additionally re-randomises the
    #: azimuth anchor, which extra sources in a single draw do not.
    n_remeasure: int = 1
    #: The lowest score a search trial takes.  The trial's score is the mean of its draws
    #: (``n_remeasure``).  A mean below the floor goes into the history, the log line and
    #: ``results.jsonl`` as the floor, and the mean itself into ``meta['score_unfloored']``
    #: (Kevin Wagner, 2026-11-01: a negative S/N is not physical and tells the search
    #: nothing).  The draws keep their own scores.  The calibration's revisit reads the means
    #: as before, and the validation's medians are not floored.  TPE ranks the trials, so a
    #: floor of 0 changes a proposal only when more than ``1 - gamma`` of them score below 0.
    #: Wherever trials are ranked (TPE's good set, the best so far, the validation
    #: candidates), ties at the floor go by evaluation order.  With ``None`` there is no
    #: floor.  Runs saved before 2026-11-01 resume without one, and ``--from-idl-setup`` runs
    #: go without one, as the IDL does.
    score_floor: Optional[float] = 0.0
    #: How the verify, the candidate search and param_verify measure.  ``"search"`` (since
    #: 2026-11-01, Kevin Wagner): with the search's own S/N
    #: (:func:`~klip_tpe.metrics.mawet_peak_snr`) under the rules of the run's metric, its
    #: matched filter, despike, radial band and pixel mask included, and with every ring and map
    #: of the run leaving the pixel mask out.  ``"idl"``: as before, with the IDL verify's S/N
    #: (``near2v_snrfap``: a Gaussian kernel, no despike or band, the keep-out around the
    #: located peak), and with the pixel mask in the search's rings and the grid's matched
    #: filter alone.  Runs saved before 2026-11-01 resume, re-reduce and verify with ``"idl"``,
    #: and so do ``--from-idl-setup`` runs.
    verify_snr: str = "search"
    #: Under a forward-modelled metric (``--metric fmmf``, :class:`klip_tpe.fmmf.FMMFSNR`), each
    #: noise aperture and band pixel takes the source's template turned to its azimuth, the
    #: template a source there would have (NEAR2 note, 2026-11-01).  ``False`` reads every
    #: sample off the one map of the unturned template, as runs saved before did and resume.
    fmmf_turn: bool = True
    #: Under a forward-modelled metric, each noise aperture takes a forward model of its own, from
    #: a forward-model pass with a source alone on its pixel, and a sample between two apertures,
    #: as each bin of the radial band, their two models weighted by azimuth
    #: (:class:`klip_tpe.fmmf.FMTemplates`).  Each sample is then filtered as a source there
    #: would be, where the PSF or the coronagraph is not round about the star too (NEAR2 note,
    #: 2026-11-01, asked 2).  For the noise of the source's own filter, turning (``fmmf_turn``)
    #: stays exact where the noise is round about the star, and this where the noise changes as
    #: the PSF does.  It costs a pass per aperture, about ``2 pi r / FWHM`` per source, on every
    #: image the metric scores: the search's draws, the calibration's, the validation's and the
    #: winner's.  Off by default (Kevin Wagner, 2026-11-02), and runs saved before resume
    #: without it.
    fmmf_fm_apertures: bool = False
    #: Under a forward-modelled metric, the matched filter correlates the image with each
    #: template, as a matched filter does, so a source shaped like it gives its least-squares
    #: amplitude.  ``False`` convolves, which turns the template 180 deg first and kept 0.82 to
    #: 0.93 of a source's amplitude and S/N in the median on the runs' KLIP-FM templates (GitHub
    #: agent's finding 13, Kevin Wagner, 2026-11-03).  Round kernels, every other metric's, give the
    #: same map either way.  Runs saved before 2026-11-04 resume with ``False``, as they scored.
    fmmf_correlate: bool = True
    inject_inset_fwhm: float = 1.0        # injection band inset from the annulus edges
    pair_area_midpoint: bool = True       # 2 sources -> both at sqrt((r_in^2+r_out^2)/2), 180 deg apart (IDL 2026-09-05)
    #: Every injection of every stage (search, k-scan re-score, calibration, validation,
    #: param_verify) at this one separation, arcsec, instead of the band the annulus gives
    #: (``pair_area_midpoint``, ``inject_inset_fwhm``): a companion's own radius, say, so the
    #: search is scored where it matters.  Two sources are still 180 deg apart; the sampler's
    #: floor (``min_r_fwhm``) still applies; it must lie in every annulus the run scores.
    #: None (the default): the band, as before.
    inject_rho: Optional[float] = None
    #: Freeze the search's injected sources -- radii AND azimuths -- for a whole annulus, so
    #: every configuration is scored on one speckle realization.  OFF by default, because it
    #: is NOT what ``optimize_near_2_tpe`` does and it defeats something the IDL designed in
    #: deliberately.
    #:
    #: What the IDL does (``near2m_randpos``, and its own comment says so): the source
    #: SEPARATIONS are a deterministic ladder, identical for every evaluation of an annulus,
    #: so the score is never biased by radial throughput luck -- but the AZIMUTH anchor
    #: ``th0 = randomu(seed)*360.`` is re-drawn on every evaluation, the comment's reason
    #: being "so sources still rotate eval-to-eval (anti-gaming)".  ``near2m_randpos`` is
    #: called from inside ``for it=it_start, n_iter-1``, at four call sites.
    #:
    #: :class:`PositionSampler`'s ``"spread"`` strategy already reproduces that exactly --
    #: same ``r0 = r_lo + 0.5*span/n`` ladder, same random ``th0`` per call -- so the port was
    #: faithful before this flag existed.
    #:
    #: The flag was added on 2026-09-13 on a misreading: a NEAR run showed the *same*
    #: configuration scoring over a spread of 6.6 (sd ~1.0), which was taken for a porting
    #: bug.  The variance is real, and the IDL accepts it on purpose: its defense is the
    #: validated election, which re-scores the top candidates at FRESH positions, not a
    #: frozen injection pattern.  Freezing the azimuths lets the optimizer tune to the
    #: speckle realization at those particular position angles, which is the gaming the IDL
    #: comment names -- a search score that rises without sensitivity improving.  A NEAR run
    #: spent 2037 evaluations injecting at PA 87.39 / 267.39 before this was caught.
    #:
    #: Left in place, off, because pairing is a legitimate experiment to be able to run (it
    #: is how you measure how much of a search's gain is realization luck); it is a
    #: documented departure from the reference, never the default.
    fixed_sources: bool = False

    k_mode: str = "search"                # search | scan_rescore | scan
    k_scan_max: int = 30
    seed_default: bool = True             # evaluate the default config as trial 0
    defaults: Dict[str, Any] = field(default_factory=dict)   # default-config overrides
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    contrast_grid: ContrastGridConfig = field(default_factory=ContrastGridConfig)
    final_grid: FinalGridConfig = field(default_factory=FinalGridConfig)
    kfit_order: int = 2
    save_fits: bool = True
    save_eval_images: bool = True         # per-eval injected/clean crops (annulusNN/evals/, IDL evalNNNN_score_inj)
    batch: int = 1                        # trials in flight (>1: another trajectory than 1, see batch_mode)
    batch_mode: str = "pipeline"          # "pipeline" (a new proposal when the oldest trial is in) | "sync"
    #: Adjust ``batch``, the trials in flight, every ``batch_adapt_every`` trials of a pipelined search,
    #: between ``batch_min`` and ``batch_max``, from how long the main thread waited for the oldest trial
    #: and how idle the workers were (:meth:`Runner._batch_adapt`).  The command line's ``--batch auto``,
    #: the default for its new runs, starts at :data:`BATCH_AUTO_START`.  The trajectory then depends on
    #: the machine's timing, and ``klip-tpe reproduce`` reproduces the run from its records
    #: (:meth:`Runner.reproduce`).  A run saved before 2026-11-29 has none and keeps its number.
    batch_auto: bool = False
    batch_min: int = 8
    batch_max: int = 64
    batch_adapt_every: int = 25
    bench_tag: str = "none"
    notes: str = ""
    # --- protocol extensions (defaults reproduce the previous behavior) ---
    opt_width: bool = False
    width_range: Tuple[float, float] = (15.0, 30.0)
    r_cap: float = 70.0
    stitch_every: int = 10
    write_setup_files: bool = True
    verify: bool = False
    verify_n_boot: int = 100
    param_verify: Optional[bool] = None
    n_pv: int = 20
    pv_divmin: float = 0.05
    candidates: bool = False
    cand_snrmin: float = 2.0
    cand_verify_top: int = 5
    legacy_stitch: bool = False
    edge_padding: str = "between"         # "between" (only where annuli meet) | "all" (every edge, the IDL)
    stitch_blend: str = "mosaic"          # "mosaic" (2 px band, T/sigma^2) | "own" (no band) | "weighted" (1/sigma^2)
    mosaic_angles: int = 8                # angles per radius of the responses, under "mosaic"
    mosaic_contrast_factor: float = 2.0   # their contrast over the seam's S/N-5 contrast, under "mosaic"
    verify_position: str = "given"        # "given" (sources at their positions) | "peak" (within 1.5 px)
    klip_eig_cut: str = "relative"        # "relative" (the round-off floor) | "absolute" (1e-6, the IDL)
    klip_nan_fit: str = "masked"          # "masked" (each target where it and its references hold data) | "zero"
    nw_var: str = "data"                  # "data" (each pixel's variance over the frames with data) | "all"
    snr_noise: bool = True                # the S/N maps divide each image by its expected noise (noise maps)
    snr_min_coverage: float = 0.05        # the S/N maps leave blank the pixels below this coverage of residual frames
    sampler_fallback: bool = True         # a draw that breaks the sampler's rules placed one source at a time
    ee_aperture: str = "exact"            # "exact" (each pixel by its area) | "whole": the stamps' normalization
    stitch_overlap_pads: bool = False     # pad the stitch's tile edges between overlapping annuli
    stitch_injections: str = "all"        # "all" (every annulus' validation sources in each) | "own"
    #: Record each proposal at one point of the configurations that reduce as it does (:meth:`Runner._fold`):
    #: the high-pass widths that give one boxcar, and a ``k_klip`` past the references the configuration
    #: leaves.  A run saved before 2026-11-29 has none and searches every value as it did.
    fold_equivalent: bool = True
    #: Reduce each request on frames cropped to what its zone needs (:func:`klip_tpe.reducer.frame_crop_window`),
    #: its images put back in the full frame.  A run saved before 2026-12-01 has none and keeps the full frames.
    frame_crop: bool = True
    #: What the binning does with a last bin of fewer than half ``bin`` frames (:func:`klip_tpe.klip.bin_groups`):
    #: "fold" it into the bin before it, or share their frames evenly, where the angle limit allows, or "keep"
    #: it, as the IDL predecessor does.  A run saved before 2026-12-15 has none and keeps it.
    bin_tail: str = "fold"
    #: the library the run rotates its frames with, "scipy" | "opencv" (klip.set_rotation_backend):
    #: a new run takes KLIP_TPE_ROTATE (default auto: OpenCV 5 when installed, else scipy) and
    #: records it, and a resume keeps it.  None in a run recorded before 2026-11-10: scipy.
    rotation: Optional[str] = None
    partition_weighting: Optional[str] = None
    partition_combine: str = "coverage"   # "coverage" | "inverse_variance" | "scalar" (one weight per partition)
    fm_curve: bool = True
    #: the most reduction threads that score draws at once on a pipelined search, 0 for no cap
    #: (Runner._score_slots, a user's note of 2026-12-12)
    score_threads: int = 0
    fm_preview: bool = True              # live KLIP-FM preview at each new best (IDL: 'after 1st best'), in the
    #                                      background during a search on worker processes (Runner._fm_preview_want)
    fm_one_at_a_time: bool = False       # the cross-check's test sources each on its own FM pass
    sidelobes: str = field(default_factory=lambda: _SIDELOBES_DEFAULT["mode"])   # "farthest" | "clean" | "off"
    #: Before a new run's first evaluation, move every searched reduction dimension alone
    #: and see whether it changes the clean reduction
    #: (:func:`klip_tpe.liveness.check_live_dimensions`, about ``1 + ndim`` reductions; a
    #: resumed run is not re-checked).  ``"warn"`` logs a dimension that never does and goes
    #: on, ``"strict"`` (or ``True``) stops the run, ``False`` / ``"off"`` skips the check.
    #: Off here; ``klip-tpe near`` / ``generic`` warn (``--strict-liveness``,
    #: ``--no-liveness-check``).  A dead dimension is the bug class of the IDL ``parstr``
    #: omission, which the search itself cannot see.
    liveness_check: Union[bool, str] = False
    #: Known sources to take out of the frames before EVERY reduction the run makes --
    #: ``[(rho_arcsec, pa_deg, contrast), ...]``, each injected with the negative of its
    #: contrast (:mod:`klip_tpe.companion`; fit the values there, in a reference-star
    #: configuration).  Declaring a companion ``known`` keeps injections 1.5 FWHM away and
    #: drops noise apertures within 1.5 FWHM of it, which is enough on the ground, where
    #: speckles dominate its outer light.  It is not enough when the speckle floor is far
    #: below the companion: on JWST/NIRCam, HIP 65426 b's light, spread by the reduction over
    #: its KLIP sector, set the metric's ring scatter at 5-14x the companion-free value
    #: across the whole inner annulus and ~2x at 2.2" -- the search then learned to suppress
    #: the companion rather than the star.  Removing it first keeps it out of the basis, the
    #: rings and the score.  Only the positive injections are ever scored; the known-source
    #: exclusions still apply, to the residual.  Empty (the default) changes nothing.
    subtract_known: List[Tuple[float, float, float]] = field(default_factory=list)
    #: Fewest of the frames that must hold data at a sky position for a source to be injected there and
    #: for the noise to sample it, as a fraction, when the frames hold NaN (``Reducer.has_nan``), such
    #: as beyond a detector's edge.  The run writes ``coverage.fits``, the fraction at each pixel of the
    #: final image (:func:`klip_tpe.klip.coverage_map`), and the pixels below this join the metric's
    #: ``pixel_mask`` and the sampler's ``forbidden_mask``, so the final grid leaves those position
    #: angles out too.  0 masks only where no frame holds data, and frames without NaN change nothing.
    min_coverage: float = 0.5
    #: How every injected stamp goes to its sub-pixel position, ``"linear"`` (the IDL predecessor's
    #: bilinear ``fshift``), ``"cubic"`` (a cubic spline with its prefilter) or ``"quintic"``, carried in each
    #: reduction's parameters as ``inject_interp`` (:func:`klip_tpe.injection.interp_order`).  None
    #: leaves it to the reducer's default, "linear" unless its ``defaults`` say otherwise.  The bilinear
    #: shift spreads a stamp, so an injected source has 6 to 9 % less peak than a real one at a FWHM of
    #: 2.5 to 3 px, and the contrast curves err that much on the conservative side.  A run keeps the
    #: placement it began with, since a resume reads it from the checkpoint.
    inject_interp: Optional[str] = None
    #: What the frames are, when they are not the instrument's default: ``cube_name`` (the
    #: cube file read for each night), ``dropped_frames`` (``{"n4": [551], ...}``, frames left
    #: out of a night at load, by their index in its cube), ``subtracted_sources`` (``[[rho,
    #: pa, contrast], ...]`` taken out of every frame once, at load,
    #: :meth:`KLIPReducer.subtract_sources`) and ``injected_sources`` (added the same way), as
    #: the reducer reports them in its ``data_edits``.  A new run records them here, so the
    #: checkpoint holds them, and a resume refuses a reducer whose frames differ.  The command
    #: line fills the reducer from here on ``klip-tpe resume`` and ``extend`` when
    #: ``--cube-name`` / ``--drop-frames`` / ``--subtract-sources`` / ``--inject-sources`` are
    #: not typed.  Empty: the default frames.
    data_edits: Dict[str, Any] = field(default_factory=dict)

    def per_annulus(self, val, ia: int) -> int:
        if isinstance(val, (list, tuple, np.ndarray)):
            return int(val[min(ia, len(val) - 1)])
        return int(val)

    @property
    def nann(self) -> int:
        if self.ann_extra:
            return len(self.zones)
        return max(len(self.ann_edges) - 1, 1)

    @property
    def zones(self) -> List[Tuple[float, float]]:
        """Every annulus' zone ``(inner, outer)`` px, numbered by center: those between the
        ``ann_edges`` and the ``ann_extra`` ones.  Refused when a zone is empty, when two are
        the same, or when one holds another (the inner edges and the outer edges must both
        grow with the center), and with ``opt_width``."""
        e = [float(v) for v in (self.ann_edges or [])]
        base = [(e[i], e[i + 1]) for i in range(len(e) - 1)]
        if not self.ann_extra:
            return base if base else [(0.0, e[0] if e else 70.0)]
        if self.opt_width:
            raise ValueError("ann_extra (--ann-extra) does not go with opt_width: an adaptive run has no fixed zones")
        extra = []
        for z in self.ann_extra:
            if len(z) != 2:
                raise ValueError(f"ann_extra: {z!r} is not one (inner, outer) pair")
            extra.append((float(z[0]), float(z[1])))
        zs = sorted(base + extra, key=lambda z: (0.5 * (z[0] + z[1]), z[0]))
        for a, b in zs:
            if not b > a >= 0.0:
                raise ValueError(f"annulus zone {a:g}-{b:g} px is empty or starts below 0")
        for (a0, b0), (a1, b1) in zip(zs, zs[1:]):
            if not (a1 > a0 and b1 > b0):
                raise ValueError(f"annulus zones {a0:g}-{b0:g} and {a1:g}-{b1:g} px: "
                                 + ("the same zone twice" if (a0, b0) == (a1, b1) else "one holds the other")
                                 + ".  Each annulus needs inner and outer edges beyond the one before it")
        return zs

    @property
    def tiles(self) -> List[Tuple[float, float]]:
        """Each annulus' tile in the stitch (:func:`klip_tpe.stitch.annulus_tiles`): where
        annuli overlap, each radius from the annulus with the nearest center.  Without
        ``ann_extra`` the tiles are the zones."""
        from .stitch import annulus_tiles
        return annulus_tiles(self.zones)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RunConfig":
        d = dict(d)
        # a run saved before edge_padding existed padded every edge: it resumes that way
        d.setdefault("edge_padding", "all")
        d.setdefault("ann_extra", [])
        # and one saved before batch_mode evaluated its batches whole
        d.setdefault("batch_mode", "sync")
        # and one saved before 2026-11-17 summed its TPE densities over every sample
        d.setdefault("tpe_density", "exact")
        d["calibration"] = _from_dict_filtered(CalibrationConfig, d.get("calibration", {}))
        # one saved before 2026-10-28 compared candidates by their vectors and reported the
        # election's median: it goes on that way, so its annuli stay alike
        v = dict(d.get("validation") or {})
        v.setdefault("dedup", "vector")
        v.setdefault("n_rescore", 0)
        d["validation"] = _from_dict_filtered(ValidationConfig, v)
        # and one saved before the injection grid existed made no grid, and one saved before
        # 2026-11-25 summed whole pixels in its apertures
        cg = d.get("contrast_grid")
        d["contrast_grid"] = (_from_dict_filtered(ContrastGridConfig, dict({"aperture": "whole"}, **cg))
                              if isinstance(cg, dict) else ContrastGridConfig(mode="off", aperture="whole"))
        # and one saved before the final-image grid existed (2026-11-16) elects no winner again
        fg = d.get("final_grid")
        d["final_grid"] = (_from_dict_filtered(FinalGridConfig, fg) if isinstance(fg, dict)
                           else FinalGridConfig(mode="off"))
        # a run saved before the noise rings left the sidelobes out keeps its rings
        d.setdefault("sidelobes", "off")
        # and one saved before 2026-11-01 its negative scores, and its verify
        d.setdefault("score_floor", None)
        d.setdefault("verify_snr", "idl")
        d.setdefault("fmmf_turn", False)
        d.setdefault("fmmf_fm_apertures", False)
        d.setdefault("fmmf_correlate", False)
        # and one saved before 2026-11-03 its stitch: pads between overlapping annuli, and each
        # annulus' injected image with its own sources
        d.setdefault("stitch_overlap_pads", True)
        d.setdefault("stitch_injections", "own")
        # and one saved before 2026-11-25 its blended seams, its verify's 1.5 px peak search and the
        # absolute eigenvalue cut
        d.setdefault("stitch_blend", "weighted")
        d.setdefault("verify_position", "peak")
        d.setdefault("klip_eig_cut", "absolute")
        d.setdefault("sampler_fallback", False)
        d.setdefault("ee_aperture", "whole")
        # and one saved before 2026-11-28 its one weight per partition and its zero-filled fit
        d.setdefault("partition_combine", "scalar")
        d.setdefault("klip_nan_fit", "zero")
        d.setdefault("nw_var", "all")
        d.setdefault("snr_noise", False)
        # and one saved before 2026-11-29 searched every value of the equivalent configurations
        d.setdefault("fold_equivalent", False)
        # and one saved before 2026-12-01 reduced on the full frames
        d.setdefault("frame_crop", False)
        # and one saved before 2026-12-15 kept a short last bin
        d.setdefault("bin_tail", "keep")
        return _from_dict_filtered(cls, d)


# ----------------------------------------------------------------------------
# records
# ----------------------------------------------------------------------------
@dataclass
class EvalRecord:
    annulus: int
    index: int                                # 0-based slot in the annulus history
    phase: str
    x: List[float]
    config: Dict[str, Any]
    sources: List[Tuple[float, float, float]]
    score: Optional[float]                    # search objective (None = failed)
    raw_score: Optional[float]                # uncorrected median S/N
    per_source: List[Optional[float]]
    raw_per_source: List[Optional[float]]
    clean_per_source: Optional[List[Optional[float]]]
    #: each selected partition's own raw S/N.  Empty since 2026-10-25: the search scores the
    #: combined image only, and measuring every night's image of every draw as well took two
    #: thirds of the main thread's time per trial (NEAR2, 5 draws, 6 nights).  Records
    #: written before keep their values, and the readers take either.
    partition_snr: Dict[str, Optional[float]]
    k_used: Optional[Any]
    contrast: float
    wall_s: float
    meta: Dict[str, Any] = field(default_factory=dict)
    #: from the trial's dispatch until the last of its reductions was back (s).  ``wall_s``
    #: runs on to its scoring, which with several trials in flight also holds the wait for
    #: workers and for the main thread to reach it.  ``meta['t_dispatch']`` is the dispatch
    #: time itself (epoch s), from which the display counts the trial's whole time.
    reduce_s: Optional[float] = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=_json_default)


@dataclass
class AnnulusResult:
    annulus: int
    inrad: float
    outrad: float
    contrast: float
    search_best_index: int
    search_best_score: float
    validated: bool
    winner_index: int
    winner_score: float
    winner_x: List[float]
    winner_config: Dict[str, Any]
    validation_table: List[Dict[str, Any]]
    validation_samples: Dict[str, List[float]]     # r_as, snr pooled over the winner's trials
    contrast_curve: Optional[Dict[str, List[float]]] = None
    distance_to_bounds: Optional[Dict[str, float]] = None
    n_evaluations: int = 0
    winner_sources: List[Tuple[float, float, float]] = field(default_factory=list)   # committed trial's injections
    partitions: List[str] = field(default_factory=list)                              # selected partition ids
    k_used: Any = None                                                               # representative / per-partition k
    fm_curve: Optional[Dict[str, List[float]]] = None                                # KLIP-FM cross-check (A §9.1)
    per_source: Optional[List[Optional[float]]] = None                               # raw per-source S/N, committed trial
    k_default: Optional[int] = None                                                  # calibration's default-config k
    #: the elected candidate's median on the election's own draws, when ``winner_score`` is
    #: its median on fresh draws (``ValidationConfig.n_rescore``), else None.  The election
    #: picks the largest of noisy medians, so this one is high.
    election_score: Optional[float] = None
    #: the fresh trials' scores behind ``winner_score``, their injections (as the
    #: ``trial_sources`` of ``validation.json``) and the committed one, whose sources are
    #: ``winner_sources``
    rescore_trials: Optional[List[Optional[float]]] = None
    rescore_sources: Optional[List[List[List[float]]]] = None
    rescore_committed: Optional[int] = None
    #: ``[[eval, same_as_eval], ...]`` (0-based): configurations the validation skipped because
    #: their clean reduction equals an earlier candidate's (``ValidationConfig.dedup``)
    validation_duplicates: List[List[int]] = field(default_factory=list)
    #: the injection-recovery curve (``RunConfig.contrast_grid``): per separation ``r_as``,
    #: the median contrast at the target S/N over the settled positions (``curve``), its 16th
    #: and 84th percentiles and the counts; ``annulusNN/contrast_grid.json`` has every position
    grid_curve: Optional[Dict[str, Any]] = None
    #: the final round (``ValidationConfig.n_final``): ``n_draws`` and per entrant its
    #: ``candidate``, ``eval_index``, first-round ``validated_score``, ``final_score`` and
    #: ``trials``, with ``winner_candidate``.  ``validation_final.json`` adds the draws.
    final_round: Optional[Dict[str, Any]] = None
    #: the final-image grid's record (``RunConfig.final_grid``), whether its election ``changed``
    #: the winner, the winner's ``run``, ``kind``, ``eval_index`` and scores, with ``config`` where
    #: it changed, ``change`` (the sweep and the paired gain of the last change) and ``held_out``
    #: (the gain on the curve's grid).  None without the stage
    final_grid: Optional[Dict[str, Any]] = None

    @property
    def final_config(self) -> Dict[str, Any]:
        """The configuration the run's final image takes, the final-image grid's winner, else the validation's.
        """
        fg = self.final_grid or {}
        return dict(fg["config"]) if fg.get("changed") and fg.get("config") else self.winner_config

    @property
    def final_partitions(self) -> List[str]:
        """The partitions the final configuration selects, those of the validation's winner where it names none.
        """
        sel = self.final_config.get("selected") if (self.final_grid or {}).get("changed") else None
        return [str(p) for p in (sel or self.partitions)]

    @property
    def final_score(self) -> float:
        """The validated score of the final configuration, NaN where the final-image grid's winner has none.
        """
        return _final_score(self)

    @property
    def final_label(self) -> str:
        """Which configuration the run's final image takes, for a printed line.
        """
        fg = self.final_grid or {}
        if fg.get("changed"):
            ev = fg.get("eval_index")
            return (f"the final grid's winner, {fg.get('run')} {fg.get('kind')} eval "
                    f"{'-' if ev is None else int(ev) + 1}, in place of eval {self.winner_index + 1}")
        return (f"eval {self.winner_index + 1}, " + ("validated" if self.validated else "the search's best")
                + (", kept by the final grid" if fg else ""))

    def final_image_path(self, run_dir: str, kind: str = "clean") -> str:
        """Return the path of the final configuration's image of the annulus.

        Parameters
        ----------
        run_dir : str
            The run's directory.
        kind : {"clean", "inj"}, default "clean"
            The reduction without injections or with the annulus' own sources.

        Returns
        -------
        path : str
            ``final_grid/annulusNN_best_KIND.fits`` where the final-image grid changed the winner, else
            ``annulusNN/best_KIND.fits``, the validation's winner's.
        """
        if (self.final_grid or {}).get("changed"):
            return os.path.join(run_dir, "final_grid", f"annulus{int(self.annulus) + 1:02d}_best_{kind}.fits")
        return os.path.join(run_dir, f"annulus{int(self.annulus) + 1:02d}", f"best_{kind}.fits")

    def to_dict(self) -> Dict[str, Any]:
        return json.loads(json.dumps(asdict(self), default=_json_default))

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AnnulusResult":
        return _from_dict_filtered(cls, d)


def _mosaic_key(sm: Dict[str, Any]) -> Optional[Tuple[Tuple[int, ...], Tuple[str, ...], float]]:
    """Return what tells a recorded seam apart, its two annuli, their configurations and its edge.

    Parameters
    ----------
    sm : dict
        A seam as :func:`mosaic_record` keeps it.

    Returns
    -------
    key : tuple or None
        The annuli, the configuration ids and the edge rounded to 1e-3 px, None for a record without them.
    """
    try:
        return (tuple(int(v) for v in sm["annuli"]), tuple(str(v) for v in sm["config_ids"]),
                round(float(sm["edge"]), 3))
    except (KeyError, TypeError, ValueError):
        return None


def mosaic_record(seams: Optional[Sequence[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
    """Return the seams of the linear mosaic as the records keep them (``final_results.json``, ``stitch_mosaic``).

    Parameters
    ----------
    seams : sequence of dict or None
        The seams (:meth:`Runner._mosaic_seams`).

    Returns
    -------
    record : list of dict or None
        Each seam without its places in one stitch's order (``inner``, ``outer``) or what one call reduced
        (``measured``, ``reductions``), None without seams.
    """
    if seams is None:
        return None
    return [{k: v for k, v in sm.items() if k not in ("inner", "outer", "measured", "reductions")} for sm in seams]


def _final_score(r: "AnnulusResult") -> float:
    """Return the validated score of an annulus' final configuration.

    Parameters
    ----------
    r : AnnulusResult
        The annulus' result.

    Returns
    -------
    score : float
        The final-image grid winner's validated score where it changed the winner, NaN where that
        winner has none, else the validation winner's score.
    """
    fg = r.final_grid or {}
    if not fg.get("changed"):
        return float(r.winner_score)
    v = fg.get("validated_score")
    return float("nan") if v is None else float(v)


#: where ``RunConfig.batch_auto`` starts the trials in flight of a new run (``--batch auto``)
BATCH_AUTO_START = 16

#: the main thread waited for the oldest trial at least this fraction of a stretch: more trials in flight,
#: if the workers have room (:func:`batch_step`)
BATCH_WAIT_MORE = 0.2
#: ... at most this fraction: fewer, since the search goes at the main thread's pace
BATCH_WAIT_LESS = 0.05
#: the CPU workers sat idle with no job waiting at least this fraction of their time: they have room
BATCH_DRY_ROOM = 0.2
#: ... at most this fraction, with every card busy at least :data:`BATCH_CARD_FULL`: they are full
BATCH_DRY_FULL = 0.05
#: a card busy less than this fraction of the time has room
BATCH_CARD_ROOM = 0.6
#: a card busy at least this fraction of the time is full
BATCH_CARD_FULL = 0.9
#: the CPU workers idle with no job waiting at least this fraction of their time, while a card is full, or a
#: card busy less than this other fraction while they are full: the share is off, and the trials in flight
#: stay (:func:`batch_step`)
BATCH_DRY_IDLE = 0.5
BATCH_CARD_IDLE = 0.3

#: the part of the jobs measured on each side that must carry a cost estimate for the automatic share of whole
#: trials to weigh the jobs by it rather than count them (:meth:`Runner._card_adapt_whole`)
CARD_COST_COVER = 0.9
#: the part of their worker-seconds the CPU workers must have spent with a job, in a stretch of whole trials,
#: for its rate to count as theirs at full load.  A job runs up to 3 times faster on workers mostly idle
#: (:meth:`Runner._card_adapt_whole`)
CARD_FULL_LOAD = 0.8
#: the part of a stretch a card must have been busy, beside CPU workers under :data:`CARD_FULL_LOAD`, for its
#: share of whole trials to step toward them (:meth:`Runner._card_adapt_whole`), a full card as
#: :data:`BATCH_CARD_FULL` has it
CARD_SATURATED = 0.9


def batch_step(b: int, lo: int, hi: int, wait: float, dry: Optional[float] = None,
               cards: Optional[Sequence[float]] = None) -> Tuple[int, str]:
    """Return the trials in flight for the next stretch of a pipelined search, and which way it moved.

    More when the main thread waited for the oldest trial and the workers had room, since trials then came
    back slowly while workers sat idle.  Fewer when the main thread hardly waited, since the search then goes
    at its pace and fewer trials in flight only make the proposals fresher.  Fewer too when it waited but
    the workers were full, since more trials would only queue.  It does not go up when one side, the CPU workers
    or a card, was full and the other mostly idle (:data:`BATCH_DRY_IDLE`, :data:`BATCH_CARD_IDLE`).  The card's
    share then has to move, and more trials would queue on the full side, whose oldest the search waits for.
    A step up is a quarter of the number, at least 2, and a step down an eighth, at least 1, so the number
    settles rather than swings.

    Parameters
    ----------
    b : int
        The trials in flight now.
    lo : int
        The fewest.
    hi : int
        The most.
    wait : float
        Fraction of the stretch the main thread waited for the oldest trial.
    dry : float or None, default None
        Fraction of the CPU workers' time they sat idle with no job waiting, None when not measured.
    cards : sequence of float or None, default None
        Each card's busy fraction, None without cards.

    Returns
    -------
    b : int
        The trials in flight from now on.
    moved : {"more", "fewer", "same"}
        Which way the number moved.
    """
    busy = [float(v) for v in (cards or []) if v is not None]
    cpu_room = dry is not None and dry >= BATCH_DRY_ROOM
    cpu_full = dry is not None and dry <= BATCH_DRY_FULL
    card_room = any(v < BATCH_CARD_ROOM for v in busy)
    # one side full and the other mostly idle: the share is off, which more trials in flight cannot mend (a
    # user's note of 2026-11-29: the trials in flight swung between 17 and 64 with the share).  A card near
    # full beside CPU workers with some room is the balance itself, and there more trials still pay
    mixed = (cpu_full and any(v < BATCH_CARD_IDLE for v in busy)) or \
        (dry is not None and dry >= BATCH_DRY_IDLE and any(v >= BATCH_CARD_FULL for v in busy))
    room = not mixed and ((dry is None and not busy) or cpu_room or card_room)
    full = cpu_full and all(v >= BATCH_CARD_FULL for v in busy)
    b, lo, hi = int(b), max(int(lo), 1), max(int(hi), 1)
    if wait >= BATCH_WAIT_MORE and room:
        new = b + max(2, int(round(b / 4.0)))
    elif wait <= BATCH_WAIT_LESS or (wait >= BATCH_WAIT_MORE and full):
        new = b - max(1, int(round(b / 8.0)))
    else:
        new = b
    new = min(max(new, lo), max(hi, lo))
    return new, ("more" if new > b else "fewer" if new < b else "same")


def _key_value(v: Any) -> Any:
    """Return a value of a request in a form that compares and prints the same in every run.

    Parameters
    ----------
    v : object
        The value.

    Returns
    -------
    value : object
        Numbers as floats of 12 digits, booleans as such, sequences and mappings as sorted tuples, the rest as
        text.
    """
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(f"{float(v):.12g}")
    if isinstance(v, dict):
        return tuple(sorted((str(k), _key_value(x)) for k, x in v.items()))
    if isinstance(v, (list, tuple, np.ndarray)):
        return tuple(_key_value(x) for x in v)
    if hasattr(v, "as_tuple"):
        return _key_value(v.as_tuple())
    return str(v)


#: guards the making of a runner's scoring slots (:meth:`Runner._score_slots`)
_SCORE_SLOTS_LOCK = threading.Lock()

#: the counts of the KLIP-FM previews an annulus makes in the background (:meth:`Runner._fm_preview_note`)
FM_PREVIEW_STATS = {"asked": 0, "made": 0, "shown": 0, "failed": 0, "lag_sum": 0.0, "lag_max": 0.0,
                    "make_sum": 0.0, "make_max": 0.0, "end_wait": 0.0}


def _record_place(line: str, point: bool = False) -> Optional[tuple]:
    """Return the annulus and index of a line of ``results.jsonl``, and its point if asked.

    Parameters
    ----------
    line : str
        The line.
    point : bool, default False
        Whether to return the record's point too.

    Returns
    -------
    place : tuple or None
        ``(annulus, index)``, both counted from 0, with the point (``x``) as an array or None when ``point``,
        None for a line that is not a record.
    """
    try:
        r = json.loads(line)
        place = (int(r["annulus"]), int(r["index"]))
    except (ValueError, KeyError, TypeError):
        return None
    if not point:
        return place
    try:
        x = np.asarray(r.get("x"), float) if r.get("x") is not None else None
    except (ValueError, TypeError):
        x = None
    return place + (x,)


def _text_place(line: str) -> Optional[Tuple[int, int]]:
    """Return the annulus and index of a line of ``results.txt``, both counted from 0, None for another line.

    Parameters
    ----------
    line : str
        The line, which starts with the annulus and the evaluation counted from 1 (:meth:`Runner._log_row`).

    Returns
    -------
    place : tuple of int or None
        ``(annulus, index)``.
    """
    parts = line.split()
    try:
        return int(parts[0]) - 1, int(parts[1]) - 1
    except (IndexError, ValueError):
        return None


def _log_tail(path: str, first: int) -> Tuple[int, List[int], List[bytes]]:
    """Return an append-only log's number of lines, and the byte offset and bytes of each from line ``first`` on.

    The log is read once, a line at a time, and only its tail is kept, since ``results.jsonl`` can run to
    gigabytes.

    Parameters
    ----------
    path : str
        The log.
    first : int
        The first line kept, counted from 0.

    Returns
    -------
    count : int
        The number of lines.
    offsets : list of int
        The byte offset of each line kept.
    lines : list of bytes
        The lines kept, each with its newline.
    """
    count, pos, offsets, lines = 0, 0, [], []
    with open(path, "rb") as f:
        for ln in f:
            if count >= first:
                offsets.append(pos)
                lines.append(ln)
            pos += len(ln)
            count += 1
    return count, offsets, lines


def _reduction_key(cfg: Config, sources, k_scan: bool, fm_sources, extras: bool) -> str:
    """Return a short key of a reduction's request, the same in every run that asks for it.

    A run lists the jobs a free card reduced under their tag and this key (:meth:`Runner._card_free_record`), so a
    reproduction tells apart the reductions a stage tags alike (:meth:`klip_tpe.reproduce.RecordedRun.card_jobs_for`).

    Parameters
    ----------
    cfg : Config
        The configuration as reduced, its zone and the run's rules in its parameters.
    sources : sequence of Source or None
        The sources injected.
    k_scan : bool
        Whether it scans the KL modes.
    fm_sources : sequence of Source or None
        The KLIP-FM sources.
    extras : bool
        Whether it makes the reference images.

    Returns
    -------
    key : str
        16 hexadecimal digits.
    """
    what = (_key_value(cfg.params), _key_value({str(p): d for p, d in (cfg.per_partition or {}).items()}),
            tuple(str(p) for p in (cfg.selected or [])), _key_value(list(sources or [])), bool(k_scan),
            _key_value(list(fm_sources or [])), bool(extras))
    return hashlib.sha1(repr(what).encode()).hexdigest()[:16]


#: the most trials a card's lane keeps queued under ``--gpu-queue auto`` (:func:`card_queue_step`), the fewest
#: being :data:`klip_tpe.parallel.CARD_QUEUE`
CARD_QUEUE_MAX = 8
#: a card idle with no job of its own at least this fraction of its workers' time over a stretch gets one more
#: trial queued on its lane (:func:`card_queue_step`)
CARD_QUEUE_DRY_MORE = 0.1
#: ... at most this fraction, with at least :data:`CARD_QUEUE_SPARE` trials' jobs waiting in its queue on average,
#: one fewer
CARD_QUEUE_DRY_LESS = 0.02
#: the trials' jobs a card kept waiting on average, beside hardly running dry, for one fewer queued.  Above 1, so a
#: card that needs between k and k + 1 trials queued settles at k + 1 rather than swing between the two
CARD_QUEUE_SPARE = 1.5


def card_queue_step(k: int, lo: int, hi: int, dry: Optional[float],
                    waiting: Optional[float] = None) -> Tuple[int, str]:
    """Return the trials a card's lane keeps queued for the next stretch, and which way it moved.

    A card's lane asks for its next trial as the main thread takes one of its trials, so a card that finishes
    its queue before the main thread has scored and taken the oldest trial sits idle.  Short trials run dry
    that way.  On Procyon 8 the card was 55 to 74 % busy in the outer annuli with 2 queued, its trials reduced in
    1.3 to 3.4 s but scored in 3.7 to 5.1 s (a user's note of 2026-12-08).  One more is queued when the card sat
    idle with nothing of its own to do at least :data:`CARD_QUEUE_DRY_MORE` of its workers' time.  One fewer
    when it hardly did (:data:`CARD_QUEUE_DRY_LESS`) and kept at least :data:`CARD_QUEUE_SPARE` trials' jobs
    waiting on average, since a trial less in flight then costs the card nothing and makes the lane's proposals
    fresher and its trials dropped at the search's end fewer.

    Parameters
    ----------
    k : int
        The trials queued now.
    lo : int
        The fewest.
    hi : int
        The most.
    dry : float or None
        Fraction of the card's workers' time over the stretch they sat idle with no job of the card's waiting,
        None when not measured.
    waiting : float or None, default None
        The card's jobs waiting in its queue on average over the stretch, in trials, None when not measured.

    Returns
    -------
    k : int
        The trials queued from now on.
    moved : {"more", "fewer", "same"}
        Which way the number moved.
    """
    k, lo, hi = int(k), max(int(lo), 1), max(int(hi), 1)
    if dry is None:
        new = k
    elif dry >= CARD_QUEUE_DRY_MORE:
        new = k + 1
    elif dry <= CARD_QUEUE_DRY_LESS and waiting is not None and waiting >= CARD_QUEUE_SPARE:
        new = k - 1
    else:
        new = k
    new = min(max(new, lo), max(hi, lo))
    return new, ("more" if new > k else "fewer" if new < k else "same")


def _batch_text(auto: bool, b: int) -> str:
    """Return the trials in flight for the log, such as "16" or "auto, at 16".

    Parameters
    ----------
    auto : bool
        Whether the number adjusts itself (``RunConfig.batch_auto``).
    b : int
        The number.

    Returns
    -------
    text : str
        The text.
    """
    return f"auto, at {int(b)}" if auto else f"{int(b)}"


def _shares_text(shares: Optional[Sequence[float]]) -> str:
    """Return the cards' shares for the log, such as "12 %" or "12 / 9.5 %".

    Parameters
    ----------
    shares : sequence of float or None
        One share a card, in percent.

    Returns
    -------
    text : str
        The text, "--" without shares.
    """
    if not shares:
        return "--"
    return " / ".join(f"{float(v):g}" for v in shares) + " %"


#: what the cards' share is of under each placement that has one, for the log
_PLACE_WHAT = {"whole": "the trials", "split": "the injected draws"}


def _per_hour(n: int, seconds: float) -> str:
    """Return a count over a stretch as a rate for the log, such as "84 an hour".

    Parameters
    ----------
    n : int
        The count.
    seconds : float
        The stretch, in seconds.

    Returns
    -------
    text : str
        The rate, "--" for a stretch of no time.
    """
    if not seconds > 0:
        return "--"
    v = 3600.0 * float(n) / float(seconds)
    return f"{v:.0f} an hour" if v >= 10 else f"{v:.1f} an hour"


def _shares_within(shares: Sequence[float]) -> List[float]:
    """Return the cards' shares within the automatic share's bounds, for an automatic share that starts from them.

    Parameters
    ----------
    shares : sequence of float
        One share a card, in percent, such as the share as set a run has been at.

    Returns
    -------
    shares : list of float
        Each at least :data:`~klip_tpe.parallel.CARD_SHARE_FLOOR`, so the card's speed is measured, and at most
        100, and all together at most :data:`~klip_tpe.parallel.CARD_SHARE_CAP`, as the re-balances keep them.
    """
    from .parallel import CARD_SHARE_CAP, CARD_SHARE_FLOOR
    out = [min(max(float(v), CARD_SHARE_FLOOR), 100.0) for v in shares]
    if sum(out) > CARD_SHARE_CAP:
        out = [round(v * CARD_SHARE_CAP / sum(out), 1) for v in out]
    return out


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return [None if (isinstance(v, float) and not np.isfinite(v)) else v for v in o.tolist()]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, Source):
        return o.as_tuple()
    if hasattr(o, "to_dict"):
        return o.to_dict()
    return str(o)


def _secs(v: Optional[float]) -> str:
    """A duration for a log line: ``1.6s``, ``212s``, or ``--`` when unknown."""
    if v is None or not np.isfinite(v):
        return "--"
    return f"{v:.1f}s" if v < 100 else f"{v:.0f}s"


def _error_why(exc: BaseException) -> str:
    """A failed evaluation's ``meta['why']``: the error, shortened for a record."""
    s = f"error: {exc!r}"
    return s if len(s) <= 300 else s[:297] + "..."


def _crop_notes(meta: Optional[Dict[str, Any]], clean: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return the frame crop's notes of an evaluation's reductions, for its record.

    A record kept none of them before 2026-12-01, so a run's records could not show which reductions
    worked on cropped frames (a user's note of 2026-12-01).

    Parameters
    ----------
    meta : dict or None
        The injected images' notes (:attr:`klip_tpe.reducer.EvalImages.meta`), each partition's under its id,
        or one reducer's own.
    clean : dict or None, default None
        The clean images' notes, whose reasons for the full frames join the injected images'.

    Returns
    -------
    notes : dict
        ``frame_crop``, the crop's height and width of each partition whose injected reduction cropped its
        frames (:attr:`klip_tpe.runner.RunConfig.frame_crop`), and ``frame_crop_note``, why a reduction that
        would have cropped kept the full frames, each partition's under its id.  One reducer's are its own,
        not under an id.  Empty when no reduction cropped or noted anything.
    """
    def parts(m):
        # (crops, notes) of one set of images, keyed by partition, or by None for one reducer's own
        if not isinstance(m, dict):
            return {}, {}
        if "frame_crop" in m or "frame_crop_note" in m or "params" in m:
            m = {None: m}
        crops = {p: [int(v) for v in d["frame_crop"]] for p, d in m.items()
                 if isinstance(d, dict) and isinstance(d.get("frame_crop"), (list, tuple))}
        notes = {p: str(d["frame_crop_note"]) for p, d in m.items() if isinstance(d, dict) and d.get("frame_crop_note")}
        return crops, notes

    crops, notes = parts(meta)
    notes = {**parts(clean)[1], **notes}
    out: Dict[str, Any] = {}
    for key, got in (("frame_crop", crops), ("frame_crop_note", notes)):
        if got:
            out[key] = got[None] if list(got) == [None] else {str(p): v for p, v in got.items() if p is not None}
    return out


def _job_seconds(meta: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Return an evaluation's reduction jobs by where they ran, from the pool's notes in the images' notes.

    Each job's note comes from :func:`klip_tpe.parallel._note_job`.

    Parameters
    ----------
    meta : dict or None
        The images' notes (:attr:`klip_tpe.reducer.EvalImages.meta`), each partition's under its id, or one
        reducer's own.

    Returns
    -------
    jobs : dict of str to dict
        Under ``cpu``, ``card`` (the first card) and ``card1``, ``card2`` and so on, the ``jobs`` that ran there,
        their seconds ``s`` as the pool counts them, their estimated ``cost`` where every one has one, and on the
        CPU workers the seconds they timed reducing (``work_s``).  Empty without worker processes.
    """
    if not isinstance(meta, dict):
        return {}
    parts = [meta] if isinstance(meta.get("job"), dict) else [m for m in meta.values() if isinstance(m, dict)]
    out: Dict[str, Dict[str, float]] = {}
    for m in parts:
        j = m.get("job")
        if not isinstance(j, dict) or j.get("s") is None:
            continue
        k = int(j.get("card") or 0)
        lane = "cpu" if j.get("on") != "card" else ("card" if k == 0 else f"card{k}")
        _job_add(out, lane, j)
    return out


def _job_add(out: Dict[str, Dict[str, float]], lane: str, j: Dict[str, Any]) -> None:
    """Add one job, or a sum of jobs, to the jobs of an evaluation under where they ran.

    Parameters
    ----------
    out : dict of str to dict
        The jobs by where they ran, as :func:`_job_seconds` gives them.
    lane : str
        Where they ran, such as ``"cpu"`` or ``"card"``.
    j : dict
        The job's ``s`` and, where it has them, ``cost`` and ``work_s``, or a sum's with its ``jobs``.

    Returns
    -------
    out : dict of str to dict
        Its entry under ``lane`` grown by the job, its ``cost`` dropped once a job lacks one.
    """
    d = out.setdefault(lane, {"jobs": 0, "s": 0.0})
    first = d["jobs"] == 0
    d["jobs"] += int(j.get("jobs", 1))
    d["s"] = round(d["s"] + float(j["s"]), 4)
    for key, nd in (("cost", 6), ("work_s", 4)):
        if j.get(key) is not None and (first or key in d):
            d[key] = round(d.get(key, 0.0) + float(j[key]), nd)
        else:
            d.pop(key, None)


def _whys(counts: "collections.Counter", top: int = 3) -> str:
    """The commonest reasons of a count of failed draws, for a log line."""
    items = counts.most_common()
    out = ", ".join(f"{n} {w}" for w, n in items[:top])
    rest = sum(n for _, n in items[top:])
    return out + (f", {rest} other" if rest else "")


def _grid_ring_text(sidelobe: str, rule: Any, hw_deg: float, r_px: float, fwhm: float, pxscale: float) -> str:
    """What the contrast grid's noise ring leaves out beside the source, for its log line: the
    run's sidelobe rule, the grid's own arcs (``ContrastGridConfig.sidelobe`` "rotation" or
    "fixed"), or with neither (the grid's "off", the default) the 1.5 FWHM keep-out alone, as
    the IDL contrast generators skip the source and the aperture each side.  The keep-out had
    been logged as "sidelobes" (MWC 758 ALES session, 2026-11-03)."""
    at = f"at {float(r_px) * float(pxscale):.2f}\""
    if rule is not None:
        return f"the run's sidelobe rule, +/- {float(rule.half_width(float(r_px), float(fwhm))):.1f} deg {at}"
    if str(sidelobe).lower() == "off":
        return f"no sidelobe arcs, the ring skips +/- {float(hw_deg):.1f} deg (1.5 FWHM) beside the source {at}"
    return f"sidelobes +/- {float(hw_deg):.1f} deg {at}"


def _few_apertures(d: Dict[str, Any], min_ring: int, arc_deg: float, keepout: bool = False) -> str:
    """Why a contrast-grid position kept fewer than ``min_ring`` noise apertures, for its
    record and the log, from its S/N details (:func:`klip_tpe.metrics.sidelobe_snr`).  Where
    the fallback was tried, the reason is the ring itself, not the sidelobes.  ``keepout``: the
    angle is the 1.5 FWHM keep-out, the grid's ring with no sidelobe arcs."""
    def aps(k: int) -> str:
        return f"{k} noise aperture{'' if k == 1 else 's'}"
    tried, n_fb = d.get("fallback_tried"), d.get("n_fallback")
    if tried == "clean" and n_fb is not None:
        return f"{aps(int(n_fb))} on the clean reduction's ring (fewer than {min_ring})"
    if tried == "farthest" and n_fb is not None:
        return f"{aps(int(n_fb))} on the whole ring (fewer than {min_ring})"
    k = int(d.get("n_arcs", d.get("n_left", d.get("nclean", 0))))
    if keepout:
        return f"{aps(k)} left beside the 1.5 FWHM keep-out, +/- {float(arc_deg):.0f} deg (fewer than {min_ring})"
    return (f"{aps(k)} left beside the +/- {float(d.get('arc_deg', arc_deg)):.0f} deg sidelobes "
            f"(fewer than {min_ring})")


def _atomic_write(path: str, text: Union[str, bytes], keep: Optional[str] = None) -> None:
    """Replace ``path`` atomically and durably (:func:`klip_tpe.durable.write`).  After a
    crash of the machine it holds the old contents or all of the new, never nothing.
    ``keep`` moves the version being replaced to that name first."""
    durable.write(path, text, keep=keep)


#: the save before the newest, kept beside checkpoint.json (see :meth:`Runner._write_checkpoint`)
CHECKPOINT_PREV = "checkpoint.prev.json"


def _read_checkpoint(path: str) -> Dict[str, Any]:
    """The state in a checkpoint file.  Raises when the file cannot be read or is not a
    klip-tpe checkpoint (a 0-byte file left by a crash, a sync client's placeholder)."""
    with open(path) as f:
        st = json.load(f)
    if not (isinstance(st, dict) and all(k in st for k in ("config", "space", "rng_state", "ia"))):
        raise ValueError("not a klip-tpe checkpoint")
    return st


def checkpoint_candidates(run_dir: str) -> List[str]:
    """``checkpoint.json`` and every copy of it a file-sync client has made alongside --
    ``checkpoint (<name>'s conflicted copy <date> N).json`` (Dropbox), ``checkpoint 2.json``
    (macOS, iCloud), ``checkpoint (1).json`` (Google Drive), ``checkpoint.sync-conflict-...``
    (Syncthing).  ``checkpoint.json`` first when it exists."""
    main = os.path.join(run_dir, "checkpoint.json")
    others = sorted(p for p in glob.glob(os.path.join(run_dir, "checkpoint*.json")) if p != main)
    return ([main] if os.path.exists(main) else []) + others


def _checkpoint_progress(st: Dict[str, Any]) -> Tuple[int, int, int, int, float]:
    """How far a checkpoint had got: evaluations recorded, then annuli finished, then
    post-annulus hooks run, then wall time -- each only ever grows within a run.

    Ahead of all of these, the number of :meth:`Runner.extend` calls behind it.  An extend
    that re-validates an annulus records no new evaluation and goes back to an earlier
    annulus, so by the other counts its saves trail the finished run's.  They come later
    all the same, and ``checkpoint.prev.json`` (or a backup copy) of the finished run must
    not outrank them."""
    hooks = st.get("hooks_done") or {}
    n_hooks = sum(len(v) for v in hooks.values()) if isinstance(hooks, dict) else 0
    return (int(st.get("extends") or 0), int(st.get("records_count") or 0),
            int(st.get("ia") or 0) + (1 if st.get("annulus_done") else 0), n_hooks, float(st.get("wall_s") or 0.0))


def load_checkpoint(run_dir: str, log: Optional[Callable[[str], None]] = None
                    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """The most advanced readable checkpoint of ``run_dir``: ``(state, path)``, or
    ``(None, None)`` when there is none.

    Not simply ``checkpoint.json``.  A synced folder can hand the real name to a stale
    version: on 2026-09-23 Dropbox moved H2K's newest save (800 evaluations, annulus done,
    param_verify recorded) into ``checkpoint (... conflicted copy ... 48).json`` and put an
    older, online-only version back as ``checkpoint.json``.  A resume that trusted the name
    would have gone back in time; one that could not read the placeholder would have started
    the run over.  So every copy is read and the one furthest along wins -- which is also
    right if a stale resume had happened in between, since its evaluations replay the same
    configurations from the same RNG state.  Ties go to ``checkpoint.json``.

    The run keeps the save before the newest as ``checkpoint.prev.json``, and it is one of
    the copies.  It wins only when ``checkpoint.json`` is missing or unreadable, which a
    crash of the machine in the middle of replacing it can leave.
    """
    say = log or (lambda s: None)
    main = os.path.join(run_dir, "checkpoint.json")
    best, bad, main_st = None, [], None
    for p in checkpoint_candidates(run_dir):
        try:
            st = _read_checkpoint(p)
        except Exception as exc:
            bad.append((os.path.basename(p), exc))
            continue
        key = _checkpoint_progress(st)
        if p == main:
            main_st = st
        if best is None or key > best[0]:
            best = (key, st, p)
    for name, exc in bad:
        say(f"  checkpoint: {name} unreadable ({exc!r}) -- skipped")
    if best is None:
        return None, None
    n_best = int(best[1].get("records_count") or 0)
    if best[2] != main:
        if main_st is not None:
            was = f"at {int(main_st.get('records_count') or 0)} evaluations"
        else:
            was = "unreadable" if os.path.exists(main) else "missing"
        if os.path.basename(best[2]) == CHECKPOINT_PREV and main_st is None:
            say(f"  checkpoint: resuming from {CHECKPOINT_PREV} ({n_best} evaluations), the save before "
                f"the newest -- checkpoint.json is {was}, as the machine stopping while it was replaced leaves it.")
        else:
            say(f"  checkpoint: resuming from {os.path.basename(best[2])} ({n_best} evaluations) -- "
                f"checkpoint.json is {was}.  A file-sync client (Dropbox?) moved the newest save aside.")
    res = os.path.join(run_dir, "results.jsonl")
    if os.path.exists(res):
        try:
            with open(res, "rb") as f:            # complete lines: a crash can leave half of one
                n_lines = sum(chunk.count(b"\n") for chunk in iter(lambda: f.read(1 << 20), b""))
            if n_lines < n_best:
                say(f"  checkpoint: it counts {n_best} evaluations but results.jsonl holds {n_lines} lines -- "
                    f"that file may have been replaced by a sync client; the search resumes from the checkpoint")
        except Exception:
            pass
    return best[1], best[2]


def _rotation_info() -> str:
    """The library this process rotates frames with, and its version (``run_setup.json``)."""
    from .klip import rotation_info
    return rotation_info()


def _write_fits(path: str, data: np.ndarray, header: Optional[Dict[str, Any]] = None,
                history: Sequence[str] = ()) -> None:
    """FITS writer with the provenance header of :func:`klip_tpe.stitch.fits_header`."""
    from .stitch import write_fits
    try:
        write_fits(path, data, header, history)
    except Exception:  # pragma: no cover  (no astropy)
        np.save(path.replace(".fits.gz", "").replace(".fits", "") + ".npy", data)


class _ReductionQueue:
    """Reductions submitted over time and taken back in the order submitted.

    It is the stream a pipelined search feeds its trials' reductions into and :meth:`Runner._trial_finish`
    reads.  ``window`` threads run them, and the rest wait their turn.  With a window of 1 each reduction
    runs on this thread when its result is taken.  A reduction that raises yields its exception as the
    result.

    Parameters
    ----------
    window : int
        Number of threads, 1 or less for none.

    Attributes
    ----------
    wait_s : float
        Seconds the taker spent waiting for results not yet in, which the main process' line of each
        annulus reads (:meth:`Runner._main_note`).
    """

    def __init__(self, window: int):
        self.serial = int(window) <= 1
        self.wait_s = 0.0
        self._ex = None
        if not self.serial:
            import concurrent.futures as _cf
            self._ex = _cf.ThreadPoolExecutor(max_workers=int(window), thread_name_prefix="klip-red")
        self._items: collections.deque = collections.deque()
        self._n = 0

    def submit(self, fn: Callable[[], Any]):
        """Queue a reduction.

        Parameters
        ----------
        fn : callable
            The reduction, a function of no arguments.

        Returns
        -------
        future : concurrent.futures.Future or None
            Its future, which the card lanes wait on (:meth:`Runner._lanes_wait`), None on a window of 1.
        _items : deque
            The reduction appended, as its future or, on a window of 1, itself.
        """
        self._items.append(fn if self.serial else self._ex.submit(fn))
        return None if self.serial else self._items[-1]

    def __iter__(self):
        return self

    def __next__(self) -> Tuple[int, Any]:
        """Return the next result, waiting for it when it is not in, the wait counted in :attr:`wait_s`.

        Returns
        -------
        i : int
            Its index, in the order submitted.
        result : object
            The reduction's result, or the exception it raised.

        Raises
        ------
        StopIteration
            When every result has been taken.
        """
        if not self._items:
            raise StopIteration
        it = self._items.popleft()
        i, self._n = self._n, self._n + 1
        try:
            if self.serial:
                return i, it()
            from .parallel import pump_wait
            ready, t0 = it.done(), time.time()
            try:
                return i, pump_wait([it])[0]
            finally:
                if not ready:
                    self.wait_s += time.time() - t0
        except Exception as exc:          # noqa: BLE001 - handed to the caller
            return i, exc

    def close(self) -> None:
        """Drop what has not started; what is running finishes on its own."""
        if self._ex is not None:
            self._ex.shutdown(wait=False, cancel_futures=True)


class _Scored:
    """A draw's injected images and their search score (a :class:`ScoreResult`, or the
    exception scoring raised), made in the thread that ran the reduction
    (:meth:`Runner._scored_calls`)."""

    __slots__ = ("images", "score")

    def __init__(self, images, score):
        self.images, self.score = images, score


# ----------------------------------------------------------------------------
# runner
# ----------------------------------------------------------------------------
class RunCallback:
    """Hook interface for live display / extra products.  Subclass and override; every
    method receives the runner and may read ``runner.history``, ``runner.results``...
    Exceptions raised by callbacks are logged and swallowed so a plotting problem can
    never kill a multi-day run."""

    def on_setup(self, runner) -> None: ...
    def on_calibration(self, runner, info: Dict[str, Any], images: Optional[Dict[str, Any]]) -> None:
        """``images`` = ``{'inj': EvalImages, 'clean': EvalImages | None, 'sources': [Source],
        'per_source': [...], 'clean_per_source': [...] | None}`` of the last calibration
        measurement at the default config (None when no measurement succeeded)."""
        ...
    def on_calibration_trial(self, runner, ia: int, trial: int, contrast: float, msnr: float,
                             images: Optional[Dict[str, Any]]) -> None:
        """After every calibration trial (IDL ``near2m_calshow``): ``images`` as in
        :meth:`on_calibration` for the last measurement of that trial."""
        ...
    def on_eval(self, runner, record: "EvalRecord", inj: EvalImages, clean: Optional[EvalImages], is_best: bool) -> None: ...
    def on_draw(self, runner, draw: int, n_draws: int, record: "EvalRecord", inj: EvalImages,
                clean: Optional[EvalImages]) -> None:
        """One remeasurement of a trial under ``RunConfig.n_remeasure > 1``, before the draws
        are averaged into the trial's score.  ``record`` is that draw alone.

        Deliberately NOT ``on_eval``: the display times every ``on_eval`` to derive the
        completion rate and both ETAs, and counts them for its panel cadence, so feeding
        draws through it would report the interval between draws as the cost of a trial and
        divide the ETA by ``n_remeasure``.  A callback that ignores this hook loses nothing -- the averaged
        trial still arrives through ``on_eval``.
        """
        ...
    def on_validation_trial(self, runner, ia: int, ci: int, n_cand: int, eval_index: int, trial: int, n_valid: int,
                            inj: EvalImages, clean: Optional[EvalImages], sources, score_result, trials) -> None:
        """After every validation trial: candidate ``ci`` (of ``n_cand``, = search eval
        ``eval_index``), trial ``trial`` (of ``n_valid``), its images, sources, the
        :class:`ScoreResult` and the trial scores so far."""
        ...
    def on_validation(self, runner, table: List[Dict[str, Any]], winner: Dict[str, Any]) -> None: ...
    def on_annulus_done(self, runner, result: "AnnulusResult", winner: Dict[str, Any]) -> None: ...
    def on_stitch(self, runner, kind: str, files: Dict[str, str]) -> None: ...
    def on_verify(self, runner, annulus: int, kind: str, result: Any) -> None: ...
    def on_final_grid(self, runner, state: Dict[str, Any]) -> None:
        """After each step of the final-image grid: each tile's calibration, each annulus' election in each
        sweep, each held-out check and each wave of the curve, and at the stage's end.  ``state`` is
        :meth:`klip_tpe.final_grid.FinalGrid.snapshot`, which ``final_grid/progress.json`` holds too."""
        ...
    def on_finish(self, runner) -> None: ...


def _same_reduction(a, b) -> bool:
    """Two reductions (:class:`~klip_tpe.reducer.EvalImages`) that are the same, bit for bit:
    the combined image and, where both have one, the per-partition stack.  A reduction is a
    pure function of its configuration and the data, on any number of threads, so a
    configuration that differs only in parameters the reduction never reads gives exactly
    this, and one that differs in anything it reads does not."""
    ia, ib = getattr(a, "image", None), getattr(b, "image", None)
    if ia is None or ib is None or np.shape(ia) != np.shape(ib):
        return False
    if list(getattr(a, "partitions", None) or []) != list(getattr(b, "partitions", None) or []):
        return False
    if not np.array_equal(np.asarray(ia), np.asarray(ib), equal_nan=True):
        return False
    sa, sb = getattr(a, "stack", None), getattr(b, "stack", None)
    if sa is not None and sb is not None:
        return np.shape(sa) == np.shape(sb) and bool(np.array_equal(np.asarray(sa), np.asarray(sb), equal_nan=True))
    return True


def _dropped(d: Optional[Dict[str, Any]]) -> Dict[str, List[int]]:
    """A ``dropped_frames`` record, ``{"n4": [551], ...}``, with each partition's indices sorted
    and unique, partitions with none left out, in natural order (n4 before n10)."""
    out = {str(k): sorted({int(i) for i in (v or [])}) for k, v in dict(d or {}).items()}
    return {k: out[k] for k in sorted(out, key=lambda x: (len(x), x)) if out[k]}


def _dropped_text(d: Dict[str, List[int]]) -> str:
    """``{"n4": [551]}`` as ``n4 frame 551 dropped``."""
    d = _dropped(d)
    if not d:
        return "no frames dropped"
    return ", ".join(f"{k} frame{'s' if len(v) > 1 else ''} {' '.join(str(i) for i in v)}"
                     for k, v in d.items()) + " dropped"


def _core_edits(d: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The part of a ``data_edits`` record that says what the frames are, for comparison:
    the cube name, the frames dropped and the sources subtracted and added (a file name is
    only where they came from)."""
    d = dict(d or {})
    out: Dict[str, Any] = {}
    if d.get("cube_name"):
        out["cube_name"] = str(d["cube_name"])
    drop = _dropped(d.get("dropped_frames"))
    if drop:
        out["dropped_frames"] = drop
    for key in ("subtracted_sources", "injected_sources"):
        src = [[float(v) for v in s] for s in (d.get(key) or [])]
        if src:
            out[key] = src
    return out


def _in_order(stack: Optional[np.ndarray], have: Optional[Sequence[Any]],
              want: Optional[Sequence[Any]]) -> Optional[np.ndarray]:
    """A per-partition stack in the partition order ``want``, from the order ``have`` it came in.
    As it is when either order is unknown or they hold different partitions."""
    if stack is None or not have or not want:
        return stack
    h, w = [str(p) for p in have], [str(p) for p in want]
    if h == w or sorted(h) != sorted(w) or len(h) != np.shape(stack)[0]:
        return stack
    return np.stack([np.asarray(stack)[h.index(p)] for p in w])


def _src_key(s: Sequence[float]) -> Tuple[float, float]:
    """A source's place, ``(rho, PA)`` rounded, to tell whether an image holds it."""
    return (round(float(s[0]), 6), round(float(s[1]), 4))


def _same_sources(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> bool:
    """Whether two source lists put sources at the same places."""
    return sorted(_src_key(s) for s in a) == sorted(_src_key(s) for s in b)


def _describe_edits(d: Dict[str, Any]) -> str:
    if not d:
        return "the default frames"
    bits = []
    if d.get("cube_name"):
        bits.append(f"cube {d['cube_name']}")
    if d.get("dropped_frames"):
        bits.append(_dropped_text(d["dropped_frames"]))
    for key, what in (("subtracted_sources", "subtracted"), ("injected_sources", "added")):
        src = d.get(key) or []
        if src:
            c = [s[2] for s in src]
            bits.append(f"{len(src)} {what} source(s), contrast {min(c):.3g} to {max(c):.3g}")
    return ", ".join(bits)


def _describe_inputs(inputs: Optional[Sequence[Dict[str, Any]]]) -> str:
    """Name the data files a command typed that are not the run's own, for a line of the log.

    Parameters
    ----------
    inputs : sequence of dict or None
        The files and directories read, as :func:`klip_tpe.cli._data_inputs` lists them.

    Returns
    -------
    text : str
        Each file typed that the run's record does not name (``run_record`` not True), its name and the
        first 12 digits of its SHA-1, a directory by its path.  Empty when there are none.
    """
    bits = []
    for d in inputs or []:
        if not d.get("given") or d.get("run_record") is True:
            continue
        path = str(d.get("path", ""))
        bits.append(f"{d.get('option', 'file')} {os.path.basename(path)} (SHA-1 {str(d['sha1'])[:12]})"
                    if d.get("sha1") else f"{d.get('option', 'directory')} {path}")
    return ", ".join(bits)


class Runner:
    """Drive the optimizer against a reducer.

    Parameters
    ----------
    reducer
        any :class:`~klip_tpe.reducer.Reducer`; a :class:`PartitionedReducer` for
        multi-partition data.
    space
        the :class:`~klip_tpe.space.SearchSpace` (its ``project`` hook is applied
        to every proposal).  With ``config.opt_width`` it must carry an integer
        ``width`` dim (``Param('width', w0, w1, 'int')``).
    objective
        :class:`~klip_tpe.metrics.Objective` (search metric + clean-subtraction rule).
    sampler
        :class:`~klip_tpe.positions.PositionSampler`.
    config
        :class:`RunConfig`.
    run_dir
        output directory (created).  Use :meth:`Runner.resume` to continue a run and
        :meth:`Runner.extend` to reopen one with a bigger budget.
    """

    CKPT_VERSION = 2
    #: the run being reproduced (:meth:`reproduce`, :class:`klip_tpe.reproduce.RecordedRun`), None in a run of
    #: its own, and its card placement
    _repro = None
    _repro_place: Optional[str] = None
    #: the run a resumed checkpoint is a reproduction of, None for a run of its own
    _reproduce_of: Optional[str] = None

    def __init__(self, reducer: Reducer, space: SearchSpace, objective: Objective,
                 sampler: PositionSampler, config: RunConfig, run_dir: str,
                 throughput_fn: Optional[Callable] = None, log: Callable[[str], None] = print,
                 callbacks: Sequence[RunCallback] = (), resume: str = "auto",
                 _from_checkpoint: bool = False):
        self.reducer, self.space, self.objective = reducer, space, objective
        #: "auto" -- continue a run already check-pointed in ``run_dir`` (every run is
        #: resumable, however it was built: a script that constructs a Runner directly gets
        #: the same recovery as the command line).  "never" starts a fresh search over it.
        self.resume_mode = str(resume or "auto").lower()
        self.sampler, self.cfg, self.run_dir = sampler, config, run_dir
        self.throughput_fn = throughput_fn
        self.log = log
        self._apply_sampler_config()
        self._install_sidelobes()
        self._install_fmmf_turn()
        self._install_rotation(from_checkpoint=_from_checkpoint)
        self._install_eig_cut()
        self._install_nan_fit()
        self._install_bin_tail()
        self._install_ee_aperture()
        self.callbacks: List[RunCallback] = list(callbacks)
        self._last_images: Dict[str, Any] = {}
        os.makedirs(run_dir, exist_ok=True)
        self._install_coverage()
        if self.cfg.seed is None:
            self.cfg.seed = int(time.time()) % (2 ** 31)
        self.rng = np.random.default_rng(self.cfg.seed)
        self.results: List[Optional[AnnulusResult]] = []
        self.ia = 0
        self.history: Optional[History] = None
        self.contrast = float(self.cfg.contrast0)
        self.records_count = 0
        self.wall0 = time.time()
        self.wall_prev = 0.0
        self._recal_done = 0
        self._best_images: Dict[str, Any] = {}
        self._nsrc_warned: Dict[int, int] = {}     # annulus -> count already reported
        self._nsrc_cache: Dict[int, int] = {}      # annulus -> resolved count (the probe is not free)
        self._draw_tally: Dict[int, Dict[str, Any]] = {}   # annulus -> search draws, failed draws, reasons
        self._card_mark: Optional[Dict[str, Any]] = None    # the card's counts as the search started
        self._card_annuli: Dict[int, Dict[str, Any]] = {}   # annulus -> its search's card numbers
        self._main_annuli: Dict[int, Dict[str, Any]] = {}   # annulus -> its search's main-process numbers
        self._main_acc: Optional[Dict[str, Any]] = None
        self._main_acc_lock = threading.Lock()                  # the reduction threads add their scoring to it
        self._card_shares: Optional[List[float]] = None     # the automatic share, one a card
        self._card_shares_auto = True                       # False for a checkpoint's share as set
        self._card_trial_shares: Dict[str, List[float]] = {}   # trial tag -> the shares it went out with
        self._card_trial_card: Dict[str, int] = {}          # trial tag -> its card under whole trials, -1 the CPU
        self._lanes: Optional[List[Dict[str, Any]]] = None  # the lanes of a search under --gpu-place side
        self._lane_rngs: Dict[Tuple[int, int], np.random.Generator] = {}   # (annulus, card) -> its lane's generator
        self._lane_rng_states: Dict[Tuple[int, int], Dict[str, Any]] = {}  # the same, as the checkpoint left them
        self._lane_tally: Dict[int, Dict[str, Any]] = {}    # annulus -> its trials by lane, and those dropped
        self._lane_win: Optional[Dict[str, Any]] = None     # the start of the lanes' line's stretch
        self._lane_queue: Dict[int, int] = {}               # card -> the trials its lane keeps queued
        self._card_place_ckpt: Optional[str] = None         # the placement the checkpoint recorded
        self._card_place_saved: Optional[str] = None        # the same, kept after the change is seen
        self._card_trials: List[Tuple[int, float]] = []     # whole trials since the last re-balance: card, time
        self._card_win: Optional[Dict[str, Any]] = None     # the counts at the last re-balance
        self._card_cpu_full: Optional[Tuple[str, float]] = None   # the CPU workers' last rate at full load, its units
        self._card_since = 0                                # search trials since then
        self._batch_win: Optional[Dict[str, Any]] = None    # the measures at the last change of batch
        self._batch_since = 0                               # search trials since then
        self._calib_images: Optional[Dict[str, Any]] = None
        self._k_default = int(self.cfg.defaults.get("k_klip", 10) or 10)
        self._resumed = False
        self._extend_mode = False
        self._inflight = None              # trials in flight in a pipelined search (checkpointed)
        self._resume_pending = None        # ... and those a checkpoint had in flight
        self._vt_on_disk: Dict[Tuple[int, int], Optional[Dict[str, int]]] = {}   # validation trial records written
        self._ann_images: Dict[int, Dict[str, Any]] = {}       # per-annulus winner images (memory cache)
        self._val_dups: Dict[int, List[List[int]]] = {}         # per annulus: [eval, same_as_eval] skipped
        self._ann_histories: Dict[int, History] = {}           # completed annuli's histories
        self._pv_results: Dict[int, Dict[str, Any]] = {}       # param_verify outputs per annulus
        self._hooks_done: Dict[int, List[str]] = {}             # post-annulus hooks completed (checkpointed)
        self._last_final = False
        self._ckpt_written = 0.0                                # when checkpoint.json was last written
        self._ckpt_stats: Dict[str, float] = {"writes": 0, "write_s": 0.0, "last_s": 0.0, "mb": 0.0}
        self._ckpt_serial_s = 0.0                               # the serialization the next write counts
        self._cpu_mark: Optional[Dict[str, Any]] = None          # the CPU workers' counts as a search started
        self._cpu_annuli: Dict[int, Dict[str, Any]] = {}         # annulus -> its search's CPU-worker numbers
        self._ckpt_pending: Optional[Dict[str, Any]] = None     # a routine checkpoint held back (see checkpoint)
        self._ckpt_main_ok: Optional[bool] = None               # checkpoint.json worth keeping as .prev? (None: look)
        self._unsynced: set = set()                             # files the next checkpoint write fsyncs first
        self._extends = 0                                       # Runner.extend calls behind this state
        #: proof of life, stamped from its own thread: the run's own files advance once per
        #: completed evaluation, which on a loaded machine cannot tell a slow reduction from
        #: a dead process.  See :mod:`klip_tpe.heartbeat`.
        self.hb = Heartbeat(run_dir, log=self.log)
        if self.cfg.opt_width and not _from_checkpoint and len(self.cfg.ann_edges) > 1:
            self.log(f"opt_width: keeping the first inner edge only ({self.cfg.ann_edges[0]} px)")
            self.cfg.ann_edges = [float(self.cfg.ann_edges[0])]
        if self.cfg.opt_width and "width" not in self.space.bases:
            raise ValueError("opt_width needs a searched 'width' dim in the space "
                             "(SearchSpace.add(Param('width', w0, w1, 'int')))")
        if self.cfg.ann_extra:
            zs, ts = self.cfg.zones, self.cfg.tiles        # refuses zones that cannot be tiled
            self.log("annuli by center, zone (tile) px: " + ", ".join(
                f"{k + 1}: {z[0]:g}-{z[1]:g}" + ("" if tuple(z) == tuple(t) else f" ({t[0]:.2f}-{t[1]:.2f})")
                for k, (z, t) in enumerate(zip(zs, ts))))
        self._install_partition_combine()

    def _install_partition_combine(self) -> None:
        """Give a partitioned reducer the run's combination of its partitions.

        That is ``RunConfig.partition_combine`` (:attr:`klip_tpe.reducer.PartitionedReducer.combine`) and,
        when the run set it, ``partition_weighting``.  A resume adopts the checkpoint's, so a run keeps the
        combination it began with.

        Raises
        ------
        ValueError
            If ``partition_combine`` is unknown.
        """
        if not isinstance(self.reducer, PartitionedReducer):
            return
        if self.cfg.partition_weighting:
            self.reducer.weighting = self.cfg.partition_weighting
        mode = str(getattr(self.cfg, "partition_combine", "scalar") or "scalar").lower()
        if mode not in COMBINE_MODES:
            raise ValueError(f"partition_combine is one of {COMBINE_MODES}, not {mode!r}")
        self.reducer.combine = mode
        said = getattr(self, "_combine_said", None)
        if mode != "coverage" and said != mode and len(self.reducer.partitions()) > 1:
            self._combine_said = mode
            self.log("  partitions: " + ("one weight each, as runs made before 2026-11-28 combine them"
                                         if mode == "scalar" else
                                         "each weighted at each pixel by its frames with data there over its "
                                         "noise per frame") + f" (RunConfig.partition_combine {mode})")

    def _emit(self, event: str, *args) -> None:
        for cb in self.callbacks:
            fn = getattr(cb, event, None)
            if fn is None:
                continue
            try:
                fn(self, *args)
            except Exception as exc:      # never let a display problem kill a run
                self.log(f"  callback {type(cb).__name__}.{event} failed: {exc!r}")

    def _on_draw(self, ia: int, j: int, n: int, rec: "EvalRecord", inj, clean) -> None:
        """One remeasurement finished: log it and offer it to the display."""
        s = (f"failed ({rec.meta.get('why') or 'no reason given'})" if rec.score is None
             else f"{rec.score:.3f}")
        self.log(f"[ann {ia+1}]   draw {j+1}/{n} score={s}  ({rec.wall_s:.0f}s)")
        self._emit("on_draw", j, n, rec, inj, clean)

    def _guard(self, what: str, fn: Callable, *args, **kw):
        """Run an optional stage; any exception is logged and swallowed."""
        try:
            return fn(*args, **kw)
        except Exception as exc:
            self.log(f"  {what} skipped: {exc!r}")
            return None

    # ------------------------------------------------------------------ setup
    @property
    def fwhm(self) -> float:
        return float(self.reducer.fwhm)

    @property
    def pxscale(self) -> float:
        return float(self.reducer.pxscale)

    @property
    def has_partitions(self) -> bool:
        return bool(self.space.partitions)

    @property
    def best_images(self) -> Dict[str, Any]:
        """Images of the current annulus' running search best: ``inj`` / ``clean``
        arrays, ``inj_images`` / ``clean_images`` (:class:`EvalImages`), ``record``,
        ``zone``, ``sources`` and, with ``fm_preview``, ``fm`` = ``{'fm_image',
        'curve', 'sources', 'clean'}`` (A §9.3).  Empty before the first evaluation."""
        return self._best_images

    @property
    def do_fm(self) -> bool:
        """KLIP-FM passes are possible (reducer support).  In the scan k-modes the FM pass
        runs at the k the record / winner actually used (never as a k-scan cube)."""
        return bool(getattr(self.reducer, "supports_fm", False))

    @property
    def do_param_verify(self) -> bool:
        pv = self.cfg.param_verify
        return self.has_partitions if pv is None else bool(pv)

    def _annulus(self, ia: int) -> Tuple[float, float]:
        """Nominal zone of annulus ``ia`` (px).  With ``opt_width`` the outer edge is the
        committed one when known, else the width-range midpoint default."""
        e = self.cfg.ann_edges
        if self.cfg.ann_extra:
            z = self.cfg.zones[ia]
            return float(z[0]), float(z[1])
        if self.cfg.opt_width:
            a_in = float(e[min(ia, len(e) - 1)]) if e else 0.0
            if ia + 1 < len(e):
                return a_in, float(e[ia + 1])
            w0, w1 = self.cfg.width_range
            return a_in, float(min(a_in + round(0.5 * (w0 + w1)), self.cfg.r_cap))
        if len(e) >= 2:
            return float(e[ia]), float(e[ia + 1])
        return 0.0, float(e[0]) if e else 70.0

    def _zone(self, ia: int, cfg: Optional[Config] = None) -> Tuple[float, float]:
        """Zone actually reduced for ``cfg`` (opt_width: ``outrad = min(inrad + width, r_cap)``)."""
        a_in, a_out = self._annulus(ia)
        if self.cfg.opt_width and cfg is not None and cfg.params.get("width") is not None:
            a_out = float(min(a_in + float(cfg.params["width"]), self.cfg.r_cap))
        return a_in, a_out

    def _pad_edges(self, a_in: float, a_out: float) -> Tuple[bool, bool]:
        """Whether a zone's inner and outer edges are padded (:attr:`RunConfig.edge_padding`).

        ``"between"`` pads only an edge another annulus shares.  The run's innermost edge is
        the first annulus' inner edge.  Its outermost edge is the last annulus' outer edge,
        or with ``opt_width`` an outer edge that leaves no room for another annulus (at
        ``r_cap``, or closer to it than the smallest width, where the run stops)."""
        if str(self.cfg.edge_padding).lower() == "all":
            return True, True
        e = [float(v) for v in (self.cfg.ann_edges or [])]
        if self.cfg.opt_width:
            lo = e[0] if e else 0.0
            w_lo = float(self.cfg.width_range[0]) if self.cfg.width_range else 0.0
            outer_end = a_out >= self.cfg.r_cap - 0.5 or self.cfg.r_cap - a_out < w_lo
        elif self.cfg.ann_extra:
            # the run's innermost and outermost edges, over every zone
            zs = self.cfg.zones
            lo, hi = min(z[0] for z in zs), max(z[1] for z in zs)
            outer_end = a_out >= hi - 1e-6
        else:
            lo, hi = (e[0], e[-1]) if len(e) >= 2 else (0.0, e[0] if e else 70.0)
            outer_end = a_out >= hi - 1e-6
        return a_in > lo + 1e-6, not outer_end

    def _tiles(self, zones: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """The stitch's tiles for these annuli' zones (:func:`klip_tpe.stitch.annulus_tiles`):
        the zones themselves unless annuli overlap (``RunConfig.ann_extra``)."""
        from .stitch import annulus_tiles
        if not self.cfg.ann_extra:
            return [tuple(z) for z in zones]
        return annulus_tiles(zones)

    def _image_tiles(self, tiles: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """The tiles the stitched images are made over (:func:`~klip_tpe.stitch.open_ends`): the
        scored tiles, with the innermost and outermost reaching the whole KLIP zones of their
        annuli, so every image product shows the full reduction (MWC 758 ALES session,
        2026-11-07).  The scored tiles still assign positions to annuli, and the scores, the
        contrast grid and the candidate search stay inside the scored annuli.
        ``legacy_stitch`` keeps the scored tiles, as the IDL stitch cropped to them."""
        from .stitch import open_ends
        return [tuple(t) for t in tiles] if self.cfg.legacy_stitch else open_ends(tiles)

    def _tile_pads(self, zones: Sequence[Tuple[float, float]], pad: float = 2.0,
                   annuli: Optional[Sequence[Tuple[float, float]]] = None) -> List[Tuple[float, float]]:
        """Return each stitch tile's pads, by how the run stitches an edge two annuli share.

        Under :attr:`RunConfig.stitch_blend` ``"own"`` no edge between two tiles is padded, so each
        pixel comes from the annulus whose tile holds it (:func:`klip_tpe.stitch.tile_masks`).  Under
        ``"mosaic"`` and ``"weighted"`` an edge between annuli takes ``pad`` on both sides and the stitch
        blends that band, by each annulus' response over its noise variance pixel by pixel
        (:meth:`_mosaic_seams`) or by one weight per annulus, except an edge between two annuli that
        overlap, unless :attr:`RunConfig.stitch_overlap_pads`, since it lies inside both zones.  The
        run's innermost and outermost edges take ``pad`` only where :meth:`_pad_edges` pads them.

        Parameters
        ----------
        zones : sequence of tuple of 2 floats
            The tiles, ``(rin, rout)`` in pixels, innermost first.
        pad : float, default 2.0
            Pad of a padded edge, in pixels.
        annuli : sequence of tuple of 2 floats or None, default None
            The annuli' zones the tiles were made from, which tell where two annuli overlap.

        Returns
        -------
        pads : list of tuple of 2 floats
            Each tile's ``(pad_in, pad_out)``, in pixels.

        Notes
        -----
        A blended band takes the last 2 px of one annulus' tile from its neighbor's padding, a radius the
        neighbor's configuration was never searched, calibrated or validated at, and the 1/sigma^2
        weights give the quieter annulus nearly all of it whatever it keeps of a source.  On the paper's
        beta Pic run the stitch kept a median 8 % of a source 1 px inside a seam.  Hence ``"own"`` for
        new runs from the audit of 2026-11-25, as the KLIP codes pyKLIP and VIP process each pixel in one
        zone.  ``"own"`` in turn lost the other side of that seam, where the aperture and the noise ring
        reach into the inner annulus' noisier image.  Of the rules compared on that run (2026-11-28) only
        ``"mosaic"`` left no separation without a contrast on either side of either seam, and it came
        within 1.28 times the best rule's contrast at every radius.
        """
        over = [False] * len(zones)
        if annuli is not None and len(annuli) == len(zones) and not getattr(self.cfg, "stitch_overlap_pads", True):
            for k in range(len(annuli) - 1):
                over[k] = float(annuli[k][1]) > float(annuli[k + 1][0]) + 1e-9
        own = str(getattr(self.cfg, "stitch_blend", "weighted")).lower() == "own"
        n = len(zones)
        out = []
        for k, (a_in, a_out) in enumerate(zones):
            pin, pout = self._pad_edges(float(a_in), float(a_out))
            pin = pin and not (k > 0 and (over[k - 1] or own))
            pout = pout and not (over[k] or (own and k < n - 1))
            out.append((pad if pin else 0.0, pad if pout else 0.0))
        return out

    def _band(self, ia: int, cfg: Optional[Config] = None) -> Tuple[float, float]:
        """Injection band (arcsec), inset by ``inject_inset_fwhm`` FWHM from each edge
        (opt_width: both bounds at the zone mid-radius, A §3.1)."""
        return self._band_for(ia, self._nsrc(ia), cfg)

    def _band_for(self, ia: int, n: int, cfg: Optional[Config] = None) -> Tuple[float, float]:
        """:meth:`_band` for an explicit source count, so the packing check can ask what a
        candidate ``n`` would place without calling back into :meth:`_nsrc`."""
        a_in, a_out = self._zone(ia, cfg)
        if self.cfg.inject_rho is not None:
            r = float(self.cfg.inject_rho)
            if not a_in * self.pxscale <= r <= a_out * self.pxscale:
                raise ValueError(f"RunConfig.inject_rho {r:.3f}\" lies outside annulus {ia + 1}, "
                                 f"{a_in * self.pxscale:.3f}-{a_out * self.pxscale:.3f}\"")
            return r, r
        if self.cfg.opt_width:
            rmid = 0.5 * (a_in + a_out)
            return rmid * self.pxscale, rmid * self.pxscale
        if self.cfg.pair_area_midpoint and int(n) == 2:
            # addendum 2 §2b: a pair sits at the annulus' area-weighted mid radius (half the
            # annulus area inside, half outside), 180 deg apart; the band collapses to that
            # radius BEFORE the placement routine, whose 1.5-FWHM IWA clamp still applies.
            r_area = float(np.sqrt(0.5 * (a_in ** 2 + a_out ** 2)))
            return r_area * self.pxscale, r_area * self.pxscale
        rlo = a_in + self.cfg.inject_inset_fwhm * self.fwhm
        rhi = a_out - self.cfg.inject_inset_fwhm * self.fwhm
        if rhi <= rlo:
            rlo = rhi = 0.5 * (a_in + a_out)
        return rlo * self.pxscale, rhi * self.pxscale

    def _known(self) -> List[Tuple[float, float]]:
        """Real companions the objective was told about [(rho_as, pa_deg), ...]; they are
        excluded from the noise rings of the contrast curve."""
        try:
            return [tuple(k) for k in getattr(self.objective.metric, "known", ()) or ()]
        except Exception:
            return []

    def _excl_fwhm(self) -> float:
        """The metric's keep-out around a source (FWHM), which the verify's noise rings use too."""
        return float(getattr(getattr(self.objective, "metric", None), "excl_fwhm", 1.5) or 1.5)

    def _nsrc_asked(self, ia: int) -> Optional[int]:
        """The count ``RunConfig.n_sources`` asks for in annulus ``ia``, or None for the rule."""
        ns = self.cfg.n_sources
        if isinstance(ns, (list, tuple, np.ndarray)):
            # per annulus, the last entry repeating (like n_iter / n_init)
            ns = ns[min(ia, len(ns) - 1)] if len(ns) else None
        # 0 or None hands the annulus back to the rule -- in a list, as documented, and as a
        # single value too.  A 0 used to be taken literally: the annulus asked for no sources,
        # the ring-survival loop below had nothing to try, and none were injected.
        return int(ns) if ns else None

    def _nsrc(self, ia: int) -> int:
        ns = self._nsrc_asked(ia)
        if ia in self._nsrc_cache:
            return self._nsrc_cache[ia]
        a_in, a_out = self._zone(ia, None)
        asked = int(ns) if ns is not None else n_sources_rule(ia, a_out * self.pxscale, None)
        n = asked
        for cand in range(asked, 0, -1):
            if self._ring_survives(ia, cand):
                n = cand
                break
        mr = self._min_ring()
        rule = getattr(self.objective, "sidelobes", None)
        # The count used can still starve a ring: one source close to the star, whose ring
        # holds only a handful of apertures, is never capped.  Asked at the sources themselves
        # and over more azimuths than the cap asks: where a source falls on the pixel grid
        # moves its count by one.  Asked before the count is logged, because the count line
        # may claim only the rings this probe saw keep ``min_ring``.
        got = self._ring_clean(ia, n, ndraw=12, at_sources=True)
        starved = got is not None and got[0] < mr
        if n < asked and self._nsrc_warned.get(ia) != n:
            self._nsrc_warned[ia] = n
            if rule is not None:
                self.log(f"  annulus {ia+1}: {asked} sources requested, {n} used -- more would leave some source "
                         f"fewer than {mr} noise apertures outside the sources' ADI sidelobes (+/- "
                         f"{rule.half_width(a_out, self.fwhm):.0f} deg at the outer edge), or put one in "
                         f"another's sidelobe")
            else:
                self.log(f"  annulus {ia+1}: {asked} sources requested, {n} used -- more would leave "
                         f"some separation's Mawet ring fewer than {mr} clean apertures, and it would "
                         f"fall back to the radial band there")
        elif n == asked and self._nsrc_warned.get(ia) != n:
            # the count an annulus keeps is said too, so a log without the line above is not
            # read as the cap having been skipped.  It claims the rings keep ``min_ring`` only
            # when the probe at the sources saw every one do it: the cap never asks a single
            # source (``_ring_survives`` passes n <= 1), and its blank probe can differ from the
            # sources' own rings close to the star.  A starved ring gets the line below instead,
            # and a ring that could not be measured gets no claim.
            self._nsrc_warned[ia] = n
            src = "as asked" if ns is not None else "as the count for its separation gives"
            head = f"  annulus {ia+1}: {n} source{'s' * (n != 1)} a draw, {src}"
            if got is None or starved:
                self.log(head)
            elif rule is not None:
                self.log(f"{head}, and each keeps at least {mr} noise apertures outside the sources' ADI "
                         f"sidelobes (+/- {rule.half_width(a_out, self.fwhm):.0f} deg at the outer edge)")
            else:
                self.log(f"{head}, and each separation's Mawet ring keeps at least {mr} clean apertures")
        if starved:
            few, rho, most = got
            who = "one source" if n == 1 else f"with {n} sources, the one"
            keeps = f"{few}" if most == few else f"{few} to {most}"
            if rule is not None:
                inst = ("the clean reduction's ring" if rule.mode == "clean"
                        else f"the {mr} or more apertures farthest from it")
                self.log(f"  annulus {ia+1}: {who} at {rho:.3f}\" keeps {keeps} noise aperture"
                         f"{'s' * (most != 1)} outside its ADI sidelobes, fewer than {mr}"
                         + (f", so its noise comes from {inst}" if most < mr else
                            f" at some azimuths, and there its noise comes from {inst}"))
            else:
                self.log(f"  annulus {ia+1}: {who} at {rho:.3f}\" keeps {keeps} clean aperture"
                         f"{'s' * (most != 1)} in its Mawet ring, fewer than {mr}"
                         + (", so its S/N comes from the radial band instead" if most < mr else
                            f" at some azimuths, and there its S/N comes from the radial band instead"))
        self._nsrc_cache[ia] = n
        return n

    def _card_counts(self) -> Optional[Dict[str, Any]]:
        """Return the cards' and the CPU workers' running counts.

        Returns
        -------
        counts : dict or None
            ``marked``, ``jobs`` (reduced), ``refused`` (by reason), ``memory`` (out of memory), ``busy_s``,
            ``workers`` and ``share``, the cards together, ``cards`` (each card's ``jobs``, ``busy_s``,
            ``workers``, ``up``, ``marked``, ``refused`` and ``memory``, the last two counted, the
            estimated cost of its jobs, ``cost``, ``cost_busy_s``, ``cost_jobs``, ``marked_cost`` and
            ``lost_cost``, and where the pool counts them ``idle_dry_s``, its workers' seconds idle with no job
            of its own, and ``queued_job_s``, its jobs' seconds waiting for a worker), ``cpu`` (the CPU workers'
            ``jobs``, ``busy_s``, ``workers``, ``cost``, ``cost_busy_s``, ``cost_jobs`` and ``idle_dry_s``, where
            the pool counts it), ``eligible`` (the jobs a card could have taken) and ``t``, when they were read,
            None without card workers (:meth:`klip_tpe.parallel.ProcessPool.card_summary`).
        """
        cs = getattr(self.reducer, "card_summary", lambda: None)()
        if not cs:
            return None
        def cost(c):                                # the estimated cost of the jobs that had one
            return {"cost": float(c.get("cost") or 0.0), "cost_busy_s": float(c.get("cost_busy_s") or 0.0),
                    "cost_jobs": int(c.get("cost_jobs") or 0)}

        cards = [{"jobs": int(c.get("jobs") or 0), "busy_s": float(c.get("busy_s") or 0.0),
                  "workers": max(int(c.get("workers") or 1), 1), "up": bool(c.get("up", True)),
                  "marked": int(c.get("marked") or 0), "refused": int(sum((c.get("refused") or {}).values())),
                  "memory": int(c.get("memory") or 0), "marked_cost": float(c.get("marked_cost") or 0.0),
                  "lost_cost": float(c.get("lost_cost") or 0.0), **cost(c),
                  **{k: float(c[k]) for k in ("idle_dry_s", "queued_job_s") if c.get(k) is not None}}
                 for c in (cs.get("cards") or [])]
        cpu = cs.get("cpu") or {}
        return {"marked": int(cs.get("marked") or 0), "jobs": int(cs.get("jobs") or 0),
                "refused": dict(cs.get("refused") or {}), "memory": int(cs.get("memory") or 0),
                "busy_s": float(cs.get("busy_s") or 0.0), "workers": max(int(cs.get("workers") or 1), 1),
                "share": cs.get("share"), "cards": cards,
                "cpu": {"jobs": int(cpu.get("jobs") or 0), "busy_s": float(cpu.get("busy_s") or 0.0),
                        "workers": max(int(cpu.get("workers") or 1), 1), **cost(cpu),
                        **({"idle_dry_s": float(cpu["idle_dry_s"])} if cpu.get("idle_dry_s") is not None else {})},
                "eligible": int(cs.get("eligible") or 0), "t": float(cs.get("t") or time.time())}

    def _cpu_counts(self) -> Optional[Dict[str, Any]]:
        """Return the CPU workers' counts so far, for an annulus' numbers.

        Returns
        -------
        counts : dict or None
            ``jobs``, ``busy_s`` (from sending a job to taking its result), ``work_s`` (reducing, as the
            workers time it), ``idle_dry_s`` and ``idle_queued_s`` (worker-seconds idle with no job waiting,
            and with jobs waiting), ``workers`` and ``t``, None without worker processes
            (:meth:`klip_tpe.parallel.ProcessPool.cpu_summary`).
        """
        f = getattr(self.reducer, "cpu_summary", None)
        cs = f() if callable(f) else None
        if not cs:
            return None
        return {k: (int(cs.get(k) or 0) if k in ("jobs", "workers") else float(cs.get(k) or 0.0))
                for k in ("jobs", "busy_s", "work_s", "idle_dry_s", "idle_queued_s", "workers")} | {"t": time.time()}

    def _cpu_note(self, ia: int) -> None:
        """Log how the CPU workers spent an annulus' search, and keep the numbers.

        The line splits the workers' time into reducing, moving a job in and its result out (from the job's
        sending to the taking of its result, less the reduction the worker timed), idle with no job waiting
        and idle with jobs waiting.  A worker takes the next waiting job as soon as its result is taken, so
        idle time with no job waiting is the queue running dry, and the transfers count as busy (NEAR2 note,
        2026-11-17).  The numbers go into :attr:`_cpu_annuli` and the annulus' ``annulus_done.json``.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.
        """
        now, mark = self._cpu_counts(), getattr(self, "_cpu_mark", None)
        self._cpu_mark = None
        if now is None or not isinstance(mark, dict):
            return
        jobs = now["jobs"] - mark["jobs"]
        span = max(now["t"] - mark["t"], 1e-9)
        cap = span * max(now["workers"], 1)
        d = {k: (now[k] - mark[k]) / cap for k in ("busy_s", "work_s", "idle_dry_s", "idle_queued_s")}
        if jobs <= 0:
            return
        move = max(d["busy_s"] - d["work_s"], 0.0) if d["work_s"] > 0 else None
        self.log(f"  annulus {ia+1}: the {now['workers']} CPU workers were busy {100 * d['busy_s']:.0f} % of the "
                 f"search's {_dur(span)}"
                 + (f", {100 * d['work_s']:.0f} % reducing and {100 * move:.0f} % moving jobs and results"
                    if move is not None else "")
                 + f", idle {100 * d['idle_dry_s']:.0f} % with no job waiting and {100 * d['idle_queued_s']:.0f} % "
                 f"with jobs waiting, over {jobs} jobs")
        self.__dict__.setdefault("_cpu_annuli", {})[ia] = {"annulus": ia + 1, "jobs": jobs, "search_s": round(span, 1),
                                "workers": now["workers"], "busy_fraction": round(d["busy_s"], 4),
                                "work_fraction": round(d["work_s"], 4) if move is not None else None,
                                "move_fraction": round(move, 4) if move is not None else None,
                                "idle_dry_fraction": round(d["idle_dry_s"], 4),
                                "idle_queued_fraction": round(d["idle_queued_s"], 4)}

    def _card_note(self, ia: int) -> None:
        """Log the cards' numbers for an annulus' search, and keep them.

        The lines give how many of the search's jobs were marked for the cards, how many the cards reduced,
        how many their reducer turned away, by reason, and how busy each card's workers were, all since the
        search started (:attr:`_card_mark`), with the automatic share where it ended.  The numbers go into
        :attr:`_card_annuli`, from which the annulus' ``annulus_done.json`` and the run's summary take them,
        and the mark is cleared.  An annulus without a search has no mark and gets no line.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.
        """
        now = self._card_counts()
        mark = getattr(self, "_card_mark", None)
        if now is None or not isinstance(mark, dict):
            return
        marked, done, oom = now["marked"] - mark["marked"], now["jobs"] - mark["jobs"], now["memory"] - mark["memory"]
        r0 = mark["refused"]
        refused = {k: v - r0.get(k, 0) for k, v in now["refused"].items() if v - r0.get(k, 0) > 0}
        nref = sum(refused.values())
        why = ", ".join(f"{k} {v}" for k, v in sorted(refused.items(), key=lambda kv: -kv[1]))
        back = marked - nref - done
        span = max(now["t"] - mark["t"], 1e-9)
        busy = (now["busy_s"] - mark["busy_s"]) / (span * now["workers"])
        resumed = bool(mark.get("resumed"))
        c0 = mark.get("cards") or []
        each = [(c["busy_s"] - (c0[k]["busy_s"] if k < len(c0) else 0.0)) / (span * c["workers"])
                for k, c in enumerate(now.get("cards") or [])]
        shares = self._card_shares_now()
        self.log(f"  annulus {ia+1}: the card reduced {done} of the {marked} jobs marked for it"
                 + (f", and turned away {nref} ({why})" if nref else "")
                 + (f"; {back} went back to the CPU workers" if back > 0 else "")
                 + (f" ({oom} needed more than a worker's share of its memory)" if back > 0 and oom > 0 else ""))
        if len(each) > 1:
            who = " and ".join(f"card {k}'s {c['workers']} worker{'s' * (c['workers'] != 1)}"
                               + (" were busy " if k == 0 else " ") + f"{100 * b:.0f} %"
                               for k, (c, b) in enumerate(zip(now["cards"], each)))
            line = f"  annulus {ia+1}: {who} of the search's {_dur(span)}"
        else:
            line = (f"  annulus {ia+1}: the card's {now['workers']} worker{'s' * (now['workers'] != 1)} were busy "
                    f"{100 * busy:.0f} % of the search's {_dur(span)}")
        self.log(line + (" since the resume" if resumed else "")
                 + (f", at a share of {_shares_text(shares)} at its end" if shares is not None else ""))
        rec = {"annulus": ia + 1, "marked": marked, "jobs": done, "refused": nref, "memory": oom,
               "busy_fraction": round(busy, 4), "search_s": round(span, 1), "workers": now["workers"],
               "share": now["share"], "since_resume": resumed}
        if len(each) > 1:
            rec["cards_busy_fraction"] = [round(b, 4) for b in each]
        if shares is not None:
            rec["shares_end"] = list(shares)
        lt = (getattr(self, "_lane_tally", None) or {}).pop(ia, None)
        if lt:                                    # the cards on lanes of their own (--gpu-place side)
            n_cards = len(now.get("cards") or []) or 1
            got = [int(lt["trials"].get(k, 0)) for k in range(n_cards)]
            rec["lanes"] = {"cpu": int(lt["trials"].get(-1, 0)), "cards": got, "dropped": int(lt["dropped"])}
            who = (f"the card's {got[0]}" if n_cards == 1 else
                   " and ".join(f"card {k}'s {v}" for k, v in enumerate(got)))
            self.log(f"  annulus {ia+1}: the CPU workers' lane scored {rec['lanes']['cpu']} trials and {who}"
                     + (f", and {lt['dropped']} still on a card at the end were dropped" if lt["dropped"] else "")
                     + (" since the resume" if resumed else ""))
        self._card_annuli[ia] = rec
        self._card_mark = None

    def _main_note(self, ia: int) -> None:
        """Log how busy the main process was during an annulus' search, and keep the numbers.

        Once the workers keep up, the main process sets a pipelined search's pace, since every trial waits
        for it to be scored, recorded and followed by the next proposal.  The first line gives the share of
        the search's time the main thread was not waiting for a trial's reductions, and how long a trial
        waited for it on average once its reductions were back and scored.  The second gives the main
        thread's time per trial and its steps, scoring what the workers left, recording the trial,
        proposing and sending out the next one, and the trial's files, checkpoint, display and log line, with
        the time the reduction threads spent scoring its draws beside the main thread (:meth:`_scored_calls`).
        The third splits the main thread's last step, a new best's images and KLIP-FM preview
        (:meth:`_set_best_images`) apart from the trial's files since 2026-12-02 (a user's note of that date), and
        counts the running stitches made and those left as they were with the best unchanged
        (:meth:`_running_stitch_due`).  A fourth splits the proposing: the model's proposals, and the main thread's
        own time computing, ``time.thread_time``, which falls short of the step's when the reduction threads that
        score the draws hold the interpreter or every core is busy.  A user's note of 2026-12-12 found 0.21 to
        0.30 s a trial proposing where the trials were cheap, while a TPE proposal from 10,000 trials of a
        20-dimension space takes about 0.03 s.  A fifth gives the cores the main process computed on, all its
        threads together (``time.process_time``), with the reduction threads' own time computing while they
        scored the draws, and under ``RunConfig.score_threads`` their wait for a scoring slot
        (:meth:`_score_slots`).  The interpreter runs one thread's Python at a time, so a process near one core
        whose threads wait is likely held by it.
        The numbers go into :attr:`_main_annuli`, from which the annulus' ``annulus_done.json`` and the run's
        summary take them (NEAR2 note, 2026-11-16).  A search without trials in flight gets no line.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.

        Returns
        -------
        _main_annuli : dict
            The annulus' numbers, under its index.
        _main_acc : None
            The annulus' counts, done with.
        """
        acc, self._main_acc = self._main_acc, None
        if not isinstance(acc, dict) or not acc.get("n"):
            return
        n = int(acc["n"])
        span = max(time.time() - float(acc["t0"]), 1e-9)
        busy = 1.0 - min(float(acc["wait"]) / span, 1.0)
        steps = {k: float(acc[k]) / n for k in ("score", "record", "propose", "rest")}
        per = sum(steps.values())
        since = " since the resume" if acc.get("resumed") else ""
        self.log(f"  annulus {ia+1}: the main process was busy {100 * busy:.0f} % of the search's {_dur(span)}{since}, "
                 f"and a trial waited {float(acc['trial_wait']) / n:.2f} s for it on average once it was reduced "
                 f"and scored")
        threads = float(acc.get("thread_score", 0.0)) / n
        self.log(f"  annulus {ia+1}: the main process took {per:.3f} s a trial, {steps['score']:.3f} s scoring, "
                 f"{steps['record']:.3f} s recording, {steps['propose']:.3f} s proposing and {steps['rest']:.3f} s "
                 f"on the files, the checkpoint, the display and the log"
                 + (f", and its reduction threads {threads:.3f} s scoring the trial's draws" if threads else ""))
        rest = {k: float(acc.get("rest_" + k, 0.0)) / n for k in ("checkpoint", "display", "stitch", "best", "files")}
        c0, c1 = acc.get("ckpt0") or {}, getattr(self, "_ckpt_stats", None) or {}
        writes = int(c1.get("writes", 0)) - int(c0.get("writes", 0))
        w_s = float(c1.get("write_s", 0.0)) - float(c0.get("write_s", 0.0))
        ck = {"writes": writes, "write_s": round(w_s / writes, 4) if writes else None,
              "mb": round(float(c1.get("mb", 0.0)), 2)}
        made, kept = int(acc.get("stitch_made", 0)), int(acc.get("stitch_kept", 0))
        self.log(f"  annulus {ia+1}: of that, {rest['checkpoint']:.3f} s went to the checkpoint ({writes} write"
                 f"{'s' * (writes != 1)}" + (f" of {ck['write_s']:.2f} s each, the last {ck['mb']:.1f} MB" if writes else "")
                 + f"), {rest['display']:.3f} s to the display, {rest['stitch']:.3f} s to the running stitch, "
                 f"{rest['best']:.3f} s to a new best's images and KLIP-FM preview and {rest['files']:.3f} s to the "
                 f"trial's files and log line"
                 + (f", the running stitch made {made} time{'s' * (made != 1)} and left as it was {kept} time"
                    f"{'s' * (kept != 1)}, the best unchanged" if made or kept else ""))
        model, cpu = float(acc.get("propose_model", 0.0)) / n, float(acc.get("propose_cpu", 0.0)) / n
        if steps["propose"] > 0:
            self.log(f"  annulus {ia+1}: of its {steps['propose']:.3f} s proposing a trial, {model:.3f} s went to the "
                     f"model's proposals, and the main thread ran {cpu:.3f} s of it, waiting the rest for the "
                     f"interpreter its reduction threads held or for a core")
        t_cpu, t_wait = float(acc.get("thread_score_cpu", 0.0)) / n, float(acc.get("thread_score_wait", 0.0)) / n
        cap = int(getattr(self.cfg, "score_threads", 0) or 0)
        cores = max(time.process_time() - float(acc.get("cpu0", time.process_time())), 0.0) / span
        self.log(f"  annulus {ia+1}: over the search{since} the main process computed on {cores:.2f} cores on average"
                 + (f", and its reduction threads computed {t_cpu:.3f} s of their {threads:.3f} s a trial scoring the "
                    f"draws" + (f", after waiting {t_wait:.3f} s a trial for one of the {cap} scoring slots" if cap
                                else ", with no cap on how many score at once") if threads else ""))
        self._main_annuli[ia] = {"annulus": ia + 1, "trials": n, "search_s": round(span, 1),
                                 "busy_fraction": round(busy, 4),
                                 "trial_wait_s": round(float(acc["trial_wait"]) / n, 4),
                                 "step_s": {k: round(v, 5) for k, v in steps.items()},
                                 "thread_score_s": round(threads, 5),
                                 "rest_s": {k: round(v, 5) for k, v in rest.items()}, "checkpoint": ck,
                                 "stitch": {"made": made, "kept": kept},
                                 "propose_s": {"model": round(model, 5), "cpu": round(cpu, 5)},
                                 "thread_score_cpu_s": round(t_cpu, 5), "thread_score_wait_s": round(t_wait, 5),
                                 "score_threads": cap, "process_cores": round(cores, 3),
                                 "since_resume": bool(acc.get("resumed"))}

    def _main_per_annulus(self, results: Sequence[AnnulusResult]) -> List[Dict[str, Any]]:
        """Return each finished annulus' main-process numbers, for the run's summary.

        Parameters
        ----------
        results : sequence of AnnulusResult
            The finished annuli.

        Returns
        -------
        numbers : list of dict
            Each annulus' numbers (:meth:`_main_note`), from this process or, for an annulus finished before
            a resume, from its ``annulus_done.json``, an annulus without them left out.
        """
        out = []
        for r in results:
            rec = self._main_annuli.get(int(r.annulus))
            if rec is None:
                try:
                    with open(os.path.join(self._ann_dir(int(r.annulus)), "annulus_done.json")) as f:
                        rec = json.load(f).get("main")
                except (OSError, ValueError, AttributeError):
                    rec = None
            if rec:
                out.append(dict(rec))
        return out

    def _mark_card(self, resumed: bool = False) -> None:
        """Take the cards' counts as an annulus' search starts, into :attr:`_card_mark` and :attr:`_card_win`.

        The automatic share's next re-balance (:meth:`_card_adapt`) then measures from here.  The CPU workers'
        rate at full load in jobs starts over, since an annulus' jobs differ in size from the last one's, and
        a rate in cost goes on (:meth:`_card_adapt_whole`).

        Parameters
        ----------
        resumed : bool, default False
            Whether the search goes on from a checkpoint, when its numbers cover the time since.

        Returns
        -------
        _card_mark, _card_win : dict or None
            The cards' counts now (:meth:`_card_counts`).
        _card_cpu_full : tuple of (str, float) or None
            None when its units were jobs.
        """
        # in jobs the rate is the last annulus' job size, while the cost estimate scales with the job
        # (a user's answer of 2026-12-01 to the GitHub agent's question)
        kept = getattr(self, "_card_cpu_full", None)
        if kept is not None and kept[0] != "cost":
            self._card_cpu_full = None
        self._card_mark = self._card_counts()
        if self._card_mark is not None:
            self._card_mark["resumed"] = bool(resumed)
        self._card_win = self._card_mark
        self._card_since = 0
        self._card_trials = []
        self._batch_win, self._batch_since = None, 0
        self._main_acc = {"t0": time.time(), "cpu0": time.process_time(), "resumed": bool(resumed), "n": 0,
                          "wait": 0.0, "trial_wait": 0.0, "score": 0.0, "record": 0.0, "propose": 0.0, "rest": 0.0,
                          "ckpt0": dict(getattr(self, "_ckpt_stats", None) or {})}
        cpu = getattr(self, "_cpu_counts", None)          # a stand-in runner may lack it
        self._cpu_mark = cpu() if callable(cpu) else None

    def _card_adaptive(self) -> int:
        """Return the trials between two re-balances of the automatic share, 0 when the share stays as set.

        Returns
        -------
        every : int
            The reducer's ``card_adapt_every``, 0 without a partitioned reducer or a card share, and under
            ``--gpu-place side``, which has no share (:meth:`_search_lanes`).
        """
        if not isinstance(self.reducer, PartitionedReducer) or self._card_place() == "side":
            return 0
        n = int(getattr(self.reducer, "card_adapt_every", 0) or 0)
        f = getattr(self.reducer, "card_shares_start", None)
        return n if n > 0 and callable(f) and max(f() or [0.0]) > 0 else 0

    def _card_shares_now(self) -> Optional[List[float]]:
        """Return each card's share for the trials dispatched now, under the automatic share.

        It starts at the reducer's ``card_share`` (:meth:`~klip_tpe.reducer.PartitionedReducer.card_shares_start`)
        and changes at the re-balances (:meth:`_card_adapt`).  A resume goes on from the share the run left, the
        automatic share or the share as set it has been at (:meth:`_card_shares_resumed`), unless the number of
        cards or the placement changed (:meth:`_card_place`), when it starts again.  The log says which.

        Returns
        -------
        shares : list of float or None
            One share a card, in percent, None when the share stays as set, which the pool then holds.
        _card_shares, _card_shares_auto : list of float and bool
            The automatic share, set at the first call under it, and True.
        _card_place_ckpt : str
            The placement now, set at the first call, so a change from the checkpoint's is seen once.
        """
        if not self._card_adaptive():
            return None
        start = list(self.reducer.card_shares_start())
        if not getattr(self, "_card_said", False):
            shares, origin, note = self._card_shares_resumed(start)
            self._card_said = True
            if note:
                self.log(note)
            what = "of the trials, each wholly on a card or the CPU workers" if self._card_place() == "whole" \
                else "of each trial's injected draws"
            if shares is None:
                at = f"starting at {_shares_text(start)}"
            elif origin == "auto":
                at = f"at {_shares_text(shares)}, the automatic share where the run left it"
            else:
                at = (f"at {_shares_text(shares)}, from the share as set the run has been at"
                      + (" (card.json)" if origin == "card.json" else ""))
            self.log(f"  card: share auto {what}, {at}, re-balanced every {self._card_adaptive()} trials")
            self._card_shares, self._card_shares_auto = shares, True
            self._card_place_ckpt = self._card_place()     # the change is seen once
        if self._card_shares is None:
            self._card_shares = start
        return list(self._card_shares)

    def _card_shares_resumed(self, start: List[float]) -> Tuple[Optional[List[float]], str, Optional[str]]:
        """Return the share the automatic share goes on from in this process, where it comes from, and why not.

        It is the checkpoint's share (:attr:`_card_shares`), the automatic share where the run left it or, from
        2026-12-06, the share as set it has been at (:meth:`_card_shares_saved`), which goes on within the
        automatic share's bounds (:func:`_shares_within`).  A resume whose command line turns the automatic share
        on in a run at a share as set goes on from that share, as ``card.json`` gives it (the reducer's
        ``card_shares_fixed_before``).  A checkpoint saved before then kept the automatic share of the run's last
        re-balance through the share as set, and ``auto`` went back to 64.1 % on a NOMIC run kept at 20 % (a
        user's note of 2026-12-05).

        Parameters
        ----------
        start : list of float
            Each card's share as set (:meth:`~klip_tpe.reducer.PartitionedReducer.card_shares_start`).

        Returns
        -------
        shares : list of float or None
            One share a card, None to start at ``start``, for a new run, another number of cards or another
            placement.
        origin : {"auto", "fixed", "card.json", ""}
            The automatic share the run left, the share as set the checkpoint holds, the one ``card.json`` gives,
            or none.
        note : str or None
            Why the run's share starts again, for the log, None when it does not.
        """
        if getattr(self, "_card_said", False):
            return (None if self._card_shares is None else [float(v) for v in self._card_shares]), "auto", None
        shares, origin = self._card_shares, ("auto" if self._card_shares_auto else "fixed")
        before = getattr(self.reducer, "card_shares_fixed_before", None)
        if before and getattr(self, "_resumed", False):
            shares, origin = [float(v) for v in before], "card.json"
        if shares is None:
            return None, "", None
        kind = "automatic share" if origin == "auto" else "share as set"
        if len(shares) != len(start):
            return None, "", (f"  card: the run's {kind} was for {len(shares)} card(s) and this process has "
                              f"{len(start)}, so it starts again at {_shares_text(start)}")
        if self._card_place_moved():
            was = self._card_place_saved if self._card_place_saved in ("whole", "split", "side") else "split"
            place = self._card_place()
            if was == "side":
                return None, "", (f"  card: the run's cards had lanes of their own (--gpu-place side), and now "
                                  f"the share is of {_PLACE_WHAT[place]} (--gpu-place {place}), so it starts at "
                                  f"{_shares_text(start)}")
            return None, "", (f"  card: the run's {kind} was of {_PLACE_WHAT[was]}, and now it is of "
                              f"{_PLACE_WHAT[place]} (--gpu-place {place}), so it starts again at "
                              f"{_shares_text(start)}")
        if origin != "auto":
            shares = _shares_within(shares)
        return [float(v) for v in shares], origin, None

    def _card_shares_saved(self) -> Tuple[Optional[List[float]], bool]:
        """Return the cards' share the checkpoint keeps, and whether it is the automatic share.

        Under the automatic share it is the share where the re-balances left it, and before this process' first
        trial the share the run goes on from (:meth:`_card_shares_kept`), a share as set within the automatic
        share's bounds.  Under a share as set it is that share, from 2026-12-06, so a resume that turns the
        automatic share on goes on from the share the run has been at (:meth:`_card_shares_resumed`).  The
        checkpoint kept the automatic share of the run's last re-balance through a share as set before then (a
        user's note of 2026-12-05).

        Returns
        -------
        shares : list of float or None
            One share a card, None without a card and under ``--gpu-place side``, which has no share.
        auto : bool
            Whether it is the automatic share.
        """
        if self._card_adaptive():
            if not getattr(self, "_card_said", False):
                # a checkpoint taken before the first trial goes out keeps the share the trials will go out at
                return self._card_shares_kept(), True
            return (None if self._card_shares is None else [float(v) for v in self._card_shares]), True
        if self._card_place() == "side":
            return None, False
        f = getattr(self.reducer, "card_shares_start", None) if isinstance(self.reducer, PartitionedReducer) else None
        try:
            fixed = [float(v) for v in f()] if callable(f) else []
        except ValueError:
            fixed = []
        return (fixed if fixed and max(fixed) > 0 else None), False

    def _card_place(self) -> str:
        """Return where the search's trials go with cards, ``"side"``, ``"whole"`` or ``"split"``.

        It is the reducer's ``card_place`` when that names one, as the command line's ``--gpu-place`` and
        ``card.json`` do.  Otherwise it is the run's own, ``"side"`` for a new run (``"whole"`` from 2026-11-29
        to 2026-12-06) and on a resume the checkpoint's, ``"split"`` for a run saved before 2026-11-29, which
        records none.  A reproduction takes the reproduced run's (:meth:`reproduce`).

        Returns
        -------
        place : {"side", "whole", "split"}
            The placement (:data:`klip_tpe.parallel.CARD_PLACES`).
        """
        from .parallel import CARD_PLACES
        asked = getattr(self.reducer, "card_place", None)
        if asked in CARD_PLACES:
            return str(asked)
        if getattr(self, "_repro", None) is not None:
            return str(self._repro_place) if self._repro_place in CARD_PLACES else "split"
        if getattr(self, "_resumed", False):
            was = getattr(self, "_card_place_ckpt", None)
            return str(was) if was in CARD_PLACES else "split"
        return "side"

    def _card_place_moved(self) -> bool:
        """Return whether this resume sends the trials elsewhere than the checkpoint did.

        The trials the checkpoint had in flight went out with shares of another kind then, of the trials, of
        their injected draws or none, on the lanes.

        Returns
        -------
        moved : bool
            True on a resume whose placement (:meth:`_card_place`) is not the checkpoint's, which a run
            saved before 2026-11-29 records as none, its trials split.
        """
        if not getattr(self, "_resumed", False):
            return False
        from .parallel import CARD_PLACES
        was = getattr(self, "_card_place_saved", None)
        return (str(was) if was in CARD_PLACES else "split") != self._card_place()

    def _card_place_sync(self) -> None:
        """Give the reducer the run's placement and its automatic share, for the pool's line on each card.

        A resumed run's trials go out at the automatic share where it left it (:meth:`_card_shares_kept`),
        and the pool's lines said the share as set, 50 % of the trials on a NOMIC run left at 34.2 % (a
        user's note of 2026-11-30).

        Returns
        -------
        card_place_run : str
            Set on the reducer, the run's placement (:meth:`_card_place`).
        card_shares_run : list of float or None
            Set on the reducer, the share the run's automatic share goes on from, None for the share as set.
        """
        if isinstance(self.reducer, PartitionedReducer):
            self.reducer.card_place_run = self._card_place()
            self.reducer.card_shares_run = self._card_shares_kept()

    def _card_shares_kept(self) -> Optional[List[float]]:
        """Return the share a resumed run's automatic share goes on from, which its trials go out with from the start.

        It is the automatic share the run left, or the share as set it has been at (:meth:`_card_shares_resumed`).

        Returns
        -------
        shares : list of float or None
            One share a card, None without the automatic share, for a new run, or when the share starts
            again, for another number of cards or another placement (:meth:`_card_shares_now`).
        """
        if not self._card_adaptive():
            return None
        try:
            start = self.reducer.card_shares_start()
        except ValueError:
            return None
        return self._card_shares_resumed(list(start))[0]

    def _despike_sync(self, run_dir: Optional[str] = None) -> None:
        """Give the objective's metric the despike rule a run was made with, as its ``run_setup.json`` says.

        The instruments' builders spare a core (``declip_isolated``, :func:`klip_tpe.metrics.declip`) by
        default since 2026-11-29.  A run's record says ``declip_isolated`` only when it is on, so a run whose
        record lacks it despikes as the IDL predecessor does, whether made before then or with the rule
        off.  A resumed or reproduced run keeps its own rule whatever its objective was built with, since one
        search would otherwise mix two.

        Parameters
        ----------
        run_dir : str or None, default None
            The run whose record to follow, None for this runner's own.
        """
        try:
            with open(os.path.join(run_dir or self.run_dir, "run_setup.json")) as f:
                rec = (json.load(f).get("objective") or {}).get("metric")
        except (OSError, ValueError, AttributeError):
            return
        m = getattr(self.objective, "metric", None)
        if not isinstance(rec, dict) or m is None or not hasattr(m, "declip_isolated"):
            return
        want = bool(rec.get("declip_isolated", False))
        if bool(m.declip_isolated) != want:
            m.declip_isolated = want
            self.log(f"  the despike {'spares a core (declip_isolated)' if want else 'follows the IDL predecessor'}, "
                     f"as the run's run_setup.json records, whatever the objective was built with")

    def _card_trial_where(self, tag: str, shares: Optional[Sequence[float]]) -> Optional[int]:
        """Return where a whole trial goes, a card or the CPU workers, None when the trials are split.

        Parameters
        ----------
        tag : str
            The trial's tag.
        shares : sequence of float or None
            Each card's share of the trials, None for the reducer's as set.

        Returns
        -------
        where : int or None
            The card, counted from 0, -1 for the CPU workers, None under ``"split"`` or without a card.
            A reproduction sends each trial where its record says it went
            (:meth:`klip_tpe.reproduce.RecordedRun.placement_for_tag`), whatever the run's last placement.
            Under ``"side"`` a trial that no lane sends goes to the CPU workers, which with a card on the side is
            only an annulus' seed or a reseed.  The calibration, the validation and the stages after it do not
            come here.  Under ``"side"`` their jobs go to a card while it has a worker free, with backup copies on
            the CPU workers (:meth:`_card_free_on`), and under ``"whole"`` and ``"split"`` to the CPU workers.
        """
        if not isinstance(self.reducer, PartitionedReducer):
            return None
        got = getattr(getattr(self, "_repro", None), "placement_for_tag", lambda t: None)(tag)
        if got is not None:
            return None if got[0] == "split" else int(got[1])
        place = self._card_place()
        if place not in ("whole", "side"):
            return None
        try:
            sh = list(shares) if shares is not None else list(self.reducer.card_shares_start())
        except ValueError:
            return None
        if not sh or max(sh) <= 0:
            return None
        if place == "side":
            return -1
        from .parallel import card_trial_pick
        k = card_trial_pick(tag, sh)
        return -1 if k is None else int(k)

    def _card_adapt(self, ia: int, rec: Optional[EvalRecord] = None) -> None:
        """Count a search trial in, and every ``card_adapt_every`` trials re-balance the automatic share.

        The cards' and the CPU workers' rates at full load since the last re-balance set the new shares, of
        work in the jobs' estimated cost under whole trials and of jobs under split.  Under whole trials
        (:meth:`_card_place`) each card takes the share of the trials at which it and the CPU workers keep
        pace (:meth:`_card_adapt_whole`).  Otherwise each takes the share of the injected draws at which they
        would finish the trials' jobs together (:func:`klip_tpe.parallel.card_balance`).  Each change is
        logged and appended to ``card_shares.jsonl`` in the run directory.  A stretch that measured too few
        trials or jobs runs on until it has them.  The trials dispatched from then on carry the new shares,
        and the checkpoint keeps them.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.
        rec : EvalRecord or None, default None
            The trial's record, whose card (``meta['trial_card']``) and time (``reduce_s``) whole trials
            count.

        Returns
        -------
        _card_shares : list of float
            The new shares, when a re-balance changed them.
        _card_win, _card_since, _card_trials : dict, int, list
            The counts the stretch is measured from, and the trials counted since with each whole trial's
            card and time, started again at each re-balance.
        card_shares.jsonl : file
            A line appended in the run directory for each change, with the stretch's counts, its span
            (``span_s``) and each side's busy fraction (``busy``).
        """
        every = self._card_adaptive()
        if not every or getattr(self, "_repro", None) is not None:      # a reproduction takes the recorded shares
            return
        self._card_since += 1
        where = None if rec is None else (rec.meta or {}).get("trial_card")
        if where is not None and getattr(rec, "reduce_s", None) is not None and not (rec.meta or {}).get("failed"):
            self._card_trials.append((int(where), float(rec.reduce_s)))
        if self._card_since < every:
            return
        now = self._card_counts()
        win = self._card_win
        if now is None:
            return
        if win is None or len(win.get("cards") or []) != len(now["cards"]):
            self._card_win, self._card_since, self._card_trials = now, 0, []
            return
        if self._card_place() == "whole":
            self._card_adapt_whole(ia, now, win)
            return
        from .parallel import card_balance
        cur = self._card_shares_now()
        cpu = (now["cpu"]["jobs"] - win["cpu"]["jobs"], now["cpu"]["busy_s"] - win["cpu"]["busy_s"],
               now["cpu"]["workers"])
        cards = [None if not c["up"] else (c["jobs"] - w["jobs"], c["busy_s"] - w["busy_s"], c["workers"])
                 for c, w in zip(now["cards"], win["cards"])]
        new, measured = card_balance(cpu, cards, now["eligible"] - win["eligible"], cur)
        if new is None:
            return                              # too few jobs measured: the stretch goes on
        n_trials, self._card_win, self._card_since = self._card_since, now, 0
        if new == cur:
            return
        self._card_shares = list(new)
        rates = ", ".join(f"card {k} {60 * r:.0f}" if len(new) > 1 else f"card {60 * r:.0f}"
                          for k, r in enumerate(measured["card_rates"]) if r is not None)
        self.log(f"  card: share {_shares_text(cur)} -> {_shares_text(new)} over the last {n_trials} trials, "
                 f"jobs a minute at full load {rates}, CPU workers {60 * measured['cpu_rate']:.0f}")
        span = float(now.get("t") or 0.0) - float(win.get("t") or 0.0)

        def frac(busy_s, workers):
            # a side's busy fraction over the stretch, with a reader's timing in the line (a user's note of 2026-12-02)
            return round(busy_s / (max(int(workers), 1) * span), 4) if span > 0 else None
        entry = {"annulus": ia + 1, "after_trials": 0 if self.history is None else len(self.history),
                 "shares": list(new), "previous": list(cur), "trials": n_trials, "span_s": round(span, 1),
                 "cpu": {"jobs": cpu[0], "busy_s": round(cpu[1], 3), "workers": cpu[2], "busy": frac(cpu[1], cpu[2])},
                 "cards": [None if c is None else {"jobs": c[0], "busy_s": round(c[1], 3), "workers": c[2],
                                                   "busy": frac(c[1], c[2])}
                           for c in cards],
                 "eligible": measured["eligible"], "balanced": measured["balanced"],
                 "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        try:
            with open(os.path.join(self.run_dir, "card_shares.jsonl"), "a") as f:
                f.write(json.dumps(entry, default=_json_default) + "\n")
        except OSError as exc:                       # a record for the reader, never fatal
            self.log(f"  card_shares.jsonl: {exc!r}")

    def _card_adapt_whole(self, ia: int, now: Dict[str, Any], win: Dict[str, Any]) -> None:
        """Re-balance the automatic share of whole trials, from the work rates at full load since the last re-balance.

        Each card's new share is the one at which it and the CPU workers keep pace
        (:func:`klip_tpe.parallel.card_balance_whole`), its jobs turned away or too large for its memory going
        to the CPU workers.  The work is the jobs' estimated cost when nearly every job measured had one
        (:data:`CARD_COST_COVER`), else their number.  A stretch that kept the CPU workers busy under
        :data:`CARD_FULL_LOAD` of their worker-seconds takes their rate from the last stretch that kept them
        busy, since their jobs then ran up to 3 times as fast, each alone on the cores.  That rate goes on into
        the next annulus when it is in cost, which scales with the job, and starts over there when it is in
        jobs (:meth:`_mark_card`).  A card busy at least :data:`CARD_SATURATED` of a stretch in which the CPU
        workers had room, under :data:`CARD_FULL_LOAD`, steps its share at least
        :data:`~klip_tpe.parallel.CARD_SHARE_STEP` points toward them, whatever its balance says.  It holds the
        search up, and their rate at full load can only be measured again once they are busy.  The trials'
        mean times from dispatch go to ``card_shares.jsonl`` too, as a record, with the stretch's span and each
        side's busy fraction.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.
        now : dict
            The counts now (:meth:`_card_counts`).
        win : dict
            The counts at the last re-balance.

        Returns
        -------
        _card_shares : list of float
            The new shares, when they changed.  The trials dispatched from then on carry them.
        _card_win, _card_since, _card_trials : dict, int, list
            ``now``, and no trials since, once the stretch measured enough to re-balance.
        _card_cpu_full : tuple of (str, float)
            The units and the CPU workers' rate, from a stretch that kept them busy.
        card_shares.jsonl : file
            A line appended in the run directory for each change, with the stretch's counts, rates and
            balanced shares.
        """
        from .parallel import CARD_SHARE_STEP, card_balance_whole
        cur = self._card_shares_now()
        if not cur:
            return

        def d(a, b, k):
            return a.get(k, 0) - b.get(k, 0)

        pairs = list(zip(now["cards"], win["cards"]))
        sides = [(now["cpu"], win["cpu"])] + [(c, w) for c, w in pairs if c["up"]]
        # the estimated cost when nearly every job measured had one, on every side that did jobs
        use_cost = all(d(a, b, "cost_jobs") >= CARD_COST_COVER * d(a, b, "jobs") and d(a, b, "cost_busy_s") > 0
                       for a, b in sides if d(a, b, "jobs") > 0) and d(now["cpu"], win["cpu"], "cost_jobs") > 0

        def side(a, b):
            if use_cost:
                return d(a, b, "cost"), d(a, b, "cost_busy_s"), a["workers"], d(a, b, "cost_jobs")
            return d(a, b, "jobs"), d(a, b, "busy_s"), a["workers"], d(a, b, "jobs")

        cpu = side(now["cpu"], win["cpu"])
        cards, passed = [], []
        for c, w in pairs:
            cards.append(side(c, w) if c["up"] else None)
            marked_cost, lost_cost = d(c, w, "marked_cost"), d(c, w, "lost_cost")
            marked = d(c, w, "marked")
            lost = d(c, w, "refused") + d(c, w, "memory")
            if use_cost and marked_cost > 0:
                passed.append(min(max(1.0 - lost_cost / marked_cost, 0.0), 1.0))
            else:
                passed.append(None if marked <= 0 else min(max(1.0 - lost / marked, 0.0), 1.0))
        units = "cost" if use_cost else "jobs"
        span = float(now.get("t") or 0.0) - float(win.get("t") or 0.0)
        idle = d(now["cpu"], win["cpu"], "idle_dry_s") if "idle_dry_s" in now["cpu"] and "idle_dry_s" in win["cpu"] \
            else None
        load = (None if idle is None or not span > 0 else
                min(max(1.0 - idle / (max(int(now["cpu"]["workers"]), 1) * span), 0.0), 1.0))
        # workers mostly idle run each job alone on the cores, up to 3 times as fast, so such a stretch takes
        # their last rate at full load in place of its own (a user's note of 2026-11-30)
        kept = getattr(self, "_card_cpu_full", None)
        carry = load is not None and load < CARD_FULL_LOAD and kept is not None and kept[0] == units
        # a card kept busy while the CPU workers had room holds the search up, and their rate at full load
        # cannot be measured again while they stay idle, so its share steps toward them (a user's note of
        # 2026-12-02: a card 97 to 101 % busy beside CPU workers 16 to 44 % busy kept 64 to 73 % of the trials)
        busy = [None if not c["up"] or not span > 0 else d(c, w, "busy_s") / (max(int(c["workers"]), 1) * span)
                for c, w in pairs]
        low = load is not None and load < CARD_FULL_LOAD
        step = [bool(low and b is not None and b >= CARD_SATURATED) for b in busy]
        new, measured = card_balance_whole(cpu, cards, cur, passed, cpu_rate=kept[1] if carry else None,
                                           step_down=step if any(step) else None)
        if new is None:
            return                              # too few jobs measured: the stretch goes on
        if not carry and (load is None or load >= CARD_FULL_LOAD):
            self._card_cpu_full = (units, float(measured["cpu_rate"]))
        trials = self._card_trials

        def mean(k):
            t = [s for w, s in trials if w == k and np.isfinite(s)]
            return len(t), (round(float(np.mean(t)), 3) if t else None)
        n_trials, self._card_win, self._card_since, self._card_trials = self._card_since, now, 0, []
        if new == cur:
            return
        self._card_shares = list(new)
        mu_c = measured["cpu_rate"]
        if use_cost:
            each = [(k, r / mu_c) for k, r in enumerate(measured["card_rates"]) if r is not None]
            what = ("the card did " + f"{each[0][1]:.2f}" if len(new) == 1 else
                    " and ".join(f"card {k} {x:.2f}" if n else f"card {k} did {x:.2f}"
                                 for n, (k, x) in enumerate(each)))
            how = f"at full load {what} times the CPU workers' work, by the jobs' estimated cost"
        else:
            rates = ", ".join(f"card {k} {60 * r:.0f}" if len(new) > 1 else f"card {60 * r:.0f}"
                              for k, r in enumerate(measured["card_rates"]) if r is not None)
            how = f"jobs a minute at full load {rates}, CPU workers {60 * mu_c:.0f}"
        if carry:
            how += (f", the CPU workers' rate from their last stretch at full load, this one keeping them "
                    f"{100 * load:.0f} % busy")
        elif load is not None and load < CARD_FULL_LOAD:
            how += f", the CPU workers {100 * load:.0f} % busy and no rate of theirs at full load yet"
        stepped = [k for k, v in enumerate(measured.get("stepped") or []) if v]
        if stepped:
            who = " and ".join(("the card" if len(new) == 1 else f"card {k}") + f" {100 * busy[k]:.0f} %"
                               for k in stepped)
            how += (f".  Busy {who} of the stretch while the CPU workers had room, "
                    + ("its share steps" if len(stepped) == 1 else "their shares step")
                    + f" at least {CARD_SHARE_STEP:g} points toward them")
        self.log(f"  card: share of the trials {_shares_text(cur)} -> {_shares_text(new)} over the last {n_trials} "
                 f"trials, {how}")

        def counts(a, b):
            return {"jobs": d(a, b, "jobs"), "busy_s": round(d(a, b, "busy_s"), 3), "workers": a["workers"],
                    "cost": round(d(a, b, "cost"), 6), "cost_busy_s": round(d(a, b, "cost_busy_s"), 3),
                    "cost_jobs": d(a, b, "cost_jobs")}
        nc, tc = mean(-1)
        entry = {"annulus": ia + 1, "after_trials": 0 if self.history is None else len(self.history),
                 "place": "whole", "shares": list(new), "previous": list(cur), "trials": n_trials,
                 "units": "cost" if use_cost else "jobs", "span_s": round(span, 1),
                 "cpu": dict(counts(now["cpu"], win["cpu"]), rate=round(mu_c, 6),
                             measured=None if measured["cpu_measured"] is None else round(measured["cpu_measured"], 6),
                             load=None if load is None else round(load, 4), carried=bool(carry), trials=nc, mean_s=tc),
                 "cards": [None if not c["up"] else
                           dict(counts(c, w), rate=None if r is None else round(r, 6),
                                passed=None if p is None else round(p, 4), trials=mean(k)[0], mean_s=mean(k)[1],
                                busy=None if busy[k] is None else round(busy[k], 4),
                                stepped=bool((measured.get("stepped") or [False] * len(new))[k]))
                           for k, ((c, w), p, r) in enumerate(zip(pairs, passed, measured["card_rates"]))],
                 "balanced": measured["balanced"], "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        try:
            with open(os.path.join(self.run_dir, "card_shares.jsonl"), "a") as f:
                f.write(json.dumps(entry, default=_json_default) + "\n")
        except OSError as exc:                       # a record for the reader, never fatal
            self.log(f"  card_shares.jsonl: {exc!r}")

    def _batch_measures(self) -> Dict[str, Any]:
        """Return what :meth:`_batch_adapt` measures a stretch by, as it stands now.

        Returns
        -------
        measures : dict
            ``t``, ``wait`` (the main thread's wait for the oldest trial so far in this annulus' search, for the
            CPU workers' oldest on the lanes, :meth:`_search_lanes`), ``cpu`` (:meth:`_cpu_counts`) and ``card``
            (:meth:`_card_counts`).
        """
        acc = self._main_acc if isinstance(self._main_acc, dict) else {}
        wait = acc["wait_cpu"] if "wait_cpu" in acc else acc.get("wait", 0.0)
        return {"t": time.time(), "wait": float(wait), "cpu": self._cpu_counts(),
                "card": self._card_counts()}

    def _batch_adapt(self, ia: int) -> None:
        """Count a search trial in, and every ``batch_adapt_every`` trials adjust the trials in flight.

        Only a pipelined search on a parallel reducer under ``RunConfig.batch_auto`` adjusts them, and not
        while reproducing a run (:meth:`reproduce`).  A stretch is measured by the main thread's wait for the
        oldest trial, the
        CPU workers' idle time with no job waiting and each card's busy time, and :func:`batch_step` takes
        the next number from them.  Each change is logged and appended to ``batch.jsonl`` in the run
        directory, and the checkpoint's configuration keeps the number.  With the cards on lanes of their own
        (:meth:`_search_lanes`) the number is the CPU workers' lane's, the stretch counts its trials alone, and
        the cards' busy time is left out.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.
        """
        c = self.cfg
        if not (getattr(c, "batch_auto", False) and self._pipelined() and self._parallel_reducer()) \
                or self._repro is not None:
            return
        self._batch_since += 1
        win = self._batch_win
        if win is None:
            self._batch_win, self._batch_since = self._batch_measures(), 0
            return
        if self._batch_since < max(int(c.batch_adapt_every), 1):
            return
        now = self._batch_measures()
        wall = now["t"] - win["t"]
        if not wall > 0:
            return
        wait = min(max(now["wait"] - win["wait"], 0.0) / wall, 1.0)
        dry = None
        if now["cpu"] is not None and win["cpu"] is not None:
            dt = max(now["cpu"]["t"] - win["cpu"]["t"], 1e-9)
            dry = min(max(now["cpu"]["idle_dry_s"] - win["cpu"]["idle_dry_s"], 0.0)
                      / (max(int(now["cpu"]["workers"]), 1) * dt), 1.0)
        cards = None
        # the cards on lanes of their own (--gpu-place side) do not wait on the CPU workers' trials in flight,
        # so their busy fractions say nothing of the number
        if now["card"] is not None and win["card"] is not None and self._card_place() != "side" \
                and len(now["card"]["cards"]) == len(win["card"]["cards"]):
            dt = max(now["card"]["t"] - win["card"]["t"], 1e-9)
            cards = [min(max(c1["busy_s"] - c0["busy_s"], 0.0) / (c1["workers"] * dt), 1.0)
                     for c1, c0 in zip(now["card"]["cards"], win["card"]["cards"]) if c1["up"]]
        b = int(c.batch)
        new, moved = batch_step(b, int(c.batch_min), int(c.batch_max), wait, dry, cards)
        n_trials, self._batch_win, self._batch_since = self._batch_since, now, 0
        if new == b:
            return
        c.batch = new
        lanes = isinstance(self._main_acc, dict) and "wait_cpu" in self._main_acc
        said = (f"the main thread waited {100 * wait:.0f} % of the time for the "
                + ("CPU workers' oldest trial" if lanes else "oldest trial")
                + ("" if dry is None else f", the CPU workers sat idle with nothing queued {100 * dry:.0f} %")
                + ("" if not cards else ", " + " and ".join(
                    (f"card {k} busy" if len(cards) > 1 else "the card busy") + f" {100 * v:.0f} %"
                    for k, v in enumerate(cards))))
        self.log(f"[ann {ia+1}] trials in flight {b} -> {new}: over the last {n_trials} trials {said}")
        self._batch_record(ia, {"batch": new, "previous": b, "auto": True, "trials": n_trials,
                                "wait": round(wait, 4), "cpu_dry": None if dry is None else round(dry, 4),
                                "cards_busy": None if cards is None else [round(v, 4) for v in cards]})

    def _batch_record(self, ia: Optional[int], entry: Dict[str, Any]) -> None:
        """Append a change of the trials in flight to ``batch.jsonl`` in the run directory.

        Parameters
        ----------
        ia : int or None
            The annulus, counted from 0, None for the run's.
        entry : dict
            The change, to which the annulus, the trials so far and the time are added.
        """
        rec = dict({"annulus": None if ia is None else int(ia) + 1,
                    "after_trials": 0 if self.history is None else len(self.history)}, **entry)
        rec["time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        try:
            os.makedirs(self.run_dir, exist_ok=True)
            with open(os.path.join(self.run_dir, "batch.jsonl"), "a") as f:
                f.write(json.dumps(rec, default=_json_default) + "\n")
        except OSError as exc:                       # a record for the reader, never fatal
            self.log(f"  batch.jsonl: {exc!r}")

    def set_batch(self, value) -> None:
        """Set the trials in flight from here on, a number or ``"auto"``, as ``klip-tpe resume --batch`` does.

        ``"auto"`` starts from the run's number, or from :data:`BATCH_AUTO_START` for a run that kept one
        trial in flight, within ``RunConfig.batch_min`` and ``batch_max``, and puts the run on the pipeline
        (``batch_mode "pipeline"``), the only search it adjusts.  A change is logged and appended to
        ``batch.jsonl``, and the checkpoint's configuration keeps it.

        Parameters
        ----------
        value : int or str
            The number, at least 1, or ``"auto"``.

        Raises
        ------
        ValueError
            If ``value`` is neither ``"auto"`` nor a whole number from 1.
        """
        c = self.cfg
        was_auto, was = bool(getattr(c, "batch_auto", False)), int(c.batch)
        if str(value).strip().lower() == "auto":
            auto = True
            b = min(max(was if was > 1 else BATCH_AUTO_START, int(c.batch_min)), int(c.batch_max))
        else:
            try:
                b = int(str(value).strip())
            except ValueError:
                raise ValueError(f"batch {value!r}: a whole number from 1, or auto") from None
            if b < 1:
                raise ValueError(f"batch {value!r}: a whole number from 1, or auto")
            auto = False
        if (auto, b) == (was_auto, was):
            self.log(f"  trials in flight: {_batch_text(auto, b)}, as the run has been using")
            return
        c.batch_auto, c.batch = auto, b
        mode = ""
        if auto and str(getattr(c, "batch_mode", "sync")).lower() != "pipeline":
            c.batch_mode = "pipeline"
            mode = ", in the pipeline (it was whole batches)"
        self.log(f"  trials in flight: {_batch_text(auto, b)} from now on (it was {_batch_text(was_auto, was)}){mode}")
        self._batch_record(self.ia if self.history is not None else None,
                           {"batch": b, "previous": was, "auto": auto, "previous_auto": was_auto, "set": True})

    def set_fm_preview(self, on: bool) -> None:
        """Turn the KLIP-FM preview at each new best on or off from here on, as ``klip-tpe resume`` does.

        A run's setting otherwise comes from its checkpoint, so a long run could not turn the preview off (a
        user's note of 2026-12-11).  A change is logged, and the checkpoint's configuration keeps it.

        Parameters
        ----------
        on : bool
            Whether each new best gets its preview (``RunConfig.fm_preview``).

        Returns
        -------
        cfg : RunConfig
            Its ``fm_preview`` set.
        """
        was, on = bool(self.cfg.fm_preview), bool(on)
        word = {True: "on", False: "off"}
        if on == was:
            self.log(f"  KLIP-FM preview at each new best: {word[on]}, as the run has been using")
            return
        self.cfg.fm_preview = on
        self.log(f"  KLIP-FM preview at each new best: {word[on]} from now on (it was {word[was]})")

    def set_score_threads(self, n: int) -> None:
        """Cap the reduction threads that score draws at once from here on, as ``klip-tpe resume`` does.

        Parameters
        ----------
        n : int
            The cap, 0 for none (``RunConfig.score_threads``).

        Returns
        -------
        cfg : RunConfig
            Its ``score_threads`` set, which the checkpoint keeps.
        """
        was, n = int(getattr(self.cfg, "score_threads", 0) or 0), max(int(n), 0)
        word = (lambda v: f"at most {v} at once" if v else "no cap")
        if n == was:
            self.log(f"  reduction threads scoring draws: {word(n)}, as the run has been using")
            return
        self.cfg.score_threads = n
        self.log(f"  reduction threads scoring draws: {word(n)} from now on (it was {word(was)})")

    def _card_per_annulus(self, results: Sequence[AnnulusResult]) -> List[Dict[str, Any]]:
        """Return each finished annulus' card numbers, for the run's summary.

        Parameters
        ----------
        results : sequence of AnnulusResult
            The finished annuli.

        Returns
        -------
        numbers : list of dict
            Each annulus' numbers (:meth:`_card_note`), from this process or, for an annulus finished before
            a resume, from its ``annulus_done.json``, an annulus without them left out.
        """
        out = []
        for r in results:
            rec = self._card_annuli.get(int(r.annulus))
            if rec is None:
                try:
                    with open(os.path.join(self._ann_dir(int(r.annulus)), "annulus_done.json")) as f:
                        rec = json.load(f).get("card")
                except (OSError, ValueError, AttributeError):
                    rec = None
            if rec:
                out.append(dict(rec))
        return out

    def _apply_sampler_config(self) -> None:
        """``RunConfig.min_r_fwhm`` onto the run's sampler (the base of a replay), so the run
        injects with the floor it was started with, whatever sampler the caller built.  Then
        the metric's inner guard is fitted to that floor (:meth:`_fit_inner_guard`).
        ``RunConfig.sampler_fallback`` goes onto the sampler the same way."""
        v = getattr(self.cfg, "min_r_fwhm", None)
        smp = getattr(self.sampler, "base", None) or self.sampler
        if v is not None and hasattr(smp, "min_r_fwhm"):
            smp.min_r_fwhm = float(v)
        if hasattr(smp, "fallback"):
            smp.fallback = bool(getattr(self.cfg, "sampler_fallback", True))
        self._fit_inner_guard(smp)

    def _sampler_note(self, ia: int) -> Optional[str]:
        """Log the draws of an annulus the sampler could not keep evenly spaced, or clear of its rules at all.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.

        Returns
        -------
        line : str or None
            The line logged, None when every draw since the last note kept clear of the rules.
        """
        smp = getattr(self.sampler, "base", None) or self.sampler
        now = (int(getattr(smp, "n_fallbacks", 0) or 0), int(getattr(smp, "n_rule_breaks", 0) or 0))
        was = getattr(self, "_sampler_seen", (0, 0))
        self._sampler_seen = now
        fb, rb = now[0] - was[0], now[1] - was[1]
        if not (fb or rb):
            return None
        line = (f"  annulus {ia + 1}: injections, {fb} draw(s) placed one source at a time, no evenly spaced draw "
                f"keeping clear of the sampler's rules, and {rb} draw(s) injected breaking them")
        self.log(line)
        return line

    def _pa_coverage(self) -> Optional[float]:
        """The data's parallactic-angle coverage (deg): the largest PA range of any partition's
        frames, or of the frames, or None when the reducer does not give them."""
        pids = list(getattr(self.reducer, "reducers", {}) or {}) if isinstance(self.reducer, PartitionedReducer) else [None]
        spans = []
        for pid in pids:
            try:
                ang = self.reducer.frame_angles(pid) if pid is not None else self.reducer.frame_angles()
            except Exception:                 # noqa: BLE001
                ang = None
            if ang is not None and np.size(ang) > 1:
                spans.append(float(np.ptp(np.asarray(ang, float))))
        return max(spans) if spans else None

    def _sidelobe_rule(self, rotation_deg: Optional[float] = None, mode: Optional[str] = None):
        """``RunConfig.sidelobes`` as a :class:`~klip_tpe.metrics.Sidelobes`, at ``rotation_deg``
        (default: the data's PA coverage), or None when it is ``"off"``."""
        from .metrics import Sidelobes
        m = str(mode or self.cfg.sidelobes or "off").lower()
        if m == "off":
            return None
        if m not in ("farthest", "clean"):
            raise ValueError(f"sidelobes {m!r} (RunConfig.sidelobes={self.cfg.sidelobes!r}): "
                             f"'farthest', 'clean' or 'off'")
        gc = self.cfg.contrast_grid
        rot = self._pa_coverage() if rotation_deg is None else rotation_deg
        return Sidelobes(rotation_deg=rot, mode=m, min_apertures=4, floor_fwhm=float(gc.sidelobe_fwhm),
                         radial_fwhm=float(gc.known_radial_fwhm))

    def _install_sidelobes(self) -> None:
        """The objective's noise rings, from ``RunConfig.sidelobes``: every configuration is
        scored with the same arcs, those of the data's PA coverage, so the noise samples do
        not depend on the configuration being compared."""
        if not hasattr(self.objective, "sidelobes"):
            return
        try:
            rule = self._sidelobe_rule()
        except ValueError:
            raise
        except Exception as exc:              # noqa: BLE001 - the rings fall back to the old ones
            rule = None
            self.log(f"  sidelobe rings unavailable ({exc!r}): the noise rings keep the sidelobes")
        self.objective.sidelobes = rule
        # and the sampler draws no source in another's arc (the base of a replay too)
        smp = getattr(self.sampler, "base", None) or self.sampler
        if hasattr(smp, "sidelobes"):
            smp.sidelobes = rule

    def _install_coverage(self) -> None:
        """``RunConfig.min_coverage`` onto the metric and the sampler, for frames that hold NaN.

        The coverage map, the fraction of the frames that hold data at each pixel of the final image
        (:meth:`klip_tpe.reducer.Reducer.coverage_map`), is read from the run's ``coverage.fits`` or
        computed and written there, and kept as :attr:`coverage`.  The pixels below ``min_coverage``
        join the metric's ``pixel_mask`` and the sampler's ``forbidden_mask``, so no source is injected
        there and no noise sample is taken there, and become the metric's ``coverage_mask``, which the
        rings count apart (:func:`klip_tpe.metrics.mawet_peak_snr`).  Frames without NaN leave them alone,
        and so does a run that began without them, which resumes as it began.
        """
        self.coverage = None
        if not bool(getattr(self.reducer, "has_nan", False)):
            return
        path = os.path.join(self.run_dir, "coverage.fits")
        if (os.path.exists(os.path.join(self.run_dir, "results.jsonl")) and not os.path.exists(path)
                and self.resume_mode != "never"):
            # a run started before the masks keeps scoring as it began, and its directory is only read
            self.log("  coverage: this run began without the coverage masks, so it goes on without them")
            return
        cov = None
        try:
            from astropy.io import fits
            if os.path.exists(path):
                cov = np.asarray(fits.getdata(path), np.float32)
        except Exception:                     # noqa: BLE001 - computed again below
            cov = None
        if cov is None:
            t0 = time.time()
            try:
                cov = self.reducer.coverage_map(threads=int(max(1, min(os.cpu_count() or 1, 8))))
            except Exception as exc:          # noqa: BLE001 - the run goes on without the masks
                self.log(f"  coverage: not computed ({exc!r}), so nothing is masked for it")
                return
            if cov is None:
                return
            cov = np.asarray(cov, np.float32)
            try:
                from astropy.io import fits
                fits.writeto(path, cov, overwrite=True)
                self._durable_later(path)
            except Exception as exc:          # noqa: BLE001 - the masks do without the file
                self.log(f"  coverage.fits not written ({exc!r})")
            self.log(f"  coverage: the fraction of the frames with data at each pixel, in {time.time() - t0:.0f} s")
        self.coverage = cov
        thr = float(getattr(self.cfg, "min_coverage", 0.5) or 0.0)
        low = (cov <= 0.0) if thr <= 0.0 else (cov < thr)
        ny, nx = cov.shape
        yy, xx = np.mgrid[0:ny, 0:nx]
        r = np.hypot(xx - (nx - 1) / 2.0, yy - (ny - 1) / 2.0)
        part = r[cov < 1.0 - 1e-6]
        full = float(part.min()) if part.size else float(r.max())
        some = r[~low]
        reach = float(some.max()) if some.size else 0.0
        pxs = float(self.pxscale)
        self.log(f"  coverage: every frame holds data within {full:.0f} px ({full * pxs:.2f}\"), and at least "
                 f"{thr:g} of them out to {reach:.0f} px ({reach * pxs:.2f}\") at some position angles.  "
                 f"{100 * float(low[(r >= full) & (r <= reach)].mean()) if reach > full else 0.0:.0f}% of the "
                 f"pixels between are masked for the injections and the noise (coverage.fits, min_coverage {thr:g})")
        m = getattr(self.objective, "metric", None)
        if m is not None and hasattr(m, "coverage_mask"):
            m.coverage_mask = low.copy()
        if m is not None and hasattr(m, "pixel_mask"):
            pm = getattr(m, "pixel_mask", None)
            if pm is None:
                m.pixel_mask = low.copy()
            elif np.shape(pm) == low.shape:
                m.pixel_mask = np.asarray(pm, bool) | low
            else:
                self.log(f"  coverage: the metric's pixel_mask {np.shape(pm)} is not the image's {low.shape}, "
                         f"so it does not take the coverage")
        smp = getattr(self.sampler, "base", None) or self.sampler
        if hasattr(smp, "forbidden_mask"):
            fm = getattr(smp, "forbidden_mask", None)
            if fm is None:
                smp.forbidden_mask = low.copy()
                smp.mask_angle_convention = str(getattr(m, "angle_convention", None)
                                                or getattr(self.reducer, "angle_convention", "pa"))
            elif np.shape(fm) == low.shape:
                smp.forbidden_mask = np.asarray(fm, bool) | low
            else:
                self.log(f"  coverage: the sampler's forbidden_mask {np.shape(fm)} is not the image's {low.shape}, "
                         f"so it does not take the coverage")
            if not getattr(smp, "mask_pxscale", None):
                smp.mask_pxscale = pxs

    def _install_fmmf_turn(self) -> None:
        """``RunConfig.fmmf_turn``, ``fmmf_fm_apertures`` and ``fmmf_correlate`` on a
        forward-modelled metric (:class:`klip_tpe.fmmf.FMMFSNR`): whether its noise samples take
        the source's template turned to their azimuth, whether each noise aperture takes a
        forward model of its own, and whether the filter correlates or convolves.  A run saved
        before keeps the filter it was scored with."""
        m = getattr(self.objective, "metric", None)
        if m is not None and hasattr(m, "turn") and hasattr(m, "needs_fm"):
            m.turn = bool(getattr(self.cfg, "fmmf_turn", True))
            m.fm_apertures = bool(getattr(self.cfg, "fmmf_fm_apertures", False))
            m.correlate = bool(getattr(self.cfg, "fmmf_correlate", True))

    def _ring_rules(self) -> Dict[str, Any]:
        """Return the search's noise-ring rules, which the verify, the candidate search and the parameter verify take.

        Their rings are then measured as the search's (Kevin Wagner, 2026-11-01): its matched filter,
        despike, keep-outs, radial band, small-sample correction and pixel mask
        (:func:`klip_tpe.metrics.ring_rules`).  ``position`` adds where a source is read
        (``RunConfig.verify_position``, :func:`klip_tpe.verify.search_px`).  The S/N maps, noise curves
        and contrast curves take the pixel mask (:meth:`_pixel_mask`).

        Returns
        -------
        rules : dict
            The rules, or :data:`~klip_tpe.metrics.VERIFY_IDL` for a run that keeps the measures of before
            2026-11-01.
        """
        from .metrics import VERIFY_IDL, ring_rules
        if self._verify_idl():
            return dict(VERIFY_IDL)
        out = ring_rules(getattr(self.objective, "metric", None))
        # where the verify reads a source (RunConfig.verify_position, klip_tpe.verify.search_px)
        out["position"] = str(getattr(self.cfg, "verify_position", "peak") or "peak").lower()
        return out

    def _verify_idl(self) -> bool:
        """Does the run keep the measures of before 2026-11-01 (``RunConfig.verify_snr``)?"""
        return str(getattr(self.cfg, "verify_snr", "search") or "search").lower() == "idl"

    def _pixel_mask(self) -> Optional[np.ndarray]:
        """The search metric's pixel mask (the disk), which every ring and map leaves out.  None
        for a run that keeps the measures of before 2026-11-01, whose products did without it."""
        if self._verify_idl():
            return None
        return getattr(getattr(self.objective, "metric", None), "pixel_mask", None)

    def _verify_rule(self):
        """The sidelobe rule of the verify, the candidate search and the products' S/N maps:
        the objective's (``RunConfig.sidelobes``, at the data's PA coverage), None when the
        run's rings keep the sidelobes."""
        return getattr(self.objective, "sidelobes", None)

    def _known_arcs(self) -> List[Tuple[float, float, float, float]]:
        """The known companions' ADI arcs under the sidelobe rule, which the products' S/N maps
        leave out of their noise.  None when the rule is off or there is no known companion."""
        rule = self._verify_rule()
        known = [tuple(k) for k in getattr(self.sampler, "known", ()) or ()]
        if rule is None or not known:
            return []
        return [(float(k[0]), float(k[1]), rule.half_width(float(k[0]) / self.pxscale, self.fwhm),
                 float(rule.radial_fwhm)) for k in known]

    def _noise_of(self, ev: Optional[EvalImages]) -> Optional[np.ndarray]:
        """Return an image's expected noise map for the S/N maps, under :attr:`RunConfig.snr_noise`.

        Parameters
        ----------
        ev : EvalImages or None
            The image, with its residual frames' counts (:func:`klip_tpe.reducer.expected_noise`).

        Returns
        -------
        noise : ndarray or None
            The map, NaN below :attr:`RunConfig.snr_min_coverage`, or None when the run's S/N maps take no
            noise map or the image has no counts.
        """
        if ev is None or not bool(getattr(self.cfg, "snr_noise", False)):
            return None
        from .reducer import expected_noise
        try:
            return expected_noise(ev, float(getattr(self.cfg, "snr_min_coverage", 0.05)))
        except Exception:                 # noqa: BLE001 - the S/N maps do without it
            return None

    def _snr_map(self, img: np.ndarray, **kw) -> np.ndarray:
        """Make the S/N map of a product, its noise without the known companions or the pixel mask.

        Parameters
        ----------
        img : ndarray, shape (ny, nx)
            The product, with the star at ``((nx-1)/2, (ny-1)/2)``.
        kw : dict
            More keywords for :func:`~klip_tpe.products.snr_map`, such as ``exclude_xy`` (sources
            left out of the noise besides the known companions), ``info`` or ``noise`` (the image's
            expected noise, :meth:`_noise_of`, which a run without :attr:`RunConfig.snr_noise` leaves
            out).

        Returns
        -------
        snr : ndarray, shape (ny, nx)
            The S/N map.

        Notes
        -----
        The known companions' keep-outs (``excl_fwhm`` of the map, 1.5 FWHM) are always left out of
        each radius' noise, and under the sidelobe rule their ADI arcs too.  Before 2026-11-23 only
        the rule's arcs left them out, so with the rule off, the default, a companion counted in its
        own radius' noise, and a bright one could read half its S/N (a user's note of 2026-11-22).
        """
        from .products import snr_map
        arcs = self._known_arcs()
        if arcs:
            kw.update(excl_arcs=arcs, pxscale=self.pxscale, angle_convention=self.reducer.angle_convention)
        known = self._known_xy(np.shape(img))
        if known:
            kw["exclude_xy"] = list(kw.get("exclude_xy") or []) + known
        kw.setdefault("pixel_mask", self._pixel_mask())
        if kw.get("noise") is None or not bool(getattr(self.cfg, "snr_noise", False)):
            kw.pop("noise", None)
        return snr_map(img, self.fwhm, **kw)

    def _known_xy(self, shape) -> List[Tuple[float, float]]:
        """Return the pixels of the known companions, the metric's and the sampler's.

        Parameters
        ----------
        shape : tuple of int
            Shape of the image, ``(ny, nx)``, with the star at its middle.

        Returns
        -------
        xy : list of tuple of 2 floats
            Each companion's ``(x, y)``, each listed once.
        """
        known: List[Tuple[float, float]] = []
        for k in list(self._known()) + [tuple(k) for k in getattr(self.sampler, "known", ()) or ()]:
            kk = (float(k[0]), float(k[1]))
            if kk not in known:
                known.append(kk)
        return self._inj_xy(known, shape)

    def _snr_product(self, img: np.ndarray, hdr: Dict[str, Any], **kw) -> Tuple[np.ndarray, Dict[str, Any], Dict]:
        """:meth:`_snr_map` of a product and its FITS header, which names the radii whose noise
        band was widened past the pixel mask (:func:`~klip_tpe.products.snr_widened_header`) and,
        with a noise map (``noise``, :attr:`RunConfig.snr_noise`), says so (``SNRNOISE``)."""
        from .products import snr_widened_header
        info: Dict[str, Any] = {}
        noisy = kw.get("noise") is not None and bool(getattr(self.cfg, "snr_noise", False))
        snr = self._snr_map(img, info=info, **kw)
        h = dict(hdr, **snr_widened_header(info))
        if noisy:
            h.update(SNRNOISE="expected noise map", SNRMINCV=float(getattr(self.cfg, "snr_min_coverage", 0.05)))
        return snr, h, info

    def _fit_inner_guard(self, smp) -> None:
        """Lower the metric's inner guard (``inner_fwhm``, no S/N inside it) to the injection
        floor when the floor is closer in, so every source the sampler places is scored.

        A guard outside the floor fails every draw between the two, in every stage.  The
        guard is never raised: inside the floor nothing is injected, and other measurements
        (a candidate's S/N, the known companions') keep the metric's own guard."""
        m = getattr(self.objective, "metric", None)
        g = getattr(m, "inner_fwhm", None)
        try:
            # the floor in the metric's own FWHM, which need not be the sampler's
            floor = float(smp.min_r_fwhm) * float(smp.fwhm_as) / (float(m.pxscale) * float(m.fwhm))
            g = float(g)
        except (AttributeError, TypeError, ValueError, ZeroDivisionError):
            return
        if not np.isfinite(floor) or floor >= g * (1.0 - 1e-9):
            return
        m.inner_fwhm = max(floor, 0.0)
        self.log(f"  injection floor {float(smp.min_r_fwhm):g} FWHM: the metric scores sources from "
                 f"{m.inner_fwhm:.3f} FWHM (its inner guard was {g:g})"
                 + (f".  Inside {5 / (2 * np.pi):.3f} FWHM a ring holds fewer than 5 apertures and "
                    f"a source there still gets no S/N" if m.inner_fwhm < 5 / (2 * np.pi) else ""))

    def _ring_survives(self, ia: int, n: int) -> bool:
        """Would ``n`` sources leave every one of their rings ``min_ring`` clean apertures?

        Asked of the REAL geometry -- the sampler's own placement, scored by
        :func:`mawet_peak_snr` itself -- rather than a closed form.  A closed form has to
        assume the sources share one ring, and the default sampler does not place them that
        way: ``rho[i]`` steps across the injection band, so sources sit at different radii
        and mostly stay out of each other's exclusion zones.  Assuming co-radial sources
        understates what a wide annulus holds by a wide margin -- on MIRI's 6.7-36 px band
        it says 2 where the measured answer is past 14.

        The co-radial cases are the ones where it really does bite (``fixed_pa``,
        ``opt_width``, and the ``pair_area_midpoint`` pair), and they are covered here too
        because ``_band_for`` collapses the band for them.
        """
        if n <= 1:
            return True
        got = self._ring_clean(ia, n)
        return got is None or got[0] >= self._min_ring()    # a guard that cannot measure must not veto

    def _min_ring(self) -> int:
        """The clean apertures a source's ring has to keep: the sidelobe rule's minimum when
        the rings leave the sidelobes out (``RunConfig.sidelobes``), else the metric's."""
        rule = getattr(self.objective, "sidelobes", None)
        if rule is not None:
            return int(rule.min_apertures)
        return int(getattr(getattr(self.objective, "metric", None), "min_ring", 6) or 6)

    def _inner_fwhm(self) -> float:
        """The metric's inner guard (FWHM), for the places that call ``mawet_peak_snr`` directly."""
        g = getattr(getattr(self.objective, "metric", None), "inner_fwhm", None)
        return 1.0 if g is None else float(g)

    def _ring_clean(self, ia: int, n: int, ndraw: int = 2,
                    at_sources: bool = False) -> Optional[Tuple[int, float, int]]:
        """The fewest clean noise apertures any of ``n`` sources keeps in its Mawet ring, over
        ``ndraw`` probe draws of the run's own sampler, that source's separation (arcsec), and
        the most any draw's worst source keeps.  None when it cannot be measured.  The first
        two draws are the ones the source-count cap asks (:meth:`_ring_survives`).

        The cap probes a blank frame, on which the metric takes the first pixel of its search
        window as each source's peak, one up and one to the left of it, and lays the ring
        through that.  ``at_sources`` puts a spike on each source instead, so the metric finds
        it where it was put, as it finds an injected source.  Close to the star the two
        differ: on NEAR at 0.312" the blank probe keeps 0 apertures where the source keeps 3
        or 4.

        With the sidelobe rule (``RunConfig.sidelobes``) a ring keeps the apertures outside
        every source's arc and the known companions', and a source that sits in another
        source's arc keeps none: its own signal would carry that source's sidelobe."""
        m = getattr(self.objective, "metric", None)
        mr = self._min_ring()
        rule = getattr(self.objective, "sidelobes", None)
        try:
            lo, hi = self._band_for(ia, n, None)
            shape = self._probe_shape()
            if shape is None:
                return None
            conv = getattr(self.reducer, "angle_convention", "pa")
            cx, cy = star_center(shape)
            probe = np.zeros(shape, float)
            worst, most = None, None
            # the geometry's own sampler: a replay of recorded draws must not spend them here
            smp = getattr(self.sampler, "base", None) or self.sampler
            seeds = [0x5E3D, 0xC0FFEE] + list(range(1, int(ndraw) - 1))
            for seed in seeds[:max(int(ndraw), 1)]:
                src = smp.sample(n, lo, hi, np.random.default_rng([int(self.cfg.seed or 0),
                                                                   int(ia), int(n), seed]))
                kw = {}
                if at_sources:
                    probe = np.zeros(shape, float)
                    xs, ys = source_xy([s.rho for s in src], [s.theta for s in src], self.pxscale, cx, cy, conv)
                    for x, y in zip(xs, ys):
                        ix, iy = int(round(x)), int(round(y))
                        if 0 <= iy < shape[0] and 0 <= ix < shape[1]:
                            probe[iy, ix] = 1.0
                    kw["declip_nsig"] = None          # the spikes must stay
                mkw = dict(known=self._known(), excl_fwhm=float(getattr(m, "excl_fwhm", 1.5) or 1.5),
                           pixel_mask=getattr(m, "pixel_mask", None), inner_fwhm=self._inner_fwhm(),
                           angle_convention=conv, **kw)
                if getattr(m, "coverage_mask", None) is not None:
                    mkw["coverage_mask"] = m.coverage_mask
                if rule is not None:
                    from dataclasses import replace as _replace
                    from .metrics import sidelobe_snr
                    _, det = sidelobe_snr(probe, [s.rho for s in src], [s.theta for s in src], self.pxscale,
                                          self.fwhm, _replace(rule, min_apertures=0), min_ring=mr, **mkw)
                    det = [dict(d, nclean=d["n_arcs"]) for d in det]
                    rp = [s.rho / self.pxscale for s in src]
                    for i in range(len(src)):
                        for j in range(len(src)):
                            dth = abs((src[i].theta - src[j].theta + 180.0) % 360.0 - 180.0)
                            if (i != j and abs(rp[i] - rp[j]) <= rule.radial_fwhm * self.fwhm
                                    and dth <= rule.half_width(rp[j], self.fwhm)):
                                det[i]["nclean"] = 0      # in source j's sidelobe
                else:
                    _, det = mawet_peak_snr(probe, [s.rho for s in src], [s.theta for s in src],
                                            self.pxscale, self.fwhm, min_ring=mr, return_details=True, **mkw)
                fewest = None
                for s, d in zip(src, det):
                    c = int(d.get("nclean", 0))
                    if worst is None or c < worst[0]:
                        worst = (c, float(s.rho))
                    fewest = c if fewest is None else min(fewest, c)
                if fewest is not None:
                    most = fewest if most is None else max(most, fewest)
            return None if worst is None else (worst[0], worst[1], most)
        except Exception:
            return None

    def _probe_shape(self) -> Optional[Tuple[int, int]]:
        """Frame shape for the packing probe, from whichever reducer holds data."""
        for r in [self.reducer] + list(getattr(self.reducer, "reducers", {}).values() or []):
            c = getattr(getattr(r, "data", None), "cube", None)
            if c is not None and np.ndim(c) == 3:
                return tuple(int(v) for v in np.shape(c)[1:])
        pm = getattr(getattr(self.objective, "metric", None), "pixel_mask", None)
        return None if pm is None else tuple(int(v) for v in np.shape(pm))

    def search_sources(self, ia: int, contrast: float) -> List[Source]:
        """One frozen set of injected sources for annulus ``ia``.

        Only used when ``RunConfig.fixed_sources`` is on, which is NOT the default and is a
        documented departure from ``optimize_near_2_tpe`` -- see that field.  The reference
        re-draws the azimuths every evaluation on purpose; this is here for the experiment of
        pairing every comparison on one speckle realization, not for production.

        Drawn from a generator seeded only by the run seed and the annulus index -- never
        from ``self.rng``, whose state advances with the search.  That independence is what
        makes them reproducible: a resumed run recovers the same positions, so the
        evaluations either side of the restart stay comparable.
        """
        cached = getattr(self, "_fixed_src", None)
        if cached is None or cached[0] != int(ia):
            rng = np.random.default_rng([int(self.cfg.seed or 0), int(ia), 0x5E3D])
            rlo, rhi = self._band(ia, None)          # the annulus' own band, not a config's
            self._fixed_src = (int(ia), self.sampler.sample(self._nsrc(ia), rlo, rhi, rng, contrast))
        return [Source(s.rho, s.theta, float(contrast)) for s in self._fixed_src[1]]

    def _make_optimizer(self, ia: int) -> Optimizer:
        c = self.cfg
        has_parts = bool(self.space.partitions)
        pbest = float(c.pbest or 0.0)
        wtie = has_parts if c.warmstart_tie is None else c.warmstart_tie
        n_init = c.per_annulus(c.n_init, ia)
        if c.search_mode == "tpe":
            return TPE(self.space, n_init=n_init, gamma=c.gamma, ncand=c.ncand, prior_weight=c.prior_weight,
                       bw_floor=c.bw_floor, pbest=pbest, p_local=c.p_local, n_elite=c.n_elite,
                       explore_frac=c.explore_frac, blocks=c.blocks, warmstart_tie=wtie, link_params=c.link_params,
                       density=c.tpe_density)
        if c.search_mode == "random":
            return RandomSearch(self.space, n_init=0, warmstart_tie=wtie, link_params=c.link_params)
        if c.search_mode == "grid":
            return GridSearch(self.space, budget=c.per_annulus(c.n_iter, ia) - 1, axes=c.grid_axes,
                              base_vector=self._default_vector(), link_params=c.link_params)
        raise ValueError(c.search_mode)

    def _default_vector(self, k: Optional[int] = None) -> np.ndarray:
        ov = dict(self.cfg.defaults)
        if k is not None:
            ov["k_klip"] = k
        return self.space.default_vector(ov)

    def _zone_overrides(self, ia: int, cfg: Optional[Config] = None) -> Dict[str, Any]:
        a_in, a_out = self._zone(ia, cfg)
        return {"inrad": a_in, "outrad": a_out}

    def _config_from_dict(self, d: Dict[str, Any]) -> Config:
        """Rebuild a :class:`Config` from its ``to_dict`` form (partition ids matched by str)."""
        per_s = d.get("per_partition", {})
        per = {}
        for pid in self.space.partitions:
            if str(pid) in per_s:
                per[pid] = dict(per_s[str(pid)])
        sel_s = [str(s) for s in d.get("selected", [])]
        sel = [pid for pid in self.space.partitions if str(pid) in sel_s] or list(self.space.partitions)
        x = np.asarray(d.get("x", self.space.default_vector()), float)
        return Config(dict(d.get("params", {})), per, sel, x)

    # -------------------------------------------------------------- reduction
    def _known_negatives(self) -> List[Source]:
        """``RunConfig.subtract_known`` as negative injections."""
        return [Source(float(r), float(p), -abs(float(c))) for r, p, c in (self.cfg.subtract_known or [])]

    def _reduce(self, cfg: Config, sources: Optional[Sequence[Source]], k_scan: bool = False,
                tag: str = "", zone: Optional[Tuple[float, float]] = None,
                fm_sources: Optional[Sequence[Source]] = None, extras: bool = False,
                card: bool = False, card_group: Optional[Sequence[str]] = None,
                card_shares: Optional[Sequence[float]] = None) -> EvalImages:
        """Reduce one configuration at the current annulus' zone.

        The zone's edges shared with another annulus are padded, a forward-modeled metric gets the KLIP-FM
        pass of the sources it scores, and the known sources taken out of the frames
        (``RunConfig.subtract_known``) go in as negative injections the caller never sees.

        Parameters
        ----------
        cfg : Config
            The configuration.
        sources : sequence of Source or None
            Sources to inject, None for the clean reduction.
        k_scan : bool, default False
            Whether to return the images for every number of KL modes.
        tag : str, default ""
            Label of the reduction.
        zone : tuple of 2 floats or None, default None
            Zone ``(inrad, outrad)``, in pixels, in place of the annulus', as the seam patches use it.
        fm_sources : sequence of Source or None, default None
            KLIP-FM test sources, for ``EvalImages.fm_image``.
        extras : bool, default False
            Whether to also make the ``nosub`` and ``cadi`` reference images.
        card : bool, default False
            Whether the partition jobs may go to the card workers, as the search's injected draws may.
        card_group : sequence of str or None, default None
            Tags of every marked reduction of the trial, for the cards' ``"trial"`` rule
            (:func:`klip_tpe.parallel.card_assign`).
        card_shares : sequence of float or None, default None
            Each card's share for the trial, under the automatic share.  None takes the pool's.

        Returns
        -------
        ev : EvalImages
            The images.
        """
        ia_over = self._zone_overrides(self.ia, cfg) if zone is None else {"inrad": zone[0], "outrad": zone[1]}
        # zone geometry is a run property, not a searched parameter (unless searched)
        params = dict(cfg.params)
        params.pop("width", None)
        for k, v in ia_over.items():
            if k not in self.space.bases or zone is not None:
                params[k] = v
        per = {}
        for pid, d in cfg.per_partition.items():
            dd = dict(d)
            dd.pop("width", None)
            dd.update({k: v for k, v in ia_over.items() if k not in self.space.bases or zone is not None})
            per[pid] = dd
        # which zone edges the reducer pads: by default only those shared with another annulus
        z_in = float(params.get("inrad", ia_over["inrad"]))
        z_out = float(params.get("outrad", ia_over["outrad"]))
        pad_in, pad_out = self._pad_edges(z_in, z_out)
        params.update(pad_in=pad_in, pad_out=pad_out)
        for dd in per.values():
            dd.update(pad_in=pad_in, pad_out=pad_out)
        interp = getattr(self.cfg, "inject_interp", None)
        if interp:
            # the run's placement travels with the request, so the workers need no reducer of their own
            params.setdefault("inject_interp", str(interp))
            for dd in per.values():
                dd.setdefault("inject_interp", str(interp))
        # and so does its eigenvalue cut (RunConfig.klip_eig_cut), since the workers may have forked
        # before the runner set the reducers' defaults
        cut = str(getattr(self.cfg, "klip_eig_cut", "relative") or "relative").lower()
        params["klip_eig_cut"] = cut
        for dd in per.values():
            dd["klip_eig_cut"] = cut
        # and the fit's NaN rule (RunConfig.klip_nan_fit)
        nan_fit = str(getattr(self.cfg, "klip_nan_fit", "zero") or "zero").lower()
        params["klip_nan_fit"] = nan_fit
        for dd in per.values():
            dd["klip_nan_fit"] = nan_fit
        # and the noise-weighted combination's variance rule (RunConfig.nw_var)
        nw_var = str(getattr(self.cfg, "nw_var", "all") or "all").lower()
        params["nw_var"] = nw_var
        for dd in per.values():
            dd["nw_var"] = nw_var
        # and the frames' crop to the zone (RunConfig.frame_crop)
        crop = bool(getattr(self.cfg, "frame_crop", False))
        params["frame_crop"] = crop
        for dd in per.values():
            dd["frame_crop"] = crop
        # and the binning's rule for a short last bin (RunConfig.bin_tail)
        tail = str(getattr(self.cfg, "bin_tail", "keep") or "keep").lower()
        params["bin_tail"] = tail
        for dd in per.values():
            dd["bin_tail"] = tail
        # and the stamps' normalization aperture (RunConfig.ee_aperture)
        ee = str(getattr(self.cfg, "ee_aperture", "exact") or "exact").lower()
        params["ee_aperture"] = ee
        for dd in per.values():
            dd["ee_aperture"] = ee
        cfg2 = Config(params, per, cfg.selected, cfg.x)
        if (fm_sources is None and sources and not k_scan and self.reducer.supports_fm
                and getattr(self.objective.metric, "needs_fm", False)):
            # a forward-modelled matched filter needs this configuration's KLIP-FM response
            # of the very sources it is about to score (KLIP-FM is undefined under k_scan;
            # a reducer without it falls back to the numerical FM, see Runner._fm_for)
            fm_sources = sources
        # known sources taken out of the frames (RunConfig.subtract_known): appended here, the
        # one place every reduction of the run passes through, and never seen by a caller --
        # each scores the list it passed in
        neg = self._known_negatives()
        if neg:
            sources = list(sources or []) + neg
        if isinstance(self.reducer, PartitionedReducer):
            # card= only when it is set, so a reduce_config of the old signature (a wrapper, a
            # test's spy) still serves every other reduction
            more = {"card": True} if card else {}
            if card and card_group:
                more["card_group"] = list(card_group)
            if card and card_shares:
                more["card_shares"] = [float(v) for v in card_shares]
            free = not card and self._card_free_on()
            # where its jobs ran goes in card_jobs.jsonl with a free card, and once the file is there without
            # one, so a resume without a card lists the CPU for what it reduces again (_card_jobs_listed)
            listed = free or (not card and self._card_jobs_listed())
            key = _reduction_key(cfg2, sources, k_scan, fm_sources, extras) if listed else None
            if free:
                more["card_free"] = True
            elif not card and getattr(getattr(self, "_repro", None), "card_jobs", None):
                # a reproduction sends each job the run's free card reduced to that card again
                force = self._repro.card_jobs_for(tag, _reduction_key(cfg2, sources, k_scan, fm_sources, extras),
                                                  cfg2.selected)
                if force:
                    more["card_force"] = force
            ev = self.reducer.reduce_config(cfg2, sources, k_scan, tag, fm_sources=fm_sources, extras=extras,
                                            **more)
            if listed:
                self._card_free_record(tag, key, ev, cfg2.selected)
            return ev
        res = self.reducer.reduce(ReductionRequest(cfg2.params, sources, k_scan, tag, fm_sources=fm_sources,
                                                   extras=extras))
        return EvalImages(res.image, None, None, None, res.meta, fm_image=getattr(res, "fm_image", None),
                          nosub=getattr(res, "nosub", None), cadi=getattr(res, "cadi", None),
                          counts=[getattr(res, "counts", None)], n_frames=[getattr(res, "n_frames", None)],
                          frame_noise=[getattr(res, "frame_noise", None)])

    # -- KLIP-FM (A §9.1 / §9.3) -------------------------------------------------
    def _fm_pass(self, cfg: Config, zone: Tuple[float, float], contrast: float, tag: str,
                 sources: Optional[Sequence[Source]] = None,
                 clean_img: Optional[np.ndarray] = None, one_at_a_time: bool = False,
                 keep_singles: bool = False) -> Optional[Dict[str, Any]]:
        """One CLEAN reduction of ``cfg`` with the KLIP-FM model cube of ``sources``
        (default: the golden-angle test spiral of ``products.fm_test_sources``) and the
        FM 5-sigma curve against ``clean_img`` (default: the pass' own clean image).
        Returns ``{'images': EvalImages, 'fm_image', 'clean', 'sources', 'curve',
        'one_at_a_time'}`` with ``curve`` a JSON-safe dict of lists, or None when the reducer
        produced no FM image.

        ``one_at_a_time``: a forward-model pass for each source on its own, and each source's
        response read on its own model, so none is read through another's self-subtraction
        lobes.  The model is linear in the sources (first order, Pueyo 2016), so the sum of
        the single models, which is the ``fm_image`` returned, is the joint pass' model.  It
        costs a reduction per source.  ``keep_singles`` returns the single models too, as
        ``'fm_singles'`` (one image per source, in order)."""
        from .products import fm_contrast_curve, fm_responses, fm_test_sources
        a_in, a_out = zone
        rin = max(float(a_in), self.fwhm)
        srcs = list(sources) if sources else fm_test_sources(rin, float(a_out), self.pxscale, contrast)
        srcs = [Source(s.rho, s.theta, contrast) for s in srcs]
        kfn, conv = self.reducer.matched_filter_kernel, self.reducer.angle_convention
        resp = None
        if one_at_a_time and len(srcs) > 1:
            calls = [lambda s=s, j=j: self._reduce(cfg, None, fm_sources=[s], tag=f"{tag}_s{j}")
                     for j, s in enumerate(srcs)]
            evs: List[EvalImages] = []
            with contextlib.closing(self._run_ordered(calls, self._reduction_window(len(cfg.selected)))) as stream:
                for _, res in stream:
                    if isinstance(res, BaseException):
                        raise res
                    evs.append(res)
            if any(e.fm_image is None for e in evs):
                return None
            resp = np.array([fm_responses(e.fm_image, [s], self.pxscale, self.fwhm, kernel_fn=kfn,
                                          angle_convention=conv, flatten=self.flatten_products)[0]
                             for e, s in zip(evs, srcs)])
            ev = evs[0]
            fm_image = np.sum([np.asarray(e.fm_image, float) for e in evs], axis=0)
        else:
            ev = self._reduce(cfg, None, fm_sources=srcs, tag=tag)
            if ev.fm_image is None:
                return None
            fm_image = ev.fm_image
        clean = ev.image if clean_img is None else clean_img
        cc = fm_contrast_curve(fm_image, clean, contrast, self.fwhm, self.pxscale, rin, float(a_out), srcs,
                               kernel_fn=kfn, angle_convention=conv, flatten=self.flatten_products,
                               known=self._known(), resp=resp, pixel_mask=self._pixel_mask())
        curve = {k: [None if not np.isfinite(v) else float(v) for v in np.atleast_1d(np.asarray(v_, float))]
                 for k, v_ in cc.items()}
        out = {"images": ev, "fm_image": fm_image, "clean": clean, "sources": srcs, "curve": curve,
               "one_at_a_time": resp is not None}
        if keep_singles and resp is not None:
            out["fm_singles"] = [np.asarray(e.fm_image, float) for e in evs]
        return out

    @staticmethod
    def _fm_section(curve: Optional[Dict[str, Any]], ia: int, contrast: float) -> List[str]:
        """The ``# KLIP-FM`` block of ``contrast_curve.txt`` (A §6.4): two comment lines
        then ``sep_arcsec  contrast_5sig`` rows (empty list when the curve has no points)."""
        if not curve:
            return []
        rows = [(r, c) for r, c in zip(curve.get("r_as") or [], curve.get("curve") or [])
                if r is not None and c is not None and np.isfinite(r) and np.isfinite(c) and c > 0]
        if not rows:
            return []
        L = [f"# KLIP-FM cross-check 5-sigma contrast  (annulus {ia+1}, clean forward-model pass at the winner "
             f"config, {len(rows)} test sources on the golden-angle spiral, contrast_inj={contrast:.3e})",
             "# sep_arcsec   contrast_5sig"]
        L += [f"{r:10.4f}   {c:12.4e}" for r, c in rows]
        return L

    # -- injection-recovery contrast curve -----------------------------------------
    def _rotation_deg(self, cfg: Config) -> Optional[float]:
        """The field rotation the configuration's references can span (deg): the largest PA
        range of the selected partitions' frames, capped by the largest ``anglemax`` among them.
        None when the reducer does not give its frames' angles."""
        pids = list(cfg.selected) if cfg.selected else [None]
        spans = []
        for pid in pids:
            try:
                ang = (self.reducer.frame_angles(pid) if isinstance(self.reducer, PartitionedReducer)
                       else self.reducer.frame_angles())
            except Exception:                 # noqa: BLE001
                ang = None
            if ang is not None and np.size(ang) > 1:
                spans.append(float(np.ptp(np.asarray(ang, float))))
        if not spans:
            return None
        rot = max(spans)
        am = []
        for pid in pids:
            v = (cfg.params_for(pid) if pid is not None else cfg.params).get("anglemax")
            if v is not None and np.isfinite(float(v)):
                am.append(float(v))
        return min(rot, max(am)) if am else rot

    def _rotation_note(self, cfg: Config, rlo: float, rhi: float) -> str:
        """Return how far the frames turn a source in the injection band, for a log line.

        Parameters
        ----------
        cfg : Config
            The configuration, whose selected partitions' frames count.
        rlo : float
            Inner edge of the injection band, in arcsec.
        rhi : float
            Outer edge of the injection band, in arcsec.

        Returns
        -------
        note : str
            ``" (the frames turn X deg, Y FWHM of arc at R\")"``, or an empty string when the reducer
            gives no angles.
        """
        try:                                  # a log line's detail, never a reason to fail the scan
            rot = self._rotation_deg(cfg)
            if rot is None or not np.isfinite(rot):
                return ""
            r_mid = 0.5 * (float(rlo) + float(rhi))
            arc = np.deg2rad(rot) * r_mid / self.pxscale / max(float(self.fwhm), 1e-9)
        except Exception:                     # noqa: BLE001
            return ""
        return f" (the frames turn {rot:.1f} deg, {arc:.1f} FWHM of arc at {r_mid:.2f}\")"

    def _grid_geometry(self, cfg: Config) -> Dict[str, Any]:
        """The contrast grid's measuring settings at ``cfg``: the metric's FWHM, pixel scale,
        angle convention and ring settings, the sidelobe half-width ``hw(r_px)`` (deg), the
        known companions and their arcs (:meth:`_contrast_grid`, :meth:`_grid_snr`)."""
        from . import contrast_grid as CG
        gc = self.cfg.contrast_grid
        metric = getattr(self.objective, "metric", None)

        def mget(k, dflt):
            v = getattr(metric, k, dflt) if metric is not None else dflt
            return dflt if v is None and dflt is not None else v
        fwhm, pxscale = float(mget("fwhm", self.fwhm)), float(mget("pxscale", self.pxscale))
        rot = self._rotation_deg(cfg)

        def hw(r_px: float) -> float:
            return CG.footprint_deg(r_px, fwhm, gc, rot)
        known = [(float(k[0]), float(k[1])) for k in self._known()]
        # the sidelobe rule (RunConfig.sidelobes) at this configuration's rotation: at least 4
        # noise apertures, the farthest from the source or the clean ring's where the arcs leave
        # fewer.  "off": the grid's own arcs (ContrastGridConfig.sidelobe, none by default), and
        # no S/N where they leave fewer than min_ring
        rule = self._sidelobe_rule(rotation_deg=rot if str(gc.sidelobe).lower() != "fixed" else float("nan"))
        return {"metric": metric, "mget": mget, "fwhm": fwhm, "pxscale": pxscale, "rot": rot, "hw": hw,
                "inner": float(mget("inner_fwhm", 1.0)) * fwhm,
                "conv": mget("angle_convention", None) or getattr(self.reducer, "angle_convention", "pa"),
                "known": known, "known_arcs": [(rk, tk, hw(rk / pxscale), gc.known_radial_fwhm) for rk, tk in known],
                # the aperture S/N takes the ring as the IDL contrast generators do, any 2 or more
                "rule": rule, "min_ring": (int(rule.min_apertures) if rule is not None else
                                           2 if str(gc.snr).lower() == "aperture" else int(mget("min_ring", 6))),
                "aperture": str(gc.snr).lower() == "aperture"}

    def _grid_snr(self, geo: Dict[str, Any], img: np.ndarray, r_px: float, theta: float,
                  clean: Optional[np.ndarray] = None) -> Tuple[float, Dict[str, Any]]:
        """Return the S/N the contrast grid measures for an injected source, and its details.

        The S/N is :func:`~klip_tpe.metrics.aperture_mawet_snr` or the matched-filter
        :func:`~klip_tpe.metrics.mawet_peak_snr`, with the noise ring leaving out the source, its
        sidelobes and the known companions and their arcs, under the sidelobe rule through
        :func:`~klip_tpe.metrics.sidelobe_snr`.  The matched filter reads the source at its position
        (``RunConfig.verify_position``), or for a run saved before 2026-11-25 at the metric's peak
        search.

        Parameters
        ----------
        geo : dict
            The grid's measuring settings (:meth:`_grid_geometry`).
        img : ndarray, shape (ny, nx)
            The injected image.
        r_px : float
            Separation of the source, in pixels.
        theta : float
            Angle of the source, in degrees.
        clean : ndarray or None, default None
            The clean image, which the sidelobe rule's ``"clean"`` mode reads.

        Returns
        -------
        snr : float
            The S/N, NaN where none.
        details : dict
            The measure's details for the source, ``nclean``, ``why`` and the ring's.
        """
        from .metrics import aperture_mawet_snr, sidelobe_snr
        from .verify import legacy_position
        gc, mget, metric = self.cfg.contrast_grid, geo["mget"], geo["metric"]
        img = np.asarray(img, float)
        pxscale, fwhm = geo["pxscale"], geo["fwhm"]
        rho = float(r_px) * pxscale
        rule = geo.get("rule")
        # an injection's position is given, so the matched-filter S/N reads it there
        # (RunConfig.verify_position), or for a run saved before 2026-11-25 at the metric's peak search
        sp = float(mget("search_px", 1.5)) if legacy_position(self._ring_rules()) else 0.0
        # the aperture S/N's exact apertures (ContrastGridConfig.aperture), or the whole pixels of a run
        # saved before 2026-11-25
        exact = str(getattr(gc, "aperture", "exact") or "exact").lower() == "exact"
        if rule is not None:
            if geo["aperture"]:
                kw: Dict[str, Any] = dict(excl_fwhm=float(mget("excl_fwhm", 1.5)), measure=aperture_mawet_snr,
                                          pixel_mask=self._pixel_mask(), exact=exact)
                cln = None if clean is None else np.asarray(clean, float)
            else:
                flat = bool(mget("flatten", False))
                kw = dict(kernel=metric.kernel(rho) if callable(getattr(metric, "kernel", None)) else None,
                          search_px=sp, excl_fwhm=float(mget("excl_fwhm", 1.5)),
                          declip_nsig=mget("declip_nsig", 6.0), declip_isolated=bool(mget("declip_isolated", False)),
                          band_fwhm=float(mget("band_fwhm", 0.6)),
                          penalty=str(mget("penalty", "geometric")), pixel_mask=mget("pixel_mask", None),
                          inner_fwhm=float(mget("inner_fwhm", 1.0)))
                if mget("coverage_mask", None) is not None:
                    kw["coverage_mask"] = mget("coverage_mask", None)
                img = radprof(img) if flat else img
                cln = None if clean is None else (radprof(np.asarray(clean, float)) if flat else np.asarray(clean, float))
            snr, det = sidelobe_snr(img, [rho], [theta], pxscale, fwhm, rule, img_clean=cln, known=geo["known"],
                                    angle_convention=geo["conv"], **kw)
            return float(snr[0]), dict(det[0])
        # sidelobe "off" (the IDL contrast generators): no arcs, the S/N's own keep-outs alone
        arcs = ([] if str(gc.sidelobe).lower() == "off" else
                [(rho, float(theta), geo["hw"](float(r_px)), max(gc.known_radial_fwhm, 1.0))] + geo["known_arcs"])
        if geo["aperture"]:
            snr, det = aperture_mawet_snr(img, [rho], [theta], pxscale, fwhm, excl_fwhm=float(mget("excl_fwhm", 1.5)),
                                          angle_convention=geo["conv"], known=geo["known"], excl_arcs=arcs,
                                          return_details=True, pixel_mask=self._pixel_mask(), exact=exact)
        else:
            kern = metric.kernel(rho) if callable(getattr(metric, "kernel", None)) else None
            im = radprof(img) if mget("flatten", False) else img
            snr, det = mawet_peak_snr(im, [rho], [theta], pxscale, fwhm, kernel=kern,
                                      search_px=sp, excl_fwhm=float(mget("excl_fwhm", 1.5)),
                                      known=geo["known"], declip_nsig=mget("declip_nsig", 6.0),
                                      declip_isolated=bool(mget("declip_isolated", False)),
                                      band_fwhm=float(mget("band_fwhm", 0.6)), min_ring=geo["min_ring"],
                                      penalty=str(mget("penalty", "geometric")), pixel_mask=mget("pixel_mask", None),
                                      inner_fwhm=float(mget("inner_fwhm", 1.0)), angle_convention=geo["conv"],
                                      return_details=True, excl_arcs=arcs, coverage_mask=mget("coverage_mask", None))
        return float(snr[0]), dict(det[0])

    def _contrast_grid(self, ia: int, cfg: Config, zone: Tuple[float, float],
                       fm_curve: Optional[Dict[str, Any]], curve: Optional[Dict[str, Any]],
                       clean_img: Optional[np.ndarray] = None) -> Optional[Dict[str, Any]]:
        """Annulus ``ia``'s injection-recovery contrast curve at the winner config ``cfg``
        (:mod:`klip_tpe.contrast_grid`): one injected source per reduction, each test position
        iterated on its contrast to the target S/N, the noise rings without the injected source,
        the known companions and their sidelobes.  The first guesses come from the KLIP-FM curve,
        else the validated one.  Writes ``contrast_grid.json`` (every position and trial),
        ``contrast_grid.txt`` (the curve) and a section of ``contrast_curve.txt``, and returns the
        curve (:func:`klip_tpe.contrast_grid.summarize`).  The positions of ``mode="random"`` come
        from :meth:`_side_rng`, so the run's generator stands where it did."""
        from . import contrast_grid as CG
        gc = self.cfg.contrast_grid
        if not gc.enabled:
            return None
        a_in, a_out = float(zone[0]), float(zone[1])
        geo = self._grid_geometry(cfg)
        fwhm, pxscale, rot, hw, known = geo["fwhm"], geo["pxscale"], geo["rot"], geo["hw"], geo["known"]
        seps = CG.separations_px(a_in, a_out, fwhm, gc, floor_px=max(geo["inner"], fwhm))
        if str(gc.mode).lower() == "random":
            positions = CG.random_positions(seps, gc.sep_step_fwhm * fwhm, gc.n_samples,
                                            self._side_rng("contrast_grid", ia))
        else:
            positions = CG.grid_positions(seps, gc.n_pa)
        for p in positions:
            for rk, tk in known:
                if CG.in_footprint(p.r_px, p.theta, rk / pxscale, tk, hw(rk / pxscale), gc.known_radial_fwhm * fwhm):
                    p.status, p.why = "excluded", "in a known companion's sidelobes"
                    break
        # first guesses: a 5-sigma curve already in hand, scaled to the target
        guide = None
        for cc in (fm_curve, curve):
            if cc and cc.get("r_as") and cc.get("curve"):
                r_ = np.array([np.nan if v is None else v for v in cc["r_as"]], float)
                c_ = np.array([np.nan if v is None else v for v in cc["curve"]], float)
                ok = np.isfinite(r_) & np.isfinite(c_) & (c_ > 0)
                if ok.any():
                    o = np.argsort(r_[ok])
                    guide = (r_[ok][o], np.log(c_[ok][o]))
                    break
        scale = float(gc.target_snr) / 5.0

        def start(p) -> float:
            if guide is None:
                return float(self.contrast) * scale
            return float(np.exp(np.interp(p.r_px * pxscale, guide[0], guide[1]))) * scale
        window = self._reduction_window(len(cfg.selected))

        def reduce_many(batch):
            calls = [lambda p=p, c=c: self._reduce(cfg, [Source(p.r_px * pxscale, p.theta, c)],
                                                   tag=f"a{ia+1}_cg{p.index}_{len(p.trials)}") for p, c in batch]
            with contextlib.closing(self._run_ordered(calls, window)) as stream:
                for _, res in stream:
                    yield res
        min_ring, aperture = geo["min_ring"], geo["aperture"]
        # no arcs: the angle is the 1.5 FWHM keep-out, not a sidelobe
        keepout = geo.get("rule") is None and str(gc.sidelobe).lower() == "off"

        def measure(res, p, c):
            snr, d = self._grid_snr(geo, res.image, p.r_px, p.theta, clean=clean_img)
            p.noise = d.get("fallback")
            if d.get("why"):
                return np.nan, str(d["why"])
            if int(d.get("nclean", 0)) < min_ring:
                return np.nan, _few_apertures(d, min_ring, hw(p.r_px), keepout=keepout)
            return snr, None
        t0 = time.time()
        n_test = sum(p.status != "excluded" for p in positions)
        self.log(f"  contrast grid: {n_test} position(s) on {seps.size} separation(s), one injection per reduction, "
                 f"S/N {gc.target_snr:g} +/- {100 * gc.precision:g} % ({'aperture' if aperture else 'matched-filter'} S/N, "
                 + _grid_ring_text(gc.sidelobe, geo.get("rule"), hw(float(np.median(seps))), float(np.median(seps)),
                                   fwhm, pxscale) + ")")
        positions, n_red = CG.run_grid(
            positions, start, reduce_many, measure, gc, log=self.log,
            stage=lambda s_: self.hb.stage(f"annulus {ia + 1} contrast grid: {s_}", write=False, annulus=ia))
        out = CG.summarize(positions, seps, pxscale, gc, [hw(r) for r in seps], n_red)
        out["rotation_deg"] = rot
        d = self._ann_dir(ia)
        _atomic_write(os.path.join(d, "contrast_grid.json"),
                      json.dumps(dict(out, positions=[p.to_dict(pxscale) for p in positions]), indent=1,
                                 default=_json_default))
        n_ok = sum(p.status in CG.STATUS_DONE for p in positions)
        hdr = (f"annulus {ia + 1}  injection-recovery {gc.target_snr:g}-sigma contrast  (one injection per reduction, "
               f"{n_test} positions, {gc.n_pa if str(gc.mode).lower() != 'random' else gc.n_samples} "
               f"{'per separation' if str(gc.mode).lower() != 'random' else 'random'}, S/N {gc.target_snr:g} +/- "
               f"{100 * gc.precision:g} %, {'aperture' if aperture else 'matched-filter'} S/N, median over position angle, "
               f"a blocked position counted above the settled ones)")
        rows = [(r, c, lo, hi, n_, np_, nb_, cs_) for r, c, lo, hi, n_, np_, nb_, cs_ in
                zip(out["r_as"], out["curve"], out["p16"], out["p84"], out["n"], out["n_pos"], out["n_blocked"],
                    out["curve_settled"])]
        with open(os.path.join(d, "contrast_grid.txt"), "w") as f:
            f.write(f"# {hdr}\n# sep_arcsec   contrast_median   p16   p84   n_settled   n_tested   n_blocked   "
                    f"median_settled\n")
            for r, c, lo, hi, n_, np_, nb_, cs_ in rows:
                f.write(f"{r:10.4f}   {np.nan if c is None else c:12.4e}   {np.nan if lo is None else lo:12.4e}   "
                        f"{np.nan if hi is None else hi:12.4e}   {n_:4d}   {np_:4d}   {nb_:4d}   "
                        f"{np.nan if cs_ is None else cs_:12.4e}\n")
        with open(os.path.join(d, "contrast_curve.txt"), "a") as f:
            f.write(f"# {hdr}\n# sep_arcsec   contrast_5sig\n")
            for r, c, *_ in rows:
                if c is not None:
                    f.write(f"{r:10.4f}   {c:12.4e}\n")
        self._durable_later(os.path.join(d, "contrast_grid.json"), os.path.join(d, "contrast_grid.txt"),
                            os.path.join(d, "contrast_curve.txt"))
        self.log(f"  contrast grid: {n_ok} of {n_test} position(s) settled in {n_red} reductions "
                 f"({time.time() - t0:.0f} s), {sum(out['n_blocked'])} blocked"
                 + (f", {out['n_excluded']} excluded for the known companions" if out["n_excluded"] else ""))
        # why positions failed, and where the noise came from instead of the ring beside the arcs
        failed = collections.Counter(str(p.why) for p in positions if p.status == "failed")
        for why, k in failed.most_common():
            self.log(f"  contrast grid: {k} position(s) failed: {why}")
        noise = collections.Counter(str(p.noise) for p in positions if p.noise and p.status in CG.STATUS_DONE)
        for how, k in noise.most_common():
            what = ("the clean reduction's ring" if how == "clean"
                    else f"the {min_ring} or more apertures farthest from the source"
                    + (", the known companions' arcs let in" if "known" in how else ""))
            self.log(f"  contrast grid: {k} settled position(s) measured on {what}: fewer than {min_ring} "
                     f"apertures were left beside the sidelobes")
        return out if n_ok else None

    def _fmkw(self, fm) -> Dict[str, Any]:
        """``fm=`` is passed to the objective only for a metric that asked for the
        forward model, so every other objective keeps its original signature."""
        return {"fm": fm} if getattr(self.objective.metric, "needs_fm", False) else {}

    def _fm_for(self, inj: Optional[EvalImages], clean: Optional[EvalImages] = None,
                cfg: Optional[Config] = None, sources: Optional[Sequence[Source]] = None) -> Dict[str, Any]:
        """The forward model to score this pair of reductions with.

        The analytic KLIP-FM image when the reducer produced one; otherwise the
        **numerical** forward model ``injected - clean``, which is the same quantity to
        first order (both reductions see the same data and the same configuration, so the
        speckle field cancels and what is left is the pipeline's response to the injected
        sources, self-subtraction and all).  That fallback is what gives a matched filter
        to the backends with no analytic FM -- this package's pyKLIP, VIP and spaceKLIP
        ones.  Both scoring calls of :meth:`Objective.score_search` get the *same* array, so
        the injected and clean terms are always filtered with identical kernels.

        With ``RunConfig.fmmf_fm_apertures`` and the configuration ``cfg`` the images were
        reduced with, also ``fm_at``, a :class:`klip_tpe.fmmf.FMTemplates` that makes this
        configuration's forward model of a source alone at each noise aperture the metric asks
        for (:meth:`_fm_passes`), at the contrast of ``sources``.  Both scoring calls share it,
        and with it the passes.
        """
        if not getattr(self.objective.metric, "needs_fm", False) or inj is None:
            return {}
        fm = getattr(inj, "fm_image", None)
        if fm is None and clean is not None and getattr(self.objective.metric, "fm_from_difference", True):
            a, b = np.asarray(inj.image, float), np.asarray(clean.image, float)
            if a.ndim == 2 and a.shape == b.shape:
                fm = a - b
        out: Dict[str, Any] = {"fm": fm}
        if (cfg is not None and fm is not None and getattr(self.objective.metric, "fm_apertures", False)
                and np.ndim(inj.image) == 2):
            from .fmmf import FMTemplates
            cs = [abs(float(s.contrast)) for s in (sources or []) if np.isfinite(s.contrast) and s.contrast]
            out["fm_at"] = FMTemplates(lambda srcs, cfg=cfg, clean=clean: self._fm_passes(cfg, srcs, clean),
                                       np.shape(inj.image), self.pxscale,
                                       contrast=float(np.median(cs)) if cs else float(self.contrast),
                                       angle_convention=getattr(self.reducer, "angle_convention", "pa"))
        return out

    def _fm_passes(self, cfg: Config, srcs: Sequence[Source], clean: Optional[EvalImages] = None
                   ) -> Iterator[Optional[np.ndarray]]:
        """One forward-model pass of ``cfg`` for each of ``srcs``, a source alone in each, as
        many at once as the reducer serves, yielded in order as they come: the KLIP-FM image of
        a clean reduction with that model source, or on a reducer without KLIP-FM the numerical
        forward model, the reduction with that source injected minus ``clean``.  None for a pass
        that failed or gave no image, and for every pass when there is neither KLIP-FM nor a
        clean image to subtract."""
        srcs = list(srcs)
        analytic = bool(getattr(self.reducer, "supports_fm", False))
        if not srcs or (not analytic and (clean is None
                                          or not getattr(self.objective.metric, "fm_from_difference", True))):
            for _ in srcs:
                yield None
            return
        if analytic:
            calls = [lambda s=s, j=j: self._reduce(cfg, None, fm_sources=[s], tag=f"fm_ap{j}")
                     for j, s in enumerate(srcs)]
        else:
            calls = [lambda s=s, j=j: self._reduce(cfg, [s], tag=f"fm_ap{j}_inj") for j, s in enumerate(srcs)]
        failed: List[BaseException] = []
        with contextlib.closing(self._run_ordered(calls, self._reduction_window(len(cfg.selected)))) as stream:
            for _, res in stream:
                img = None
                if isinstance(res, BaseException):
                    failed.append(res)
                elif analytic:
                    img = getattr(res, "fm_image", None)
                else:
                    a, b = np.asarray(res.image, float), np.asarray(clean.image, float)
                    img = a - b if a.ndim == 2 and a.shape == b.shape else None
                yield None if img is None else np.asarray(img, float)
        if failed:
            self.log(f"  FMMF: {len(failed)} of {len(srcs)} forward-model passes at the noise apertures failed "
                     f"({failed[0]!r}), and those apertures take their neighbors' models")

    def _score_stack(self, stack: Optional[np.ndarray], parts, sources,
                     fm_stack: Optional[np.ndarray] = None) -> Dict[str, Optional[float]]:
        """Each partition's own raw S/N, ``score_raw`` on its image.  The search has not called
        it since 2026-10-25 (:attr:`EvalRecord.partition_snr`), and it stays for scripts."""
        out: Dict[str, Optional[float]] = {}
        if stack is None:
            return out
        for i, (pid, img) in enumerate(zip(parts, stack)):
            try:
                fm = None if fm_stack is None or i >= len(fm_stack) else fm_stack[i]
                r = self.objective.score_raw(img, sources, **self._fmkw(fm))
                out[str(pid)] = None if not np.isfinite(r.score) else float(r.score)
            except Exception:
                out[str(pid)] = None
        return out

    def _project(self, x: np.ndarray, is_random: bool, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Return a proposal as the search records it: sanitized, projected and folded.

        Parameters
        ----------
        x : ndarray, shape (ndim,)
            The proposal.
        is_random : bool
            Whether it was drawn at random rather than proposed by the model.
        rng : numpy.random.Generator or None, default None
            The generator the projection draws from, None for the run's, a card lane's own under
            ``--gpu-place side`` (:meth:`_search_lanes`).

        Returns
        -------
        x : ndarray, shape (ndim,)
            The point.
        """
        x = self.space.sanitize(x)
        fold = bool(getattr(self.cfg, "fold_equivalent", False))
        if self.space.project is not None or fold:
            zone = self._zone(self.ia, self.space.decode(x)) if self.cfg.opt_width else self._annulus(self.ia)
            if self.space.project is not None:
                x = self.space.project(x, self.space, rng=self.rng if rng is None else rng, is_random=is_random,
                                       zone=zone)
                x = self.space.sanitize(x)
            if fold:
                x = self.space.sanitize(self._fold(x, zone))
        return x

    def _fold(self, x: np.ndarray, zone) -> np.ndarray:
        """Record a proposal at one point of the configurations that reduce as it does (``RunConfig.fold_equivalent``).

        The high-pass widths that give one boxcar go to one of them (:func:`~klip_tpe.feasibility.fold_highpass`)
        where every partition's high-pass is this package's, and a ``k_klip`` past the references the
        configuration leaves goes to their number (:func:`~klip_tpe.feasibility.fold_k_klip`) where the reducer
        counts them.  A user's note of 2026-11-28 (FLIP) found tutorial 03's searches spending evaluations on
        such configurations.

        Parameters
        ----------
        x : ndarray, shape (ndim,)
            The point, sanitized and projected.
        zone : sequence of 2 floats or None
            The annulus' inner and outer radii, in pixels.

        Returns
        -------
        x : ndarray, shape (ndim,)
            The point folded.
        """
        from .feasibility import fold_highpass, fold_k_klip
        if bool(getattr(self.reducer, "highpass_boxcar", False)):
            x = fold_highpass(x, self.space)
        fn = getattr(self.reducer, "reference_pool", None)
        if callable(fn):
            if not isinstance(self.reducer, PartitionedReducer):
                def fn(pid, params, outrad, _f=fn):
                    return _f(params, outrad)
            x = fold_k_klip(x, self.space, fn, zone)
        return x

    # -- k handling ------------------------------------------------------------
    def _with_k(self, cfg: Config, k: int) -> Config:
        params = dict(cfg.params, k_klip=k)
        per = {p: dict(d, k_klip=k) for p, d in cfg.per_partition.items()}
        x = cfg.x.copy()
        for i in self.space.dims_of_base("k_klip"):
            x[i] = self.space.params[i].sanitize(k)
        return Config(params, per, cfg.selected, x)

    def _with_k_map(self, cfg: Config, kmap: Dict[Any, int]) -> Config:
        """Per-partition k (``kpn``); the global ``k_klip`` becomes the rounded median."""
        km = {str(p): int(v) for p, v in kmap.items() if v is not None}
        per = {}
        for p, d in cfg.per_partition.items():
            per[p] = dict(d, k_klip=km[str(p)]) if str(p) in km else dict(d)
        vals = [km[str(p)] for p in cfg.selected if str(p) in km] or list(km.values())
        params = dict(cfg.params, k_klip=int(max(round(float(np.median(vals))), 1)) if vals else cfg.params.get("k_klip"))
        x = cfg.x.copy()
        for i in self.space.dims_of_base("k_klip"):
            p = self.space.params[i]
            if p.partition is not None and str(p.partition) in km:
                x[i] = p.sanitize(km[str(p.partition)])
            elif p.partition is None and vals:
                x[i] = p.sanitize(params["k_klip"])
        return Config(params, per, cfg.selected, x)

    def _apply_k_flag(self, cfg: Config, k_hist) -> Config:
        """Re-apply the k recorded in a history flag (scan modes only)."""
        if self.cfg.k_mode not in SCAN_MODES:
            return cfg
        if isinstance(k_hist, dict):
            return self._with_k_map(cfg, k_hist)
        if isinstance(k_hist, (int, float)) and np.isfinite(k_hist) and k_hist >= 1:
            return self._with_k(cfg, int(k_hist))
        return cfg

    def _k_scan_max(self) -> int:
        kmax = int(self.cfg.k_scan_max)
        dims = self.space.dims_of_base("k_klip")
        if len(dims):
            kmax = min(kmax, int(max(self.space.params[i].hi for i in dims)))
        return max(kmax, 1)

    @staticmethod
    def _nanmean_stack(stack: np.ndarray, w: Optional[np.ndarray] = None) -> np.ndarray:
        stack = np.asarray(stack, float)
        w = np.ones(stack.shape[0]) if w is None else np.asarray(w, float)
        fin = np.isfinite(stack)
        num = np.tensordot(w, np.where(fin, stack, 0.0), axes=(0, 0))
        den = np.tensordot(w, fin.astype(float), axes=(0, 0))
        return num / np.where(den > 0, den, np.nan)

    def _pnkpick(self, stack: np.ndarray, weights: Optional[np.ndarray], sources: Sequence[Source],
                 cstack: Optional[np.ndarray] = None, scan: Optional[EvalImages] = None,
                 cscan: Optional[EvalImages] = None) -> Tuple[List[int], Dict[str, Any]]:
        """``near2m_pnkpick``: per-partition k over a ``(npart, nk, ny, nx)`` scan cube.
        Init = each partition's standalone argmax, then two passes of greedy coordinate
        ascent on the combined image's median raw metric.  Returns 1-based k per
        partition and the S/N-vs-k curves.  With ``scan`` (and ``cscan``), each partition
        takes its weight at each pixel at its k (:meth:`EvalImages.partition_weights`)."""
        npart, nk = stack.shape[:2]
        w = np.ones(npart) if weights is None else np.asarray(weights, float)

        def med(img, cl=None):
            try:
                return float(self.objective.score_raw(img, sources, cl).score)
            except Exception:
                return np.nan

        snrk = np.full((npart, nk), np.nan)
        kk = []
        for j in range(npart):
            for k in range(nk):
                snrk[j, k] = med(stack[j, k], None if cstack is None else cstack[j, k])
            kk.append(int(np.nanargmax(snrk[j])) if np.any(np.isfinite(snrk[j])) else nk // 2)

        def comb(kidx, cube, ev=None):
            imgs = np.stack([cube[j, kidx[j]] for j in range(npart)])
            if ev is None or ev.weight_maps is None:
                return self._nanmean_stack(imgs, w)
            from .reducer import combine_stack
            return combine_stack(imgs, np.stack([np.broadcast_to(np.asarray(ev.partition_weights(j, kidx[j]), float),
                                                                 imgs.shape[1:]) for j in range(npart)]))

        for _ in range(2):
            for j in range(npart):
                bk, bs = kk[j], -np.inf
                for k in range(nk):
                    kk[j] = k
                    s = med(comb(kk, stack, scan), None if cstack is None else comb(kk, cstack, cscan))
                    if np.isfinite(s) and s > bs:
                        bs, bk = s, k
                kk[j] = bk
        return [k + 1 for k in kk], {"snrk_pn": snrk.tolist()}

    def _kscan_pick(self, cfg: Config, sources: Sequence[Source], tag: str) -> Tuple[Config, Any, Dict[str, Any]]:
        """Per-eval k-scan (A §5.9 b/d): returns the config with the chosen k(s), the
        ``k_used`` value (int, or ``{pid: k}`` for ``k_mode='scan'`` on partitions) and
        diagnostics (``kbest``, ``kpn``, the scan curve)."""
        kmax = self._k_scan_max()
        cfgk = self._with_k(cfg, kmax)
        calls = [lambda: self._reduce(cfgk, sources, k_scan=True, tag=tag + "_scan")]
        if self._metric_reads_clean():
            calls.append(lambda: self._reduce(cfgk, None, k_scan=True, tag=tag + "_cscan"))
        got = [r for _, r in self._run_ordered(calls, len(calls) if self._parallel_reducer() else 1)]
        for r in got:                                  # the first failure, in the old order
            if isinstance(r, BaseException):
                raise r
        scan, cscan = got[0], (got[1] if len(got) > 1 else None)
        nk = int(scan.image.shape[0])
        info: Dict[str, Any] = {}
        stack = scan.stack
        if (self.cfg.k_mode == "scan" and stack is not None and stack.ndim == 4 and stack.shape[0] >= 1
                and scan.partitions is not None):
            kk, extra = self._pnkpick(stack, scan.weights, sources, None if cscan is None else cscan.stack,
                                      scan=scan, cscan=cscan)
            kmap = {str(p): int(k) for p, k in zip(scan.partitions, kk)}
            cfg = self._with_k_map(cfg, kmap)
            k_used: Any = {str(p): kmap[str(p)] for p in cfg.selected if str(p) in kmap}
            info.update(extra, kpn=k_used, kbest=int(cfg.params.get("k_klip") or 1))
        else:
            sc = [self.objective.score_raw(scan.image[k], sources, None if cscan is None else cscan.image[k]).score
                  for k in range(nk)]
            kbest = int(np.nanargmax(sc)) + 1 if np.any(np.isfinite(sc)) else max(1, nk // 2)
            cfg = self._with_k(cfg, kbest)
            k_used = kbest
            info.update(kbest=kbest, snrk=[None if not np.isfinite(v) else float(v) for v in sc])
        return cfg, k_used, info

    # -- evaluation ------------------------------------------------------------
    def _draw_sources(self, cfg: Config, contrast: float, rng: Optional[np.random.Generator] = None) -> List[Source]:
        """Return the sources one evaluation of a configuration injects when the caller supplies none.

        Each evaluation draws afresh, from the band the configuration defines.  With ``opt_width`` that band is
        the configuration's own mid-radius, which is why freezing is meaningless there and stays off.  The
        non-default ``fixed_sources`` returns the annulus' frozen set instead, which draws nothing.

        Parameters
        ----------
        cfg : Config
            The configuration.
        contrast : float
            The sources' contrast.
        rng : numpy.random.Generator or None, default None
            The generator to draw from, None for the run's (:attr:`rng`), a card lane's own under
            ``--gpu-place side`` (:meth:`_search_lanes`).

        Returns
        -------
        sources : list of Source
            The sources, ``n_sources`` of the annulus.
        rng : numpy.random.Generator
            The generator drawn from, moved on, unless the sources are the frozen set.
        """
        if self.cfg.fixed_sources and not self.cfg.opt_width:
            return self.search_sources(self.ia, contrast)
        rlo, rhi = self._band(self.ia, cfg)
        return self.sampler.sample(self._nsrc(self.ia), rlo, rhi, self.rng if rng is None else rng, contrast)

    def _kscan_active(self) -> bool:
        """Each evaluation picks its own k by a k-scan (``k_mode`` scan / scan_rescore)."""
        return bool(self.cfg.k_mode in SCAN_MODES and getattr(self.reducer, "supports_kscan", False))

    def _needs_clean(self, raw_only: bool = False) -> bool:
        """Tell whether a score needs the clean reduction of its configuration.

        Parameters
        ----------
        raw_only : bool, default False
            Whether the score is the injected image's alone, with no clean term subtracted.

        Returns
        -------
        needs : bool
            True when the objective subtracts the clean term (unless ``raw_only``) or the metric
            reads the clean image (:meth:`_metric_reads_clean`).
        """
        return bool((self.objective.needs_clean and not raw_only) or self._metric_reads_clean())

    def _metric_reads_clean(self) -> bool:
        """Tell whether the metric reads the clean image on every call.

        Returns
        -------
        reads : bool
            True for a difference metric (``needs_clean``) and for one that reads its noise on the
            clean image (``wants_clean``).
        """
        m = self.objective.metric
        return bool(getattr(m, "needs_clean", False) or getattr(m, "wants_clean", False))

    # -- reductions in flight ----------------------------------------------------
    def _parallel_reducer(self) -> bool:
        """Whether the reducer can serve several reductions at once (a partitioned reducer
        with a worker budget of 2 or more)."""
        return getattr(self.reducer, "max_workers", 1) >= 2

    def _reduction_window(self, n_sel: Optional[int] = None) -> int:
        """How many independent reductions to keep in flight: enough partition jobs to fill
        the reducer's worker slots, the free cards' workers among them outside the search
        (:meth:`_card_free_on`), plus one so the next is queued while a result is being
        scored.  1 on a serial reducer."""
        if not self._parallel_reducer():
            return 1
        slots = int(getattr(self.reducer, "job_slots", lambda: 2)() or 2)
        if self._card_free_on():
            # a card with a worker free takes a job waiting for the CPU workers, so their slots count too
            try:
                per = max(int(getattr(self.reducer, "card_workers", 1) or 1), 1)
                slots += per * len(self.reducer.card_shares_start())
            except (TypeError, ValueError):
                pass
        n = max(int(n_sel or len(getattr(self.reducer, "reducers", {}) or {}) or 1), 1)
        return max(2, -(-slots // n) + 1)

    def _memory_note(self) -> None:
        """The reducer's line on its worker processes' memory, when it has one (Linux):
        what a pool of this size needs, for choosing ``--workers`` / ``--threads-per-job``."""
        note = getattr(self.reducer, "memory_note", None)
        line = self._guard("worker memory", note) if callable(note) else None
        if line:
            self.log(f"  {line}")

    def _start_workers(self) -> None:
        """Start the reducer's worker processes, if it has any, from this thread.  A forked
        worker inherits every lock the parent's other threads held at the fork, held, so
        the pool is started before any reduction thread exists (and, from :meth:`run`,
        before the heartbeat thread).  Starting it again is a no-op."""
        start = getattr(self.reducer, "start_workers", None)
        if callable(start):
            self._guard("worker pool", start)

    def _run_ordered(self, calls: Sequence[Callable[[], Any]], window: int):
        """Run ``calls`` (no-argument callables, each one reduction) with at most ``window``
        in flight, and yield ``(i, result)`` in the order given.  A call that raises yields
        its exception as the result, so the caller decides what a failure means.  The
        reductions are pure functions of their arguments, so the schedule changes when
        they finish, never what they return.  Waiting services the live window."""
        calls = list(calls)
        if window <= 1 or len(calls) <= 1:
            for i, fn in enumerate(calls):
                try:
                    res = fn()
                except Exception as exc:          # noqa: BLE001 - handed to the caller
                    res = exc
                yield i, res
            return
        import concurrent.futures as _cf
        from .parallel import pump_wait
        self._start_workers()
        ex = _cf.ThreadPoolExecutor(max_workers=min(int(window), len(calls)), thread_name_prefix="klip-red")
        finished = False
        try:
            futs: Dict[int, Any] = {}
            nxt = 0
            for i in range(len(calls)):
                while nxt < len(calls) and nxt - i < window:
                    futs[nxt] = ex.submit(calls[nxt])
                    nxt += 1
                f = futs.pop(i)
                try:
                    res = pump_wait([f])[0]
                except Exception as exc:          # noqa: BLE001
                    res = exc
                yield i, res
            finished = True
        finally:
            # left early (an interrupt, a caller that has what it needs): drop what has not
            # started instead of waiting for it
            ex.shutdown(wait=finished, cancel_futures=not finished)

    def evaluate(self, x: np.ndarray, phase: str, contrast: Optional[float] = None,
                 sources: Optional[Sequence[Source]] = None, raw_only: bool = False,
                 tag: str = "eval", clean: Optional[EvalImages] = None
                 ) -> Tuple[EvalRecord, EvalImages, Optional[EvalImages]]:
        """Reduce + score one (already projected) vector.

        Sources are drawn fresh for this evaluation, as ``optimize_near_2_tpe`` does: the
        radial ladder is deterministic for the annulus, the azimuth anchor is not.  The
        caller may supply its own instead (calibration, validation and param-verify all do),
        and the non-default ``fixed_sources`` freezes them for the annulus instead.

        ``clean``: this configuration's clean reduction, already made.  Only the injected
        image is then reduced.  The draws of one averaged trial share it
        (:meth:`evaluate_mean`): the clean image depends on the configuration alone, never
        on where the sources went.  Ignored in the k-scan modes, where every evaluation
        picks its own k and so reduces its own clean image.
        """
        t0 = time.time()
        contrast = self.contrast if contrast is None else float(contrast)
        cfg = self.space.decode(x)
        if sources is None:
            sources = self._draw_sources(cfg, contrast)
        else:
            sources = [Source(s.rho, s.theta, contrast) for s in sources]
        k_used = None
        given_clean, clean = clean, None
        kinfo: Dict[str, Any] = {}
        sr = None
        why = None
        try:
            if self._kscan_active():
                given_clean = None
                cfg, k_used, kinfo = self._kscan_pick(cfg, sources, tag)
                # re-score at the chosen k(s) on fresh positions, as IDL does: its k-scan
                # picks on one set (inj_rho/inj_theta) and then draws hrho/htheta for the
                # re-score reduction, so the scan's selection bias does not carry into the
                # recorded score.  Only the non-default fixed_sources keeps the one set.
                if not self.cfg.fixed_sources:
                    rlo, rhi = self._band(self.ia, cfg)
                    sources = self.sampler.sample(self._nsrc(self.ia), rlo, rhi, self.rng, contrast)
            need_clean = self._needs_clean(raw_only)
            t_reduced = None
            if need_clean and given_clean is not None:
                inj = self._reduce(cfg, sources, tag=tag + "_inj")
                clean = given_clean
            elif need_clean and getattr(self.reducer, "max_workers", 1) >= 2:
                # injected and clean reductions concurrently (IDL: clean on the 2nd worker per night)
                import concurrent.futures as _cf
                from .parallel import pump_wait
                with _cf.ThreadPoolExecutor(max_workers=2, thread_name_prefix="klip-eval") as ex:
                    f_inj = ex.submit(self._reduce, cfg, sources, tag=tag + "_inj")
                    f_cln = ex.submit(self._reduce, cfg, None, tag=tag + "_clean")
                    inj, clean = pump_wait([f_inj, f_cln])
            else:
                inj = self._reduce(cfg, sources, tag=tag + "_inj")
                if need_clean:
                    clean = self._reduce(cfg, None, tag=tag + "_clean")
            t_reduced = time.time()
            sr = self._score_images(inj, clean, sources, raw_only, cfg=cfg)
            failed = False
        except Exception as exc:  # a failed reduction scores as failed, never as a stale image
            self.log(f"  evaluation failed: {exc!r}")
            inj = EvalImages(np.full((2, 2), np.nan))
            sr = None
            failed = True
            why = _error_why(exc)
            t_reduced = time.time()
        rec = self._eval_record(cfg, phase, contrast, sources, inj, sr, failed, k_used, kinfo, t0, t_reduced,
                                why=why, clean=clean)
        return rec, inj, clean

    def _score_images(self, inj: EvalImages, clean: Optional[EvalImages], sources: Sequence[Source],
                      raw_only: bool = False, cfg: Optional[Config] = None):
        """The objective on one injected image (and the clean one), as :meth:`evaluate`
        scores it.  ``cfg``: the configuration the images were reduced with, for the
        forward-model passes at the noise apertures (``RunConfig.fmmf_fm_apertures``)."""
        fmkw = self._fm_for(inj, clean, cfg=cfg, sources=sources)
        if raw_only:
            return self.objective.score_raw(inj.image, sources, None if clean is None else clean.image, **fmkw)
        return self.objective.score_search(inj.image, sources, None if clean is None else clean.image, **fmkw)

    def _eval_record(self, cfg: Config, phase: str, contrast: float, sources: Sequence[Source],
                     inj: EvalImages, sr, failed: bool, k_used: Any = None,
                     kinfo: Optional[Dict[str, Any]] = None, t0: Optional[float] = None,
                     t_reduced: Optional[float] = None, why: Optional[str] = None,
                     clean: Optional[EvalImages] = None) -> EvalRecord:
        """Return the record of one scored, or failed, evaluation.

        A record without a score says why in ``meta['why']``, ``why`` for a failed one (the error) and the
        objective's reason for a NaN score.  The partitions the cards reduced go into ``meta['card']``, and on
        several cards each one's card into ``meta['card_index']``.  The frame crop of each partition, and why
        one kept the full frames, go into ``meta['frame_crop']`` and ``meta['frame_crop_note']``
        (:func:`_crop_notes`).  The injected reduction's jobs by where they ran go into ``meta['job']``, and the
        clean reduction's into ``meta['job_clean']`` (:func:`_job_seconds`).

        Parameters
        ----------
        cfg : Config
            The configuration.
        phase : str
            The phase.
        contrast : float
            The contrast injected.
        sources : sequence of Source
            The sources injected.
        inj : EvalImages
            The injected images.
        sr : object or None
            The score's result, with ``score``, ``raw_score`` and ``per_source``, None for a failed one.
        failed : bool
            Whether the evaluation failed.
        k_used : object or None, default None
            The KL modes used, None to take them from the configuration.
        kinfo : dict or None, default None
            The k-scan's choice, ``kbest`` and ``kpn``.
        t0 : float or None, default None
            When its reductions were dispatched, None for now.
        t_reduced : float or None, default None
            When the last of them was back.
        why : str or None, default None
            Why a failed evaluation failed.
        clean : EvalImages or None, default None
            The clean images, whose crop notes join the injected images'.

        Returns
        -------
        record : EvalRecord
            The record.
        """
        kinfo = kinfo or {}
        t0 = time.time() if t0 is None else t0
        if k_used is None:
            k_used = cfg.params.get("k_klip")
            if cfg.per_partition:
                k_used = {str(p): cfg.per_partition[p].get("k_klip") for p in cfg.selected}
        meta = {"failed": failed, "selected": [str(s) for s in cfg.selected],
                "zone": list(self._zone(self.ia, cfg)),
                "angle_convention": str(getattr(self.reducer, "angle_convention", "pa")),
                "t_dispatch": float(t0)}
        if failed:
            meta["why"] = why or "error"
        elif sr is not None and not np.isfinite(sr.score):
            meta["why"] = getattr(sr, "why", None) or "score not finite"
        if kinfo:
            meta["kbest"] = kinfo.get("kbest")
            if "kpn" in kinfo:
                meta["kpn"] = kinfo["kpn"]
        # the partitions the card workers reduced (PartitionedReducer.card_share), and on several
        # cards which card each went to
        on_card = [str(p) for p, m in (getattr(inj, "meta", None) or {}).items()
                   if isinstance(m, dict) and m.get("card")]
        if on_card:
            meta["card"] = on_card
            which = {str(p): int(m.get("card_index") or 0) for p, m in (getattr(inj, "meta", None) or {}).items()
                     if isinstance(m, dict) and m.get("card")}
            if any(which.values()):
                meta["card_index"] = which
        meta.update(_crop_notes(getattr(inj, "meta", None), getattr(clean, "meta", None)))
        # each side's seconds and cost, for a card's cost model fitted trial by trial (a user's note of 2026-12-05)
        for key, imgs in (("job", inj), ("job_clean", clean)):
            jobs = _job_seconds(getattr(imgs, "meta", None))
            if jobs:
                meta[key] = jobs
        rec = EvalRecord(
            annulus=self.ia, index=-1, phase=phase, x=[float(v) for v in cfg.x], config=cfg.to_dict(),
            sources=[s.as_tuple() for s in sources],
            score=None if (failed or not np.isfinite(sr.score)) else float(sr.score),
            raw_score=None if failed else (None if not np.isfinite(sr.raw_score) else float(sr.raw_score)),
            per_source=[] if failed else [None if not np.isfinite(v) else float(v) for v in sr.per_source],
            raw_per_source=[] if failed else [None if not np.isfinite(v) else float(v) for v in sr.raw_per_source],
            clean_per_source=None if (failed or sr.clean_per_source is None)
            else [None if not np.isfinite(v) else float(v) for v in sr.clean_per_source],
            partition_snr={},          # the combined score only (EvalRecord.partition_snr)
            k_used=k_used, contrast=contrast, wall_s=time.time() - t0, meta=meta,
            reduce_s=None if t_reduced is None else float(t_reduced - t0))
        return rec

    def replay_draws(self, recorded) -> None:
        """From now on, inject ``recorded`` draws in order wherever this runner would draw
        fresh positions (search, validation, remeasurement), so a configuration can be
        re-scored on other frames at the same injections.  ``recorded``: a list of draws,
        each ``[(rho, theta[, contrast]), ...]`` -- ``library_ablation.json``'s ``draws``, an
        evaluation's ``meta['draw_sources']``, a validation row's ``trial_sources``.  The
        injected contrast is the runner's.  See :class:`~klip_tpe.positions.ReplaySampler`."""
        from .positions import ReplaySampler
        base = getattr(self.sampler, "base", None) if isinstance(self.sampler, ReplaySampler) else self.sampler
        self.sampler = ReplaySampler(recorded, base=base)

    def evaluate_mean(self, x: np.ndarray, phase: str, tag: str = "eval",
                      n: Optional[int] = None, on_draw=None
                      ) -> Tuple[EvalRecord, EvalImages, Optional[EvalImages]]:
        """:meth:`evaluate` repeated on ``n`` fresh source draws, scored as their MEAN.

        One trial, one history entry: the draws are an estimator of this configuration's
        score, not separate configurations.  Appending them individually would let the
        optimizer read one trial as ``n`` and would triple the apparent budget.

        The returned record carries the MEAN in ``score`` / ``raw_score`` and everything
        positional -- ``sources``, ``per_source``, the images -- from the LAST draw, which is
        what the panel then shows.  So the panel is one real measurement and the number
        beside it is the average of ``n``; ``meta['draw_scores']`` and ``meta['draw_sd']``
        record the spread so the run reports its own noise as it goes.

        The clean image is reduced ONCE per trial and shared by its draws: it depends on the
        configuration, not on where the sources went, so reducing it per draw only repeated
        it -- ``2n`` reductions where ``n + 1`` do (6 where 4 do at ``n = 3``).  Every draw's
        positions are drawn first, in order, by the same generator calls the per-draw loop
        made, so positions and scores are the ones that loop produced.  On a parallel
        reducer the clean and all ``n`` injected reductions then go out together, one round
        (``(n + 1) x partitions`` jobs), and each draw is scored, in order, as soon as its
        image and the clean are back.  The schedule changes when a reduction finishes, not
        what it returns.  The k-scan modes keep the per-draw loop: each draw picks its own k
        there, and with it its own clean image.
        """
        n = int(self.cfg.n_remeasure if n is None else n)
        if n <= 1:
            return self.evaluate(x, phase, tag=tag)
        if not self.SHARE_CLEAN or self._kscan_active():
            return self._evaluate_draws_each(x, phase, tag, n, on_draw)
        t0 = time.time()
        cfg = self.space.decode(x)
        draws = [self._draw_sources(cfg, self.contrast) for _ in range(n)]
        back: List[float] = []
        stream = self._run_ordered(self._scored_calls(self._timed(self._trial_calls(cfg, draws, tag), back), draws),
                                   len(draws) + 1 if self._parallel_reducer() else 1)
        try:
            return self._trial_finish(x, cfg, phase, tag, draws, stream, on_draw, t0, back=back)
        finally:
            stream.close()

    @staticmethod
    def _timed(calls: Sequence[Callable[[], Any]], back: List[float]) -> List[Callable[[], Any]]:
        """``calls``, each noting in ``back`` when it returned: when its reduction was back."""
        def one(fn):
            def run():
                try:
                    return fn()
                finally:
                    back.append(time.time())
            return run
        return [one(fn) for fn in calls]

    def _trial_calls(self, cfg: Config, draws: Sequence[Sequence[Source]], tag: str,
                     shares: Optional[Sequence[float]] = None, lane: Optional[int] = None) -> List[Callable[[], Any]]:
        """Return the reductions of one trial, in the order :meth:`_trial_finish` reads them.

        They are the clean image, when the objective needs one, then each draw's injected image, tagged as
        the per-draw evaluations named them (a single draw as :meth:`evaluate` does).  A trial of a lane
        (:meth:`_search_lanes`) goes, clean image and all, to its lane's card or to the CPU workers.  Under
        whole trials (:meth:`_card_place`) the trial goes, clean image and all, to the card or the CPU workers
        its tag picks (:func:`klip_tpe.parallel.card_trial_pick`).  :attr:`_card_trial_card` keeps where it
        went for its record.  Otherwise the injected images may go to the cards, each carrying the trial's
        injected tags, over which the cards' ``"trial"`` rule counts the shares.  Under the automatic share
        the trial's shares go with it, and :attr:`_card_trial_shares` keeps them for its record.

        Parameters
        ----------
        cfg : Config
            The trial's configuration.
        draws : sequence of sequence of Source
            Each draw's sources.
        tag : str
            The trial's tag, such as ``"a1_e12"``.
        shares : sequence of float or None, default None
            Each card's share for the trial, as a resumed trial in flight recorded it.  None takes the
            automatic share now (:meth:`_card_shares_now`).
        lane : int or None, default None
            The lane the trial goes out on under ``--gpu-place side``, its card counted from 0 or -1 for the
            CPU workers, None to place it by the shares.

        Returns
        -------
        calls : list of callable
            One function per reduction, each returning its :class:`EvalImages`.
        """
        one = len(draws) == 1
        calls: List[Callable[[], Any]] = []
        ctag = (f"{tag}_clean" if one else f"{tag}_d1_clean") if self._needs_clean() else None
        # the injected draws' tags: the trial the card's share is counted over
        itags = [f"{tag}_inj"] if one else [f"{tag}_d{j + 1}_inj" for j in range(len(draws))]
        # the automatic share goes out with the trial, which keeps it (the record, a resume), and a
        # reproduced trial goes out with the shares it was recorded with.  A lane's trial carries none
        if lane is not None:
            shares, where = None, int(lane)
        else:
            if shares is None and getattr(self, "_repro", None) is not None:
                shares = self._repro.shares_for_tag(tag)
            shares = list(shares) if shares is not None else self._card_shares_now()
            if shares is not None:
                self._card_trial_shares[tag] = shares
            where = self._card_trial_where(tag, shares)
        if where is None:                         # each trial's injected draws shared out
            if ctag is not None:
                calls.append(lambda: self._reduce(cfg, None, tag=ctag))
            for d, itag in zip(draws, itags):
                srcs = [Source(s.rho, s.theta, self.contrast) for s in d]
                calls.append(lambda srcs=srcs, itag=itag: self._reduce(cfg, srcs, tag=itag, card=True,
                                                                       card_group=itags, card_shares=shares))
            return calls
        # the whole trial on one card, all of the card's share of it, or on the CPU workers
        self._card_trial_card[tag] = where
        n_cards = len(shares) if shares is not None else len(self.reducer.card_shares_start())
        card = {} if where < 0 else {
            "card": True, "card_group": ([ctag] if ctag is not None else []) + itags,
            "card_shares": [100.0 if k == where else 0.0 for k in range(n_cards)]}
        if ctag is not None:
            calls.append(lambda: self._reduce(cfg, None, tag=ctag, **card))
        for d, itag in zip(draws, itags):
            srcs = [Source(s.rho, s.theta, self.contrast) for s in d]
            calls.append(lambda srcs=srcs, itag=itag: self._reduce(cfg, srcs, tag=itag, **card))
        return calls

    def _trial_finish(self, x: np.ndarray, cfg: Config, phase: str, tag: str,
                      draws: Sequence[Sequence[Source]], stream, on_draw, t0: float, combine: bool = True,
                      back: Optional[List[float]] = None
                      ) -> Tuple[EvalRecord, EvalImages, Optional[EvalImages]]:
        """Score one trial from the stream of its reductions, draw by draw, in order.

        Failures behave as the per-draw schedule did.  A draw whose injected reduction fails is a failed
        draw.  When the clean reduction fails, draw 1 fails with it and the later draws reduce their own
        clean images, one draw at a time.  Either way the trial takes exactly its own reductions off
        ``stream``, which a concurrent batch shares between its proposals.  The record carries the shares the
        trial went out with, under the automatic share (``meta['card_shares']``), and under whole trials
        the card it went to, -1 for the CPU workers (``meta['trial_card']``).

        Parameters
        ----------
        x : ndarray
            The trial's vector.
        cfg : Config
            Its configuration.
        phase : str
            Its phase, such as "tpe".
        tag : str
            Its tag.
        draws : sequence of sequence of Source
            Each draw's sources.
        stream : iterator
            The results of :meth:`_run_ordered` over :meth:`_trial_calls`, ``(index, result)``.
        on_draw : callable or None
            Function ``on_draw(j, n, record, injected, clean)`` called for each draw.
        t0 : float
            When its reductions were dispatched.
        combine : bool, default True
            Whether to average the draws (:meth:`_combine_draws`).  False with a single draw returns that draw
            as :meth:`evaluate` would, with no ``draw_*`` entries in its record.
        back : list of float or None, default None
            When each of the trial's reductions came back (:meth:`_timed`), for the record's ``reduce_s``.

        Returns
        -------
        record : EvalRecord
            The trial's record.
        injected : EvalImages
            The last draw's injected images.
        clean : EvalImages or None
            The clean images.
        """
        n = len(draws)
        contrast = self.contrast
        recs: List[EvalRecord] = []
        last: Tuple[Any, Any, Any] = (None, None, None)

        def _done(j, out):
            nonlocal last
            rec, inj, clean = out
            recs.append(rec)
            last = out
            if on_draw is not None:
                on_draw(j, n, rec, inj, clean)

        shared, clean_exc = None, None
        if self._needs_clean():
            _, res = next(stream)
            if isinstance(res, BaseException):
                clean_exc = res
            else:
                shared = res
        for j in range(n):
            srcs = [Source(s.rho, s.theta, contrast) for s in draws[j]]
            _, res = next(stream)
            if clean_exc is not None:
                # draw 1 fails with its clean image (the injected failure is reported first,
                # as it was), and the later draws reduce their own
                err = res if isinstance(res, BaseException) else clean_exc
                self.log(f"  evaluation failed: {err!r}")
                rec = self._eval_record(cfg, phase, contrast, srcs, EvalImages(np.full((2, 2), np.nan)),
                                        None, True, t0=t0, why=_error_why(err))
                _done(0, (rec, EvalImages(np.full((2, 2), np.nan)), None))
                for _ in range(1, n):                 # the other draws' images, made without a clean one
                    next(stream)
                for jj in range(1, n):
                    _done(jj, self.evaluate(x, phase, sources=draws[jj], tag=f"{tag}_d{jj + 1}"))
                if back is not None:
                    back.append(time.time())          # their reductions, and their scoring with them
                break
            clean = shared
            why = None
            try:
                if isinstance(res, BaseException):
                    clean = None                      # as evaluate() returned it for a failed reduction
                    raise res
                if isinstance(res, _Scored):          # scored where it was reduced (_scored_calls)
                    inj, sr = res.images, res.score
                    if isinstance(sr, BaseException):
                        raise sr
                else:
                    inj = res
                    sr = self._score_images(inj, shared, srcs, cfg=cfg)
                failed = False
            except Exception as exc:                  # noqa: BLE001
                self.log(f"  evaluation failed: {exc!r}")
                inj, sr, failed, why = EvalImages(np.full((2, 2), np.nan)), None, True, _error_why(exc)
            _done(j, (self._eval_record(cfg, phase, contrast, srcs, inj, sr, failed, t0=t0, why=why, clean=clean),
                      inj, clean))
        rec, inj, clean = last
        t_red = max(back) if back else None
        shares = self._card_trial_shares.pop(tag, None)
        where = self._card_trial_card.pop(tag, None)
        if not combine and n == 1:
            if t_red is not None:
                rec.reduce_s = float(t_red - t0)
            if shares is not None:
                rec.meta["card_shares"] = list(shares)
            if where is not None:
                rec.meta["trial_card"] = int(where)
            return rec, inj, clean
        out = self._combine_draws(recs, rec, wall=time.time() - t0, reduce=None if t_red is None else t_red - t0)
        if shares is not None:
            out.meta["card_shares"] = list(shares)
        if where is not None:
            out.meta["trial_card"] = int(where)
        return out, inj, clean

    #: share one clean reduction between the draws of an averaged trial (see
    #: :meth:`evaluate_mean`).  False restores the per-draw loop -- a switch for the test
    #: that the two give the same trial, not a setting.
    SHARE_CLEAN = True

    #: score each draw in the thread that ran its reduction, as soon as its images and the
    #: trial's clean ones are back (:meth:`_scored_calls`).  False scores them on the main
    #: thread when the trial's turn comes -- a switch for the test that the two give the same
    #: run, not a setting.
    SCORE_EARLY = True

    def _score_early(self) -> bool:
        """Whether :meth:`_scored_calls` scores the draws where they were reduced: on a
        parallel reducer, for a metric that needs no forward-model pass of its own."""
        return (bool(self.SCORE_EARLY) and self._parallel_reducer()
                and not getattr(self.objective.metric, "needs_fm", False))

    def _scored_calls(self, calls: List[Callable[[], Any]], draws: Sequence[Sequence[Source]]
                      ) -> List[Callable[[], Any]]:
        """``calls`` (:meth:`_timed` over :meth:`_trial_calls`) with each draw's search score
        made in the thread that ran its reduction, once its images and the trial's clean ones
        are back, so the main thread finds the trial scored when its turn comes.  The scores
        are the ones :meth:`_trial_finish` makes: the same objective on the same images, at
        the same positions, on another thread.  Scoring is mostly convolution and array work,
        which leave the interpreter free for the main thread for much of it.  Where many
        threads score at once the main thread still waits its turn, and ``RunConfig.score_threads``
        caps them (:meth:`_score_slots`).  A draw whose clean reduction failed comes back
        unscored, for :meth:`_trial_finish`'s per-draw path."""
        if not self._score_early():
            return list(calls)
        calls = list(calls)
        has_clean = self._needs_clean()
        box: Dict[str, Any] = {"done": threading.Event(), "res": None}
        out: List[Callable[[], Any]] = []
        if has_clean:
            cfn = calls.pop(0)

            def clean_call(cfn=cfn):
                try:
                    res = cfn()
                    box["res"] = res
                    return res
                except BaseException as exc:      # noqa: BLE001 - re-raised, as before
                    box["res"] = exc
                    raise
                finally:
                    box["done"].set()
            out.append(clean_call)
        for fn, d in zip(calls, draws):
            srcs = [Source(s.rho, s.theta, self.contrast) for s in d]

            def draw_call(fn=fn, srcs=srcs):
                res = fn()                         # a failed reduction raises, as before
                clean = None
                if has_clean:
                    # the trial's clean reduction went out first, so it is running or done
                    if not box["done"].wait(timeout=600.0) or isinstance(box["res"], BaseException):
                        return res
                    clean = box["res"]
                sem, t_w = self._score_slots(), time.perf_counter()
                if sem is not None:
                    sem.acquire()                  # one of the score_threads slots
                try:
                    t_s, c_s = time.perf_counter(), time.thread_time()
                    try:
                        sr = self._score_images(res, clean, srcs)
                    except Exception as exc:      # noqa: BLE001 - _trial_finish fails the draw with it
                        sr = exc
                    self._thread_scored(time.perf_counter() - t_s, time.thread_time() - c_s, t_s - t_w)
                finally:
                    if sem is not None:
                        sem.release()
                return _Scored(res, sr)
            out.append(draw_call)
        return out

    def _thread_scored(self, seconds: float, cpu: float = 0.0, wait: float = 0.0) -> None:
        """Add a draw's scoring in a reduction thread to the annulus' main-process numbers (:meth:`_main_note`).

        Parameters
        ----------
        seconds : float
            The scoring's seconds.
        cpu : float, default 0.0
            The seconds the thread computed meanwhile (``time.thread_time``).
        wait : float, default 0.0
            The seconds it waited for a scoring slot first (:meth:`_score_slots`).

        Returns
        -------
        _main_acc : dict
            Its ``thread_score``, ``thread_score_cpu`` and ``thread_score_wait`` grown by them, during a pipelined
            search.
        """
        acc = self._main_acc
        if not isinstance(acc, dict):
            return
        with self._main_acc_lock:
            acc["thread_score"] = float(acc.get("thread_score", 0.0)) + float(seconds)
            acc["thread_score_cpu"] = float(acc.get("thread_score_cpu", 0.0)) + float(cpu)
            acc["thread_score_wait"] = float(acc.get("thread_score_wait", 0.0)) + float(wait)

    def _score_slots(self) -> Optional[threading.BoundedSemaphore]:
        """Return the slots the reduction threads take to score a draw, None without a cap.

        Where a search's trials are cheap, many reduction threads score their draws at once, and the main thread
        waits its turn for the interpreter, which runs one thread at a time.  On NOMIC's Procyon_4 runs proposing
        took 0.21 to 0.30 s a trial in the three annuli with 14 to 24 threads scoring at once, and 0.017 to 0.157 s
        in the others, with 8 or fewer (a user's note of 2026-12-12).  ``RunConfig.score_threads`` caps them.  It
        changes no score, only which thread waits.

        Returns
        -------
        slots : threading.BoundedSemaphore or None
            ``score_threads`` slots, made at the first call for that number, None for 0.
        _score_sem : tuple
            The number and its slots.
        """
        n = int(getattr(self.cfg, "score_threads", 0) or 0)
        if n <= 0:
            return None
        sem = self.__dict__.get("_score_sem")
        if sem is None or sem[0] != n:
            with _SCORE_SLOTS_LOCK:
                sem = self.__dict__.get("_score_sem")
                if sem is None or sem[0] != n:
                    sem = (n, threading.BoundedSemaphore(n))
                    self._score_sem = sem
        return sem[1]

    def _evaluate_draws_each(self, x: np.ndarray, phase: str, tag: str, n: int, on_draw=None
                             ) -> Tuple[EvalRecord, EvalImages, Optional[EvalImages]]:
        """Every draw a complete :meth:`evaluate` of its own, clean image included."""
        recs, last = [], (None, None, None)
        for j in range(n):
            rec, inj, clean = self.evaluate(x, phase, tag=f"{tag}_d{j+1}")
            recs.append(rec)
            last = (rec, inj, clean)
            if on_draw is not None:
                on_draw(j, n, rec, inj, clean)
        rec, inj, clean = last
        return self._combine_draws(recs, rec), inj, clean

    @staticmethod
    def _combine_draws(recs: List[EvalRecord], last: EvalRecord, wall: Optional[float] = None,
                       reduce: Optional[float] = None) -> EvalRecord:
        """Average the draws' scores onto the last draw's record.

        Every draw's injections, raw score and card partitions go into the record's ``draw_*`` entries, each
        draw's reasons for the full frames into its ``frame_crop_note``, and every draw's jobs into its ``job``,
        the shared clean reduction's staying in ``job_clean``.

        Parameters
        ----------
        recs : list of EvalRecord
            The draws' records.
        last : EvalRecord
            The last draw's record.
        wall : float or None, default None
            The trial's elapsed time, when its draws overlapped.  None takes the draws' sum.
        reduce : float or None, default None
            The trial's reduction time, when its draws overlapped.  None takes the draws' sum.

        Returns
        -------
        record : EvalRecord
            The trial's record.
        """
        def _mean(vals):
            v = [float(s) for s in vals if s is not None and np.isfinite(s)]
            return float(np.mean(v)) if v else None

        scores = [r.score for r in recs]
        good = [float(s) for s in scores if s is not None and np.isfinite(s)]
        meta = dict(last.meta)
        meta["draw_scores"] = [None if s is None or not np.isfinite(s) else float(s) for s in scores]
        # every draw's injections and raw score, not just the last one's: with these a trial
        # can be re-scored on other frames (positions.ReplaySampler), which a sequential RNG
        # stream cannot reproduce once the frames' forbidden sectors differ
        meta["draw_sources"] = [[list(s) for s in r.sources] for r in recs]
        meta["draw_raw_scores"] = [None if r.raw_score is None or not np.isfinite(r.raw_score)
                                   else float(r.raw_score) for r in recs]
        meta["draw_n"] = len(recs)
        meta["draw_failed"] = int(len(recs) - len(good))
        # the partitions the card reduced, draw by draw (the last draw's list stays in "card")
        if any(r.meta.get("card") for r in recs):
            meta["draw_card"] = [list(r.meta.get("card") or []) for r in recs]
        if any(r.meta.get("card_index") for r in recs):
            meta["draw_card_index"] = [dict(r.meta.get("card_index") or {}) for r in recs]
        # why a reduction kept the full frames, in any draw and not just the last (_crop_notes)
        notes = [r.meta["frame_crop_note"] for r in recs if r.meta.get("frame_crop_note")]
        if notes:
            meta["frame_crop_note"] = ({k: v for n in notes for k, v in n.items()}
                                       if all(isinstance(n, dict) for n in notes) else notes[-1])
        # every draw's jobs, and the clean reduction's once, since the draws share it (_job_seconds)
        if any(r.meta.get("job") for r in recs):
            total: Dict[str, Dict[str, float]] = {}
            for r in recs:
                for lane, d in (r.meta.get("job") or {}).items():
                    _job_add(total, lane, d)
            meta["job"] = total
        shared = next((r.meta["job_clean"] for r in reversed(recs) if r.meta.get("job_clean")), None)
        if shared is not None:
            meta["job_clean"] = shared
        # the last draw's reason is not the trial's: the trial fails only when every draw does
        meta.pop("why", None)
        if meta["draw_failed"]:
            whys = [None if (s is not None and np.isfinite(s)) else (r.meta.get("why") or "score not finite")
                    for s, r in zip(scores, recs)]
            meta["draw_why"] = whys
            if not good:
                meta["why"] = collections.Counter(w for w in whys if w).most_common(1)[0][0]
        meta["draw_sd"] = float(np.std(good, ddof=1)) if len(good) > 1 else None
        meta["draw_spread"] = float(max(good) - min(good)) if len(good) > 1 else None
        if reduce is None:
            parts = [getattr(r, "reduce_s", None) for r in recs]
            reduce = float(sum(parts)) if parts and all(v is not None for v in parts) else None
        return replace(last, score=_mean(scores), raw_score=_mean([r.raw_score for r in recs]),
                       wall_s=float(sum(r.wall_s for r in recs)) if wall is None else float(wall), meta=meta,
                       reduce_s=None if reduce is None else float(reduce))

    # ------------------------------------------------------------ calibration
    def _scan_k(self, cfg0: Config, rlo: float, rhi: float, nsrc: int, contrast: float,
                info: Dict[str, Any], k_now: int) -> Optional[int]:
        """The k-scan of the default configuration at ``contrast``: the search metric of
        every k up to :meth:`_k_scan_max`, median over ``n_remeasure`` fresh source sets
        (IDL scanned one set; one draw's argmax over a 30-point noisy curve is mostly the
        draw).  Records the curve in ``info`` and returns the best k, or None when nothing
        finite came back (the caller then keeps ``k_now``)."""
        try:
            kmax = self._k_scan_max()
            curves = []
            cfgk = self._with_k(cfg0, kmax)
            needs = self._metric_reads_clean()
            # every draw first, in order, keeping the generator state after each: a failure
            # in draw m puts it back where the draw-by-draw loop stopped
            plan = []
            for _ in range(max(int(self.cfg.calibration.n_remeasure), 1)):
                src = self.sampler.sample(nsrc, rlo, rhi, self.rng, contrast)
                plan.append((src, self.rng.bit_generator.state))
            calls: List[Callable[[], Any]] = []
            for src, _ in plan:
                calls.append(lambda src=src: self._reduce(cfgk, src, k_scan=True, tag="calib_scan"))
                if needs:
                    calls.append(lambda: self._reduce(cfgk, None, k_scan=True, tag="calib_cscan"))
            per = 2 if needs else 1
            with contextlib.closing(self._run_ordered(calls, len(calls) if self._parallel_reducer() else 1)) as st:
                for m, (src, state) in enumerate(plan):
                    got = [next(st)[1] for _ in range(per)]
                    bad = next((r for r in got if isinstance(r, BaseException)), None)
                    if bad is not None:
                        self.rng.bit_generator.state = state
                        raise bad
                    scan, cscan = got[0], (got[1] if needs else None)
                    curves.append([self.objective.score_raw(scan.image[kk], src,
                                                            None if cscan is None else cscan.image[kk]).score
                                   for kk in range(scan.image.shape[0])])
            n = min(len(c) for c in curves)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)        # all-NaN slices are a legal answer
                sc = np.nanmedian(np.array([c[:n] for c in curves], float), axis=0)
            # The spread ACROSS draws, kept rather than thrown away with the median: it is the
            # only estimate available of how much of this curve is the draw, and the margin
            # the argmax wins by has to be read against it.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                arr = np.array([c[:n] for c in curves], float)
                spread = float(np.nanmedian(np.nanmax(arr, axis=0) - np.nanmin(arr, axis=0))) \
                    if arr.shape[0] > 1 else float("nan")
            info["kscan"] = [None if not np.isfinite(v) else float(v) for v in sc]
            info["kscan_contrast"] = float(contrast)
            info["kscan_draw_spread"] = None if not np.isfinite(spread) else spread
            if not np.any(np.isfinite(sc)):
                self.log(f"  calibration k-scan at contrast {contrast:.3e}: no finite score at any k; keeping k = {k_now}")
                return None
            k = int(np.nanargmax(sc)) + 1
            now = sc[k_now - 1] if 1 <= k_now <= sc.size else np.nan
            self.log(f"  calibration k-scan at contrast {contrast:.3e}: k_default = {k} "
                     f"(S/N {sc[k - 1]:.2f}; k = {k_now} scores {now:.2f})")
            # An argmax at either end of the scanned range is not an interior optimum, and
            # saying so is the same guard locate_boundaries already applies to its own scan:
            # a extremum at the edge of the window means the window is wrong.  Measured on
            # HIP 65426 F1140C: with a background-mismatched RDI library the curve was flat to
            # 1.5% over k = 4..20 with k = 1 on top by 1.6% (the leading KL mode was the sky
            # pedestal, so removing it was the only subtraction that helped); with the
            # background fixed the argmax moved to k = 20 -- the other end -- winning by 0.1%.
            # Neither was a measurement of anything.
            edge = "bottom" if k == 1 else ("top" if k == sc.size else "")
            if edge:
                self.log(f"  calibration k-scan: WARNING k_default = {k} is at the {edge} of the "
                         f"scanned range (1..{sc.size}), so this is an edge hit and not an "
                         f"interior optimum"
                         + (f" -- the data still wants more modes at k = {sc.size}; raise "
                            f"k_klip_max, which caps the SEARCH as well as this scan"
                            if edge == "top" else
                            " -- k = 1 keeps only the single dominant mode.  That is the signature "
                            "of a basis whose first component is not the star (an unsubtracted "
                            "background, say), or of little field rotation, under which each added "
                            "mode takes more of the sources themselves"
                            + self._rotation_note(cfg0, rlo, rhi)))
            info["kscan_edge"] = edge or None
            # And when the win is inside the draw-to-draw spread, it is not a win: keep the
            # incumbent rather than moving the seed of the whole run on noise.
            if (np.isfinite(spread) and np.isfinite(now) and 1 <= k_now <= sc.size
                    and (sc[k - 1] - now) < spread):
                self.log(f"  calibration k-scan: keeping k = {k_now} -- k = {k} beats it by "
                         f"{sc[k - 1] - now:.3f} in S/N, inside the {spread:.3f} spread between "
                         f"the {arr.shape[0]} draws, so the argmax is not resolved")
                info["kscan_unresolved"] = True
                return None
            return k
        except Exception as exc:
            self.log(f"  calibration k-scan failed ({exc!r}); keeping k = {k_now}")
            return None

    def calibrate(self, ia: int) -> Tuple[float, int, Dict[str, Any]]:
        """Choose the injection contrast for annulus ``ia`` (see :class:`CalibrationConfig`).
        Returns ``(contrast, k_default, info)``.

        Order of operations (since 2026-09-17): the contrast is walked into the target S/N
        window at the configured default ``k`` first; the k-scan that picks the seed's ``k``
        runs only once the sources sit at that S/N, and the window is then re-measured at
        the k it chose (the contrast keeps moving if that took it out of the window).
        ``optimize_near_2_tpe`` scanned k once at the *starting* contrast and calibrated at
        that k -- fine when the starting contrast is close, which NEAR's per-annulus
        ``use_contrast`` made it, but the generic ``contrast0 = 3e-5`` is orders of magnitude
        from the calibrated value on every public data set here.  At 3e-5 the sources scored
        S/N ~ 0 on beta Pic (and ~ 40 on HD 95086), ``argmax_k`` of that curve was the noise,
        and the seed k -- also the k the contrast was calibrated at -- came out 4/6/13, 8,
        4/1 and 18/6 across the annuli of runs A2, B2, C and D (2026-09-16/17): a different
        "default" per annulus, chosen by a coin.  With a forced contrast the scan runs at
        that contrast, as before, and the window is not enforced.
        """
        cc = self.cfg.calibration
        self.hb.stage(f"annulus {ia + 1} calibration", annulus=ia)
        forced = 0.0
        if cc.forced is not None and len(cc.forced) > ia and cc.forced[ia] and cc.forced[ia] > 0:
            forced = float(cc.forced[ia])
        contrast = forced if forced > 0 else self.contrast
        c_start = contrast
        info: Dict[str, Any] = {"forced": forced, "trials": []}
        x0 = self._default_vector()
        x0 = self._project(x0, is_random=False)
        cfg0 = self.space.decode(x0)
        for k, v in cc.overrides.items():
            cfg0.params[k] = v
            for d in cfg0.per_partition.values():
                d[k] = v
        kdef0 = int(cfg0.params.get("k_klip", self.cfg.defaults.get("k_klip", 10)) or 10)
        kdef = kdef0
        info["k_default_initial"] = kdef0
        rlo, rhi = self._band(ia, cfg0)
        nsrc = self._nsrc(ia)
        scan_wanted = bool(cc.scan_k and ("k_klip" in self.space.bases or self.cfg.k_mode in SCAN_MODES)
                           and self.reducer.supports_kscan)
        scanned = False
        rescued = False
        c_at_cap = False
        cfgk = self._with_k(cfg0, kdef)
        info["k_default"] = kdef
        self._calib_images = None
        msnr = np.nan
        budget = int(cc.max_trials)
        trial = 0
        while trial < budget:
            vals = []
            whys: List[Optional[str]] = []       # per draw: why it has no score (None: it has one)
            src = []
            errors: List[BaseException] = []
            # the remeasurements' positions first, in order (every draw happens whatever
            # fails), then their reductions together, scored in order
            draws = [self.sampler.sample(nsrc, rlo, rhi, self.rng, contrast) for _ in range(cc.n_remeasure)]
            need_c = bool(self.objective.needs_clean) or self._metric_reads_clean()
            calls: List[Callable[[], Any]] = []
            for d in draws:
                calls.append(lambda d=d, cfgk=cfgk: self._reduce(cfgk, d, tag="calib_inj"))
                if need_c:
                    calls.append(lambda cfgk=cfgk: self._reduce(cfgk, None, tag="calib_clean"))
            with contextlib.closing(self._run_ordered(calls, len(calls) if self._parallel_reducer() else 1)) \
                    as stream:
                for src in draws:
                    got_inj = next(stream)[1]
                    got_cln = next(stream)[1] if need_c else None
                    try:
                        if isinstance(got_inj, BaseException):
                            raise got_inj
                        inj = got_inj
                        if isinstance(got_cln, BaseException):
                            raise got_cln
                        clean = got_cln
                        r = self.objective.score_search(inj.image, src, None if clean is None else clean.image,
                                                        **self._fm_for(inj, clean, cfg=cfgk, sources=src))
                        vals.append(r.score)
                        whys.append(None if np.isfinite(r.score) else (getattr(r, "why", None) or "score not finite"))
                        # keep the last measurement for the display (on_calibration images)
                        self._calib_images = {
                            "inj": inj, "clean": clean, "sources": list(src), "contrast": contrast, "config": cfgk,
                            "per_source": [None if not np.isfinite(v) else float(v) for v in r.per_source],
                            "clean_per_source": None if r.clean_per_source is None
                            else [None if not np.isfinite(v) else float(v) for v in r.clean_per_source]}
                    except Exception as exc:
                        self.log(f"  calibration reduction failed: {exc!r}")
                        vals.append(np.nan)
                        whys.append(_error_why(exc))
                        errors.append(exc)
            if trial == 0 and errors and len(errors) == len(vals):
                # Not a calibration problem: the DEFAULT reduction of this annulus does not run
                # at all -- and every evaluation of the search uses the same reducer on the
                # same zone with the same injection ladder, so every one of them would fail
                # the same way.  Left alone, that is what happened: paper run D on 2026-09-17
                # spent 350 evaluations on a pyklip/numpy mismatch and ended with "run
                # complete" and no winner.  Stop here, with the reason.
                raise RuntimeError(
                    f"the default reduction of annulus {ia + 1} failed on all {len(errors)} attempts "
                    f"({errors[-1]!r}); nothing in the search can succeed until that is fixed") from errors[-1]
            msnr = nanmedian_even(vals)
            info["trials"].append({"contrast": contrast, "k": kdef,
                                   "snr": None if not np.isfinite(msnr) else float(msnr),
                                   "values": [None if not np.isfinite(v) else float(v) for v in vals]})
            nfail = sum(w is not None for w in whys)
            if nfail:
                info["trials"][-1]["why"] = whys
            self.log(f"  calibration trial {trial+1}: contrast={contrast:.3e}  k={kdef}  median S/N={msnr:.2f}"
                     + (f"  ({nfail} of {len(whys)} draws failed: "
                        f"{_whys(collections.Counter(w for w in whys if w))})" if nfail else ""))
            self._emit("on_calibration_trial", ia, trial + 1, contrast, msnr, self._calib_images)
            if self.cfg.write_setup_files:
                self._write_setup_file(os.path.join(self._ann_dir(ia), f"calib{trial+1:04d}_setup.txt"), "calib",
                                       ia, trial + 1, cfgk, src, contrast, msnr, kdef)
            in_window = bool(np.isfinite(msnr) and cc.target[0] <= msnr <= cc.target[1])
            settled = forced > 0 or not np.isfinite(msnr) or in_window
            if scan_wanted and not scanned and (forced > 0 or in_window):
                # The sources now sit where the search will see them: pick the seed's k here.
                scanned = True
                knew = self._scan_k(cfg0, rlo, rhi, nsrc, contrast, info, kdef)
                if knew is not None and knew != kdef:
                    kdef = knew
                    cfgk = self._with_k(cfg0, kdef)
                    info["k_default"] = kdef
                    if forced <= 0:
                        # the window was measured at the old k; re-measure at the one the seed
                        # will use, with a full budget to walk the contrast back into the window
                        # (a scan's best k is by construction the one that raised the S/N most).
                        # A forced contrast cannot move, so it keeps its one trial (the seed
                        # evaluation reports the S/N at the chosen k anyway).
                        budget = trial + 1 + int(cc.max_trials)
                        trial += 1
                        continue
            if settled:
                break
            fac = float(np.clip(cc.aim / max(msnr, 0.5), cc.step_clip[0], cc.step_clip[1]))
            contrast *= fac
            caps = [v for v in (cc.ceiling, cc.max_contrast) if v is not None]
            cap = min(caps) if caps else None
            if cap is not None and contrast > cap:
                # The S/N is not following the injected flux at this k.  Before giving up,
                # ask the k-scan whether ANY k detects the sources at the last measured
                # contrast: at small radii the configured k over-subtracts a source that
                # every reference frame contains (run A2's [6, 12] px annulus at k = 10:
                # S/N ~ 1 from 3e-3 to 1e-1, while k = 1 sees the same sources at S/N 10).
                # If one does, the walk continues at that k with a fresh budget; the seed's
                # k is still chosen by the scan at the calibrated contrast afterwards.
                c_last = float(info["trials"][-1]["contrast"])
                if scan_wanted and not rescued and cc.max_contrast is not None:
                    rescued = True
                    knew = self._scan_k(cfg0, rlo, rhi, nsrc, c_last, info, kdef)
                    best = np.nanmax(np.array([np.nan if v is None else v for v in info.get("kscan", [])], float)) \
                        if info.get("kscan") else np.nan
                    if knew is not None and knew != kdef and np.isfinite(best) and best >= 2.0:
                        # walk again from the starting contrast, upward, so the first contrast
                        # inside the window is the one adopted: the S/N of a bright source on
                        # a small ring saturates, and a walk resumed at c_last would stop there
                        self.log(f"  calibration: S/N did not follow the contrast at k = {kdef}; walking again "
                                 f"from {c_start:.2e} at k = {knew} (scan S/N {best:.2f} at {c_last:.2e})")
                        kdef = knew
                        cfgk = self._with_k(cfg0, kdef)
                        info["k_default"] = kdef
                        info["rescue_k"] = kdef
                        contrast = c_start
                        budget = trial + 1 + int(cc.max_trials)
                        trial += 1
                        continue
                # No k sees them either.  Stay AT the cap rather than walking past it: one more
                # trial measures the S/N the search will actually be scored against there, and
                # if that is still outside the window the annulus is uncalibrated -- said
                # loudly below, not raised, because a default configuration that cannot see an
                # injection is a statement about the default and not about the problem.
                if c_at_cap:
                    contrast = cap
                    break
                contrast = cap
                c_at_cap = True
            trial += 1
        if scan_wanted and not scanned and np.isfinite(msnr) and msnr >= 2.0:
            # the window was never reached within the budget, but the sources are detected:
            # a scan here is still about the right regime (there is no budget left to
            # re-measure at the chosen k, so the recorded S/N is the one at k = kdef0)
            knew = self._scan_k(cfg0, rlo, rhi, nsrc, contrast, info, kdef)
            if knew is not None:
                kdef = knew
                info["k_default"] = kdef
        info["contrast"] = contrast
        info["snr"] = None if not np.isfinite(msnr) else float(msnr)
        info["k_default"] = kdef
        # Did the calibration do its job?  A forced contrast is not calibrated by definition;
        # otherwise the window is the job.  Saying so here is the difference between a run
        # whose injected S/N means "5 sigma" and one whose axis is a guess: the old code
        # printed nothing and the contrast kept climbing.
        info["uncalibrated"] = bool(forced <= 0 and not (np.isfinite(msnr)
                                                        and cc.target[0] <= msnr <= cc.target[1]))
        if info["uncalibrated"]:
            hist = ", ".join(f"{t['contrast']:.1e} -> {t['snr'] if t['snr'] is None else round(t['snr'], 2)}"
                             for t in info["trials"])
            caps = [v for v in (cc.ceiling, cc.max_contrast) if v is not None]
            at_cap = bool(caps) and contrast >= 0.999 * min(caps)
            self.log(f"  ** annulus {ia + 1} could NOT be calibrated: the default configuration's median S/N "
                     f"is {msnr:.2f}, outside {cc.target[0]:g}-{cc.target[1]:g}, at contrast {contrast:.3e}"
                     + (f" -- the cap (CalibrationConfig.max_contrast)" if at_cap else "")
                     + f".  Trials: {hist}.  The search will run at that contrast, so its injected S/N is "
                     f"not on the usual scale and neither is this annulus' 5-sigma curve.  An S/N that does "
                     f"not follow the injected flux usually means the {nsrc} injected sources are limiting "
                     f"each other's noise ring (their KLIP wings land in each other's apertures): inject "
                     f"fewer in this annulus (RunConfig.n_sources takes a per-annulus list; the rule gives "
                     f"{n_sources_rule(ia, self._annulus(ia)[1] * self.pxscale, None)} here) or widen it.")
        return contrast, kdef, info

    # ----------------------------------------------------------------- search
    def _floor_score(self, rec: EvalRecord) -> EvalRecord:
        """:attr:`RunConfig.score_floor` on a trial's score, the mean of its draws.  Below the
        floor the score becomes the floor and the mean goes into ``meta['score_unfloored']``.
        The draws' own scores are left as they are.  A record is floored once."""
        f = getattr(self.cfg, "score_floor", None)
        s = rec.score
        if f is None or s is None or not np.isfinite(s) or s >= f or "score_unfloored" in rec.meta:
            return rec
        rec.meta["score_unfloored"] = float(s)
        rec.score = float(f)
        return rec

    def _unfloored_y(self) -> np.ndarray:
        """The history's scores before :attr:`RunConfig.score_floor`: the means of the
        trials' draws, which the calibration's revisit (:meth:`_recal_check`) reads."""
        y = self.history.y.copy()
        for j, fl in enumerate(self.history.flags[:y.size]):
            u = fl.get("unfloored") if isinstance(fl, dict) else None
            if u is not None:
                y[j] = float(u)
        return y

    def _append(self, rec: EvalRecord) -> int:
        """Add a scored trial to the annulus' history, with its flags, its rows in the logs and its setup file.

        Parameters
        ----------
        rec : EvalRecord
            The trial, floored here (:meth:`_floor_score`) and given its index.

        Returns
        -------
        i : int
            Its index in the history.
        history : History
            The annulus' history, with the trial's vector, score and flags.  A trial of several draws
            keeps their number (``draw_n``) and its last draw's score (``draw_last``) among them.
        results.txt, results.jsonl : file
            The trial's row and record, appended in the run directory (:meth:`_log_row`).
        evalNNNN_setup.txt : file
            The trial's setup in the annulus' directory, when ``write_setup_files`` is set and it did not
            fail.
        """
        self._floor_score(rec)
        rec.index = len(self.history)
        fl = {"phase": rec.phase, "raw": rec.raw_score, "wall": rec.wall_s, "sources": rec.sources, "k": rec.k_used}
        if rec.meta.get("score_unfloored") is not None:
            fl["unfloored"] = float(rec.meta["score_unfloored"])
        if int(rec.meta.get("draw_n") or 1) > 1:      # the sources are the last draw's, its score among these
            fl["draw_n"] = int(rec.meta["draw_n"])
            last = (rec.meta.get("draw_scores") or [None])[-1]
            if last is not None:
                fl["draw_last"] = float(last)
        i = self.history.append(np.array(rec.x), np.nan if rec.score is None else rec.score, fl)
        if self._repro is not None:
            self._repro.check(rec)
        self._log_row(rec)
        if self.cfg.write_setup_files and not rec.meta.get("failed"):
            cfg = self._config_from_dict(rec.config)
            self._write_setup_file(os.path.join(self._ann_dir(rec.annulus), f"eval{rec.index+1:04d}_setup.txt"),
                                   "eval", rec.annulus, rec.index + 1, cfg, [Source(*s) for s in rec.sources],
                                   rec.contrast, rec.score, rec.k_used)
        return i

    def _log_row(self, rec: EvalRecord) -> None:
        names = self.space.names
        rpath = os.path.join(self.run_dir, "results.txt")
        new = not os.path.exists(rpath) or os.path.getsize(rpath) == 0
        with open(rpath, "a") as f:
            if new:
                f.write("# annulus iter phase " + " ".join(names) + "   k_klip   score   raw_score   wall_s\n")
            kstr = rec.k_used if not isinstance(rec.k_used, dict) else "[" + ",".join(
                str(v) for v in rec.k_used.values()) + "]"
            sc = "nan" if rec.score is None else f"{rec.score:.4f}"
            rw = "nan" if rec.raw_score is None else f"{rec.raw_score:.4f}"
            f.write(f"{rec.annulus+1:3d} {rec.index+1:5d} {rec.phase:<7s} "
                    + " ".join(f"{v:9.4f}" for v in rec.x) + f"   {kstr}   {sc}   {rw}   {rec.wall_s:.1f}\n")
        jpath = os.path.join(self.run_dir, "results.jsonl")
        with open(jpath, "a") as f:
            f.write(rec.to_json() + "\n")
        self._durable_later(rpath, jpath)          # on disk before a checkpoint counts this line
        self.records_count += 1

    #: where a resume moves the records written after the checkpoint it resumes from (:meth:`_set_aside_records`)
    SUPERSEDED = ("results_superseded.jsonl", "results_superseded.txt")

    def _set_aside_records(self, ia: int, last: Optional[Tuple[int, np.ndarray]] = None) -> None:
        """Move the records written after the checkpoint a resume starts from out of ``results.jsonl``.

        A trial's record is written as it enters the history, and the checkpoint after its bookkeeping, so a run
        that stops in between leaves records the checkpoint does not count.  A hard kill leaves the evaluations
        since the last routine write too (:meth:`checkpoint`).  The resume runs those trials again, and before
        2026-12-11 their records went into ``results.jsonl`` a second time, so a reader had to drop the repeats
        (a user's note of that date).  With a trajectory that depends on timing, under ``--batch auto`` or the
        cards' lanes, the trial the resume gives an index can even differ from the one the record holds, and the
        resume's is the one in the run's history.  The lines after the last record the checkpoint counts
        (:meth:`_records_counted`) therefore go to :attr:`SUPERSEDED`, ``results.jsonl`` and ``results.txt``
        keep the rest, and the resume writes the records of its own trials.  Nothing moves when a line after
        it is not a record of the checkpoint's annulus or a later one, or when the file does not show which
        record that is.

        Parameters
        ----------
        ia : int
            The checkpoint's annulus, counted from 0.
        last : tuple or None, default None
            The index of the checkpoint's last evaluation in that annulus and its point, None when the annulus
            has none in the checkpoint's history.

        Returns
        -------
        results.jsonl, results.txt : files
            Cut back to the lines the checkpoint counts, the others appended to ``results_superseded.jsonl`` and
            ``results_superseded.txt``.
        """
        jpath = os.path.join(self.run_dir, "results.jsonl")
        first = max(int(self.records_count) - 1, 0)
        try:
            _, offsets, tail = _log_tail(jpath, first)
        except OSError:
            return
        text = [ln.decode("utf-8", "replace") for ln in tail]
        keep = self._records_counted(text, ia, last, first)
        if keep is None or keep >= first + len(tail):
            return
        extra, cut = tail[keep - first:], offsets[keep - first]
        where = [_record_place(ln) for ln in text[keep - first:]]
        if any(w is None or w[0] < int(ia) for w in where):
            self.log(f"  results.jsonl: {len(extra)} line(s) after the last record the checkpoint counts, not all of "
                     f"them records of annulus {ia + 1} or later, so they stay")
            return
        try:
            self._set_aside_lines(jpath, self.SUPERSEDED[0], extra, cut)
            tpath = os.path.join(self.run_dir, "results.txt")
            if os.path.exists(tpath):
                with open(tpath, "rb") as f:
                    head = 1 if f.readline().startswith(b"#") else 0
                _, t_off, t_tail = _log_tail(tpath, head + keep)
                if t_tail and _text_place(t_tail[0].decode("utf-8", "replace")) == tuple(where[0]):
                    self._set_aside_lines(tpath, self.SUPERSEDED[1], t_tail, t_off[0])
                elif t_tail:
                    self.log("  results.txt: its lines do not follow results.jsonl's, so it stays as it is")
        except OSError as exc:
            self.log(f"  results.jsonl: could not set aside the {len(extra)} record(s) past the checkpoint ({exc!r})")
            return
        evs = ", ".join(f"annulus {a + 1} eval {i + 1}" for a, i in where[:4]) + (", ..." if len(where) > 4 else "")
        self.log(f"  results.jsonl: {len(extra)} record{'s' * (len(extra) != 1)} written after the checkpoint this "
                 f"resume starts from ({evs}), set aside in {self.SUPERSEDED[0]}, as the resume makes those "
                 f"evaluations again")

    def _set_aside_lines(self, path: str, aside: str, lines: Sequence[bytes], cut: int) -> None:
        """Append a log's last lines to the file beside it, then cut them off the log.

        Parameters
        ----------
        path : str
            The log.
        aside : str
            The file's name in the run directory.
        lines : sequence of bytes
            The log's lines from byte ``cut`` to its end.
        cut : int
            Where the log ends after.

        Returns
        -------
        aside : file
            The lines appended, and on disk before the log is cut.
        path : file
            Cut back to byte ``cut``.
        """
        with open(os.path.join(self.run_dir, aside), "ab") as f:
            f.writelines(lines)
            f.flush()
            durable.fsync_fd(f.fileno())
        with open(path, "rb+") as f:
            f.truncate(cut)
            f.flush()
            durable.fsync_fd(f.fileno())

    def _records_counted(self, lines: Sequence[str], ia: int, last: Optional[Tuple[int, np.ndarray]],
                         first: int = 0) -> Optional[int]:
        """Return how many of ``results.jsonl``'s first lines the checkpoint a resume starts from counts.

        The checkpoint's ``records_count`` is the number of records the run wrote, and a resume before
        2026-12-11 that ran a trial again wrote a second record of it, so a file can hold more lines up to the
        checkpoint than it counts.  So where the checkpoint's history has an evaluation, the last line that is
        its record, of its annulus and index and at its point, ends what it counts, at or after line
        ``records_count``.  Where it has none, the count holds, and the line after it must be the annulus'
        first evaluation.

        Parameters
        ----------
        lines : sequence of str
            The lines of ``results.jsonl`` from line ``first`` on.
        ia : int
            The checkpoint's annulus, counted from 0.
        last : tuple or None
            The index of the checkpoint's last evaluation in that annulus and its point, None for none.
        first : int, default 0
            The line ``lines`` start at, counted from 0, at most ``records_count - 1``.

        Returns
        -------
        keep : int or None
            The number of lines the checkpoint counts, None when the file does not show it, with a line in the
            log when lines follow.
        """
        n, total = int(self.records_count), int(first) + len(lines)
        lo = max(n - 1, 0)
        if first > lo:
            raise ValueError(f"the lines start at {first}, past line {lo}, the last the checkpoint may count")
        if last is None:
            if total > n and (_record_place(lines[n - first]) or (None, None))[:2] != (int(ia), 0):
                self.log(f"  results.jsonl: {total - n} line(s) past the {n} the checkpoint counts, the first "
                         f"not annulus {ia + 1}'s first evaluation, so they stay")
                return None
            return n
        i_last, x_last = int(last[0]), np.asarray(last[1], float)
        for p in range(total - 1, lo - 1, -1):
            w = _record_place(lines[p - first], point=True)
            if w is not None and w[:2] == (int(ia), i_last) and w[2] is not None and np.shape(w[2]) == x_last.shape \
                    and np.allclose(w[2], x_last, rtol=1e-9, atol=1e-12):
                return p + 1
        if total > lo:
            self.log(f"  results.jsonl: the checkpoint's last evaluation, annulus {ia + 1} eval {i_last + 1}, is not "
                     f"among its last {total - lo} line(s), so nothing is set aside")
        return None

    def _durable_later(self, *paths: str) -> None:
        """Files the next checkpoint write makes durable before it writes the checkpoint
        (:meth:`_sync_files`): what the checkpoint counts or points to, written since."""
        with _UNSYNCED_LOCK:
            self.__dict__.setdefault("_unsynced", set()).update(p for p in paths if p)

    def _sync_files(self) -> None:
        """fsync every file :meth:`_durable_later` collected, then their directories, then
        the run directory (it holds the annulus directories' own entries)."""
        with _UNSYNCED_LOCK:
            paths = self.__dict__.get("_unsynced") or set()
            self._unsynced = set()
        if not paths:
            return
        dirs = {os.path.abspath(self.run_dir)}
        for p in sorted(paths):
            if durable.fsync_file(p):
                dirs.add(os.path.dirname(os.path.abspath(p)))
        for d in sorted(dirs, key=len, reverse=True):          # deepest first
            durable.fsync_dir(d)

    def _set_best_images(self, rec: EvalRecord, inj: EvalImages, clean: Optional[EvalImages],
                         background: Optional[bool] = None) -> None:
        """Keep a new best's images for the live display, the running stitch and the fallback products.

        With ``RunConfig.fm_preview``, the default, the best also gets a KLIP-FM preview (A §9.3): one more clean
        reduction, with the KLIP-FM model of the best's sources and its FM 5-sigma curve, for the live window.
        Where the search's trials carry no clean image, the preview's clean image becomes the best's, which
        the annulus' products take when it has no validation.  During a search on worker processes the preview
        is made in the background (:meth:`_fm_preview_want`).  Made here, it waited for the CPU workers behind
        the trials in flight while the main thread held the search, 5 to 13 min a new best in the outer annuli
        of a NOMIC run with the cards idle (a user's note of 2026-12-11).

        Parameters
        ----------
        rec : EvalRecord
            The best's record.
        inj : EvalImages
            Its injected images, which get the preview's KLIP-FM image (``fm_image``).
        clean : EvalImages or None
            Its clean images, None when the trial made none.
        background : bool or None, default None
            Whether the preview is made in the background.  None makes it so during a search on worker
            processes (:meth:`_fm_preview_background`).

        Returns
        -------
        _best_images : dict
            ``inj``, ``clean``, ``record``, ``inj_images``, ``clean_images``, ``zone`` and ``sources``, and the
            preview as ``fm`` once it is made (:meth:`_fm_preview_apply`).
        """
        cfg = self._apply_k_flag(self._config_from_dict(rec.config), rec.k_used)
        sources = [Source(*s) for s in rec.sources]
        self._best_images = {"inj": inj.image, "clean": None if clean is None else clean.image,
                             "record": rec, "inj_images": inj, "clean_images": clean,
                             "zone": self._zone(self.ia, cfg), "sources": sources}
        # A §9.3: the live KLIP-FM preview at each new best, one more clean reduction (on by default)
        if not (self.cfg.fm_preview and self.do_fm and not rec.meta.get("failed") and sources):
            return
        job = {"rec": rec, "inj": inj, "clean": clean, "cfg": cfg, "zone": self._zone(self.ia, cfg),
               "contrast": rec.contrast, "tag": f"a{self.ia+1}_e{rec.index+1}_fm", "sources": sources,
               "clean_img": None if clean is None else clean.image}
        if self._fm_preview_background() if background is None else bool(background):
            self._fm_preview_want(job)
            return
        try:
            self._fm_preview_apply(job, self._fm_preview_make(job))
        except Exception as exc:
            self.log(f"  KLIP-FM preview failed: {exc!r}")

    def _fm_preview_make(self, job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Make a best's KLIP-FM preview (:meth:`_fm_pass`).

        Parameters
        ----------
        job : dict
            The best's preview, as :meth:`_set_best_images` sets it out.

        Returns
        -------
        fm : dict or None
            The pass, None when the reducer made no KLIP-FM image.
        """
        return self._fm_pass(job["cfg"], job["zone"], job["contrast"], job["tag"], sources=job["sources"],
                             clean_img=job["clean_img"])

    def _fm_preview_apply(self, job: Dict[str, Any], fm: Optional[Dict[str, Any]]) -> bool:
        """Give the best its KLIP-FM preview, unless a newer best or a re-calibration has replaced it.

        Parameters
        ----------
        job : dict
            The preview's best, as :meth:`_set_best_images` set it out.
        fm : dict or None
            The pass (:meth:`_fm_pass`).

        Returns
        -------
        applied : bool
            Whether the best took it.
        _best_images : dict
            ``fm`` set, and ``clean`` from the pass where the best had none.
        """
        if fm is None or self._best_images.get("record") is not job["rec"]:
            return False
        self._best_images["fm"] = fm
        job["inj"].fm_image = fm["fm_image"]            # visible to the display through the images
        if job["clean"] is None and self._best_images.get("clean") is None:
            self._best_images["clean"] = fm["clean"]
        return True

    def _fm_preview_background(self) -> bool:
        """Return whether a new best's KLIP-FM preview is made in the background.

        It is during a search (:attr:`_in_search`) on worker processes, where the pool takes the preview's jobs
        beside the trials' and the main thread goes on.  A serial reducer makes it on the main thread, as
        before.

        Returns
        -------
        background : bool
            True during a search on worker processes.
        """
        return bool(getattr(self, "_in_search", False)) and self._parallel_reducer()

    def _fm_preview_want(self, job: Dict[str, Any]) -> None:
        """Ask for a best's KLIP-FM preview in the background, at most one being made at a time.

        With none being made it starts now (:meth:`_fm_preview_start`).  Otherwise it waits for the one being made,
        and a newer best's replaces it, so a run of new bests costs one preview more, not one each.  The main
        thread gives the best its preview when it is made (:meth:`_fm_preview_poll`), and the search's end waits
        for the last (:meth:`_fm_preview_finish`).

        Parameters
        ----------
        job : dict
            The best's preview, as :meth:`_set_best_images` sets it out.

        Returns
        -------
        _fmp : dict
            ``busy``, the preview being made, and ``next``, the newest best's, waiting, with the preview counted
            in its ``stats`` (:meth:`_fm_preview_note`).
        job : dict
            ``t_ask``, when it was asked.
        """
        st = self._fm_preview_state()
        st["stats"]["asked"] += 1
        job["t_ask"] = time.time()
        if st["busy"] is None:
            self._fm_preview_start(job)
        else:
            st["next"] = job

    def _fm_preview_state(self) -> Dict[str, Any]:
        """Return the state of the KLIP-FM previews made in the background, set up at its first use.

        Returns
        -------
        state : dict
            ``busy``, the preview being made, ``next``, the one waiting, and ``stats``, the annulus' counts and
            times (:meth:`_fm_preview_note`).
        _fmp : dict
            The state.
        """
        st = self.__dict__.setdefault("_fmp", {"busy": None, "next": None})
        if "stats" not in st:
            st["stats"] = dict(FM_PREVIEW_STATS)
        return st

    def _fm_preview_start(self, job: Dict[str, Any]) -> None:
        """Make a best's KLIP-FM preview on a thread of its own.

        The thread is a daemon, so a run that stops leaves it behind rather than waiting for its reduction.  It
        reduces with the pool as the search's threads do, and the main thread takes its result.

        Parameters
        ----------
        job : dict
            The best's preview, as :meth:`_set_best_images` sets it out.

        Returns
        -------
        _fmp : dict
            Its ``busy`` the preview, with its ``done`` event, its ``fm`` or its ``exc``, its start ``t0`` and its
            end ``t1``, and one more ``made`` in its ``stats``.
        """
        st = self._fm_preview_state()
        st["stats"]["made"] += 1
        box = dict(job, done=threading.Event(), fm=None, exc=None, t0=time.time(), t1=None)

        def make():
            try:
                box["fm"] = self._fm_preview_make(box)
            except BaseException as exc:          # noqa: BLE001 - logged by the main thread
                box["exc"] = exc
            finally:
                box["t1"] = time.time()
                box["done"].set()
        st["busy"] = box
        threading.Thread(target=make, name="klip-fm-preview", daemon=True).start()

    def _fm_preview_poll(self, wait: bool = False) -> None:
        """Give the best the KLIP-FM preview made in the background, if it is done, and start the one waiting.

        Parameters
        ----------
        wait : bool, default False
            Whether to wait for the one being made, servicing the live window meanwhile.

        Returns
        -------
        _fmp : dict
            ``busy`` the next one, if one waited, else None, and the one done counted in its ``stats``: failed,
            or shown with its time from the new best and its own.
        _best_images : dict
            The preview taken (:meth:`_fm_preview_apply`).
        """
        st = self.__dict__.get("_fmp")
        if not st or st["busy"] is None:
            return
        box = st["busy"]
        if not box["done"].is_set():
            if not wait:
                return
            from .parallel import run_idle_hooks
            while not box["done"].wait(0.1):
                run_idle_hooks()
        st["busy"] = None
        stats = self._fm_preview_state()["stats"]
        made = float(box["t1"] or time.time()) - float(box["t0"])
        stats["make_sum"] += made
        stats["make_max"] = max(stats["make_max"], made)
        if box["exc"] is not None:
            stats["failed"] += 1
            self.log(f"  KLIP-FM preview failed: {box['exc']!r}")
        elif self._fm_preview_apply(box, box["fm"]):
            lag = time.time() - float(box.get("t_ask") or box["t0"])
            stats["shown"] += 1
            stats["lag_sum"] += lag
            stats["lag_max"] = max(stats["lag_max"], lag)
        nxt, st["next"] = st["next"], None
        if nxt is not None and self._best_images.get("record") is nxt["rec"]:
            self._fm_preview_start(nxt)

    def _fm_preview_finish(self) -> None:
        """Wait for the KLIP-FM previews made in the background at a search's end, the best's last.

        The best keeps its preview for the annulus' end, the display's and, where the search's trials carry no
        clean image, the products', which take the preview's clean image without a validation.  The thread then
        no longer reduces in the annulus' zone as the next annulus starts.

        Returns
        -------
        _fmp : dict
            Nothing being made or waiting, and the wait added to its ``stats``' ``end_wait``.
        _best_images : dict
            The best's preview taken.
        """
        t0 = time.time()
        while True:
            st = self.__dict__.get("_fmp")
            if not st or (st["busy"] is None and st["next"] is None):
                break
            if st["busy"] is None:
                nxt, st["next"] = st["next"], None
                if self._best_images.get("record") is not nxt["rec"]:
                    continue
                self._fm_preview_start(nxt)
            self._fm_preview_poll(wait=True)
        if self.__dict__.get("_fmp") is not None:
            self._fm_preview_state()["stats"]["end_wait"] += time.time() - t0

    def _fm_preview_note(self, ia: int) -> Optional[Dict[str, Any]]:
        """Log what the KLIP-FM previews made in the background cost an annulus, and start its counts over.

        A preview's jobs queue behind the trials the CPU workers hold, so it comes some time after its new best,
        and the search's end waits for the last (:meth:`_fm_preview_finish`).  A user's note of 2026-12-11 planned
        to report that wait on runs with half the CPU workers.  The line gives how many new bests asked for one,
        how many were made and shown, the time from a new best to its preview, and the end's wait.  On a synthetic
        search of 24 trials whose previews took 2 s longer than a trial it read ``annulus 1: KLIP-FM previews in the
        background for 6 new bests, 2 made and 1 shown, each shown 3s after its best on average and 3s at most, and
        the search's end waited 3s for the last``.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.

        Returns
        -------
        numbers : dict or None
            ``asked``, ``made``, ``shown``, ``failed`` and ``replaced``, those asked for and neither shown nor
            failed, ``lag_mean_s`` and ``lag_max_s`` from a new best to its preview, ``make_mean_s`` and
            ``make_max_s`` from a preview's start to its end, and ``end_wait_s``, the times to the millisecond, so
            a fast preview does not read as 0 (a note from the GitHub agent, 2026-12-12).  None when the annulus
            asked for none in the background.
        _fmp : dict
            Its ``stats`` started over.
        """
        st = self.__dict__.get("_fmp")
        if st is None or "stats" not in st:
            return None
        s, st["stats"] = st["stats"], dict(FM_PREVIEW_STATS)
        asked, made, shown, failed = (int(s[k]) for k in ("asked", "made", "shown", "failed"))
        if not asked:
            return None
        out = {"asked": asked, "made": made, "shown": shown, "failed": failed,
               "replaced": max(asked - shown - failed, 0),
               "lag_mean_s": round(s["lag_sum"] / shown, 3) if shown else None,
               "lag_max_s": round(s["lag_max"], 3) if shown else None,
               "make_mean_s": round(s["make_sum"] / made, 3) if made else None,
               "make_max_s": round(s["make_max"], 3) if made else None,
               "end_wait_s": round(s["end_wait"], 3)}
        line = (f"  annulus {ia + 1}: KLIP-FM previews in the background for {asked} new best{'s' * (asked != 1)}, "
                f"{made} made and {shown} shown" + (f", {failed} failed" if failed else ""))
        if shown:
            line += (f", each shown {_dur(out['lag_mean_s'])} after its best on average and "
                     f"{_dur(out['lag_max_s'])} at most")
        if out["end_wait_s"] >= 1.0:
            line += f", and the search's end waited {_dur(out['end_wait_s'])} for the last"
        else:                                   # nothing left to make, or a moment's wait (a note of 2026-12-11)
            line += ", and the search's end waited under a second"
        self.log(line)
        return out

    def _search_annulus(self, ia: int) -> None:
        """Run annulus ``ia``'s evaluations from the history's length to ``n_iter``.

        While it runs, :attr:`_in_search` is set, so no reduction of the search goes to a card that has a worker
        free (:meth:`_card_free_on`), since the cards' lanes have theirs.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.

        Returns
        -------
        _in_search : bool
            True while it runs, and as it was again after.
        """
        with self._search_trials():
            self._search_annulus_on(ia)

    @contextlib.contextmanager
    def _search_trials(self):
        """Mark the trials of a search's history while they reduce, the seed and a reseed among them.

        Their jobs then never go to a card with a worker free (:meth:`_card_free_on`), since each trial is placed
        by its lane, and the seed and a reseed go to the CPU workers as they did.

        Yields
        ------
        None
            While the trials reduce.
        _in_search : bool
            True meanwhile, and as it was again after.
        """
        was = getattr(self, "_in_search", False)
        self._in_search = True
        try:
            yield
        finally:
            self._in_search = was

    def _search_annulus_on(self, ia: int) -> None:
        """Run annulus ``ia``'s evaluations from the history's length to ``n_iter``, :meth:`_search_annulus` holding
        :attr:`_in_search`.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.
        """
        c = self.cfg
        n_iter = c.per_annulus(c.n_iter, ia)
        opt = self._make_optimizer(ia)
        cards = self._card_lanes()
        if cards:
            if self._search_lanes(ia, n_iter, opt, cards):
                return self._search_annulus_on(ia)
            return
        if self._pipelined():
            if self._search_pipeline(ia, n_iter, opt):
                return self._search_annulus_on(ia)
            return
        if self._batch_now() > 1:
            why = " (each trial picks its k as it runs, so batches go whole)" \
                if str(c.batch_mode).lower() == "pipeline" else ""
            self.log(f"[ann {ia+1}] batches of {self._batch_now()} trials, each batch whole{why}")
        while len(self.history) < n_iter:
            nb = max(1, min(self._batch_now(), n_iter - len(self.history)))
            t_loop = time.time()
            props = self._repro.take(nb) if self._repro is not None else opt.ask(self.history, self.rng, nb)
            if not props:                       # a reproduction at the end of its records
                break
            if nb > 1 and self._batch_concurrent():
                if self._search_batch(ia, n_iter, props, t_loop):
                    return self._search_annulus_on(ia)
                continue
            for b, pr in enumerate(props):
                phase = pr.flags.get("phase", "tpe")
                is_random = phase in ("warmup", "explore", "random")
                x = self._repro_x(pr, len(self.history)) if self._repro is not None else \
                    self._project(pr.x, is_random=is_random)   # optimizer already tied link_params
                self._hb_eval(ia, len(self.history) + 1, n_iter, phase)
                rec, inj, clean = self.evaluate_mean(
                    x, phase, tag=f"a{ia+1}_e{len(self.history)+1}",
                    on_draw=lambda j, nd, r, i_, c_: self._on_draw(ia, j, nd, r, i_, c_))
                if self._after_eval(ia, n_iter, phase, rec, inj, clean, t_loop, checkpoint=b == len(props) - 1):
                    return self._search_annulus_on(ia)
                t_loop = time.time()

    def _batch_concurrent(self) -> bool:
        """Whether a batch of proposals (``RunConfig.batch > 1``) is evaluated concurrently:
        on a parallel reducer, outside the k-scan modes (where each draw picks its own k and
        the draws stay one after another)."""
        return self._parallel_reducer() and self.SHARE_CLEAN and not self._kscan_active()

    def _search_batch(self, ia: int, n_iter: int, props, t_loop: float) -> bool:
        """Evaluate a batch of proposals concurrently (``RunConfig.batch``, ``--batch``).

        Each proposal is projected, its eval index assigned and its draws' positions drawn
        at ask time, in proposal order -- the generator calls a one-at-a-time batch makes.
        Then every proposal's clean and injected reductions go out together, and the trials
        are scored and appended in index order, so the history does not depend on which
        finishes first.  The same batch evaluated one proposal at a time gives the same
        history.  Returns True when a re-calibration restarted the annulus.

        The checkpoint is taken once the whole batch is in, as for a batch evaluated one
        proposal at a time: a run stopped part way through a batch resumes at its start,
        asks for the same proposals and reduces them again, so the resumed run is the one
        that never stopped.  ``wall_s`` of each trial counts from the batch's dispatch."""
        n = max(int(self.cfg.n_remeasure), 1)
        prepared = []
        for b, pr in enumerate(props):
            phase = pr.flags.get("phase", "tpe")
            x = self._repro_x(pr, len(self.history) + b) if self._repro is not None else \
                self._project(pr.x, is_random=phase in ("warmup", "explore", "random"))
            cfg = self.space.decode(x)
            draws = [self._draw_sources(cfg, self.contrast) for _ in range(n)]
            prepared.append((phase, x, cfg, draws, f"a{ia+1}_e{len(self.history) + 1 + b}",
                             self.rng.bit_generator.state))
        calls: List[Callable[[], Any]] = []
        backs: List[List[float]] = [[] for _ in prepared]
        for (_, _, cfg, draws, tag, _), back in zip(prepared, backs):
            calls += self._timed(self._trial_calls(cfg, draws, tag), back)
        t0 = time.time()
        on_draw = (lambda j, nd, r, i_, c_: self._on_draw(ia, j, nd, r, i_, c_)) if n > 1 else None
        with contextlib.closing(self._run_ordered(calls, len(calls))) as stream:
            for b, (phase, x, cfg, draws, tag, rng_after) in enumerate(prepared):
                self._hb_eval(ia, len(self.history) + 1, n_iter, phase)
                rec, inj, clean = self._trial_finish(x, cfg, phase, tag, draws, stream, on_draw, t0,
                                                     combine=n > 1, back=backs[b])
                if self._after_eval(ia, n_iter, phase, rec, inj, clean, t_loop, rng_state=rng_after,
                                    checkpoint=b == len(prepared) - 1):
                    return True
                t_loop = time.time()
        return False

    def _after_eval(self, ia: int, n_iter: int, phase: str, rec: EvalRecord, inj: EvalImages,
                    clean: Optional[EvalImages], t_loop: float,
                    rng_state: Optional[Dict[str, Any]] = None, checkpoint: bool = True) -> bool:
        """Record one search trial: history, best images, files, display, log, checkpoint,
        running stitch, and the re-calibration revisit.  Returns True when the revisit
        reset the annulus (the caller restarts its search).  ``rng_state``: the generator
        state right after this trial's draws, restored before such a reset when later
        proposals of a concurrent batch have drawn already.  ``checkpoint=False`` inside a
        batch: the batch is checkpointed once, after its last trial."""
        i = self._append(rec)
        self._eval_bookkeeping(ia, n_iter, i, phase, rec, inj, clean, t_loop, checkpoint)
        rc = self._recal_check(ia, i)
        if rc is None:
            return False
        if rc[0] == "reset" and rng_state is not None:
            self.rng.bit_generator.state = rng_state   # as if the batch had stopped here
        return self._recal_apply(ia, rc)

    def _eval_bookkeeping(self, ia: int, n_iter: int, i: int, phase: str, rec: EvalRecord, inj: EvalImages,
                          clean: Optional[EvalImages], t_loop: float, checkpoint: bool = True,
                          count_batch: bool = True) -> None:
        """Do everything after a trial enters the history.

        That is the cards' log lines, a step of the automatic share (:meth:`_card_adapt`), which the trials
        dispatched next carry, and of the trials in flight (:meth:`_batch_adapt`), the best images, the
        trial's files, the checkpoint, the running stitch, the
        display and the log line.  The display comes last, so the trial is processed but for its own panel when
        the display counts its time from the dispatch.  The log line then gives the same two numbers,
        ``reduce`` from the dispatch until its last reduction was back and ``eval`` until now.  With several
        trials in flight neither the interval between two evaluations nor ``wall_s`` is either of them (NEAR2
        note, 2026-10-12).

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.
        n_iter : int
            The annulus' number of evaluations.
        i : int
            The trial's index in the history.
        phase : str
            Its phase.
        rec : EvalRecord
            Its record.
        inj : EvalImages
            Its injected images.
        clean : EvalImages or None
            Its clean images.
        t_loop : float
            No longer used.
        checkpoint : bool, default True
            Whether to take the checkpoint, False inside a batch, which is checkpointed after its last trial.
        count_batch : bool, default True
            Whether the trial counts toward the stretches of the trials in flight (:meth:`_batch_adapt`), False for
            a card lane's trial (:meth:`_search_lanes`).
        """
        c = self.cfg
        t0 = time.time()
        for line in getattr(self.reducer, "take_card_notes", lambda: [])():
            self.log(line)
        self._card_adapt(ia, rec)                  # the trials that go out next carry a new share
        if count_batch:
            self._batch_adapt(ia)                  # and go out to a new number in flight
        bi, bs = self.history.best()
        tb = time.time()
        self._fm_preview_poll()                    # a best's preview made in the background, if it is done
        if i == bi and inj.image is not None and inj.image.ndim == 2:
            self._set_best_images(rec, inj, clean)
        tb2 = time.time()
        self._save_eval_images(rec, inj, clean)
        t1 = time.time()
        if checkpoint:
            self.checkpoint(routine=True)
        t2 = time.time()
        if c.stitch_every and c.stitch_every > 0 and (i + 1) % int(c.stitch_every) == 0:
            self._running_stitch_due(ia)
        t3 = time.time()
        self._emit("on_eval", rec, inj, clean, i == bi)
        t4 = time.time()
        t_disp = rec.meta.get("t_dispatch")
        eval_s = None if t_disp is None else time.time() - float(t_disp)
        elapsed = time.time() - self.wall0 + self.wall_prev
        _sd = rec.meta.get("draw_sd")
        _dn = rec.meta.get("draw_n")
        _df = int(rec.meta.get("draw_failed") or 0)
        _uf = rec.meta.get("score_unfloored")
        _how = ([f"floored from {_uf:.3f}"] if _uf is not None else []) + (
            [f"mean of {_dn}"] + ([f"sd {_sd:.2f}"] if _sd is not None else []) + ([f"{_df} failed"] if _df else [])
            if _dn else [])
        self.log(f"[ann {ia+1}] eval {i+1}/{n_iter} {phase:<7s} score={rec.score if rec.score is None else round(rec.score,3)}"
                 + (f" ({', '.join(_how)})" if _how else "")
                 + (f" [{rec.meta['why']}]" if rec.score is None and rec.meta.get("why") else "")
                 + f" raw={rec.raw_score if rec.raw_score is None else round(rec.raw_score,3)}"
                 f" best={bs:.3f}@{bi+1}  contrast={self.contrast:.2e}"
                 f"  reduce {_secs(rec.reduce_s)} / eval {_secs(eval_s)}  ({elapsed/3600:.2f} h)")
        self._tally_draws(ia, rec)
        # the pipelined search adds these to its main-process numbers (_main_note)
        self._rest_split = {"checkpoint": t2 - t1, "stitch": t3 - t2, "display": t4 - t3, "best": tb2 - tb,
                            "files": (tb - t0) + (t1 - tb2) + (time.time() - t4)}

    #: the share of failed draws, after at least ``FAILED_DRAWS_AFTER`` of them, at which the
    #: log warns once per annulus (the end of the search gives the count either way)
    FAILED_DRAWS_WARN = 0.1
    FAILED_DRAWS_AFTER = 20

    def _tally_draws(self, ia: int, rec: EvalRecord) -> None:
        """Count a search trial's draws and failed draws, with their reasons, and warn once
        when failures are common.  Each failed draw also says why on its own line, but a
        rate is what shows a systematic cause: at 1.1 FWHM the inner guard failed half the
        draws for 400 evaluations before the run was stopped (NEAR2 note, 2026-10-13)."""
        t = self._draw_tally.setdefault(ia, {"n": 0, "failed": 0, "why": collections.Counter(),
                                             "warned": False, "since_resume": False})
        if rec.meta.get("draw_n"):
            n, whys = int(rec.meta["draw_n"]), [w for w in (rec.meta.get("draw_why") or []) if w]
        else:
            n, whys = 1, ([rec.meta.get("why") or "score not finite"] if rec.score is None else [])
        t["n"] += n
        t["failed"] += len(whys)
        t["why"].update(whys)
        if (not t["warned"] and t["n"] >= self.FAILED_DRAWS_AFTER
                and t["failed"] >= self.FAILED_DRAWS_WARN * t["n"]):
            t["warned"] = True
            self.log(f"  ** annulus {ia+1}: {t['failed']} of the first {t['n']} draws failed "
                     f"({_whys(t['why'])}).  A failed draw does not count toward its trial's mean.  "
                     f"Each one's reason is on its log line and in results.jsonl (meta 'why', 'draw_why')")

    def _draw_note(self, ia: int) -> None:
        """The end of a search: how many of its draws failed, and why."""
        t = self._draw_tally.get(ia)
        if not t or not t["failed"]:
            return
        since = " since the resume" if t["since_resume"] else ""
        self.log(f"  note: {t['failed']} of {t['n']} draws{since} failed ({_whys(t['why'])})")

    def _recal_check(self, ia: int, i: int) -> Optional[Tuple[str, float, Optional[float], Optional[float]]]:
        """The re-calibration revisit after the trial at index ``i``, decided but not acted
        on: None, ``("capped", S/N, cap, None)`` (a note only) or ``("reset", S/N, cap,
        new contrast)``.  A reproduction restarts where the reproduced run did, at its contrast."""
        if self._repro is not None:            # a reproduction restarts where the run did, and nowhere else
            newc = self._repro.reset_after(i)
            return None if newc is None else ("reset", float("nan"), None, float(newc))
        c = self.cfg
        cc = c.calibration
        if not (not self._extend_mode and i + 1 == cc.recal_check and self._recal_done < cc.recal_budget
                and cc.recal_budget > 0
                and not (cc.forced and len(cc.forced) > ia and cc.forced[ia] and cc.forced[ia] > 0)):
            return None
        y = self._unfloored_y()                 # the means, as before RunConfig.score_floor
        yv = y[1:cc.recal_check] if c.seed_default else y[:cc.recal_check]
        yv = yv[np.isfinite(yv)]
        if yv.size < 3:
            return None
        top = np.sort(yv)[::-1][:cc.recal_ntop]
        mwu = float(np.median(top))
        if cc.target[0] <= mwu <= cc.target[1]:
            return None
        # the cap is the smaller of the two: `ceiling` (IDL cmax_cal, off by default) and
        # `max_contrast` (the physical one, 0.1 by default)
        caps = [v for v in (cc.ceiling, cc.max_contrast) if v is not None]
        cap = min(caps) if caps else None
        if mwu < cc.target[0] and cap is not None and self.contrast >= 0.999 * cap:
            return ("capped", mwu, cap, None)
        fac = float(np.clip(cc.aim / max(mwu, 0.1), cc.step_clip[0], cc.step_clip[1]))
        newc = self.contrast * fac
        if cap is not None:
            newc = min(newc, cap)
        return ("reset", mwu, cap, newc)

    def _recal_apply(self, ia: int, rc) -> bool:
        """Act on :meth:`_recal_check`: log the note, or rescale the contrast and restart the
        annulus (True)."""
        kind, mwu, cap, newc = rc
        cc = self.cfg.calibration
        if kind == "capped":
            self.log(f"  re-cal: median top-{cc.recal_ntop} S/N {mwu:.2f} below {cc.target}, but the "
                     f"contrast is already at its cap {cap:.2e} -- a source brighter than that is "
                     f"not a calibration; continuing at {self.contrast:.2e}")
            return False
        if self._repro is not None:
            self.log(f"  re-cal: as the reproduced run did here, contrast {self.contrast:.2e} -> {newc:.2e}, "
                     f"restarting annulus")
            self._repro.next_history()
        else:
            self.log(f"  re-cal: median top-{cc.recal_ntop} S/N {mwu:.2f} outside "
                     f"{cc.target}; contrast {self.contrast:.2e} -> {newc:.2e}; restarting annulus")
        self.contrast = newc
        self._recal_done += 1
        self._reset_history(ia)
        return True

    # -- pipelined batches (RunConfig.batch_mode "pipeline") ----------------------
    def _batch_now(self) -> int:
        """Return the trials in flight the search keeps now: ``RunConfig.batch``, but 1 under ``batch_auto``
        on a serial reducer, where trials in flight would only make the proposals staler."""
        c = self.cfg
        if getattr(c, "batch_auto", False) and not self._parallel_reducer():
            return 1
        return max(int(c.batch), 1)

    def _pipelined(self) -> bool:
        """Whether this annulus search keeps ``batch`` trials in flight
        (:meth:`_search_pipeline`), as it always does under ``batch_auto`` on a parallel reducer.  Not
        in the k-scan modes, where each draw picks its own k while it is evaluated, and so draws
        positions mid-trial."""
        c = self.cfg
        auto = bool(getattr(c, "batch_auto", False)) and self._parallel_reducer()
        return ((self._batch_now() > 1 or auto)
                and str(getattr(c, "batch_mode", "sync")).lower() == "pipeline"
                and self.SHARE_CLEAN and not self._kscan_active())

    def _search_pipeline(self, ia: int, n_iter: int, opt) -> bool:
        """Search an annulus with ``batch`` trials always in flight.

        The first ``batch`` proposals are asked together.  From then on, each time the oldest trial is scored
        it enters the history, the next proposals are asked from that history (the pending trials count
        toward the warm-up and the grid, but cannot train the model), as many as bring the trials in flight
        back to ``batch``, their positions are drawn and their reductions go out, and only then are the
        finished trial's files, display, log line and checkpoint done.  Every generator call happens on this
        thread in index order, so with a fixed ``batch`` a seed gives one run whatever the machine and
        however the reductions finish.  Under ``RunConfig.batch_auto`` the number moves with the timings
        (:meth:`_batch_adapt`), and so does the trajectory.  The checkpoint records the trials in flight,
        with the shares each went out with, and a resume reduces them again before it asks for anything new,
        so the resumed run is the run that never stopped.  A re-calibration drops the trials in flight and
        puts the generator back where it was after the trial that triggered it.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.
        n_iter : int
            The annulus' number of evaluations.
        opt : Optimizer
            The optimizer.

        Returns
        -------
        restarted : bool
            True when a re-calibration restarted the annulus.
        """
        c = self.cfg
        b = self._batch_now()
        auto = bool(getattr(c, "batch_auto", False))
        n = max(int(c.n_remeasure), 1)
        per_trial = n + (1 if self._needs_clean() else 0)
        window = max(b, int(c.batch_max)) if auto else b       # the most trials ever in flight
        q = _ReductionQueue(window * per_trial if self._parallel_reducer() else 1)
        if not q.serial:
            self._start_workers()
        pend: collections.deque = collections.deque()
        self._inflight = pend
        on_draw = (lambda j, nd, r, i_, c_: self._on_draw(ia, j, nd, r, i_, c_)) if n > 1 else None

        def dispatch(item):
            item["t0"], item["back"], item["ready"] = time.time(), [], []
            # shares= only for a resumed trial that went out with some, so a _trial_calls of the old
            # signature (a test's spy) still serves every other trial
            kw = {"shares": item["card_shares"]} if item.get("card_shares") is not None else {}
            calls = self._timed(self._trial_calls(item["cfg"], item["draws"], item["tag"], **kw), item["back"])
            if item.get("card_shares") is None:
                item["card_shares"] = self._card_trial_shares.get(item["tag"])
            # each call notes when it is done, scored too: when the trial is ready for this thread
            scored = self._timed(self._scored_calls(calls, item["draws"]), item["ready"])
            item["calls"] = len(scored)
            for fn in scored:
                q.submit(fn)
            pend.append(item)

        def ask(k_new):
            rp = self._repro
            t_m = time.perf_counter()
            props = rp.take(k_new) if rp is not None else opt.ask(self._ask_history(pend), self.rng, k_new)
            self._ask_model_s = getattr(self, "_ask_model_s", 0.0) + time.perf_counter() - t_m
            for pr in props:
                phase = pr.flags.get("phase", "tpe")
                x = self._repro_x(pr, len(self.history) + len(pend)) if rp is not None else \
                    self._project(pr.x, is_random=phase in ("warmup", "explore", "random"))
                cfg = self.space.decode(x)
                draws = [self._draw_sources(cfg, self.contrast) for _ in range(n)]
                item = {"phase": phase, "x": x, "cfg": cfg, "draws": draws,
                        "tag": f"a{ia+1}_e{len(self.history) + len(pend) + 1}",
                        "rng_after": self.rng.bit_generator.state}
                if rp is not None and pr.card_shares is not None:
                    item["card_shares"] = list(pr.card_shares)
                dispatch(item)

        try:
            for item in self._resume_items():
                dispatch(item)
            if not pend and len(self.history) < n_iter:
                if auto:
                    self.log(f"[ann {ia+1}] {b} trials in flight to start with, adjusted every "
                             f"{int(c.batch_adapt_every)} trials between {int(c.batch_min)} and {int(c.batch_max)}: "
                             f"the next goes out as soon as the oldest is in")
                else:
                    self.log(f"[ann {ia+1}] {b} trials in flight: the next goes out as soon as the oldest is in")
                ask(min(b, n_iter - len(self.history)))
            t_loop = time.time()
            acc = self._main_acc if isinstance(self._main_acc, dict) else None
            while pend:
                item = pend[0]
                self._hb_eval(ia, len(self.history) + 1, n_iter, item["phase"])
                t_take, w0 = time.time(), q.wait_s
                rdy = item.get("ready") or []
                wait = max(t_take - max(rdy), 0.0) if rdy and len(rdy) >= item.get("calls", 0) else 0.0
                rec, inj, clean = self._trial_finish(item["x"], item["cfg"], item["phase"], item["tag"],
                                                     item["draws"], q, on_draw, item["t0"], combine=n > 1,
                                                     back=item["back"])
                t_scored = time.time()
                pend.popleft()
                i = self._append(rec)
                rc = self._recal_check(ia, i)
                if rc is not None and rc[0] == "reset":
                    pend.clear()
                    q.close()                       # the dropped trials' reductions that have not started
                    self.rng.bit_generator.state = item["rng_after"]
                    self._eval_bookkeeping(ia, n_iter, i, item["phase"], rec, inj, clean, t_loop)
                    return self._recal_apply(ia, rc)
                t_rec = time.time()
                m0, c0 = getattr(self, "_ask_model_s", 0.0), time.thread_time()
                # back to the trials in flight asked for, which _batch_adapt moves under batch_auto
                k = min(self._batch_now() - len(pend), n_iter - len(self.history) - len(pend))
                if k > 0:
                    ask(k)                          # the pool keeps working through what follows
                t_ask = time.time()
                model_s, cpu_s = getattr(self, "_ask_model_s", 0.0) - m0, time.thread_time() - c0
                self._eval_bookkeeping(ia, n_iter, i, item["phase"], rec, inj, clean, t_loop)
                if acc is not None:
                    waited = q.wait_s - w0
                    acc["n"] += 1
                    acc["wait"] += waited
                    acc["trial_wait"] += wait
                    acc["score"] += t_scored - t_take - waited
                    acc["record"] += t_rec - t_scored
                    acc["propose"] += t_ask - t_rec
                    acc["propose_model"] = acc.get("propose_model", 0.0) + model_s
                    acc["propose_cpu"] = acc.get("propose_cpu", 0.0) + cpu_s
                    acc["rest"] += time.time() - t_ask
                    for k, v in (getattr(self, "_rest_split", None) or {}).items():
                        acc["rest_" + k] = acc.get("rest_" + k, 0.0) + float(v)
                if rc is not None:
                    self._recal_apply(ia, rc)
                t_loop = time.time()
            return False
        finally:
            self._inflight = None
            q.close()

    def _ask_history(self, pend) -> History:
        """Return the history the optimizer proposes from.

        It is the trials scored so far, then the pending ones as unscored rows.  They advance the warm-up
        count and the grid, and cannot train the model.  The rows go behind the history's own arrays
        (:meth:`~klip_tpe.optimizers.History.with_rows`), so asking copies nothing of the history, which a
        copy for every trial did until 2026-11-17 (four copies of 4.5 MB at 10,000 trials of a 56-D space).

        Parameters
        ----------
        pend : sequence of dict
            The trials in flight.

        Returns
        -------
        history : History
            The history, good until its next append.
        """
        if not pend:
            return self.history
        return self.history.with_rows([it["x"] for it in pend],
                                      [{"phase": it["phase"], "pending": True} for it in pend])

    def _pending_state(self) -> Optional[List[Dict[str, Any]]]:
        """Return the trials in flight, as the checkpoint stores them.

        Returns
        -------
        pending : list of dict or None
            Each trial's ``phase``, ``x``, ``tag``, ``draws``, ``rng_after`` and, under the automatic share,
            ``card_shares``, in JSON, None with none in flight.  With the cards on lanes of their own
            (:meth:`_search_lanes`) each also gives its ``lane``, its card or -1 for the CPU workers,
            ``asked_at`` and ``rng_before``, the CPU workers' lane's trials first.
        """
        lanes = getattr(self, "_lanes", None)
        if lanes:
            items = [it for L in lanes for it in L["pend"]]
            if not items:
                return None
            return [{"phase": it["phase"], "x": [float(v) for v in it["x"]], "tag": it["tag"],
                     "draws": [[list(s.as_tuple()) for s in d] for d in it["draws"]],
                     "rng_after": it.get("rng_after"), "rng_before": it.get("rng_before"),
                     "lane": int(it.get("lane", -1)), "asked_at": it.get("asked_at")}
                    for it in items]
        pend = getattr(self, "_inflight", None)
        if not pend:
            return None
        return [{"phase": it["phase"], "x": [float(v) for v in it["x"]], "tag": it["tag"],
                 "draws": [[list(s.as_tuple()) for s in d] for d in it["draws"]],
                 "rng_after": it["rng_after"],
                 **({"card_shares": list(it["card_shares"])} if it.get("card_shares") is not None else {})}
                for it in pend]

    def _take_resume_pending(self) -> List[Dict[str, Any]]:
        """Return the trials a checkpoint had in flight, rebuilt for :meth:`_search_pipeline`, once.

        They must continue this annulus' history, the first being its next evaluation, else they are asked
        again.  Each keeps the shares it went out with (``card_shares``), so its jobs go to the same cards,
        unless the placement changed (:meth:`_card_place_moved`), when :meth:`_resume_items` drops them.  The
        trials of the lanes (:meth:`_search_lanes`) are tagged in the order they were asked and scored in the
        order they came in, so theirs must be this annulus' distinct tags, none past the history's length and
        the trials in flight.

        Returns
        -------
        items : list of dict
            Each trial's ``phase``, ``x``, ``cfg``, ``tag``, ``draws``, ``rng_after`` and ``card_shares``, and
            ``lane``, ``asked_at`` and ``rng_before`` for a trial of the lanes.
        """
        raw, self._resume_pending = getattr(self, "_resume_pending", None), None
        nxt = f"a{self.ia + 1}_e{len(self.history) + 1}"
        if raw and any("lane" in d for d in raw):
            pre = f"a{self.ia + 1}_e"
            tags = [str(d.get("tag", "")) for d in raw]
            nums = [int(t[len(pre):]) if t.startswith(pre) and t[len(pre):].isdigit() else -1 for t in tags]
            if min(nums) < 1 or len(set(nums)) != len(nums) or max(nums) > len(self.history) + len(raw):
                self.log(f"  (checkpoint's trials in flight on the lanes, {', '.join(tags)}, do not continue the "
                         f"{len(self.history)} evaluations of annulus {self.ia + 1}: asked again)")
                raw = None
        elif raw and raw[0].get("tag") != nxt:
            self.log(f"  (checkpoint's trials in flight start at {raw[0].get('tag')}, not {nxt}: asked again)")
            raw = None
        items = []
        for d in raw or []:
            x = np.asarray(d["x"], float)
            it = {"phase": d["phase"], "x": x, "cfg": self.space.decode(x), "tag": d["tag"],
                  "draws": [[Source(*s) for s in dr] for dr in d["draws"]],
                  "rng_after": d["rng_after"], "card_shares": d.get("card_shares")}
            if "lane" in d:
                it.update(lane=int(d["lane"]), asked_at=d.get("asked_at"), rng_before=d.get("rng_before"))
            items.append(it)
        return items

    def _resume_items(self, lanes: bool = False) -> List[Dict[str, Any]]:
        """Return the trials a checkpoint had in flight (:meth:`_take_resume_pending`), to go out again.

        Each keeps the shares it went out with, unless this resume changed the placement
        (:meth:`_card_place_moved`).  Its shares were then of the other kind, of the trials or of their
        injected draws, so it goes out with the share of the moment, which its record then carries.  Read
        as the new kind, the old shares had sent 5 of a resume's first 30 trials to the card, which then
        idled for 23 minutes (a user's note of 2026-11-30).  The trials of the lanes (:meth:`_search_lanes`)
        that go out again on a search without them are tagged afresh from the next evaluation, in order, since
        their tags were in the order they were asked, not scored.

        Parameters
        ----------
        lanes : bool, default False
            Whether they go out on the lanes.

        Returns
        -------
        items : list of dict
            The trials, as :meth:`_take_resume_pending` builds them.
        """
        items = self._take_resume_pending()
        if any(it.get("card_shares") is not None for it in items) and self._card_place_moved():
            for it in items:
                it["card_shares"] = None
            place = self._card_place()
            was = self._card_place_saved if self._card_place_saved in ("whole", "split") else "split"
            now = "on the CPU workers' lane" if place == "side" else f"with the share of {_PLACE_WHAT[place]}"
            self.log(f"  card: the {len(items)} trial(s) in flight went out with shares of {_PLACE_WHAT[was]}, "
                     f"so they go out again {now} now")
        if not lanes and any("lane" in it for it in items):
            for k, it in enumerate(items):
                it["tag"] = f"a{self.ia + 1}_e{len(self.history) + k + 1}"
                it.pop("lane", None)
        return items

    # -- the cards on lanes of their own (--gpu-place side) --------------------------------
    #: trials between two lines on the lanes' pace (:meth:`_lane_note`), the stretch of the automatic share
    #: these lines replace
    LANE_NOTE_EVERY = 25

    def _card_queue(self) -> int:
        """Return the trials each card's lane keeps queued (``PartitionedReducer.card_queue``, ``--gpu-queue``).

        Returns
        -------
        k : int
            At least 1, :data:`klip_tpe.parallel.CARD_QUEUE` for a reducer that says none.
        """
        from .parallel import CARD_QUEUE
        try:
            return max(int(getattr(self.reducer, "card_queue", CARD_QUEUE) or CARD_QUEUE), 1)
        except (TypeError, ValueError):
            return CARD_QUEUE

    def _card_queue_auto(self) -> bool:
        """Return whether each card's lane adjusts its queue (``PartitionedReducer.card_queue_auto``).

        ``--gpu-queue auto`` sets it, the default for a new run.

        Returns
        -------
        auto : bool
            True when the reducer says so, never in a reproduction, whose trials go out in the history's order.
        """
        return bool(getattr(self.reducer, "card_queue_auto", False)) and getattr(self, "_repro", None) is None

    def _lane_queue_start(self, ia: int, cards: Sequence[int]) -> Dict[int, int]:
        """Return the trials each card's lane keeps queued as an annulus' search on the lanes starts.

        Under ``--gpu-queue auto`` it is where the lane was, in this process or as the checkpoint kept it, else
        :meth:`_card_queue`.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.
        cards : sequence of int
            The cards with a lane.

        Returns
        -------
        queues : dict of int to int
            Each card's number.
        """
        kq = self._card_queue()
        was = dict(getattr(self, "_lane_queue", None) or {}) if self._card_queue_auto() else {}
        return {int(k): min(max(int(was.get(int(k), kq)), kq), max(CARD_QUEUE_MAX, kq)) for k in cards}

    def _card_lanes(self) -> List[int]:
        """Return the cards that get a lane of their own in this annulus' search, under ``--gpu-place side``.

        Returns
        -------
        cards : list of int
            Each card up in the pool with a share above 0, counted from 0.  Empty under another placement, in a
            reproduction, which takes its trials in the history's order (:meth:`reproduce`), without a card, and
            where the pipelined search keeps no trials in flight (a serial reducer, the k-scan modes).
        """
        if self._card_place() != "side" or getattr(self, "_repro", None) is not None:
            return []
        if not isinstance(self.reducer, PartitionedReducer) or not self._parallel_reducer() \
                or not self.SHARE_CLEAN or self._kscan_active():
            return []
        try:
            if max(self.reducer.card_shares_start() or [0.0]) <= 0:
                return []
        except ValueError:
            return []
        self._start_workers()                     # the pool knows which cards it has
        cs = self.reducer.card_summary()
        if not cs:
            return []
        # a card of share 0 among several (--gpu-share 0,8) is turned off
        return [int(c.get("index", k)) for k, c in enumerate(cs.get("cards") or [])
                if c.get("up", True) and float(c.get("share", 1.0) or 0.0) > 0]

    # -- the cards outside the search, while they have a worker free (--gpu-place side) ------------
    #: the file of the jobs a free card reduced outside the search, which a reproduction sends to it again
    #: (:data:`klip_tpe.reproduce.CARD_JOBS`)
    CARD_JOBS = "card_jobs.jsonl"

    def _card_free_on(self) -> bool:
        """Return whether a reduction's jobs may go to a card that has a worker free.

        With the cards on lanes of their own (``--gpu-place side``) the stages outside the search reduce on
        the CPU workers and on any card with a worker free, the CPU workers taking a backup copy of a job a
        card still holds once they have nothing else (:meth:`klip_tpe.parallel.ProcessPool._dispatch_free`).
        That keeps a run with a card from ever being slower than the CPU alone (a user's note of 2026-12-06),
        and gives the card a part of the stages where it sat idle: the validation, the final grid's 446 min on
        the joint Procyon run (a user's note of 2026-12-08), the calibration and the products.  The search's
        reductions stay off, since the cards' lanes have theirs (:attr:`_in_search`), and so does a
        reproduction's, which sends each job where the run's went (:meth:`_reduce`).  So do the commands that
        read a run without running it, such as ``rescore`` and ``rereduce``, outside :meth:`_live`.

        Returns
        -------
        on : bool
            True under ``--gpu-place side`` with a card's share above 0, while the run runs (:meth:`run`,
            :meth:`extend`), outside the search and a reproduction.
        """
        if not getattr(self, "_in_live", False):
            return False
        if getattr(self, "_in_search", False) or getattr(self, "_repro", None) is not None:
            return False
        if self._card_place() != "side" or not isinstance(self.reducer, PartitionedReducer):
            return False
        try:
            return max(self.reducer.card_shares_start() or [0.0]) > 0
        except ValueError:
            return False

    def _card_jobs_listed(self) -> bool:
        """Return whether a reduction outside the search lists where its jobs ran without a free card.

        A run lists the jobs of its reductions outside the search in :attr:`CARD_JOBS` while a free card may
        take them (:meth:`_card_free_on`), and a reproduction reads the last line of each.  A resume without a
        free card, such as one with ``--gpu none``, reduces some of them again, on the CPU workers, and a line
        left from before would send the reproduction's job to the card the run no longer used (a review of
        2026-12-09).  So once the file is there, the reductions outside the search list theirs too, each job
        as the CPU's unless its notes say a card's.

        Returns
        -------
        listed : bool
            True while the run runs (:meth:`_live`), outside the search and a reproduction, once the run's
            directory has the file (``_card_jobs_there``, which :meth:`_live` reads at its start and the first
            line written sets).
        """
        if not getattr(self, "_in_live", False) or getattr(self, "_in_search", False):
            return False
        return getattr(self, "_repro", None) is None and bool(getattr(self, "_card_jobs_there", False))

    def _card_free_record(self, tag: str, key: str, ev: EvalImages, partitions: Optional[Sequence[Any]] = None
                          ) -> None:
        """Append where the jobs of a reduction outside the search ran to :attr:`CARD_JOBS`, for a reproduction.

        Every job is listed, on the CPU workers as much as on a card, so a reduction made again after a resume
        lists where it ran the last time, which the reproduction reads.

        Parameters
        ----------
        tag : str
            The reduction's tag.
        key : str
            The reduction's key (:func:`_reduction_key`), since a stage can give several reductions one tag, as
            the calibration and the final grid's curve do.
        ev : EvalImages
            Its images, each partition's notes saying where its job ran (``meta[pid]['job']``).
        partitions : sequence or None, default None
            The reduction's partitions, each listed, as the CPU's where its notes say nothing, as a reducer
            without the process pool's notes leaves them.  None lists those whose notes say where they ran.

        Returns
        -------
        card_jobs.jsonl : file
            A line ``{"tag", "key", "partition", "card"}`` for each job, ``card`` the card whose result settled it,
            counted from 0, or -1 for the CPU workers.
        _card_jobs_there : bool
            True once a line is written (:meth:`_card_jobs_listed`).
        """
        meta = getattr(ev, "meta", None) or {}
        lines = []
        for pid in ([str(p) for p in partitions] if partitions is not None else [str(p) for p in meta]):
            m = meta.get(pid)
            job = m.get("job") if isinstance(m, dict) else None
            if isinstance(job, dict) and job.get("on") in ("card", "cpu"):
                card = int(job["card"]) if job.get("on") == "card" and job.get("card") is not None else -1
            elif partitions is not None:
                card = -1
            else:
                continue
            lines.append(json.dumps({"tag": str(tag), "key": str(key), "partition": pid, "card": card}))
        if not lines:
            return
        lock = self.__dict__.setdefault("_card_jobs_lock", threading.Lock())
        try:
            with lock, open(os.path.join(self.run_dir, self.CARD_JOBS), "a") as f:
                f.write("\n".join(lines) + "\n")
            self._card_jobs_there = True
        except OSError as exc:                       # a record for a reproduction, never fatal
            self.log(f"  {self.CARD_JOBS}: {exc!r}")

    def _card_free_mark(self) -> Optional[Dict[str, Any]]:
        """Return the pool's counts of the jobs free cards took, for a stretch's line (:meth:`_card_free_note`).

        Returns
        -------
        counts : dict or None
            Each card's ``free_jobs`` and ``free_won``, the backup copies sent and taken, and the CPU workers'
            jobs, None without cards.
        """
        cs = getattr(self.reducer, "card_summary", lambda: None)()
        if not cs:
            return None
        cards = cs.get("cards") or []
        return {"jobs": [int(c.get("free_jobs") or 0) for c in cards], "won": [int(c.get("free_won") or 0) for c in cards],
                "backups": int((cs.get("free") or {}).get("backups") or 0),
                "backups_won": int((cs.get("free") or {}).get("backups_won") or 0),
                "cpu": int((cs.get("cpu") or {}).get("jobs") or 0), "t": time.time()}

    def _card_free_note(self, what: str, mark: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Log what the free cards reduced over a stretch outside the search, from its mark (:meth:`_card_free_mark`).

        Parameters
        ----------
        what : str
            The stretch, for the line, such as "annulus 2 after its search".
        mark : dict or None
            The counts at its start.

        Returns
        -------
        numbers : dict or None
            ``cards`` (the jobs each card's result settled), ``taken`` (the jobs each took), ``backups``,
            ``backups_won``, ``cpu_jobs`` and ``seconds``, None without cards, outside ``--gpu-place side`` or with
            nothing reduced.
        """
        now = self._card_free_mark()
        if mark is None or now is None or len(now["jobs"]) != len(mark["jobs"]) or self._card_place() != "side":
            return None
        taken = [a - b for a, b in zip(now["jobs"], mark["jobs"])]
        won = [a - b for a, b in zip(now["won"], mark["won"])]
        backups, backups_won = now["backups"] - mark["backups"], now["backups_won"] - mark["backups_won"]
        cpu = now["cpu"] - mark["cpu"] - backups + backups_won        # the jobs the CPU workers' results settled
        if not sum(taken) and cpu <= 0:
            return None
        who = (f"the card reduced {won[0]}" if len(won) == 1 else
               " and ".join(f"card {k} reduced {v}" for k, v in enumerate(won)))
        self.log(f"  {what}: {who} of the jobs while it had a worker free, the CPU workers {max(cpu, 0)}"
                 + (f", and the CPU workers took {backups} backup cop{'ies' if backups != 1 else 'y'} of jobs a card "
                    f"still held as they ran out of work, {backups_won} coming in first" if backups else ""))
        return {"cards": won, "taken": taken, "backups": backups, "backups_won": backups_won,
                "cpu_jobs": max(cpu, 0), "seconds": round(now["t"] - mark["t"], 1)}

    def _lane_rng(self, ia: int, card: int) -> np.random.Generator:
        """Return a card lane's own generator in an annulus, for its proposals, their projection and their draws.

        The CPU workers' lane keeps the run's (:attr:`rng`), so it draws from the stream it draws from with no
        card.  A card's starts from the run's seed, the annulus and the card, or where the checkpoint left it,
        and goes on through the annulus' re-calibrations.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.
        card : int
            The card, counted from 0.

        Returns
        -------
        rng : numpy.random.Generator
            The generator.
        _lane_rngs : dict
            It, kept by annulus and card, made at the first call.
        """
        rngs = self.__dict__.setdefault("_lane_rngs", {})
        key = (int(ia), int(card))
        g = rngs.get(key)
        if g is None:
            g = np.random.default_rng([int(self.cfg.seed or 0), int(ia), 0xCA2D, int(card)])
            st = (getattr(self, "_lane_rng_states", None) or {}).get(key)
            if st is not None:
                g.bit_generator.state = st
            rngs[key] = g
        return g

    def _lane_rngs_saved(self) -> Optional[List[Dict[str, Any]]]:
        """Return the cards' lanes' generators in this annulus, as the checkpoint keeps them.

        Returns
        -------
        states : list of dict or None
            Each lane's ``annulus``, ``card`` and ``state``, None without lanes in this annulus.
        """
        out = [{"annulus": ia, "card": k, "state": g.bit_generator.state}
               for (ia, k), g in sorted((getattr(self, "_lane_rngs", None) or {}).items()) if ia == self.ia]
        return out or None

    def _search_lanes(self, ia: int, n_iter: int, opt, cards: Sequence[int]) -> bool:
        """Search an annulus with each card on a lane of its own, beside the CPU workers' (``--gpu-place side``).

        A run with a card should never be slower than the CPU alone (a user's note of 2026-12-06).  Under a share
        of the trials the search waited for its oldest trial, a card's among them, while the CPU workers idled
        behind it, and the share was only as good as its estimates of the two sides' speeds.  Here the CPU
        workers' lane is :meth:`_search_pipeline` as it runs with no card: ``batch`` trials in flight, or the
        number ``--batch auto`` moves, the next asked as its oldest is scored, from the run's generator.  Each
        card's lane keeps :meth:`_card_queue` trials queued on its card, or under ``--gpu-queue auto`` a number of
        its own that each stretch of :meth:`_lane_note` moves between that and :data:`CARD_QUEUE_MAX`
        (:attr:`_lane_queue`), and asks for the next, from a generator of its own (:meth:`_lane_rng`), whenever
        it has fewer.  Each proposal is asked from the trials scored so
        far on every lane, the pending ones counting as in :meth:`_ask_history`.  Each trial enters the history
        as it is scored, its record giving its lane (``meta['trial_card']``, -1 for the CPU workers) and the
        history's length it was asked at (``meta['asked_at']``).  The main thread takes whichever lane's oldest
        trial is ready first, the CPU workers' first (:meth:`_lanes_wait`).

        The budget counts every lane's trials in flight.  Once all of it is asked for, the search ends as the
        CPU workers' lane scores its last trial.  A card's trials then done are taken, and those still running
        are dropped (:meth:`_lanes_end`), so the history can end a few trials short of ``n_iter``.  A
        re-calibration drops every lane's trials in flight, and puts each lane's generator back where it was
        after the trial that triggered it or before its first trial dropped.  The checkpoint keeps every lane's
        trials in flight and generator.  A resume sends each trial on its lane again, or on the CPU workers'
        lane when its card is gone, before it asks for anything new.  The trajectory depends on the timing, as
        under ``--batch auto``, and a reproduction takes the trials in the history's order, each where its
        record says it went (:meth:`reproduce`).  A run in ``batch_mode "sync"``, as asked or as saved before
        ``batch_mode`` existed, keeps no batches on the lanes.  Its CPU workers' lane runs as the pipeline does,
        and the log says so.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.
        n_iter : int
            The annulus' number of evaluations.
        opt : Optimizer
            The optimizer.
        cards : sequence of int
            The cards that get a lane (:meth:`_card_lanes`).

        Returns
        -------
        restarted : bool
            True when a re-calibration restarted the annulus.
        """
        c = self.cfg
        auto = bool(getattr(c, "batch_auto", False))
        n = max(int(c.n_remeasure), 1)
        per_trial = n + (1 if self._needs_clean() else 0)
        b = self._batch_now()
        window = max(b, int(c.batch_max)) if auto else b      # the CPU workers' lane's most trials in flight
        kq = self._card_queue()
        auto_q = self._card_queue_auto()
        self._lane_queue = self._lane_queue_start(ia, cards)
        top = max(CARD_QUEUE_MAX, kq) if auto_q else kq       # the most a card's lane can keep queued
        lanes: List[Dict[str, Any]] = [{"card": -1, "q": _ReductionQueue(max(window * per_trial, 2)),
                                        "pend": collections.deque(), "rng": self.rng}]
        lanes += [{"card": int(k), "q": _ReductionQueue(max(top * per_trial, 2)), "pend": collections.deque(),
                   "rng": self._lane_rng(ia, k)} for k in cards]
        by_card = {L["card"]: L for L in lanes}
        self._lanes = lanes
        on_draw = (lambda j, nd, r, i_, c_: self._on_draw(ia, j, nd, r, i_, c_)) if n > 1 else None

        def in_flight():
            return sum(len(L["pend"]) for L in lanes)

        def dispatch(L, item):
            item["t0"], item["back"], item["ready"], item["lane"] = time.time(), [], [], L["card"]
            if item.get("asked_at") is None:              # a trial in flight of a checkpoint saved without lanes
                item["asked_at"] = len(self.history)
            calls = self._timed(self._trial_calls(item["cfg"], item["draws"], item["tag"], lane=L["card"]),
                                item["back"])
            # each call notes when it is done, scored too: when the trial is ready for this thread
            scored = self._timed(self._scored_calls(calls, item["draws"]), item["ready"])
            item["calls"] = len(scored)
            item["futs"] = [L["q"].submit(fn) for fn in scored]
            L["pend"].append(item)

        def ask(L, k_new):
            rng = L["rng"]
            before = rng.bit_generator.state
            t_m = time.perf_counter()
            props = opt.ask(self._ask_history([it for M in lanes for it in M["pend"]]), rng, k_new)
            self._ask_model_s = getattr(self, "_ask_model_s", 0.0) + time.perf_counter() - t_m
            for pr in props:
                phase = pr.flags.get("phase", "tpe")
                x = self._project(pr.x, is_random=phase in ("warmup", "explore", "random"), rng=rng)
                cfg = self.space.decode(x)
                draws = [self._draw_sources(cfg, self.contrast, rng=rng) for _ in range(n)]
                item = {"phase": phase, "x": x, "cfg": cfg, "draws": draws,
                        "tag": f"a{ia+1}_e{len(self.history) + in_flight() + 1}", "asked_at": len(self.history),
                        "rng_before": before, "rng_after": rng.bit_generator.state}
                before = item["rng_after"]
                dispatch(L, item)

        def refill():
            # the CPU workers' lane first, back to the trials in flight asked for, as with no card
            k = min(self._batch_now() - len(lanes[0]["pend"]), n_iter - len(self.history) - in_flight())
            if k > 0:
                ask(lanes[0], k)
            if len(lanes) == 1 or n_iter - len(self.history) - in_flight() <= 0:
                return
            cs = self.reducer.card_summary() or {}
            up = {int(cc.get("index", j)): bool(cc.get("up", True)) for j, cc in enumerate(cs.get("cards") or [])}
            for L in lanes[1:]:
                kL = self._lane_queue.get(L["card"], kq)
                while up.get(L["card"], False) and len(L["pend"]) < kL and n_iter - len(self.history) - in_flight() > 0:
                    ask(L, 1)

        try:
            for item in self._resume_items(lanes=True):
                dispatch(by_card.get(int(item.get("lane", -1)), lanes[0]), item)   # a card gone: the CPU workers'
            if not in_flight() and len(self.history) < n_iter:
                cpu = (f"{b} trials in flight to start with, adjusted every {int(c.batch_adapt_every)} trials "
                       f"between {int(c.batch_min)} and {int(c.batch_max)}" if auto else f"{b} trials in flight")
                who = "the card" if len(cards) == 1 else f"each of the {len(cards)} cards"
                ks = sorted(set(self._lane_queue.values()))
                queued = (f"{ks[0] if len(ks) == 1 else '/'.join(str(self._lane_queue[k]) for k in cards)} queued"
                          + (f" to start with, adjusted between {kq} and {top} as it runs dry or has trials to spare"
                             if auto_q else ""))
                self.log(f"[ann {ia+1}] lanes: the CPU workers keep {cpu} and {who} {queued}, each lane asking "
                         f"for its next trial as it scores one, from every trial scored so far")
                if str(getattr(c, "batch_mode", "pipeline")).lower() == "sync" and b > 1 and not auto:
                    self.log(f"[ann {ia+1}] lanes: the run's batch_mode is \"sync\", but the CPU workers' lane sends "
                             f"each next trial as its oldest is in, as the pipeline does, not its {b} trials a batch "
                             f"at a time")
            refill()
            self._lane_mark(ia)
            acc = self._main_acc if isinstance(self._main_acc, dict) else None
            if acc is not None:
                # the main thread's wait for the CPU workers' oldest trial, as with no card: the time from its last
                # CPU workers' trial done until the next was in, a card's trial in between not counting as busy
                acc.setdefault("wait_cpu", 0.0)
            t_loop = cpu_free = time.time()
            while True:
                if lanes[0]["pend"]:
                    L, waited = self._lanes_wait(lanes)
                else:
                    # the budget is all asked for and the CPU workers' lane is done: a card's trials already in
                    # are taken, and the search waits for no other
                    L = next((M for M in lanes[1:] if M["pend"]
                              and all(f is None or f.done() for f in M["pend"][0]["futs"])), None)
                    waited = 0.0
                    if L is None:
                        break
                item = L["pend"][0]
                self._hb_eval(ia, len(self.history) + 1, n_iter, item["phase"])
                t_take, w0 = time.time(), L["q"].wait_s
                rdy = item.get("ready") or []
                wait = max(t_take - max(rdy), 0.0) if rdy and len(rdy) >= item.get("calls", 0) else 0.0
                rec, inj, clean = self._trial_finish(item["x"], item["cfg"], item["phase"], item["tag"],
                                                     item["draws"], L["q"], on_draw, item["t0"], combine=n > 1,
                                                     back=item["back"])
                t_scored = time.time()
                L["pend"].popleft()
                rec.meta["asked_at"] = int(item["asked_at"])
                i = self._append(rec)
                rc = self._recal_check(ia, i)
                if rc is not None and rc[0] == "reset":
                    self._lanes_drop(lanes, trigger=(L, item))
                    self._eval_bookkeeping(ia, n_iter, i, item["phase"], rec, inj, clean, t_loop,
                                           count_batch=L["card"] < 0)
                    return self._recal_apply(ia, rc)
                t_rec = time.time()
                m0, c0 = getattr(self, "_ask_model_s", 0.0), time.thread_time()
                refill()                            # the workers and the cards keep working through what follows
                t_ask = time.time()
                model_s, cpu_s = getattr(self, "_ask_model_s", 0.0) - m0, time.thread_time() - c0
                self._eval_bookkeeping(ia, n_iter, i, item["phase"], rec, inj, clean, t_loop,
                                       count_batch=L["card"] < 0)
                self._lane_note(ia, L["card"], [M["card"] for M in lanes],
                                room=n_iter - len(self.history) - in_flight())
                if acc is not None:
                    waited_q = L["q"].wait_s - w0
                    acc["n"] += 1
                    acc["wait"] += waited + waited_q
                    acc["trial_wait"] += wait
                    acc["score"] += t_scored - t_take - waited_q
                    acc["record"] += t_rec - t_scored
                    acc["propose"] += t_ask - t_rec
                    acc["propose_model"] = acc.get("propose_model", 0.0) + model_s
                    acc["propose_cpu"] = acc.get("propose_cpu", 0.0) + cpu_s
                    acc["rest"] += time.time() - t_ask
                    for kk, v in (getattr(self, "_rest_split", None) or {}).items():
                        acc["rest_" + kk] = acc.get("rest_" + kk, 0.0) + float(v)
                    if L["card"] < 0:
                        acc["wait_cpu"] += max(min(max(rdy) if rdy else t_take, t_take) - cpu_free, 0.0)
                if L["card"] < 0:
                    cpu_free = time.time()
                if rc is not None:
                    self._recal_apply(ia, rc)
                t_loop = time.time()
            self._lanes_end(ia, lanes)
            return False
        finally:
            self._lanes = None
            for L in lanes:
                L["q"].close()

    def _lanes_wait(self, lanes: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, Any], float]:
        """Wait until a lane's oldest trial is ready, its reductions back and scored, and return that lane.

        The CPU workers' lane comes first when several are ready, so with the cards on the side its trials are
        taken as they would be with no card.  Waiting services the live window, as :func:`klip_tpe.parallel.pump_wait`
        does.

        Parameters
        ----------
        lanes : sequence of dict
            The lanes, the CPU workers' first, each with its trials in flight (``pend``), oldest first.

        Returns
        -------
        lane : dict
            The lane whose oldest trial is ready.
        waited : float
            Seconds the main thread waited for it, 0 when one was ready at once.
        """
        import concurrent.futures as _cf
        from .parallel import run_idle_hooks
        t0, waited = time.time(), False
        while True:
            for L in lanes:
                if L["pend"] and all(f is None or f.done() for f in L["pend"][0].get("futs") or []):
                    return L, (time.time() - t0 if waited else 0.0)
            waited = True
            futs = [f for L in lanes if L["pend"] for f in L["pend"][0].get("futs") or []
                    if f is not None and not f.done()]
            if futs:
                _cf.wait(futs, timeout=0.1, return_when=_cf.FIRST_COMPLETED)
            run_idle_hooks()

    def _lanes_drop(self, lanes: Sequence[Dict[str, Any]], trigger=None) -> int:
        """Drop every lane's trials in flight, the reductions not yet started with them.

        For a re-calibration (``trigger``) each lane's generator goes back: the triggering trial's lane to
        where it was after that trial, as :meth:`_search_pipeline` puts the run's, and each other lane to where
        it was before its first trial dropped.

        Parameters
        ----------
        lanes : sequence of dict
            The lanes.
        trigger : tuple of (dict, dict) or None, default None
            The lane and the trial that triggered a re-calibration, None at the search's end.

        Returns
        -------
        dropped : int
            Number of trials dropped.
        lanes : sequence of dict
            Each one's ``pend`` emptied, its queue closed and, with ``trigger``, its generator put back.
        _card_trial_card, _card_trial_shares : dict
            The dropped trials' entries taken off.
        """
        n = 0
        for L in lanes:
            if trigger is not None:
                if L is trigger[0] and trigger[1].get("rng_after") is not None:
                    L["rng"].bit_generator.state = trigger[1]["rng_after"]
                elif L["pend"] and L["pend"][0].get("rng_before") is not None:
                    L["rng"].bit_generator.state = L["pend"][0]["rng_before"]
            for it in L["pend"]:
                self._card_trial_card.pop(it["tag"], None)
                self._card_trial_shares.pop(it["tag"], None)
            n += len(L["pend"])
            L["pend"].clear()
            L["q"].close()
        return n

    def _lanes_end(self, ia: int, lanes: Sequence[Dict[str, Any]]) -> None:
        """End an annulus' search on the lanes, its budget all asked for and the CPU workers' lane done.

        The cards' trials still running are dropped, with a line, since the search never waits for a card.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.
        lanes : sequence of dict
            The lanes.

        Returns
        -------
        _lane_tally : dict
            The annulus' count of dropped trials grown.
        """
        tags = [it["tag"] for L in lanes[1:] for it in L["pend"]]
        self._lanes_drop(lanes)
        if not tags:
            return
        t = self.__dict__.setdefault("_lane_tally", {}).setdefault(ia, {"trials": collections.Counter(), "dropped": 0})
        t["dropped"] += len(tags)
        self.log(f"[ann {ia+1}] the CPU workers' lane has scored its last trial of the budget, so the "
                 f"{len(tags)} trial{'s' * (len(tags) != 1)} still on the card{'s' * (len(lanes) > 2)} "
                 f"({', '.join(tags)}) {'are' if len(tags) != 1 else 'is'} dropped: the search never waits for a card")

    def _lane_mark(self, ia: int) -> None:
        """Start the stretch of the lanes' next line (:meth:`_lane_note`), as a search on the lanes starts.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.

        Returns
        -------
        _lane_win : dict
            The stretch's start, its time, its trials by lane and the CPU workers' and the cards' counts.
        _lane_tally : dict
            The annulus' trials by lane and those dropped, made at its first search.
        """
        self.__dict__.setdefault("_lane_tally", {}).setdefault(ia, {"trials": collections.Counter(), "dropped": 0})
        self._lane_win = {"t": time.time(), "n": collections.Counter(), "cpu": self._cpu_counts(),
                          "card": self._card_counts(), "first": True}

    def _lane_note(self, ia: int, card: int, lanes: Sequence[int], room: Optional[int] = None) -> None:
        """Count a trial of a lane in, and every :attr:`LANE_NOTE_EVERY` trials log each lane's pace.

        The line gives each lane's trials over the stretch, their number an hour and how busy its workers were:
        the CPU workers' time in jobs, or the card's.  Without a share the line is what is left of the
        re-balances' monitoring (a user's note of 2026-12-06).  Each line goes into ``card_lanes.jsonl`` in the
        run directory too, each card's entry with its queue, the part of its workers' time they sat idle with
        nothing of its own to do (``idle_dry``) and its jobs waiting on average, in trials (``waiting``).  Under
        ``--gpu-queue auto`` each card's queue then moves by :func:`card_queue_step` (:meth:`_lane_queue_step`).

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.
        card : int
            The trial's lane, its card or -1 for the CPU workers.
        lanes : sequence of int
            Every lane, -1 first.
        room : int or None, default None
            Trials of the budget not yet asked for, None when not known.  With none the cards' queues stay,
            since a card then runs dry for want of budget, and so they do after a search's first stretch,
            which holds its start.

        Returns
        -------
        _lane_tally : dict
            The annulus' trials by lane, this one counted.
        _lane_win : dict
            The next stretch's start, after a line.
        card_lanes.jsonl : file
            A line appended in the run directory for each stretch.
        """
        t = self.__dict__.setdefault("_lane_tally", {}).setdefault(ia, {"trials": collections.Counter(), "dropped": 0})
        t["trials"][int(card)] += 1
        w = getattr(self, "_lane_win", None)
        if not isinstance(w, dict):
            return
        w["n"][int(card)] += 1
        total = sum(w["n"].values())
        if total < max(int(self.LANE_NOTE_EVERY), 1):
            return
        now = {"t": time.time(), "cpu": self._cpu_counts(), "card": self._card_counts()}
        span = max(now["t"] - w["t"], 1e-9)
        busy: Dict[int, Optional[float]] = {k: None for k in lanes}
        if now["cpu"] is not None and w["cpu"] is not None:
            dt = max(now["cpu"]["t"] - w["cpu"]["t"], 1e-9)
            busy[-1] = min(max(now["cpu"]["busy_s"] - w["cpu"]["busy_s"], 0.0)
                           / (max(int(now["cpu"]["workers"]), 1) * dt), 1.0)
        dry: Dict[int, Optional[float]] = {k: None for k in lanes if k >= 0}
        waiting: Dict[int, Optional[float]] = {k: None for k in lanes if k >= 0}
        if now["card"] is not None and w["card"] is not None and len(now["card"]["cards"]) == len(w["card"]["cards"]):
            dt = max(now["card"]["t"] - w["card"]["t"], 1e-9)
            for k, (c1, c0) in enumerate(zip(now["card"]["cards"], w["card"]["cards"])):
                if k in busy:
                    busy[k] = min(max(c1["busy_s"] - c0["busy_s"], 0.0) / (c1["workers"] * dt), 1.0)
                if k in dry and "idle_dry_s" in c1 and "idle_dry_s" in c0:
                    dry[k] = min(max(c1["idle_dry_s"] - c0["idle_dry_s"], 0.0) / (c1["workers"] * dt), 1.0)
                jobs = int(c1["jobs"]) - int(c0["jobs"])
                if k in waiting and "queued_job_s" in c1 and "queued_job_s" in c0 and jobs > 0 and w["n"][k] > 0:
                    # the jobs waiting on average, over a trial's jobs
                    waiting[k] = max(c1["queued_job_s"] - c0["queued_job_s"], 0.0) / dt / (jobs / float(w["n"][k]))
        names = {k: "the CPU workers" if k < 0 else ("the card" if len(lanes) == 2 else f"card {k}") for k in lanes}
        parts = [f"{names[k]} {w['n'][k]} ({_per_hour(w['n'][k], span)}"
                 + ("" if busy[k] is None else f", busy {100 * busy[k]:.0f} %") + ")" for k in lanes]
        self.log(f"[ann {ia+1}] lanes over the last {total} trials ({_dur(span)}): " + ", ".join(parts))
        queues = dict(getattr(self, "_lane_queue", None) or {})

        def more(k):
            if k < 0:
                return {}
            return {"queue": queues.get(k), "idle_dry": None if dry.get(k) is None else round(dry[k], 4),
                    "waiting": None if waiting.get(k) is None else round(waiting[k], 3)}
        entry = {"annulus": ia + 1, "after_trials": len(self.history), "span_s": round(span, 1),
                 "lanes": [{"card": int(k), "trials": int(w["n"][k]), "per_hour": round(3600.0 * w["n"][k] / span, 2),
                            "busy": None if busy[k] is None else round(busy[k], 4), **more(k)} for k in lanes],
                 "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        try:
            with open(os.path.join(self.run_dir, "card_lanes.jsonl"), "a") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError as exc:                       # a record for the reader, never fatal
            self.log(f"  card_lanes.jsonl: {exc!r}")
        self._lane_win = {"t": now["t"], "n": collections.Counter(), "cpu": now["cpu"], "card": now["card"]}
        # the first stretch of a search holds its start, before the cards had their first trials
        if self._card_queue_auto() and (room is None or room > 0) and not w.get("first"):
            for k in lanes:
                if k >= 0:
                    self._lane_queue_step(ia, k, dry.get(k), waiting.get(k), total, len(lanes) == 2)

    def _lane_queue_step(self, ia: int, card: int, dry: Optional[float], waiting: Optional[float], n_trials: int,
                         one: bool) -> None:
        """Move a card's queue by :func:`card_queue_step` after a stretch of the lanes, under ``--gpu-queue auto``.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.
        card : int
            The card, counted from 0.
        dry : float or None
            Fraction of the card's workers' time over the stretch they sat idle with nothing of its own to do.
        waiting : float or None
            Its jobs waiting on average over the stretch, in trials.
        n_trials : int
            The stretch's trials, every lane's.
        one : bool
            Whether the run has one card, for the log's wording.

        Returns
        -------
        _lane_queue : dict
            The card's number moved, which the next stretch's entry in ``card_lanes.jsonl`` gives.
        """
        q = self.__dict__.setdefault("_lane_queue", {})
        kq = self._card_queue()
        k = int(q.get(card, kq))
        new, moved = card_queue_step(k, kq, max(CARD_QUEUE_MAX, kq), dry, waiting)
        if new == k:
            return
        q[card] = new
        who = "the card's" if one else f"card {card}'s"
        why = (f"it sat idle with nothing of its own to do {100 * dry:.0f} % of the time" if moved == "more" else
               f"it was short of work {100 * dry:.0f} % of the time, with {waiting:.1f} trials' jobs waiting on "
               f"average")
        self.log(f"[ann {ia+1}] {who} queue {k} -> {new}: over the last {n_trials} trials {why}")

    #: a stage is worth a log line once it has run this many times the recent median
    #: evaluation -- generous, because the honest spread of an evaluation on a shared
    #: machine is already wide (6 s to 479 s within one RX J0534 run)
    STALL_FACTOR = 8.0
    STALL_FLOOR = 300.0

    def _hb_eval(self, ia: int, ev: int, n_iter: int, phase: str) -> None:
        """Name the evaluation about to start in ``heartbeat.json``, and set the duration
        past which it is worth saying in the log that this one is taking a while.

        The threshold comes from this run's own recent evaluations: a benchmark evaluates in
        seconds and a four-night stack in minutes, so any fixed number is either silent when
        it matters or crying wolf.  It is a note, never an abort -- the run is checkpointed
        after every evaluation and the reduction may simply be slow.
        """
        try:
            w = [float(f["wall"]) for f in (self.history.flags[-20:] if self.history else [])
                 if isinstance(f, dict) and isinstance(f.get("wall"), (int, float))
                 and np.isfinite(f["wall"]) and f["wall"] > 0]
            med = float(np.median(w)) if w else None
            self.hb.stall_after(max(self.STALL_FLOOR, self.STALL_FACTOR * med) if med else None)
            self.hb.stage(f"annulus {ia + 1} eval {ev}/{n_iter} ({phase})", write=False,
                          annulus=ia, eval=ev, n_eval=self.records_count)
        except Exception:
            pass

    # -- reproducing a run from its records (Runner.reproduce) -------------------------------
    def _repro_x(self, pr, index: int) -> np.ndarray:
        """Return a reproduced trial's vector, once it is checked to be the trial due.

        Parameters
        ----------
        pr : klip_tpe.reproduce.RecordedTrial
            The recorded trial.
        index : int
            The index the runner gives it in the annulus' history.

        Returns
        -------
        x : ndarray
            Its recorded vector, as the run's projection left it.

        Raises
        ------
        RuntimeError
            If the record is not of that index, when the reproduction has lost its place.
        """
        if int(pr.index) != int(index):
            raise RuntimeError(f"reproduce: the runner is at evaluation {index + 1} and the records at {pr.index + 1}")
        return np.asarray(pr.x, float)

    def _repro_begin(self, ia: int) -> None:
        """Start reproducing an annulus' search: every draw from then on is the next recorded one.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.
        """
        if self._repro is None:
            return
        from .positions import ReplaySampler
        draws = self._repro.start(ia)
        base = self.sampler.base if isinstance(self.sampler, ReplaySampler) else self.sampler
        self.sampler = ReplaySampler(draws, base=base)

    def _repro_end(self, ia: int) -> None:
        """End an annulus' reproduced search, the sampler back to the run's own.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.

        Raises
        ------
        klip_tpe.reproduce.RecordsEnd
            If the reproduced run did not finish the annulus: its records end here.
        """
        if self._repro is None:
            return
        from .positions import ReplaySampler
        from .reproduce import RecordsEnd
        if isinstance(self.sampler, ReplaySampler):
            left = len(self.sampler.draws) - self.sampler.i
            self.sampler = self.sampler.base
            if left and self._repro.complete(ia):
                self._repro.notes.append(f"annulus {ia + 1}: {left} recorded draw(s) were not reproduced")
        if not self._repro.complete(ia):
            raise RecordsEnd(f"the run's records end in annulus {ia + 1}'s search")

    def _repro_report(self, complete: bool) -> None:
        """Log how the reproduction compares with the run's records, and write ``reproduce_report.json``.

        Parameters
        ----------
        complete : bool
            Whether the reproduction went through the whole run.
        """
        if self._repro is None:
            return
        self._repro.complete_run = bool(complete)
        for line in self._repro.lines():
            self.log(line)
        try:
            self._repro.write(self.run_dir)
        except OSError as exc:                    # the comparison is in the log too
            self.log(f"  reproduce_report.json: {exc!r}")

    def _record_rng(self, ia: int, stage: str) -> None:
        """Record the generator's state as a stage begins, in ``rng_states.jsonl``, for a reproduction.

        A stage already recorded keeps its first state, the stage's true start, and so does a validation an
        earlier pass began (``val_cand01.pkl``), which a resume continues part way through.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.
        stage : str
            The stage, such as ``"validation"``.
        """
        from .reproduce import RNG_STATES
        path = os.path.join(self.run_dir, RNG_STATES)
        try:
            if stage == "validation" and os.path.exists(self._val_pkl(ia, 0)):
                return
            if os.path.exists(path):
                with open(path) as f:
                    for ln in f:
                        try:
                            e = json.loads(ln)
                        except ValueError:
                            continue
                        if int(e.get("annulus", 0)) == ia + 1 and e.get("stage") == stage:
                            return
            with open(path, "a") as f:
                f.write(json.dumps({"annulus": ia + 1, "stage": stage,
                                    "trials": 0 if self.history is None else len(self.history),
                                    "state": self.rng.bit_generator.state}, default=_json_default) + "\n")
            self._durable_later(path)
        except OSError as exc:                       # a record for a reproduction, never fatal
            self.log(f"  {RNG_STATES}: {exc!r}")

    @classmethod
    def reproduce(cls, src_dir: str, out_dir: str, reducer: Reducer, objective: Objective, sampler: PositionSampler,
               project=None, throughput_fn=None, log=print, callbacks: Sequence[RunCallback] = (),
               batch: Optional[int] = None) -> "Runner":
        """Return a runner that reproduces a run from its records, into a directory of its own.

        The configuration and the space come from the run's checkpoint.  Each annulus' calibration, each
        search trial's configuration, draws and cards' shares, and the re-calibrations come from its records,
        and the generator's state at each validation from ``rng_states.jsonl`` or, in a run made before that
        file, the first candidate's ``val_cand01.pkl`` (:class:`klip_tpe.reproduce.RecordedRun`).  The validation,
        the election and every stage after then draw what the run drew.  The reproduction keeps ``batch`` trials in
        flight, the run's number by default, fixed.  Each score is checked against its record and each
        winner against ``winner.json``, and the log and ``reproduce_report.json`` say how they compare.  An
        interrupted run is reproduced as far as its records go.

        Parameters
        ----------
        src_dir : str
            The run to reproduce.
        out_dir : str
            The reproduction's run directory, which must hold no run.
        reducer : Reducer
            The reducer, on the run's frames.
        objective : Objective
            The objective.
        sampler : PositionSampler
            The sampler, which draws the validation's and the later stages' positions.
        project : callable or None, default None
            The space's projection, as :meth:`resume` takes it.
        throughput_fn : callable or None, default None
            As the constructor takes it.
        log : callable, default print
            Function that takes each line of the log.
        callbacks : sequence of RunCallback, default ()
            The callbacks, such as the live display.
        batch : int or None, default None
            Trials in flight, None for the run's.

        Returns
        -------
        runner : Runner
            The runner, to :meth:`run`.

        Raises
        ------
        ValueError
            If ``out_dir`` is the run's or holds a run, or the run was extended (``klip-tpe extend``) or
            injects a fixed set of sources, which the reproduction does not reproduce.
        FileNotFoundError
            If the run has no checkpoint or no ``results.jsonl``.
        """
        from .reproduce import RecordedRun
        if os.path.abspath(out_dir) == os.path.abspath(src_dir):
            raise ValueError("a reproduction goes into a directory of its own, not the run's")
        if checkpoint_candidates(out_dir):
            raise ValueError(f"{out_dir} holds a run: a reproduction goes into a new directory")
        st, _ = load_checkpoint(src_dir, log=log)
        if st is None:
            raise FileNotFoundError(f"no readable checkpoint in {src_dir}")
        if int(st.get("extends") or 0):
            raise ValueError("the run was extended (klip-tpe extend), which a reproduction does not reproduce yet")
        cfg = RunConfig.from_dict(st["config"])
        if cfg.fixed_sources and not cfg.opt_width:
            raise ValueError("the run injects a fixed set of sources, which a reproduction does not reproduce yet")
        cfg.batch_auto = False
        cfg.batch = max(int(batch if batch is not None else cfg.batch or 1), 1)
        plan = RecordedRun(src_dir, log=log)
        space = SearchSpace.from_dict(st["space"], project=project)
        r = cls(reducer, space, objective, sampler, cfg, out_dir, throughput_fn=throughput_fn, log=log,
                callbacks=callbacks, resume="never")
        r._repro = plan
        r._repro_place = st.get("card_place") or "split"
        r._despike_sync(src_dir)
        log(f"reproduction of {src_dir} into {out_dir}: {sum(len(sg) for v in plan.segments.values() for sg in v)} "
            f"records of {len(plan.segments)} annuli, {cfg.batch} trials in flight")
        return r

    def _reset_history(self, ia: int) -> None:
        self.history = History(self.space.ndim)
        if self.cfg.seed_default:
            x0 = self._project(self._default_vector(self._k_default), is_random=False)
            with self._search_trials():
                rec, inj, clean = self.evaluate_mean(
                    x0, "seed", tag=f"a{ia+1}_seed",
                    on_draw=lambda j, nd, r, i_, c_: self._on_draw(ia, j, nd, r, i_, c_))
            self._append(rec)
            self._tally_draws(ia, rec)
            self._set_best_images(rec, inj, clean)
            self.checkpoint()          # not routine: a new segment (annulus start, re-calibration)
            self._save_eval_images(rec, inj, clean)
            self._emit("on_eval", rec, inj, clean, True)

    # ------------------------------------------------------------- validation
    def validate(self, ia: int) -> Tuple[List[Dict[str, Any]], int, Dict[str, Any]]:
        """Validate an annulus' best configurations on fresh draws and elect its winner.

        The ``n_top`` best distinct configurations of the search (:meth:`_validation_candidates`, distinct
        reductions) are scored with the raw metric on ``n_valid`` fresh draws each, and the largest median
        is elected.  With ``ValidationConfig.n_final`` the best medians go to a final round on common draws
        (:meth:`_final_round`), which a run with the final-image grid on leaves to that stage.  When two or
        more candidates had a median, the winner is scored again on ``n_rescore`` fresh draws for its
        reported median (:meth:`_rescore_winner`).  An interrupted validation resumes candidate by
        candidate.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.

        Returns
        -------
        table : list of dict
            One row per candidate, as ``validation.json`` holds them.
        vwin : int
            The winner's index among the candidates, -1 without one.
        winner : dict
            The winner's images, sources, score and configuration.
        """
        vc = self.cfg.validation
        self.hb.stage(f"annulus {ia + 1} validation", annulus=ia)
        # The search's state, written now rather than held by the routine throttle: the
        # trial records carry the RNG from here on, and they pair with this history.
        self.checkpoint()
        cands, cleans, dups = self._validation_candidates(ia, vc)
        self._val_dups[int(ia)] = [list(map(int, d)) for d in dups]
        table: List[Dict[str, Any]] = []
        vbest, vwin = -np.inf, -1
        winner: Dict[str, Any] = {}
        n_final = int(vc.n_final or 0)
        entrants: List[Tuple[float, int, Dict[str, Any]]] = []     # the final round's: (median, ci, cand)

        def enter(vscore: float, ci: int, cand: Dict[str, Any]) -> None:
            if n_final > 1 and np.isfinite(vscore):
                entrants.append((float(vscore), int(ci), cand))
                entrants.sort(key=lambda t: (-t[0], t[1]))
                del entrants[n_final:]
        # --- per-candidate resume: candidates already validated in an interrupted pass are
        #     reloaded (row from validation.json, images from val_candNN.pkl) instead of
        #     re-reduced.  Each finished candidate also refreshes checkpoint.json (RNG state),
        #     so a resumed validation continues exactly where the interrupted one stopped.
        done: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = self._load_validation_partial(ia, cands)
        for ci, e in enumerate(cands):
            x = self.history.X[e]
            cfg = self.space.decode(x)
            k_hist = self.history.flags[e].get("k")
            cfg = self._apply_k_flag(cfg, k_hist)
            if ci in done:
                row, cand = done[ci]
                table.append(row)
                vscore = row["validated_score"] if row["validated_score"] is not None else np.nan
                self.log(f"  validation cand {ci+1}/{len(cands)} (eval {e+1}) -> validated {vscore:.3f}  [resumed]")
                full = dict(cand, x=np.asarray(row["x"], float), config=cfg)
                if np.isfinite(vscore) and vscore > vbest:
                    vbest, vwin = vscore, ci
                    winner = full
                enter(vscore, ci, full)
                continue
            trials, trial_imgs, trial_src, trial_ps, samples_r, samples_s = [], [], [], [], [], []
            vwhy: Dict[int, str] = {}           # trial -> why it has no score (this session's trials)
            clean = None
            rng_before = self.rng.bit_generator.state   # before this candidate's draws: see _load_validation_partial
            part = self._load_validation_trials(ia, ci, cands)
            calls: List[Callable[[], Any]] = []
            if part is not None:       # interrupted inside this candidate: continue after its last trial
                clean = part["clean"]
                trials, trial_imgs, trial_src, trial_ps = part["trials"], part["trial_imgs"], part["trial_src"], part["trial_ps"]
                samples_r, samples_s = part["samples_r"], part["samples_s"]
                self.log(f"  validation cand {ci+1}/{len(cands)}: resuming after trial {len(trials)}/{vc.n_valid}")
            elif cleans[ci] is not None:   # reduced when the candidates were picked
                clean = cleans[ci]
            else:
                calls.append(lambda cfg=cfg, ci=ci: self._reduce(cfg, None, tag=f"a{ia+1}_val{ci}_clean"))
            # Every remaining trial's positions first, in order, by the same generator calls
            # the trial-by-trial loop made; each trial's record keeps the generator state
            # right after its own draw.  Then the clean image and the trials go out together,
            # a window at a time, and are scored in trial order: the same trials, sooner.
            plan = []
            for t in range(len(trials), vc.n_valid):
                rlo, rhi = self._band(ia, cfg)
                src = self.sampler.sample(self._nsrc(ia), rlo, rhi, self.rng, self.contrast)
                plan.append((t, src, self.rng.bit_generator.state))
                calls.append(lambda cfg=cfg, ci=ci, t=t, src=src: self._reduce(cfg, src, tag=f"a{ia+1}_val{ci}_t{t}"))
            with contextlib.closing(self._run_ordered(calls, self._reduction_window(len(cfg.selected)))) as stream:
                if part is None and clean is None:
                    _, res = next(stream)
                    if isinstance(res, BaseException):
                        self.log(f"  validation clean reduction failed: {res!r}")
                    else:
                        clean = res
                for t, src, rng_state in plan:
                    _, res = next(stream)
                    self.hb.stage(f"annulus {ia + 1} validation: candidate {ci + 1}/{len(cands)} "
                                  f"trial {t + 1}/{vc.n_valid}", write=False, annulus=ia)
                    try:
                        if isinstance(res, BaseException):
                            raise res
                        inj = res
                        r = self.objective.score_raw(inj.image, src, None if clean is None else clean.image,
                                                     **self._fm_for(inj, clean, cfg=cfg, sources=src))
                        if not np.isfinite(r.score):
                            vwhy[t] = getattr(r, "why", None) or "score not finite"
                        trials.append(r.score)
                        trial_imgs.append(inj)
                        trial_src.append(src)
                        trial_ps.append([None if not np.isfinite(v) else float(v) for v in r.per_source])
                        for s, v in zip(src, r.per_source):
                            samples_r.append(s.rho)
                            samples_s.append(v)
                        self._emit("on_validation_trial", ia, ci, len(cands), e, t, vc.n_valid, inj, clean, list(src),
                                   r, list(trials))
                    except Exception as exc:
                        self.log(f"  validation trial failed: {exc!r}")
                        vwhy[t] = _error_why(exc)
                        trials.append(np.nan)
                        trial_imgs.append(None)
                        trial_src.append(src)
                        trial_ps.append([])
                    self._save_validation_trials(ia, ci, cands, clean, trials, trial_imgs, trial_src, trial_ps,
                                                 samples_r, samples_s, rng_state)
            vs = np.array(trials, float)
            vscore = nanmedian_even(vs)
            commit = -1
            if np.isfinite(vscore):
                fin = np.flatnonzero(np.isfinite(vs))
                commit = int(fin[np.argmin(np.abs(vs[fin] - vscore))])
            row = {"candidate": ci, "eval_index": e, "search_score": float(self.history.y[e]),
                   "validated_score": None if not np.isfinite(vscore) else float(vscore),
                   "trials": [None if not np.isfinite(v) else float(v) for v in vs],
                   "trial_sources": [[list(s.as_tuple()) for s in src] for src in trial_src],
                   "x": [float(v) for v in x], "config": cfg.to_dict(), "committed_trial": commit}
            nbad = int(np.count_nonzero(~np.isfinite(vs)))
            if nbad:
                # trials resumed from an interrupted validation carry no reason
                row["trial_why"] = [None if np.isfinite(v) else vwhy.get(t, "not recorded") for t, v in enumerate(vs)]
            table.append(row)
            self.log(f"  validation cand {ci+1}/{len(cands)} (eval {e+1}, search {self.history.y[e]:.3f}) "
                     f"-> validated {vscore:.3f}"
                     + (f"  ({nbad} of {vs.size} trials failed: "
                        f"{_whys(collections.Counter(w for w in row['trial_why'] if w))})" if nbad else ""))
            if self.cfg.write_setup_files:
                self._write_setup_file(os.path.join(self._ann_dir(ia), f"valid_cand{ci+1:02d}_setup.txt"), "valid",
                                       ia, e + 1, cfg, trial_src[commit] if commit >= 0 else [], self.contrast,
                                       vscore, k_hist if self.cfg.k_mode in SCAN_MODES else None,
                                       extra={"search_score": f"{self.history.y[e]:.3f}",
                                              "trials": " ".join(f"{v:.3f}" for v in vs)})
            cand = {"eval_index": e, "score": vscore,
                    "clean": None if clean is None else clean, "inj": trial_imgs[commit] if commit >= 0 else None,
                    "sources": trial_src[commit] if commit >= 0 else [],
                    "per_source": list(trial_ps[commit]) if commit >= 0 else [],
                    "k_default": int(self._k_default) if self._k_default is not None else None,
                    "samples_r": list(samples_r), "samples_s": list(samples_s)}
            full = dict(cand, x=x.copy(), config=cfg)
            if np.isfinite(vscore) and vscore > vbest:
                vbest, vwin = vscore, ci
                winner = full
            enter(vscore, ci, full)
            # durable before the checkpoint that pairs with it (_save_validation_partial)
            _atomic_write(os.path.join(self._ann_dir(ia), "validation.json"),
                          json.dumps(table, indent=1, default=_json_default))
            self._save_validation_partial(ia, ci, cands, cand, rng_before)
            self._vt_on_disk.pop((int(ia), int(ci)), None)
            try:
                os.remove(self._val_trials_pkl(ia, ci))
            except OSError:
                pass
        if len(entrants) > 1 and int(vc.n_final_draws or 0) > 0:
            if self._final_grid_on():
                self.log(f"  validation final round: left to the final-image grid, which elects among these "
                         f"{len(cands)} candidates on the stitch (RunConfig.final_grid)")
            else:
                winner, vwin = self._final_round(ia, entrants, int(vc.n_final_draws), winner, vwin)
        # An election among two or more medians picks the largest, so the winner is scored again
        # on fresh draws.  A lone candidate's median was not selected on: its draws are fresh.
        n_re = vc.n_valid if vc.n_rescore is None else int(vc.n_rescore)
        n_med = sum(1 for row in table if row.get("validated_score") is not None)
        if vwin >= 0 and n_re > 0 and n_med > 1:
            winner = self._rescore_winner(ia, winner, n_re)
        return table, vwin, winner

    def _validation_candidates(self, ia: int, vc: "ValidationConfig"):
        """The configurations validation re-scores, best search score first: ``(cands, cleans,
        dups)``, with each candidate's clean reduction (None where none was made) and
        ``[[eval, same_as_eval], ...]`` for the configurations skipped as copies.

        Two candidates must be ``distinct_tol`` apart as parameter vectors.  With
        ``vc.dedup == "image"`` they must also reduce differently: each configuration's clean
        image is made (the candidate's first reduction anyway), and one equal to an earlier
        candidate's, bit for bit, is skipped for the next in the order.  Parameters that cannot
        change a reduction set two vectors apart without changing what they reduce: a
        deselected night's, frame cuts with no frame between them, an even high-pass width
        (``klip.highpass`` runs it as the next odd one), k past the modes a target has.  Once
        the search has settled on the live parameters it samples those freely, so its top
        holds copies.  In NEAR2's run_20261027_222223 the 25 candidates of an annulus were 7
        to 20 distinct reductions, 74 of the run's 175 validation slots re-scored a reduction
        already in the list, and the election among copies was decided by draw noise.  The
        cost is one clean reduction per copy, and no draw is taken, so the run's generator
        stands where it did.  The look goes ``vc.dedup_depth x n_top`` deep."""
        order = [int(e) for e in self.history.order()]
        X = self.history.X

        def far(e: int, others: Sequence[int]) -> bool:
            return all(self.space.distinct(X[e], X[c], vc.distinct_tol) for c in others)

        if str(vc.dedup).lower() != "image":
            cands: List[int] = []
            for e in order:
                if far(e, cands):
                    cands.append(e)
                if len(cands) >= vc.n_top:
                    break
            return cands, [None] * len(cands), []
        pool = order[:max(int(vc.dedup_depth or 1), 1) * max(int(vc.n_top), 1)]
        cands, cleans, dups = [], [], []
        pos = examined = 0
        self.hb.stage(f"annulus {ia + 1} validation: distinct candidates", write=False, annulus=ia)
        while len(cands) < vc.n_top and pos < len(pool):
            batch: List[int] = []
            while pos < len(pool) and len(batch) < vc.n_top - len(cands):
                e = pool[pos]
                pos += 1
                if far(e, cands + batch):
                    batch.append(e)
            if not batch:
                break
            cfgs = [self._apply_k_flag(self.space.decode(X[e]), self.history.flags[e].get("k")) for e in batch]
            calls = [lambda cfg=cfg, e=e: self._reduce(cfg, None, tag=f"a{ia+1}_valpick_e{e+1}_clean")
                     for e, cfg in zip(batch, cfgs)]
            window = self._reduction_window(max(len(c.selected) for c in cfgs))
            with contextlib.closing(self._run_ordered(calls, window)) as stream:
                got = [res for _, res in stream]
            examined += len(batch)
            for e, res in zip(batch, got):
                if isinstance(res, BaseException):
                    self.log(f"  validation: the clean reduction of eval {e + 1} failed ({res!r}), so it is "
                             f"validated without the comparison")
                    res = None
                same = None if res is None else next(
                    (c for c, cl in zip(cands, cleans) if cl is not None and _same_reduction(cl, res)), None)
                if same is not None:
                    dups.append([e, same])
                    continue
                cands.append(e)
                cleans.append(res)
                if len(cands) >= vc.n_top:
                    break
        if dups:
            self.log(f"  validation: {len(dups)} of the {examined} configurations examined reduce as an earlier "
                     f"candidate does (parameters that do not change the reduction), so {len(cands)} distinct "
                     f"reductions are validated")
        if len(cands) < vc.n_top:
            self.log(f"  validation: {len(cands)} distinct reduction(s) among the first {len(pool)} of the search's "
                     f"order")
        return cands, cleans, dups

    def _final_round(self, ia: int, entrants: List[Tuple[float, int, Dict[str, Any]]], n_draws: int,
                     winner: Dict[str, Any], vwin: int) -> Tuple[Dict[str, Any], int]:
        """The election again among ``entrants``, the first round's best ``(median, ci, cand)``,
        on ``n_draws`` common draws.  Draw ``t`` injects the same sources into every entrant.

        A hard draw is hard for every configuration (the GPU session found the candidates'
        scores correlated at 0.92 to 1.00 across draws), so on common draws the differences
        between their medians scatter far less than between medians on draws of their own.
        The largest median here is elected, the better first-round median on a tie.  The
        draws come from :meth:`_side_rng`, so the run's generator stands where it did, and a
        resumed run, whose first round is reloaded, makes the same round again.  Returns the
        winner, with ``score`` its median here and ``final_round`` the round's record, and its
        first-round index.  When no trial scores, the first round's winner stands."""
        sampler = getattr(self.sampler, "base", None) or self.sampler     # a replaying run draws fresh here too
        n_src = self._nsrc(ia)
        plans: List[List[List[Source]]] = []
        calls: List[Callable[[], Any]] = []
        what: List[Tuple[int, Optional[int]]] = []
        cleans: List[Any] = []
        for k, (_, ci, cand) in enumerate(entrants):
            cfg = cand["config"]
            rlo, rhi = self._band(ia, cfg)
            # one generator per draw, made afresh for each entrant: the same sources wherever the
            # entrants' injection bands agree (they differ only under opt_width)
            srcs = [list(sampler.sample(n_src, rlo, rhi, self._side_rng("final", ia, t), self.contrast))
                    for t in range(n_draws)]
            plans.append(srcs)
            cleans.append(cand.get("clean"))
            if cleans[k] is None:
                calls.append(lambda cfg=cfg, ci=ci: self._reduce(cfg, None, tag=f"a{ia+1}_valfin{ci}_clean"))
                what.append((k, None))
            for t, src in enumerate(srcs):
                calls.append(lambda cfg=cfg, ci=ci, t=t, src=src: self._reduce(cfg, src, tag=f"a{ia+1}_valfin{ci}_t{t}"))
                what.append((k, t))
        scores = np.full((len(entrants), n_draws), np.nan)
        window = self._reduction_window(min(len(c["config"].selected) for _, _, c in entrants))
        self.hb.stage(f"annulus {ia + 1} validation: the best {len(entrants)} on {n_draws} common draws",
                      write=False, annulus=ia)
        with contextlib.closing(self._run_ordered(calls, window)) as stream:
            for (k, t), (_, res) in zip(what, stream):
                if t is None:
                    if isinstance(res, BaseException):
                        self.log(f"  validation final round: a clean reduction failed: {res!r}")
                    else:
                        cleans[k] = res
                    continue
                try:
                    if isinstance(res, BaseException):
                        raise res
                    clean = cleans[k]
                    r = self.objective.score_raw(res.image, plans[k][t], None if clean is None else clean.image,
                                                 **self._fm_for(res, clean, cfg=entrants[k][2]["config"],
                                                                sources=plans[k][t]))
                    scores[k, t] = float(r.score)
                except Exception as exc:          # noqa: BLE001
                    self.log(f"  validation final round: a trial failed: {exc!r}")
                if t == n_draws - 1:
                    vs1, ci, cand = entrants[k]
                    self.log(f"  validation final round {k + 1}/{len(entrants)} (cand {ci + 1}, eval "
                             f"{int(cand['eval_index']) + 1}, first round {vs1:.3f}) -> "
                             f"{nanmedian_even(scores[k]):.3f} on {n_draws} common draws")
        meds = [nanmedian_even(row) for row in scores]
        rows = [{"candidate": int(ci), "eval_index": int(cand["eval_index"]), "validated_score": float(vs1),
                 "final_score": None if not np.isfinite(m) else float(m),
                 "trials": [None if not np.isfinite(v) else float(v) for v in sc]}
                for (vs1, ci, cand), m, sc in zip(entrants, meds, scores)]
        fin = [k for k, m in enumerate(meds) if np.isfinite(m)]
        if not fin:
            self.log("  validation final round: no trial scored, so the first round's winner stands")
            return winner, vwin
        kb = max(fin, key=lambda k: (meds[k], -k))
        vs1, ci, cand = entrants[kb]
        info = {"n_draws": int(n_draws), "rows": rows, "winner_candidate": int(ci), "first_round_winner": int(vwin)}
        _atomic_write(os.path.join(self._ann_dir(ia), "validation_final.json"),
                      json.dumps(dict(info, trial_sources=[[[list(s_.as_tuple()) for s_ in src] for src in srcs]
                                                           for srcs in plans]), indent=1, default=_json_default))
        e1 = int(entrants[0][2]["eval_index"])
        self.log(f"  validation final round: eval {int(cand['eval_index']) + 1} elected at {meds[kb]:.3f} on "
                 f"{n_draws} common draws"
                 + ("" if int(ci) == int(vwin) else
                    f" (the first round's largest median was eval {e1 + 1}'s, {entrants[0][0]:.3f})"))
        new = dict(cand, score=float(meds[kb]), final_round=info)
        if new.get("clean") is None and cleans[kb] is not None:
            new["clean"] = cleans[kb]
        return new, int(ci)

    def _side_rng(self, *tag) -> np.random.Generator:
        """A generator for draws that must leave the run's own where it stands, seeded from that
        one's state and ``tag``.  A resumed run, whose generator is restored, draws the same,
        and every later draw of the run is the one it would have been without these."""
        import hashlib
        st = json.dumps(self.rng.bit_generator.state, sort_keys=True,
                        default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        h = hashlib.sha256((st + "|" + "|".join(str(t) for t in tag)).encode()).digest()
        return np.random.default_rng(np.frombuffer(h, dtype=np.uint32))

    def _rescore_winner(self, ia: int, winner: Dict[str, Any], n: int) -> Dict[str, Any]:
        """The elected candidate on ``n`` fresh draws, whose median becomes its validated score.

        The election takes the largest of the candidates' medians, and a median of ``n_valid``
        draws scatters by a few tenths of S/N about its configuration's own, while the top
        candidates' own medians lie within a few tenths of each other.  So the largest is
        largely the luckiest, and the winner's median on the draws it was elected on is high:
        by 0.22 S/N on average over the seven annuli of NEAR2's run_20261027_222223 and up to
        0.94 in run_20261024_153342, against 200 common draws on the GPU (the medians of the
        candidates not elected were unbiased, +0.005).  Fresh draws are not selected on.  Their
        median is ``winner_score``, the trial nearest it is the committed one (the products,
        the verify's injections) and their per-source S/N give the contrast curve.  The
        election's median stays as ``election_score``.  The draws come from :meth:`_side_rng`,
        so the run's generator stands where it did.  No trial scored: the election's median
        stands."""
        cfg: Config = winner["config"]
        clean = winner.get("clean")
        rng = self._side_rng("rescore", ia, int(winner.get("eval_index", -1)))
        sampler = getattr(self.sampler, "base", None) or self.sampler     # a replaying run draws fresh here too
        plan = []
        for _ in range(int(n)):
            rlo, rhi = self._band(ia, cfg)
            plan.append(sampler.sample(self._nsrc(ia), rlo, rhi, rng, self.contrast))
        calls: List[Callable[[], Any]] = []
        if clean is None:
            calls.append(lambda: self._reduce(cfg, None, tag=f"a{ia+1}_valwin_clean"))
        calls += [lambda t=t, src=src: self._reduce(cfg, src, tag=f"a{ia+1}_valwin_t{t}") for t, src in enumerate(plan)]
        trials: List[float] = []
        imgs: List[Any] = []
        ps: List[List[Optional[float]]] = []
        samples_r: List[float] = []
        samples_s: List[float] = []
        self.hb.stage(f"annulus {ia + 1} validation: the winner on {n} fresh draws", write=False, annulus=ia)
        with contextlib.closing(self._run_ordered(calls, self._reduction_window(len(cfg.selected)))) as stream:
            if clean is None:
                _, res = next(stream)
                clean = None if isinstance(res, BaseException) else res
            for src in plan:
                _, res = next(stream)
                try:
                    if isinstance(res, BaseException):
                        raise res
                    r = self.objective.score_raw(res.image, src, None if clean is None else clean.image,
                                                 **self._fm_for(res, clean, cfg=cfg, sources=src))
                    trials.append(float(r.score))
                    imgs.append(res)
                    ps.append([None if not np.isfinite(v) else float(v) for v in r.per_source])
                    for s_, v in zip(src, r.per_source):
                        samples_r.append(s_.rho)
                        samples_s.append(v)
                except Exception as exc:          # noqa: BLE001
                    self.log(f"  validation: a fresh trial of the winner failed: {exc!r}")
                    trials.append(np.nan)
                    imgs.append(None)
                    ps.append([])
        vs = np.array(trials, float)
        med = nanmedian_even(vs) if vs.size else np.nan
        old = float(winner["score"])
        if not np.isfinite(med):
            self.log(f"  validation: no fresh trial of the winner scored, so its election median {old:.3f} stands")
            return winner
        fin = np.flatnonzero(np.isfinite(vs))
        commit = int(fin[np.argmin(np.abs(vs[fin] - med))])
        self.log(f"  validation: the winner (eval {int(winner.get('eval_index', -1)) + 1}) on {len(plan)} fresh "
                 f"draws: median {med:.3f} (elected at {old:.3f} on its own draws)")
        return dict(winner, election_score=old, score=float(med),
                    rescore_trials=[None if not np.isfinite(v) else float(v) for v in vs],
                    rescore_sources=[[list(s_.as_tuple()) for s_ in src] for src in plan], rescore_committed=commit,
                    inj=imgs[commit], sources=list(plan[commit]), per_source=list(ps[commit]),
                    samples_r=samples_r, samples_s=samples_s,
                    clean=clean if clean is not None else winner.get("clean"))

    # validation resume helpers -------------------------------------------------
    def _val_pkl(self, ia: int, ci: int) -> str:
        return os.path.join(self._ann_dir(ia), f"val_cand{ci+1:02d}.pkl")

    def _save_validation_partial(self, ia: int, ci: int, cands: List[int], cand: Dict[str, Any],
                                 rng_before: Optional[Dict[str, Any]] = None) -> None:
        """The finished candidate, durably, then the checkpoint (RNG state after this
        candidate's fresh injection draws).  The pickle carries the RNG state from before
        and after those draws as well (:meth:`_load_validation_partial`)."""
        try:
            _atomic_write(self._val_pkl(ia, ci),
                          pickle.dumps({"cands": list(cands), "cand": cand, "rng_before": rng_before,
                                        "rng": self.rng.bit_generator.state}, protocol=pickle.HIGHEST_PROTOCOL))
            self.checkpoint()
        except Exception as exc:       # scratch only -- never fatal
            self.log(f"  (validation checkpoint not written: {exc!r})")

    def _val_trials_pkl(self, ia: int, ci: int) -> str:
        return os.path.join(self._ann_dir(ia), f"val_cand{ci+1:02d}_trials.pkl")

    #: the per-trial lists a validation candidate accumulates, in the order they are kept
    _VT_LISTS = ("trials", "trial_imgs", "trial_src", "trial_ps", "samples_r", "samples_s")

    def _save_validation_trials(self, ia, ci, cands, clean, trials, trial_imgs, trial_src, trial_ps, samples_r,
                                samples_s, rng_state: Optional[Dict[str, Any]] = None) -> None:
        """Intra-candidate checkpoint (one validation trial can take minutes).

        ``val_candNN_trials.pkl`` is an append-only stream of pickles: a header with the
        candidate list and the clean reduction, written once, then one record per finished
        trial holding that trial's entries and the RNG state after its draw (``rng_state``,
        taken when the positions were drawn; validation draws every trial's positions before
        it reduces any).  Until
        2026-10-08 the file was rewritten whole after every trial -- the clean image and
        every trial image so far, ~1,300 image sets per candidate at 50 trials -- and
        checkpoint.json with it, the whole search history once per trial (found by the
        NEAR2 / IDL session).  The RNG state in the records is what checkpoint.json was
        rewritten for; :meth:`_load_validation_trials` restores it.  A write that fails
        marks the stream for a full rewrite at the next trial, so an error cannot leave a
        gap in it.
        """
        path = self._val_trials_pkl(ia, ci)
        key = (int(ia), int(ci))
        lists = dict(zip(self._VT_LISTS, (trials, trial_imgs, trial_src, trial_ps, samples_r, samples_s)))
        on_disk = self._vt_on_disk.get(key)          # {list name: entries in the file}, or None
        try:
            if on_disk is None or any(on_disk[k] > len(lists[k]) for k in self._VT_LISTS):
                with open(path, "wb") as f:
                    pickle.dump({"format": 2, "cands": list(cands), "clean": clean}, f,
                                protocol=pickle.HIGHEST_PROTOCOL)
                on_disk = {k: 0 for k in self._VT_LISTS}
            rec = {k: list(lists[k][on_disk[k]:]) for k in self._VT_LISTS}
            rec["rng"] = self.rng.bit_generator.state if rng_state is None else rng_state
            with open(path, "ab") as f:
                pickle.dump(rec, f, protocol=pickle.HIGHEST_PROTOCOL)
            self._vt_on_disk[key] = {k: len(lists[k]) for k in self._VT_LISTS}
        except Exception as exc:
            self._vt_on_disk[key] = None
            self.log(f"  (validation trial checkpoint not written: {exc!r})")

    def _load_validation_trials(self, ia: int, ci: int, cands: List[int]) -> Optional[Dict[str, Any]]:
        """The trials an interrupted pass finished for this candidate, or None.

        Reads the record stream :meth:`_save_validation_trials` writes, and the single
        pickle it wrote before 2026-10-08 (that whole state, possibly followed by records
        appended after a resume).  A record cut short by the interruption is dropped and
        cut off the file, so the next trial appends after the last complete one.  The RNG
        is set to the state after the last trial kept: the search generator then stands
        where it stood when that trial finished.
        """
        if not getattr(self, "_resumed", False):
            return None
        pk = self._val_trials_pkl(ia, ci)
        if not os.path.exists(pk):
            return None
        d: Optional[Dict[str, Any]] = None
        rng_state = None
        good_end = 0
        try:
            with open(pk, "rb") as f:
                while True:
                    try:
                        rec = pickle.load(f)
                    except EOFError:
                        break
                    except Exception:
                        if d is None:
                            return None         # not even the header: start the candidate over
                        break                   # a record cut short: keep what came before it
                    if d is None:               # header (or the old whole-state pickle)
                        d = {"cands": list(rec.get("cands", [])), "clean": rec.get("clean")}
                        for k in self._VT_LISTS:
                            d[k] = list(rec.get(k, []))
                    else:
                        for k in self._VT_LISTS:
                            d[k].extend(rec.get(k, []))
                        rng_state = rec.get("rng", rng_state)
                    good_end = f.tell()
            if os.path.getsize(pk) > good_end:
                os.truncate(pk, good_end)
        except Exception:
            return None
        if d is None or list(d["cands"]) != list(cands) or not d["trials"]:
            return None
        if rng_state is not None:
            self.rng.bit_generator.state = rng_state
        self._vt_on_disk[(int(ia), int(ci))] = {k: len(d[k]) for k in self._VT_LISTS}
        return d

    def _load_validation_partial(self, ia: int, cands: List[int]) -> Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]]:
        """The candidates an interrupted pass finished, ``{ci: (row, cand)}``.

        The checkpoint written after a candidate holds the RNG state after its draws, and
        a resume normally starts from it.  A resume from the save before it
        (``checkpoint.prev.json``, after a crash while that checkpoint was being written)
        holds the state from before them, which would draw the same positions again for the
        next candidate.  The pickles record both states.  When the RNG stands where one of
        the loaded candidates began, it moves on to where the last of them ended."""
        out: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
        if not getattr(self, "_resumed", False):
            return out
        vpath = os.path.join(self._ann_dir(ia), "validation.json")
        if not os.path.exists(vpath):
            return out
        try:
            with open(vpath) as f:
                rows = json.load(f)
        except Exception:
            return out
        now, began, ended = self.rng.bit_generator.state, False, None
        for ci, e in enumerate(cands):
            pk = self._val_pkl(ia, ci)
            if ci >= len(rows) or not os.path.exists(pk):
                break                  # candidates are validated in order; stop at the first gap
            row = rows[ci]
            try:
                with open(pk, "rb") as f:
                    d = pickle.load(f)
            except Exception:
                break
            if int(row.get("eval_index", -1)) != int(e) or list(d.get("cands", [])) != list(cands):
                break                  # a different candidate list (history changed) -> redo
            out[ci] = (row, d["cand"])
            began = began or (d.get("rng_before") is not None and d["rng_before"] == now)
            ended = d.get("rng")
        if began and ended is not None:
            self.rng.bit_generator.state = ended
        return out

    # ------------------------------------------------------------- annulus loop
    #: eval images waiting for the writer thread at most, past which the main thread waits for it
    EVAL_IMAGES_PENDING = 8
    #: gzip level of the eval images: 1, about 3 times faster than the 9 astropy takes, the files as large within
    #: 1 % on an image's noise
    EVAL_IMAGES_GZIP = 1

    def _save_eval_images(self, rec: "EvalRecord", inj: Optional[EvalImages], clean: Optional[EvalImages]) -> None:
        """Write the crops of a trial's images for ``klip-tpe render``, on a thread of their own.

        These are IDL's ``evalNNNN_score_inj.fits.gz``, compressed float32 crops of the trial's injected and clean
        images, the box the outer radius and 1.5 FWHM, from which the step display can be drawn again with each
        trial's own images (``display.render_steps``).  The crops are cut here and written by one writer thread,
        at gzip level :attr:`EVAL_IMAGES_GZIP`.  Two files a trial on the main thread, at astropy's level 9, took
        0.24 s a trial on a test search of 660 px frames (a user's note of 2026-12-08).  Past
        :attr:`EVAL_IMAGES_PENDING` trials waiting, the main thread waits for the writer.  The search's end and
        the run's end wait for what is left (:meth:`_flush_eval_images`), and a failed write is logged from the
        main thread at the next trial.

        Parameters
        ----------
        rec : EvalRecord
            The trial's record.
        inj : EvalImages or None
            Its injected images.
        clean : EvalImages or None
            Its clean images.

        Returns
        -------
        evalNNNN_inj.fits.gz, evalNNNN_clean.fits.gz : files
            In ``annulusNN/evals/``, written by the writer thread.
        _evimg : dict
            The writer, its slots and the failures it has not logged yet.
        """
        self._eval_images_said()
        if not self.cfg.save_eval_images or rec.meta.get("failed"):
            return
        try:
            d = os.path.join(self._ann_dir(rec.annulus), "evals")
            os.makedirs(d, exist_ok=True)
            _, outrad = self._zone(rec.annulus, self._config_from_dict(rec.config))
            crops = []
            for tag, ev in (("inj", inj), ("clean", clean)):
                img = None if ev is None else ev.image
                if img is None or np.ndim(img) != 2:
                    continue
                ny, nx = img.shape
                cx, cy = star_center(img.shape)
                h = int(np.ceil(outrad + 1.5 * self.fwhm)) + 1
                x0, x1 = max(int(np.floor(cx)) - h, 0), min(int(np.ceil(cx)) + h + 1, nx)
                y0, y1 = max(int(np.floor(cy)) - h, 0), min(int(np.ceil(cy)) + h + 1, ny)
                head = {"CROPX0": x0, "CROPY0": y0, "FULLNX": nx, "FULLNY": ny, "EVAL": rec.index + 1,
                        "ANNULUS": rec.annulus + 1, "IMGTYPE": f"eval {tag} image crop"}
                crops.append((os.path.join(d, f"eval{rec.index + 1:04d}_{tag}.fits.gz"),
                              np.array(img[y0:y1, x0:x1], np.float32), head))
        except Exception as exc:  # never fail a run over a display product
            self.log(f"[warn] eval image save failed: {exc!r}")
            return
        if crops:
            self._eval_images_writer(crops)

    def _eval_images_writer(self, crops: List[Tuple[str, np.ndarray, Dict[str, Any]]]) -> None:
        """Hand a trial's crops to the writer thread, waiting for a slot when :attr:`EVAL_IMAGES_PENDING` wait.

        Parameters
        ----------
        crops : list of tuple
            Each file's path, image and header cards.

        Returns
        -------
        _evimg : dict
            ``ex``, the writer thread, made at the first call, ``slots``, ``errors`` and ``pending``.
        """
        import concurrent.futures as _cf
        w = self.__dict__.get("_evimg")
        if w is None:
            w = self._evimg = {"ex": _cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="klip-evimg"),
                               "slots": threading.BoundedSemaphore(max(int(self.EVAL_IMAGES_PENDING), 1)),
                               "errors": [], "pending": set(), "lock": threading.Lock()}
        level = int(self.EVAL_IMAGES_GZIP)

        def write():
            try:
                from astropy.io import fits
                for path, img, head in crops:
                    hdr = fits.Header()
                    for k, v in head.items():
                        hdr[k] = v
                    buf = io.BytesIO()
                    fits.PrimaryHDU(img, header=hdr).writeto(buf)
                    tmp = path + ".part"
                    with open(tmp, "wb") as f:
                        f.write(gzip.compress(buf.getvalue(), compresslevel=level, mtime=0))
                    os.replace(tmp, path)
            except Exception as exc:  # noqa: BLE001 - logged by the main thread
                with w["lock"]:
                    w["errors"].append(exc)
            finally:
                w["slots"].release()

        w["slots"].acquire()
        try:
            fut = w["ex"].submit(write)
        except RuntimeError:                        # past the interpreter's shutdown, so written here
            write()
            return
        with w["lock"]:
            w["pending"].add(fut)
        fut.add_done_callback(lambda f: self._eval_images_done(w, f))

    @staticmethod
    def _eval_images_done(w: Dict[str, Any], fut) -> None:
        """Take a finished write off the writer's list.

        Parameters
        ----------
        w : dict
            The writer.
        fut : concurrent.futures.Future
            The write.

        Returns
        -------
        w : dict
            Its ``pending`` without ``fut``.
        """
        with w["lock"]:
            w["pending"].discard(fut)

    def _eval_images_said(self) -> None:
        """Log the writer thread's failures since the last call, from the main thread.

        Returns
        -------
        _evimg : dict
            Its ``errors`` emptied.
        """
        w = self.__dict__.get("_evimg")
        if not w or not w["errors"]:
            return
        with w["lock"]:
            errs, w["errors"] = list(w["errors"]), []
        for exc in errs[:3]:
            self.log(f"[warn] eval image save failed: {exc!r}")
        if len(errs) > 3:
            self.log(f"[warn] ... and {len(errs) - 3} more eval image saves failed")

    def _flush_eval_images(self, timeout: float = 120.0) -> None:
        """Wait for the writer thread to write the eval images handed to it, and log its failures.

        Parameters
        ----------
        timeout : float, default 120.0
            Seconds to wait at most.

        Returns
        -------
        evalNNNN_inj.fits.gz, evalNNNN_clean.fits.gz : files
            Every crop handed to the writer, written.
        """
        w = self.__dict__.get("_evimg")
        if not w:
            return
        import concurrent.futures as _cf
        with w["lock"]:
            pend = list(w["pending"])
        if pend:
            _cf.wait(pend, timeout=float(timeout))
        self._eval_images_said()

    def _ann_dir(self, ia: int) -> str:
        d = os.path.join(self.run_dir, f"annulus{ia+1:02d}")
        os.makedirs(d, exist_ok=True)
        return d

    def run_annulus(self, ia: int, resume_index: Optional[int] = None,
                    extend: Optional[Dict[str, Any]] = None) -> AnnulusResult:
        """Calibrate, search, validate and write the products of an annulus.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.
        resume_index : int or None, default None
            Evaluation from which an interrupted search goes on, with the checkpointed history.  None starts
            the annulus.
        extend : dict or None, default None
            ``{"mode": "validate" or "continue", "history": History, "contrast": float, "k_default": int}``
            from :meth:`extend`.  The history given replaces the calibration and the contrast is frozen.  In
            ``"continue"`` mode the prior best is scored again first and the search goes on to the new
            ``n_iter``.

        Returns
        -------
        result : AnnulusResult
            The annulus' result.
        """
        self.ia = ia
        self._card_mark = None                  # set as the search starts (_mark_card), for the annulus' line
        if resume_index is None:
            self._hooks_done.pop(ia, None)      # a fresh or extended pass re-runs its post-annulus hooks
        if resume_index is None or extend is not None:
            self._resume_pending = None         # trials in flight belong to the search that was stopped
        a_in, a_out = self._annulus(ia)
        cc = self.cfg.calibration
        if extend is not None:
            self.history = extend["history"]
            self.contrast = float(extend["contrast"])
            self._k_default = int(extend.get("k_default") or self.cfg.defaults.get("k_klip", 10) or 10)
            self._recal_done = 0
            self._best_images = {}
            self._extend_mode = True
            if extend["mode"] == "continue":
                n_iter = self.cfg.per_annulus(self.cfg.n_iter, ia)
                self.log(f"=== annulus {ia+1}: EXTEND {len(self.history)} -> {n_iter} evals "
                         f"(contrast frozen at {self.contrast:.3e}; prior best re-scored first)")
                bi, _ = self.history.best()
                if bi >= 0:
                    with self._search_trials():
                        rec, inj, clean = self.evaluate(self.history.X[bi].copy(), "reseed", tag=f"a{ia+1}_reseed")
                    self._append(rec)
                    if inj.image is not None and inj.image.ndim == 2:
                        self._set_best_images(rec, inj, clean)
                    nb, nbs = self.history.best()
                    _uf = rec.meta.get("score_unfloored")
                    self.log(f"[ann {ia+1}] eval {len(self.history)}/{n_iter} reseed  "
                             f"score={rec.score if rec.score is None else round(rec.score,3)}"
                             + (f" (floored from {_uf:.3f})" if _uf is not None else "")
                             + f" raw={rec.raw_score if rec.raw_score is None else round(rec.raw_score,3)}"
                             f" best={nbs:.3f}@{nb+1}  (prior best eval {bi+1} re-scored)  {rec.wall_s:.0f}s")
                    self.checkpoint(routine=True)
                    self._save_eval_images(rec, inj, clean)
                    self._emit("on_eval", rec, inj, clean, True)
                self._mark_card()
                self._search_annulus(ia)
            else:
                self.log(f"=== annulus {ia+1}: RE-VALIDATE {len(self.history)} existing evals in place "
                         f"(contrast {self.contrast:.3e})")
        elif resume_index is None:
            label = f"{ia+1}" if self.cfg.opt_width else f"{ia+1}/{self.cfg.nann}"
            n, asked = self._nsrc(ia), self._nsrc_asked(ia)
            how = "the rule" if asked is None else f"n_sources {asked}"
            self.log(f"=== annulus {label}: [{a_in:.1f}, {a_out:.1f}] px, {n} source{'s' * (n != 1)} ({how}), "
                     f"band {self._band(ia)[0]:.3f}-{self._band(ia)[1]:.3f}\"")
            if ia > 0 and not cc.warm_start_previous:
                self.contrast = float(self.cfg.contrast0)
            self._draw_tally.pop(ia, None)
            if self._repro is not None:
                contrast, kdef, cinfo = self._repro.calibration(ia, self._k_default)
                self._calib_images = None
                self.log(f"  reproduce: the run's calibration, contrast {contrast:.3e} and k {kdef}")
            else:
                contrast, kdef, cinfo = self.calibrate(ia)
            self.contrast = contrast
            self._k_default = kdef
            self._recal_done = 0
            cpath = os.path.join(self._ann_dir(ia), "calibration.json")
            with open(cpath, "w") as f:
                json.dump(cinfo, f, indent=1, default=_json_default)
            self._durable_later(cpath)
            self._emit("on_calibration", cinfo, self._calib_images)
            self._mark_card()                   # the search's seed trial, in _reset_history, counts too
            self._repro_begin(ia)
            self._reset_history(ia)
            self._search_annulus(ia)
        else:
            self._draw_tally[ia] = {"n": 0, "failed": 0, "why": collections.Counter(), "warned": False,
                                    "since_resume": True}
            self._restore_best_images(ia)
            self._mark_card(resumed=resume_index > 0)
            self._search_annulus(ia)
        self._repro_end(ia)
        res = self._finish_annulus(ia)
        if self._repro is not None:
            self._repro.check_annulus(ia, res)
        return res

    def _restore_best_images(self, ia: int) -> None:
        """Resume: the incumbent's images are not checkpointed, so reduce the best-so-far
        evaluation once more (same config, same injected positions, same contrast) and
        take that as the best images -- the live display's Best cells, the KLIP-FM
        preview and the fallback products need them.  One evaluation's cost.

        An evaluation of several draws keeps its last draw's sources, so that draw is the one reduced, and
        its score is compared with that draw's own (a user's note of 2026-11-30).  The evaluation's score,
        the mean of its draws, stands.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.

        Returns
        -------
        _best_images : dict
            The incumbent's images, set from the re-reduction when it succeeds (:meth:`_set_best_images`).
        """
        if self._best_images or self.history is None or len(self.history) == 0:
            return
        bi, bs = self.history.best()
        if bi < 0 or not np.isfinite(bs):
            return
        fl = self.history.flags[bi] if bi < len(self.history.flags) else {}
        srcs = [Source(*s) for s in (fl.get("sources") or [])] or None
        contrast = self.contrast
        # a checkpoint made before 2026-11-30 keeps no draw count: the run's own, of its search trials
        n = int(fl.get("draw_n") or max(int(getattr(self.cfg, "n_remeasure", 1) or 1), 1))
        which = f"draw {n} of {n} of " if n > 1 else ""
        st = self.rng.bit_generator.state                  # the re-reduction must not move the search RNG
        try:
            self.log(f"[ann {ia+1}] resume: re-reducing {which}the best-so-far eval {bi+1} (score {bs:.3f}) "
                     f"to restore its images")
            rec, inj, clean = self.evaluate(self.history.X[bi].copy(), str(fl.get("phase", "tpe")),
                                            contrast=contrast, sources=srcs, tag=f"a{ia+1}_e{bi+1}_rebest")
            rec.index = int(bi)
            self._floor_score(rec)                         # as the logged score was
            if fl.get("k") is not None:
                rec.k_used = fl["k"]
            if inj.image is not None and inj.image.ndim == 2 and not rec.meta.get("failed"):
                # the search follows, and its end waits for the preview (_fm_preview_finish)
                self._set_best_images(rec, inj, clean, background=self._parallel_reducer())
                got = "None" if rec.score is None else f"{rec.score:.3f}"
                if n > 1:
                    last = fl.get("draw_last")
                    self.log(f"[ann {ia+1}] resume: best images restored from draw {n} of {n}, re-scored {got}"
                             + (f" against that draw's logged {float(last):.3f}" if last is not None else "")
                             + f" (the eval's logged score {bs:.3f}, the mean of its {n} draws, stands)"
                             f"  {rec.wall_s:.0f}s")
                else:
                    self.log(f"[ann {ia+1}] resume: best images restored (re-scored {got} against the logged "
                             f"{bs:.3f}, which stands)  {rec.wall_s:.0f}s")
        except Exception as exc:
            self.log(f"  resume: could not restore the best images: {exc!r}")
        finally:
            self.rng.bit_generator.state = st

    def _finish_annulus(self, ia: int) -> AnnulusResult:
        """Validate an annulus whose search is done, and write its products.

        Then the winning edge is committed (``opt_width``), the checkpoint is taken, the verification hooks
        run, and ``annulus_done.json`` records the run's time at the annulus' end, its winner, its card
        numbers (:meth:`_card_note`) and the KLIP-FM previews its search made in the background
        (:meth:`_fm_preview_note`).

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.

        Returns
        -------
        result : AnnulusResult
            The annulus' result.

        Raises
        ------
        RuntimeError
            If every evaluation of the annulus failed.
        """
        bi, bs = self.history.best()
        # A search in which EVERY evaluation failed still reached this point quietly: the
        # winner index came back -1, no best_*.fits were written, and the first thing to
        # read one of those files was what finally raised -- a notebook cell, several
        # minutes and one confusing traceback later.  Tutorial 3's STPSF section spent all
        # 50 evaluations this way, injecting at 2.40" into a library built only out to
        # 2.00", and nothing said so.  Say it here, where it happened.
        ntot = len(self.history)
        nok = int(self.history.valid.sum()) if ntot else 0
        if ntot and nok == 0:
            # Logging it was not enough: the run went on to write final_results.json with
            # winner_index -1 and score -inf, the driver called it "done in 3 min", and its
            # resume logic then treated the directory as finished.  A search with no valid
            # evaluation is not a result -- stop, and say how to start over.
            raise RuntimeError(
                f"every one of the {ntot} evaluations of annulus {ia+1} FAILED -- there is "
                f"no winner and no best image.  The usual cause is an injection model that does not "
                f"span the annulus; the reason is on the 'evaluation failed:' lines above.  This run "
                f"directory now holds only failed evaluations: fix the cause, move {self.run_dir} aside "
                f"and start again (a resume would just find the same {ntot} failures and stop here).")
        elif ntot and nok < ntot:
            self.log(f"  note: {ntot - nok}/{ntot} evaluations failed")
        self._draw_note(ia)
        self.log(f"  search done: best {bs:.3f} at eval {bi+1}")
        self._card_note(ia)
        self._cpu_note(ia)
        self._main_note(ia)
        self._memory_note()
        self._flush_eval_images()               # the search's eval images all on disk before the validation
        self._fm_preview_finish()               # and the best's KLIP-FM preview made
        fm_previews = self._fm_preview_note(ia)
        free_mark = self._card_free_mark() if self._card_free_on() else None
        if self._repro is not None:            # the reproduced run's draws from here on
            st = self._repro.validation_rng(ia)
            if st is not None:
                self.rng.bit_generator.state = st
            else:
                self.log(f"  reproduce: the run kept no generator state for annulus {ia + 1}'s validation, "
                         f"so its draws are new ones")
        self._record_rng(ia, "validation")
        table, vwin, winner = ([], -1, {})
        if self.cfg.validation.n_valid >= 1 and self.cfg.validation.n_top >= 1:
            table, vwin, winner = self.validate(ia)
            self._emit("on_validation", table, winner)
            self._memory_note()
        validated = vwin >= 0
        if not validated:
            x = self.history.X[bi]
            cfg = self._apply_k_flag(self.space.decode(x), self.history.flags[bi].get("k"))
            winner = {"eval_index": bi, "score": bs, "x": x, "config": cfg,
                      "clean": None, "inj": None, "sources": [], "samples_r": [], "samples_s": [],
                      "per_source": [], "k_default": int(self._k_default) if self._k_default is not None else None}
            brec = self._best_images.get("record")
            if brec is not None and brec.index == bi:
                winner["per_source"] = list(brec.raw_per_source)
            if self._best_images.get("clean_images") is not None:
                winner["clean"] = self._best_images["clean_images"]
            elif self._best_images.get("clean") is not None:
                winner["clean"] = EvalImages(self._best_images["clean"])
            if self._best_images.get("inj_images") is not None:
                winner["inj"] = self._best_images["inj_images"]
                winner["sources"] = list(self._best_images.get("sources", []))
            elif self._best_images.get("inj") is not None:
                winner["inj"] = EvalImages(self._best_images["inj"])
        res = self._products(ia, winner, table, validated, bi, bs)
        while len(self.results) < ia:
            self.results.append(None)
        if len(self.results) > ia:
            self.results[ia] = res
        else:
            self.results.append(res)
        self._ann_histories[ia] = self.history
        if self.cfg.opt_width:
            e = list(self.cfg.ann_edges)
            if len(e) > ia + 1:
                e[ia + 1] = float(res.outrad)
            else:
                e.append(float(res.outrad))
            self.cfg.ann_edges = e
            w_lo = float(self.cfg.width_range[0]) if self.cfg.width_range else 0.0
            note = ""
            if e[ia + 1] >= self.cfg.r_cap - 0.5:
                note = "  (reached r_cap: done)"
            elif self.cfg.r_cap - e[ia + 1] < w_lo:
                note = f"  (remaining ring {self.cfg.r_cap - e[ia+1]:.1f} px < w_lo {w_lo:.0f}: done)"
            self.log(f"  committed annulus edge: [{e[ia]:.1f}, {e[ia+1]:.1f}] px" + note)
        self.checkpoint(final_annulus=True)
        # post-annulus products and verification hooks (all exception-guarded, each one
        # recorded in the checkpoint when it completes so a resumed run picks up at the
        # first unfinished hook instead of skipping or repeating them)
        self._run_hooks(ia, winner)
        # the annulus' draws the sampler could not keep evenly spaced or clear of its rules, its
        # search, calibration, validation and hooks
        self._sampler_note(ia)
        # what a free card reduced after the search: the validation, the products and the hooks
        card_after = self._card_free_note(f"annulus {ia + 1} after its search", free_mark)
        # The display's books and panels for the annulus are drawn here, on this thread.  They
        # get a stage of their own, since under the last hook's name minutes of them read as a
        # candidate search in heartbeat.json and in the stall note.
        self.hb.stage(f"annulus {ia + 1} display books", annulus=ia)
        # the run's time at the annulus' end: the annulus-done frame's "Elapsed", and the one
        # ``klip-tpe render`` draws again
        self.done_wall_s = time.time() - self.wall0 + self.wall_prev
        try:
            done = {"annulus": ia + 1, "elapsed_s": float(self.done_wall_s), "winner_index": int(res.winner_index)}
            if self._card_annuli.get(ia):
                done["card"] = self._card_annuli[ia]     # the run's summary reads it after a resume
            if self._main_annuli.get(ia):
                done["main"] = self._main_annuli[ia]
            if getattr(self, "_cpu_annuli", {}).get(ia):
                done["cpu"] = self._cpu_annuli[ia]
            if card_after:
                done["card_after_search"] = card_after
            if fm_previews:
                done["fm_preview"] = fm_previews
            _atomic_write(os.path.join(self._ann_dir(ia), "annulus_done.json"), json.dumps(done, indent=1))
        except OSError as exc:                       # a record for the display, never fatal
            self.log(f"  annulus_done.json: {exc!r}")
        self._emit("on_annulus_done", res, winner)
        return res

    HOOK_ORDER = ("stitch", "verify", "param_verify", "candidates")

    def _hooks_wanted(self) -> List[str]:
        return ["stitch"] + (["verify"] if self.cfg.verify else []) + \
               (["param_verify"] if self.do_param_verify else []) + (["candidates"] if self.cfg.candidates else [])

    def hooks_pending(self, ia: int) -> List[str]:
        done = self._hooks_done.get(ia, [])
        return [h for h in self._hooks_wanted() if h not in done]

    def _run_hooks(self, ia: int, winner: Dict[str, Any]) -> None:
        fns = {"stitch": ("running stitch", self._running_stitch, (ia, True)),
               "verify": ("verify", self._verify_hook, (ia, winner)),
               "param_verify": ("param_verify", self._param_verify_hook, (ia, winner)),
               "candidates": ("candidate search", self._candidates_hook, (ia,))}
        # An evaluation's stall threshold says nothing about these.  Each takes as long as it
        # takes, as the final products do, and the next evaluation sets the threshold again.
        self.hb.stall_after(None)
        for name in self.hooks_pending(ia):
            what, fn, args = fns[name]
            self.hb.stage(f"annulus {ia + 1} {what}", annulus=ia)
            self._guard(what, fn, *args)
            self._hooks_done.setdefault(ia, []).append(name)
            self.checkpoint(final_annulus=self._last_final)

    def _winner_from_disk(self, ia: int) -> Optional[Dict[str, Any]]:
        """Rebuild the ``winner`` dict of a completed annulus from ``winner.json`` and the
        FITS products, for re-running the post-annulus hooks after an interruption."""
        from .stitch import read_fits
        res = self.results[ia] if ia < len(self.results) else None
        if res is None:
            return None
        d = self._ann_dir(ia)
        x = np.asarray(res.winner_x, float)
        cfg = self.space.decode(x)
        h = self.annulus_history(ia)
        if h is not None and 0 <= res.winner_index < len(h):
            cfg = self._apply_k_flag(cfg, h.flags[res.winner_index].get("k"))
        parts = list(res.partitions) or [str(s) for s in cfg.selected]

        def _ev(key):
            img = read_fits(os.path.join(d, f"best_{key}.fits"))
            if img is None:
                return None
            stack = read_fits(os.path.join(d, f"best_{key}_partitions.fits"))
            return EvalImages(np.asarray(img, np.float32), None if stack is None else np.asarray(stack, np.float32),
                              None, parts if stack is not None else None)
        return {"eval_index": int(res.winner_index), "score": float(res.winner_score), "x": x, "config": cfg,
                "clean": _ev("clean"), "inj": _ev("inj"),
                "sources": [Source(*t) for t in res.winner_sources],
                "per_source": list(res.per_source or []), "k_default": res.k_default,
                "samples_r": list(res.validation_samples.get("r_as", [])),
                "samples_s": list(res.validation_samples.get("snr", []))}

    # ----------------------------------------------------------------- products
    def _write_setup_file(self, path: str, phase: str, ia: int, step: int, cfg: Config,
                          sources: Sequence[Source], contrast: float, snr, k_used=None,
                          extra: Optional[Dict[str, Any]] = None, weights=None) -> None:
        from .stitch import write_setup_file
        a_in, a_out = self._zone(ia, cfg)
        write_setup_file(path, phase, ia, step, cfg.params, a_in, a_out, [str(s) for s in cfg.selected],
                         [s.as_tuple() if isinstance(s, Source) else tuple(s) for s in sources], contrast,
                         None if snr is None else (snr if isinstance(snr, float) else float(snr)),
                         per_partition={str(k): v for k, v in cfg.per_partition.items()} if cfg.per_partition else None,
                         k_used=k_used, weights=weights, extra=extra)

    def _fits_header(self, ia: int, cfg: Config, score: float, validated: bool, phase: str = "final",
                     sources: Sequence[Source] = (), zone: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
        a_in, a_out = self._zone(ia, cfg) if zone is None else zone
        p = cfg.params
        h: Dict[str, Any] = {"ANNULUS": ia + 1, "INRAD": a_in, "OUTRAD": a_out, "SCORE": float(score),
                             "VALID": int(validated), "CONTRAST": float(self.contrast), "PHASE": phase,
                             "KKLIP": p.get("k_klip"), "BIN": p.get("bin"), "NANG": p.get("n_ang"),
                             "FILTER": p.get("filter"), "ANGSEP": p.get("angsep"), "ANGLEMAX": p.get("anglemax"),
                             "CORRTHR": p.get("corr_thresh"), "NOISEMAX": p.get("noise_max"),
                             "CORONMAX": p.get("coronoise_max"),
                             "NPART": len(cfg.selected), "PARTS": ",".join(str(s) for s in cfg.selected),
                             "METRIC": getattr(self.objective.metric, "name", "metric"),
                             "CLEANSUB": int(bool(getattr(self.objective, "clean_subtract", False))),
                             "KMODE": self.cfg.k_mode, "SEED": self.cfg.seed, "RUNDIR": os.path.basename(
                                 os.path.abspath(self.run_dir))}
        for j, s in enumerate(sources):
            h[f"INJRHO{j+1}"] = float(s.rho)
            h[f"INJPA{j+1}"] = float(s.theta)
            h[f"INJCON{j+1}"] = float(s.contrast)
        if sources:
            h["INJNSRC"] = len(sources)
        return h

    def _products(self, ia: int, winner: Dict[str, Any], table, validated: bool, bi: int, bs: float) -> AnnulusResult:
        from .products import contrast_curve
        d = self._ann_dir(ia)
        cfg: Config = winner["config"]
        a_in, a_out = self._zone(ia, cfg)
        curve = None
        clean_img = None if winner.get("clean") is None else winner["clean"].image
        inj_img = None if winner.get("inj") is None else winner["inj"].image
        if clean_img is not None and len(winner.get("samples_r", [])) >= 3:
            try:
                cc = contrast_curve(clean_img, winner["samples_r"], winner["samples_s"], self.contrast,
                                    self.fwhm, self.pxscale, max(a_in, self.fwhm), a_out,
                                    self.throughput_fn, self.cfg.kfit_order, known=self._known(),
                                    pixel_mask=self._pixel_mask())
                curve = {k: [None if not np.isfinite(v) else float(v) for v in np.atleast_1d(v_)]
                         for k, v_ in cc.items() for v in [np.asarray(v_, float)]}
                self._durable_later(os.path.join(d, "contrast_curve.txt"))
                with open(os.path.join(d, "contrast_curve.txt"), "w") as f:
                    f.write(f"# annulus {ia+1}  injection-calibrated 5-sigma contrast  (contrast_inj={self.contrast:.3e})\n")
                    f.write("# sep_arcsec   contrast_5sig\n")
                    for r, c_ in zip(cc["r_as"], cc["curve"]):
                        if np.isfinite(c_):
                            f.write(f"{r:10.4f}   {c_:12.4e}\n")
            except Exception as exc:
                self.log(f"  contrast curve failed: {exc!r}")
        sources = list(winner.get("sources") or [])
        k_used = cfg.params.get("k_klip")
        if cfg.per_partition:
            k_used = {str(p): cfg.per_partition[p].get("k_klip") for p in cfg.selected}
        hdr = self._fits_header(ia, cfg, float(winner["score"]), validated, "final", zone=(a_in, a_out))
        hdr_inj = self._fits_header(ia, cfg, float(winner["score"]), validated, "final", sources, zone=(a_in, a_out))
        # KLIP-FM cross-check curve (A §9.1): one clean forward-model pass at the winner config
        fm_curve = None
        fm = None
        if self.cfg.fm_curve and self.do_fm:
            try:
                fm = self._fm_pass(cfg, (a_in, a_out), self.contrast, f"a{ia+1}_fm", clean_img=clean_img,
                                   one_at_a_time=self.cfg.fm_one_at_a_time)
                if fm is None:
                    self.log("  KLIP-FM cross-check: reducer returned no FM image; skipped")
                else:
                    fm_curve = fm["curve"]
                    nfin = int(np.sum([c is not None and c > 0 for c in fm_curve.get("curve", [])]))
                    self.log(f"  KLIP-FM cross-check: {len(fm['sources'])} test sources"
                             f"{', one per pass' if fm.get('one_at_a_time') else ''}, {nfin} curve points")
                    sec = self._fm_section(fm_curve, ia, self.contrast)
                    if sec:
                        with open(os.path.join(d, "contrast_curve.txt"), "a") as f:
                            f.write("\n".join(sec) + "\n")
                    if self.cfg.save_fits:
                        hfm = self._fits_header(ia, cfg, float(winner["score"]), validated, "fm", fm["sources"],
                                                zone=(a_in, a_out))
                        hfm["IMGTYPE"] = "KLIP-FM forward-model response (clean pass, test spiral)"
                        _write_fits(os.path.join(d, "best_fm.fits"), np.asarray(fm["fm_image"], np.float32), hfm)
                        self._durable_later(os.path.join(d, "best_fm.fits"))
                    if clean_img is None:
                        clean_img = fm["clean"]
                    winner["fm"] = fm
            except Exception as exc:
                self.log(f"  KLIP-FM cross-check failed: {exc!r}")
                fm_curve = None
            # the finished annulus's KLIP-FM panel: the model of the winner's own injections, the
            # ones in best_inj.fits, beside their injected-PSF model
            if sources:
                try:
                    c_w = float(getattr(sources[0], "contrast", 0.0) or self.contrast)
                    fmw = self._fm_pass(cfg, (a_in, a_out), c_w, f"a{ia+1}_fm_inj", sources=sources,
                                        clean_img=clean_img)
                    if fmw is not None:
                        winner["fm_inj"] = {"fm_image": fmw["fm_image"], "sources": fmw["sources"]}
                        if self.cfg.save_fits:
                            hfi = self._fits_header(ia, cfg, float(winner["score"]), validated, "fm", fmw["sources"],
                                                    zone=(a_in, a_out))
                            hfi["IMGTYPE"] = "KLIP-FM forward model of the winner's injections (best_inj.fits)"
                            _write_fits(os.path.join(d, "best_fm_inj.fits"), np.asarray(fmw["fm_image"], np.float32),
                                        hfi)
                            self._durable_later(os.path.join(d, "best_fm_inj.fits"))
                except Exception as exc:          # noqa: BLE001 - a product, never fatal
                    self.log(f"  KLIP-FM of the winner's injections failed: {exc!r}")
        grid_curve = None
        if self.cfg.contrast_grid.enabled:
            try:
                grid_curve = self._contrast_grid(ia, cfg, (a_in, a_out), fm_curve, curve, clean_img=clean_img)
            except Exception as exc:          # noqa: BLE001 - a product, never fatal
                self.log(f"  contrast grid failed: {exc!r}")
        # the clean image's expected noise, which its S/N maps and the stitches' take (RunConfig.snr_noise)
        ev_c0 = winner.get("clean")
        noise_img = self._noise_of(ev_c0) if ev_c0 is not None and ev_c0.image is clean_img else None
        if self.cfg.save_fits:
            if clean_img is not None:
                _write_fits(os.path.join(d, "best_clean.fits"), clean_img, hdr)
                self._durable_later(os.path.join(d, "best_clean.fits"))
                self._best_images["clean"] = clean_img
            npath = os.path.join(d, "best_noise.fits")
            if noise_img is not None:
                _write_fits(npath, noise_img, dict(hdr, IMGTYPE="expected noise of best_clean.fits (residual frames)",
                                                   SNRMINCV=float(getattr(self.cfg, "snr_min_coverage", 0.05))))
                self._durable_later(npath)
            elif os.path.exists(npath):
                try:
                    os.remove(npath)                     # another best_clean.fits' noise
                except OSError:
                    pass
            if inj_img is not None:
                _write_fits(os.path.join(d, "best_inj.fits"), inj_img, hdr_inj)
                self._durable_later(os.path.join(d, "best_inj.fits"))
                self._best_images["inj"] = inj_img
                # ``_best_images`` is a bundle: the image and the sources that were injected
                # into it belong together, and every consumer treats them that way.  This
                # picture is the winner's COMMITTED trial, whose injections are validation's
                # fresh draw -- not the search evaluation the bundle was built from -- so the
                # sources have to move with it.  Leaving them behind made the annulus-done
                # panel circle the search azimuths on the committed image: every circle
                # rotated off its blob by one azimuth step (19.5 deg, ~5 px at 0.4"), on the
                # frame that stays on screen and is the one a notebook shows at the end.
                self._best_images["sources"] = list(sources)
                self._best_images["per_source"] = list(winner.get("per_source") or [])
                # the injected-PSF model of those sources, which the annulus-done frame shows
                # beside them and ``klip-tpe render`` draws again from this file
                from .injection import injected_model
                mdl = (injected_model(self.reducer, sources, np.shape(inj_img),
                                      interp=getattr(self.cfg, "inject_interp", None)) if sources else None)
                mpath = os.path.join(d, "best_inj_model.fits")
                if mdl is not None:
                    hm = dict(hdr_inj, IMGTYPE="injected-PSF model of the sources in best_inj.fits")
                    _write_fits(mpath, np.asarray(mdl, np.float32), hm)
                    self._durable_later(mpath)
                elif os.path.exists(mpath):
                    try:
                        os.remove(mpath)                 # another best_inj.fits' model
                    except OSError:
                        pass
            for key, hh in (("clean", hdr), ("inj", hdr_inj)):
                ev = winner.get(key)
                if ev is not None and getattr(ev, "stack", None) is not None:
                    h2 = dict(hh)
                    for j, pid in enumerate(ev.partitions or []):
                        h2[f"NIGHT{j+1}"] = str(pid)
                    _write_fits(os.path.join(d, f"best_{key}_partitions.fits"), ev.stack, h2)
                    self._durable_later(os.path.join(d, f"best_{key}_partitions.fits"))
        # memory cache for the stitches / hooks
        ev_c, ev_i = winner.get("clean"), winner.get("inj")
        self._ann_images[ia] = {
            "clean": clean_img, "inj": inj_img, "zone": (a_in, a_out), "noise": noise_img,
            "clean_stack": None if ev_c is None else getattr(ev_c, "stack", None),
            "inj_stack": None if ev_i is None else getattr(ev_i, "stack", None),
            "parts": [str(p) for p in (getattr(ev_c, "partitions", None) or cfg.selected)],
            "sources": [s.as_tuple() for s in sources], "contrast": self.contrast,
            "weights": None if ev_c is None else getattr(ev_c, "weights", None)}
        res = AnnulusResult(
            annulus=ia, inrad=a_in, outrad=a_out, contrast=self.contrast, search_best_index=int(bi),
            search_best_score=float(bs), validated=validated, winner_index=int(winner["eval_index"]),
            winner_score=float(winner["score"]), winner_x=[float(v) for v in winner["x"]],
            winner_config=cfg.to_dict(), validation_table=table,
            validation_samples={"r_as": [float(v) for v in winner.get("samples_r", [])],
                                "snr": [None if not np.isfinite(v) else float(v) for v in winner.get("samples_s", [])]},
            contrast_curve=curve, distance_to_bounds=self.space.distance_to_bounds(np.asarray(winner["x"])),
            n_evaluations=len(self.history), winner_sources=[s.as_tuple() for s in sources],
            partitions=[str(s) for s in cfg.selected], k_used=k_used, fm_curve=fm_curve,
            per_source=[None if (v is None or not np.isfinite(v)) else float(v) for v in (winner.get("per_source") or [])],
            k_default=winner.get("k_default"),
            election_score=None if winner.get("election_score") is None else float(winner["election_score"]),
            rescore_trials=winner.get("rescore_trials"), rescore_sources=winner.get("rescore_sources"),
            rescore_committed=winner.get("rescore_committed"),
            validation_duplicates=list(self._val_dups.get(int(ia), [])), final_round=winner.get("final_round"),
            grid_curve=grid_curve)
        # the products above and this record are what a resume reads back for a finished
        # annulus (_winner_from_disk, _annulus_images): on disk before the checkpoint that
        # marks the annulus done
        _atomic_write(os.path.join(d, "winner.json"), json.dumps(res.to_dict(), indent=1, default=_json_default))
        if self.cfg.write_setup_files:
            self._write_setup_file(os.path.join(d, "final_setup.txt"), "final", ia, int(winner["eval_index"]) + 1,
                                   cfg, sources, self.contrast, float(winner["score"]), k_used,
                                   extra={"validated": int(validated), "search_score": f"{bs:.3f}"},
                                   weights=None if ev_c is None else getattr(ev_c, "weights", None))
        self.log(f"  annulus {ia+1} winner: eval {res.winner_index+1}, "
                 f"{'validated' if validated else 'search'} score {res.winner_score:.3f}"
                 + (f" on fresh draws (elected at {res.election_score:.3f})" if res.election_score is not None else ""))
        return res

    def _annulus_images(self, ia: int) -> Optional[Dict[str, Any]]:
        """Return the images of a completed annulus' winner, from memory, else from its FITS products.

        An annulus whose winner the final-image grid changed reads that winner's images in
        ``final_grid/``, the others the validation winner's in their annulus directory.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.

        Returns
        -------
        images : dict or None
            ``clean``, ``inj``, ``zone``, ``noise`` (the clean image's expected noise, ``best_noise.fits``,
            or None), ``clean_stack``, ``inj_stack``, ``parts``, ``sources``, ``contrast`` and ``weights``,
            None without a clean image.
        """
        d = self._ann_images.get(ia)
        if d is not None and d.get("clean") is not None:
            return d
        from .stitch import read_fits
        res = self.results[ia] if ia < len(self.results) else None
        if res is not None and (res.final_grid or {}).get("changed"):
            ad, pre = os.path.join(self.run_dir, "final_grid"), f"annulus{ia+1:02d}_"
        else:
            ad, pre = os.path.join(self.run_dir, f"annulus{ia+1:02d}"), ""
        clean = read_fits(os.path.join(ad, pre + "best_clean.fits"))
        if clean is None:
            return None
        parts, sources, zone, contrast = [], [], None, None
        if res is not None:
            parts = list(res.final_partitions) or [str(s) for s in res.final_config.get("selected", [])]
            sources = list(res.winner_sources)
            zone = (res.inrad, res.outrad)
            contrast = res.contrast
        else:
            try:
                w = json.load(open(os.path.join(ad, "winner.json")))
                parts = list(w.get("partitions") or w["winner_config"].get("selected", []))
                sources = list(w.get("winner_sources", []))
                zone = (w["inrad"], w["outrad"])
                contrast = w.get("contrast")
            except Exception:
                zone = self._annulus(ia)
        noise = read_fits(os.path.join(ad, pre + "best_noise.fits")) if bool(getattr(self.cfg, "snr_noise", False)) \
            else None
        d = {"clean": clean, "inj": read_fits(os.path.join(ad, pre + "best_inj.fits")), "zone": zone,
             "noise": None if noise is None or np.shape(noise) != np.shape(clean) else noise,
             "clean_stack": read_fits(os.path.join(ad, pre + "best_clean_partitions.fits")),
             "inj_stack": read_fits(os.path.join(ad, pre + "best_inj_partitions.fits")),
             "parts": [str(p) for p in parts], "sources": sources, "contrast": contrast, "weights": None}
        self._ann_images[ia] = d
        return d

    def _stitch_weights(self, images: Sequence[np.ndarray], zones: Sequence[Tuple[float, float]]) -> np.ndarray:
        """Sensitivity weights of the final stitch (``products.stitch_annuli`` recipe)."""
        from .products import noise_profile
        n = len(images)
        w = np.ones(n)
        if self.cfg.legacy_stitch or n <= 1:
            return w
        for ia, (img, (rin, rout)) in enumerate(zip(images, zones)):
            sig, rp = noise_profile(img, self.fwhm, rin, rout, pixel_mask=self._pixel_mask())
            gi = (rp >= rin + self.fwhm) & (rp <= rout - self.fwhm) & np.isfinite(sig) & (sig > 0)
            if gi.sum() == 0:
                gi = np.isfinite(sig) & (sig > 0)
            sg = float(np.median(sig[gi])) if gi.any() else 1.0
            if not np.isfinite(sg) or sg <= 0:
                sg = 1.0
            w[ia] = 1.0 / sg ** 2
        return w / w.max()

    # ---------------------------------------------------------- the linear mosaic at the seams
    def _mosaic_on(self) -> bool:
        """Tell whether the run joins its annuli at the seams by the linear mosaic.

        Returns
        -------
        on : bool
            True under :attr:`RunConfig.stitch_blend` ``"mosaic"``, unless ``legacy_stitch``, whose stitch
            weighs every annulus equally as the IDL predecessor's did.
        """
        return str(getattr(self.cfg, "stitch_blend", "weighted")).lower() == "mosaic" and not self.cfg.legacy_stitch

    def _mosaic_store(self) -> Dict[Tuple[int, str, float], Dict[str, Any]]:
        """Return the responses measured so far, by annulus, configuration and seam.

        The first call reads those the run recorded (``final_results.json``, ``stitch_mosaic``), so a
        resumed run and the commands that read it measure only what changed.  Nothing is written to the
        run.  A file :meth:`keep_mosaic` names adds its seams and takes each new measurement.

        Returns
        -------
        store : dict
            ``(annulus, configuration id, edge)`` to the measurement (``radii``, ``resp``, ``sigma``,
            ``contrast`` and ``angles``).
        """
        if getattr(self, "_mosaic_cache", None) is None:
            self._mosaic_cache = {}
        if not getattr(self, "_mosaic_loaded", False):
            self._mosaic_loaded = True
            try:
                with open(os.path.join(self.run_dir, "final_results.json")) as f:
                    self._mosaic_absorb(json.load(f).get("stitch_mosaic"))
            except (OSError, ValueError, TypeError):
                pass
        return self._mosaic_cache

    def keep_mosaic(self, path: Optional[str]) -> int:
        """Keep the seams' responses in a file of their own as well, read now and written after each measurement.

        A stage that reads a run without writing to it keeps what it measures beside its readings, so
        that a stage started again, such as a final grid read in chunks on a run made before the mosaic,
        measures each seam once (:meth:`_mosaic_seams`).

        Parameters
        ----------
        path : str or None
            The JSON file of seams as :func:`mosaic_record` keeps them, written whole after each
            measurement.  None keeps nothing more.

        Returns
        -------
        n_seams : int
            Number of seams the file held.

        Notes
        -----
        After a user's note of 2026-11-28.  The paper's Fig. 8, read in chunks of under three minutes,
        measured the paper runs' seams again at every start, for 20 to 76 s a seam.
        """
        self._mosaic_store()                       # the run's own record first, as a resume reads it
        self._mosaic_keep = path or None
        self._mosaic_kept: Dict[Tuple[Tuple[int, ...], Tuple[str, ...], float], Dict[str, Any]] = {}
        self._mosaic_keep_lock = threading.Lock()
        if not path:
            return 0
        try:
            with open(path) as f:
                seams = json.load(f)
        except (OSError, ValueError):
            return 0
        if not isinstance(seams, list):
            return 0
        self._mosaic_absorb(seams)
        for sm in seams:
            k = _mosaic_key(sm) if isinstance(sm, dict) else None
            if k is not None:
                self._mosaic_kept[k] = sm
        return len(self._mosaic_kept)

    def _mosaic_write(self, seams: Sequence[Dict[str, Any]], log: Callable[[str], None]) -> None:
        """Add seams measured to the file :meth:`keep_mosaic` names, and write it.

        Parameters
        ----------
        seams : sequence of dict
            Seams as :meth:`_mosaic_seams` returns them.
        log : callable
            Function that takes a line saying the file could not be written.
        """
        path = getattr(self, "_mosaic_keep", None)
        if not path or not seams:
            return
        with self._mosaic_keep_lock:
            for sm in mosaic_record(seams) or []:
                k = _mosaic_key(sm)
                if k is not None:
                    self._mosaic_kept[k] = sm
            tmp = path + ".tmp"
            try:
                with open(tmp, "w") as f:
                    json.dump(list(self._mosaic_kept.values()), f, indent=1, default=float)
                os.replace(tmp, path)
            except OSError as exc:
                log(f"  stitch: the seams' responses were not kept in {path} ({exc})")

    def _mosaic_absorb(self, seams: Optional[Sequence[Dict[str, Any]]]) -> None:
        """Take a recorded set of seams' responses into the store (:meth:`_mosaic_store`).

        Parameters
        ----------
        seams : sequence of dict or None
            The seams as :meth:`_mosaic_seams` records them, as ``final_results.json`` keeps them.
        """
        if getattr(self, "_mosaic_cache", None) is None:
            self._mosaic_cache = {}
        self._mosaic_loaded = True
        for sm in seams or []:
            try:
                for j in range(2):
                    key = (int(sm["annuli"][j]) - 1, str(sm["config_ids"][j]), round(float(sm["edge"]), 3))
                    self._mosaic_cache.setdefault(key, {
                        "radii": [float(v) for v in sm["radii"]], "resp": [float(v) for v in sm["resp"][j]],
                        "sigma": [float(v) for v in sm["sigma"][j]], "contrast": float(sm["contrast"]),
                        "angles": [float(v) for v in sm["angles"]]})
            except (KeyError, TypeError, ValueError, IndexError):
                continue

    def _mosaic_member(self, r: "AnnulusResult", d: Dict[str, Any]) -> Dict[str, Any]:
        """Return what :meth:`_mosaic_seams` needs of an annulus in a stitch.

        Parameters
        ----------
        r : AnnulusResult
            The annulus' result.
        d : dict
            Its images as the stitch takes them (:meth:`_annulus_images`), with ``config`` where they are
            another configuration's than the annulus' final one.

        Returns
        -------
        member : dict
            ``annulus``, ``config``, ``clean``, ``zone``, ``contrast`` (the annulus' calibrated contrast)
            and ``score`` (its final configuration's validated score).
        """
        cfg = d.get("config")
        if cfg is None:
            cfg = r.final_config
        cfg = cfg if isinstance(cfg, Config) else self._config_from_dict(dict(cfg))
        c = d.get("contrast")
        return {"annulus": int(r.annulus), "config": cfg, "clean": d["clean"],
                "zone": tuple(float(v) for v in (d.get("zone") or self._zone(int(r.annulus), cfg))),
                "contrast": float(r.contrast if c is None else c), "score": _final_score(r)}

    def _seam_contrast(self, a: Dict[str, Any], b: Dict[str, Any]) -> Optional[float]:
        """Return the contrast a seam's responses are measured at.

        Each annulus' contrast for S/N 5 is taken as its calibrated contrast times the calibration's aim
        over its final configuration's score (at least 1).  The seam's is
        :attr:`RunConfig.mosaic_contrast_factor` times their geometric mean, a source of S/N about 10
        at the seam by default.

        Parameters
        ----------
        a, b : dict
            The two annuli (:meth:`_mosaic_member`).

        Returns
        -------
        contrast : float or None
            The contrast, None when an annulus has no calibrated contrast.
        """
        aim = float(getattr(self.cfg.calibration, "aim", 5.0) or 5.0)
        c5 = []
        for m in (a, b):
            c = m.get("contrast")
            if c is None or not np.isfinite(float(c)) or float(c) <= 0:
                return None
            sc = m.get("score")
            f = aim / max(float(sc), 1.0) if sc is not None and np.isfinite(float(sc)) else 1.0
            c5.append(float(c) * f)
        return float(getattr(self.cfg, "mosaic_contrast_factor", 2.0)) * float(np.sqrt(c5[0] * c5[1]))

    def _seam_angles(self, edge: float, cleans: Sequence[np.ndarray]) -> List[float]:
        """Return the angles a seam's responses are measured at, :attr:`RunConfig.mosaic_angles` of them.

        The candidates lie every ``360 / (3 n)`` degrees, offset by half a step, and every third one is
        taken first so that the angles spread round the star.  A candidate that breaks the sampler's rules
        at the seam (a known companion's keep-out, a forbidden sector, the mask), or whose position at the
        edge lies outside the image, on the pixel mask or on a NaN of either annulus' clean image, is left
        out.

        Parameters
        ----------
        edge : float
            The seam's radius, in pixels.
        cleans : sequence of ndarray
            The two annuli' clean images.

        Returns
        -------
        angles : list of float
            The angles, in degrees, ascending.
        """
        n = max(int(getattr(self.cfg, "mosaic_angles", 8) or 8), 1)
        m = 3 * n
        cand = [(0.5 + i) * 360.0 / m for i in range(m)]
        order = [cand[i] for k in range(3) for i in range(k, m, 3)]
        bad = getattr(self.sampler, "_bad", None)
        conv = getattr(self.reducer, "angle_convention", "pa")
        shape = np.asarray(cleans[0]).shape
        cx, cy = star_center(shape)
        pm = self._pixel_mask()
        pm = np.asarray(pm, bool) if pm is not None and np.shape(pm) == shape else None
        out: List[float] = []
        for th in order:
            if len(out) >= n:
                break
            try:
                if callable(bad) and bad(np.array([edge * self.pxscale]), np.array([th])):
                    continue
            except Exception:                 # noqa: BLE001 - a sampler without the check
                pass
            xs, ys = source_xy([edge * self.pxscale], [th], self.pxscale, cx, cy, conv)
            ix, iy = int(round(float(np.atleast_1d(xs)[0]))), int(round(float(np.atleast_1d(ys)[0])))
            if not (0 <= iy < shape[0] and 0 <= ix < shape[1]):
                continue
            if (pm is not None and pm[iy, ix]) or any(not np.isfinite(np.asarray(c)[iy, ix]) for c in cleans):
                continue
            out.append(float(th))
        return sorted(out)

    def _seam_noise(self, img: np.ndarray, radii: Sequence[float]) -> List[float]:
        """Return an image's robust noise in a 1 px ring at each radius, the known companions and the mask left out.

        Parameters
        ----------
        img : ndarray, shape (ny, nx)
            The clean image.
        radii : sequence of float
            The radii, in pixels.

        Returns
        -------
        sigma : list of float
            1.4826 times the median absolute deviation of the ring's finite pixels, NaN with fewer than 9.
        """
        img = np.asarray(img, float)
        cx, cy = star_center(img.shape)
        yy, xx = np.indices(img.shape)
        rr = np.hypot(xx - cx, yy - cy)
        out = np.zeros(img.shape, bool)
        pm = self._pixel_mask()
        if pm is not None and np.shape(pm) == img.shape:
            out |= np.asarray(pm, bool)
        conv = getattr(self.reducer, "angle_convention", "pa")
        keep = self._excl_fwhm() * float(self.fwhm)
        for kr, kt in self._known():
            kx, ky = source_xy([float(kr)], [float(kt)], self.pxscale, cx, cy, conv)
            out |= np.hypot(xx - float(np.atleast_1d(kx)[0]), yy - float(np.atleast_1d(ky)[0])) <= keep
        sig = []
        for r in radii:
            v = img[(np.abs(rr - float(r)) <= 0.5) & np.isfinite(img) & ~out]
            sig.append(float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size >= 9 else float("nan"))
        return sig

    def _mosaic_seams(self, members: Sequence[Dict[str, Any]], tiles: Sequence[Tuple[float, float]],
                      pads: Sequence[Tuple[float, float]], log: Optional[Callable[[str], None]] = None
                      ) -> List[Dict[str, Any]]:
        """Measure what the linear mosaic weights each seam's band by (:attr:`RunConfig.stitch_blend` ``"mosaic"``).

        At each padded edge two annuli share, each annulus' final configuration is reduced clean and with a
        source injected at every 0.5 px from ``edge - pad - 0.5`` to ``edge + pad + 0.5``, at
        :meth:`_seam_angles`, at :meth:`_seam_contrast`.  Its response at a radius is the median over the
        angles of the flux its image holds in the aperture (radius FWHM/2), the source taken out, per unit
        contrast, its zone's NaN counting as no flux.  Its noise is :meth:`_seam_noise` of the clean image.
        :func:`klip_tpe.stitch.seam_weight_maps` weights the band by response over noise variance.  A
        measurement :meth:`_mosaic_store` holds for the same annulus, configuration and edge is taken as it
        is, and the seams measured go to a file :meth:`keep_mosaic` names.

        Parameters
        ----------
        members : sequence of dict
            The annuli in the stitch's order (:meth:`_mosaic_member`).
        tiles : sequence of tuple of 2 floats
            Their tiles, in pixels.
        pads : sequence of tuple of 2 floats
            The tiles' pads (:meth:`_tile_pads`).
        log : callable or None, default None
            Function that takes each line of the log.  None takes the runner's.

        Returns
        -------
        seams : list of dict
            Per seam measured: ``inner`` and ``outer`` (the two annuli' places in ``members``), ``annuli``
            (counted from 1), ``config_ids``, ``edge``, ``band``, ``contrast``, ``angles``, ``radii``,
            ``resp`` and ``sigma`` (a list per annulus over ``radii``), ``measured`` (which of the two were
            reduced here) and ``reductions``.  A seam without a contrast or with fewer than 3 angles is
            left out, and the stitch weighs its band equally.

        Notes
        -----
        On the paper's beta Pic run the 12 px seam lies where annulus 2's winner keeps 0.1 to 0.3 % of a
        source's flux in the aperture and annulus 1's padding 5 to 9 %, at 10 to 15 times annulus 2's
        noise.  The 1/sigma^2 blend gave the band to annulus 2 and lost every position at 11.5 and 12 px,
        and ownership lost those at 13.5 px.  These weights stayed within 1.28 times the best rule's
        contrast at every radius of both seams (2026-11-28).
        """
        from .refine import config_key
        log = log or self.log
        store = self._mosaic_store()
        out: List[Dict[str, Any]] = []
        for j in range(len(members) - 1):
            e = float(tiles[j][1])
            if abs(float(tiles[j + 1][0]) - e) > 1e-6:
                continue
            band = max(float(pads[j][1]), float(pads[j + 1][0]))
            if band <= 0:
                continue
            a, b = members[j], members[j + 1]
            ids = [hashlib.sha1(config_key(m["config"].to_dict()).encode()).hexdigest()[:16] for m in (a, b)]
            radii = [round(float(v), 3) for v in np.arange(e - band - 0.5, e + band + 0.5 + 1e-9, 0.5)]
            keys = [(int(m["annulus"]), i, round(e, 3)) for m, i in zip((a, b), ids)]
            have = [store.get(k) if store.get(k) is not None and store[k]["radii"] == radii else None for k in keys]
            t0 = time.time()
            nred = 0
            c = next((h["contrast"] for h in have if h is not None), None)
            angles = next((list(h["angles"]) for h in have if h is not None), None)
            if any(h is None for h in have):
                why = None
                try:
                    c = self._seam_contrast(a, b) if c is None else c
                    angles = self._seam_angles(e, [a["clean"], b["clean"]]) if angles is None else angles
                    if c is None or len(angles) < 3:
                        why = "no calibrated contrast" if c is None else f"{len(angles)} angles clear"
                    else:
                        for m, k, h in zip((a, b), keys, have):
                            if h is not None:
                                continue
                            got, n = self._seam_response(m, radii, angles, c)
                            nred += n
                            if got is None:
                                why = "a clean reduction failed"
                                break
                            store[k] = got
                except Exception as exc:          # noqa: BLE001 - the stitch goes on without the seam's weights
                    why = f"the measurement failed: {type(exc).__name__}: {exc}"
                if why is not None or any(store.get(k) is None for k in keys):
                    log(f"  stitch: seam at {e:g} px between annuli {a['annulus'] + 1} and {b['annulus'] + 1} left to "
                        f"equal weights ({why or 'a reduction failed'})")
                    continue
            ms = [store[k] for k in keys]
            sm = {"inner": j, "outer": j + 1, "annuli": [int(a["annulus"]) + 1, int(b["annulus"]) + 1],
                  "config_ids": ids, "edge": e, "band": band, "contrast": float(ms[0]["contrast"]),
                  "angles": [float(v) for v in ms[0]["angles"]], "radii": radii,
                  "resp": [list(map(float, x["resp"])) for x in ms], "sigma": [list(map(float, x["sigma"])) for x in ms],
                  "measured": [h is None for h in have], "reductions": nred}
            out.append(sm)
            i0 = radii.index(round(e, 3)) if round(e, 3) in radii else len(radii) // 2
            (ta, tb), (ga, gb) = (sm["resp"][0][i0], sm["resp"][1][i0]), (sm["sigma"][0][i0], sm["sigma"][1][i0])
            wa = max(ta, 0.0) / ga ** 2 if np.isfinite(ta) and np.isfinite(ga) and ga > 0 else 0.0
            wb = max(tb, 0.0) / gb ** 2 if np.isfinite(tb) and np.isfinite(gb) and gb > 0 else 0.0
            how = (f"{nred} reductions at contrast {sm['contrast']:.2e}, {len(sm['angles'])} angles, "
                   f"{time.time() - t0:.0f} s" if nred else "as measured before")
            log(f"  stitch: seam at {e:g} px, the linear mosaic ({how}): at the edge annulus {a['annulus'] + 1} holds "
                f"{ta / tb if tb > 0 else float('inf'):.3g} times annulus {b['annulus'] + 1}'s flux of a source at "
                f"{ga / gb if gb > 0 else float('inf'):.3g} times its noise, weights {wa / max(wa + wb, 1e-300):.2f} : "
                f"{wb / max(wa + wb, 1e-300):.2f}")
        self._mosaic_write([sm for sm in out if any(sm["measured"])], log)
        return out

    def _seam_response(self, m: Dict[str, Any], radii: Sequence[float], angles: Sequence[float],
                       contrast: float) -> Tuple[Optional[Dict[str, Any]], int]:
        """Measure one annulus' response to a point source and its noise across a seam's band.

        Parameters
        ----------
        m : dict
            The annulus (:meth:`_mosaic_member`).
        radii : sequence of float
            The radii, in pixels.
        angles : sequence of float
            The angles, in degrees.
        contrast : float
            The source's contrast.

        Returns
        -------
        measurement : dict or None
            ``radii``, ``resp`` (flux in the aperture per unit contrast, the median over the angles), ``sigma``
            (:meth:`_seam_noise`), ``contrast`` and ``angles``.  None when the clean reduction failed.
        reductions : int
            Number of reductions made.
        """
        cfg, zone = m["config"], tuple(m["zone"])
        tag = f"a{int(m['annulus']) + 1}_mosaic"
        calls = [lambda: self._reduce(cfg, None, tag=tag + "_clean", zone=zone)]
        pos = [(float(r), float(th)) for r in radii for th in angles]
        calls += [(lambda r=r, th=th: self._reduce(cfg, [Source(r * self.pxscale, th, float(contrast))], tag=tag,
                                                   zone=zone, fm_sources=[])) for r, th in pos]
        res = [None] * len(calls)
        for i, ev in self._run_ordered(calls, self._reduction_window(len(cfg.selected))):
            res[i] = None if isinstance(ev, BaseException) or getattr(ev, "image", None) is None else \
                np.asarray(ev.image, float)
        clean = res[0]
        if clean is None:
            return None, len(calls)
        cx, cy = star_center(clean.shape)
        yy, xx = np.indices(clean.shape)
        conv = getattr(self.reducer, "angle_convention", "pa")
        ap_r = float(self.fwhm) / 2.0
        vals: Dict[float, List[float]] = {float(r): [] for r in radii}
        for (r, th), img in zip(pos, res[1:]):
            if img is None or img.shape != clean.shape:
                continue
            xs, ys = source_xy([r * self.pxscale], [th], self.pxscale, cx, cy, conv)
            ap = np.hypot(xx - float(np.atleast_1d(xs)[0]), yy - float(np.atleast_1d(ys)[0])) <= ap_r
            vals[float(r)].append(float(np.nansum((img - clean)[ap])) / float(contrast))
        resp = [float(np.median(vals[float(r)])) if vals[float(r)] else float("nan") for r in radii]
        return {"radii": [float(r) for r in radii], "resp": resp, "sigma": self._seam_noise(clean, radii),
                "contrast": float(contrast), "angles": [float(v) for v in angles]}, len(calls)

    def _stitch_weight_set(self, results: Sequence["AnnulusResult"], images: Sequence[Dict[str, Any]],
                           tiles: Sequence[Tuple[float, float]], pads: Sequence[Tuple[float, float]],
                           weights: Optional[Sequence[float]] = None
                           ) -> Tuple[List[Any], Optional[List[Dict[str, Any]]]]:
        """Return the weights a stitch of these annuli takes: one per annulus, or under the mosaic a map each.

        Parameters
        ----------
        results : sequence of AnnulusResult
            The annuli, in the stitch's order.
        images : sequence of dict
            Their images (:meth:`_annulus_images`).
        tiles : sequence of tuple of 2 floats
            Their tiles, in pixels.
        pads : sequence of tuple of 2 floats
            The tiles' pads.
        weights : sequence of float or None, default None
            The weights in place of the sensitivity weights (:meth:`_stitch_weights`), as ``rereduce``
            keeps the run's.

        Returns
        -------
        weights : list
            A float per annulus, or under :attr:`RunConfig.stitch_blend` ``"mosaic"`` a weight map each
            (:func:`klip_tpe.stitch.seam_weight_maps`).
        seams : list of dict or None
            The seams measured (:meth:`_mosaic_seams`), None without the mosaic.
        """
        cleans = [d["clean"] for d in images]
        zones = [tuple(d["zone"]) for d in images]
        w = self._stitch_weights(cleans, zones) if weights is None else np.asarray(weights, float)
        w = [float(v) for v in w]
        if not self._mosaic_on() or len(images) < 2:
            return w, None
        from .stitch import seam_weight_maps
        seams = self._mosaic_seams([self._mosaic_member(r, d) for r, d in zip(results, images)], tiles, pads)
        return seam_weight_maps(np.asarray(cleans[0]).shape, len(cleans), seams), seams

    def _inj_xy(self, sources: Sequence[Sequence[float]], shape) -> List[Tuple[float, float]]:
        if not sources:
            return []
        cx, cy = star_center(shape)
        xs, ys = source_xy([s[0] for s in sources], [s[1] for s in sources], self.pxscale, cx, cy,
                           getattr(self.reducer, "angle_convention", "pa"))
        return list(zip(np.atleast_1d(xs), np.atleast_1d(ys)))

    @property
    def flatten_products(self) -> bool:
        """Whether the saved stitches carry :func:`radprof`.

        Follows the metric rather than being a knob of its own, so the FITS on disk is
        the image the run actually scored.  These products used to flatten
        unconditionally, which meant a run could be optimized on one image and shipped
        with another -- and the header said ``radprof-flattened`` either way.
        """
        return bool(getattr(getattr(self.objective, "metric", None), "flatten", False))

    def _maybe_flatten(self, img: np.ndarray) -> np.ndarray:
        return radprof(img) if self.flatten_products else np.asarray(img, float)

    @property
    def _flat_tag(self) -> str:
        return " (radprof-flattened)" if self.flatten_products else ""

    def _running_stitch_images(self, ia: int, at_end: bool = False) -> Optional[Dict[str, Any]]:
        """The running stitch's images, written nowhere: ``clean``, ``inj`` (None without an
        injected image), ``sources`` (the injected ones), the annuli' ``zones`` and their
        ``tiles``, ``itiles`` and ``pads``, ``noise`` (the stitch's expected noise under
        :attr:`RunConfig.snr_noise`, or None), and the inputs (``cleans``, ``injs``, ``stacks``,
        ``istacks``, ``parts``, ``noises``).  :meth:`_running_stitch` writes them, and
        :func:`annulus_end_stitch` makes them again from a finished run's products."""
        from .stitch import stitch_noise, stitch_tiles
        cleans, injs, zones, stacks, istacks, parts, sources, noises = [], [], [], [], [], [], [], []
        for ja in range(ia + (1 if at_end else 0)):
            dj = self._annulus_images(ja)
            if dj is None or dj.get("clean") is None:
                continue
            cleans.append(dj["clean"]); injs.append(dj.get("inj")); zones.append(tuple(dj["zone"]))
            stacks.append(dj.get("clean_stack")); istacks.append(dj.get("inj_stack")); parts.append(dj.get("parts"))
            sources.extend(dj.get("sources") or [])
            noises.append(dj.get("noise"))
        if not at_end and self._best_images.get("clean") is not None:
            cleans.append(self._best_images["clean"]); injs.append(self._best_images.get("inj"))
            zones.append(tuple(self._best_images.get("zone") or self._annulus(ia)))
            ci, ii = self._best_images.get("clean_images"), self._best_images.get("inj_images")
            noises.append(self._noise_of(ci) if ci is not None and ci.image is self._best_images["clean"] else None)
            stacks.append(None if ci is None else ci.stack); istacks.append(None if ii is None else ii.stack)
            parts.append(None if ci is None else [str(p) for p in (ci.partitions or [])])
            sources.extend([s.as_tuple() for s in self._best_images.get("sources", [])])
        if not cleans:
            return None
        # the annuli done so far tile the image among themselves (nearest center where they overlap)
        tiles = self._tiles(zones)
        pads = self._tile_pads(tiles, annuli=zones)
        itiles = self._image_tiles(tiles)       # the innermost and outermost annuli' whole zones
        st = self._maybe_flatten(stitch_tiles(cleans, itiles, pads=pads))
        sti = None
        if any(i is not None for i in injs):
            sti = self._maybe_flatten(stitch_tiles([i if i is not None else c for i, c in zip(injs, cleans)], itiles,
                                                   pads=pads))
        # the stitch's expected noise (RunConfig.snr_noise), stitched as the images are
        nst = stitch_noise(noises, cleans, itiles, pads=pads) if bool(getattr(self.cfg, "snr_noise", False)) else None
        return {"clean": st, "inj": sti, "sources": sources, "zones": zones, "tiles": tiles, "itiles": itiles,
                "pads": pads, "cleans": cleans, "injs": injs, "stacks": stacks, "istacks": istacks, "parts": parts,
                "noises": noises, "noise": nst}

    def _running_stitch(self, ia: int, at_end: bool = False) -> Optional[Dict[str, Any]]:
        """Equal-weight NaN-aware running stitch (A §9.1): tiles of the previous annuli's
        winners plus the current running best (or, ``at_end``, this annulus' winner).
        Writes ``klip_stitched_running[_inj|_snr|_snr_inj].fits`` (+ the per-partition
        ``klip_stitched_running_nights.fits.gz`` at annulus end) and returns the arrays.
        At annulus end the clean and injected stitches are also kept in the annulus'
        directory, as the annulus-done frame shows them (``klip-tpe render`` draws them)."""
        if not self.cfg.save_fits:
            return None
        from .stitch import stitch_stacks
        im = self._running_stitch_images(ia, at_end)
        if im is None:
            return None
        cleans, zones, stacks, parts, sources = im["cleans"], im["zones"], im["stacks"], im["parts"], im["sources"]
        tiles, pads, itiles, st = im["tiles"], im["pads"], im["itiles"], im["clean"]
        neval = 0 if self.history is None else len(self.history)
        hdr = {"ANNULUS": ia + 1, "NEVAL": neval, "RUNNING": 1, "NANN": len(cleans), "PHASE": "final" if at_end else "eval",
               "IMGTYPE": f"running equal-weight stitch{self._flat_tag}", "EDGES": ",".join(f"{z[0]:.1f}" for z in tiles)
               + f",{tiles[-1][1]:.1f}"}
        hdr.update(self._north_header())
        files = {"clean": os.path.join(self.run_dir, "klip_stitched_running.fits")}
        _write_fits(files["clean"], st, hdr)
        keep = os.path.join(self._ann_dir(ia), "klip_stitched_running.fits") if at_end else None
        if keep:
            _write_fits(keep, st, hdr)
        nst = im.get("noise")
        if nst is not None:
            files["noise"] = os.path.join(self.run_dir, "klip_stitched_running_noise.fits")
            hn = dict(hdr, IMGTYPE="expected noise of the running stitch (residual frames)")
            _write_fits(files["noise"], nst.astype(np.float32), hn)
            if keep:
                _write_fits(os.path.join(self._ann_dir(ia), "klip_stitched_running_noise.fits"), nst.astype(np.float32), hn)
        snr, hs, _ = self._snr_product(st, dict(hdr, IMGTYPE="running stitched S/N map (Mawet)"), noise=nst)
        files["snr"] = os.path.join(self.run_dir, "klip_stitched_running_snr.fits")
        _write_fits(files["snr"], snr, hs)
        out = {"clean": st, "snr": snr, "zones": zones, "tiles": tiles, "noise": nst}
        sti = im["inj"]
        if sti is not None:
            hi = dict(hdr, IMGTYPE="running equal-weight stitch (injected)", INJNSRC=len(sources))
            for j, s in enumerate(sources):
                hi[f"INJRHO{j+1}"], hi[f"INJPA{j+1}"] = float(s[0]), float(s[1])
            files["inj"] = os.path.join(self.run_dir, "klip_stitched_running_inj.fits")
            _write_fits(files["inj"], sti, hi)
            if keep:
                _write_fits(os.path.join(self._ann_dir(ia), "klip_stitched_running_inj.fits"), sti, hi)
            files["snr_inj"] = os.path.join(self.run_dir, "klip_stitched_running_snr_inj.fits")
            si, hs, _ = self._snr_product(sti, dict(hi, IMGTYPE="running stitched S/N map (injected)"),
                                          exclude_xy=self._inj_xy(sources, sti.shape), noise=nst)
            _write_fits(files["snr_inj"], si, hs)
            out["inj"] = sti
        if at_end and any(s is not None for s in stacks):
            # the running per-partition cube blends a padded band as its clean stitch does, with equal
            # weights, except under "weighted", which keeps the stitch weights it took before 2026-11-28
            w = (self._stitch_weights(cleans, zones) if str(getattr(self.cfg, "stitch_blend", "weighted")).lower()
                 == "weighted" else np.ones(len(cleans)))
            cube, ids = stitch_stacks(stacks, parts, itiles, w, pads=pads)
            if cube is not None:
                hc = dict(hdr, IMGTYPE="running stitched per-partition cube (clean)", NNIGHT=len(ids))
                for j, p in enumerate(ids):
                    hc[f"NIGHT{j+1}"] = p
                files["nights"] = os.path.join(self.run_dir, "klip_stitched_running_nights.fits.gz")
                _write_fits(files["nights"], cube, hc)
                out.update(nights=cube, night_ids=ids, weights=w)
        self._emit("on_stitch", "running", files)
        out["files"] = files
        return out

    def _running_stitch_inputs(self, ia: int) -> Tuple[Any, ...]:
        """Return what the running stitch of an annulus' search is made of now.

        It is the annulus, the finished annuli and the running best's record and images.  The objects themselves
        are kept, not their ids, so none can be freed and its address given to a new one while the tuple holds it.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.

        Returns
        -------
        inputs : tuple
            ``(ia, number of finished annuli, best record, best clean image, best injected image)``.
        """
        b = self._best_images or {}
        return (int(ia), len(self.results), b.get("record"), b.get("clean"), b.get("inj"))

    def _running_stitch_due(self, ia: int) -> None:
        """Make the running stitch at its turn in a search, unless it would be the last one again.

        The running stitch is the finished annuli' winners and the running best (:meth:`_running_stitch`), so
        while the best stands it comes out as it did, and only the header's ``NEVAL`` would change.  It was made
        every ``stitch_every`` trials all the same, on the main thread, two S/N maps of the whole frame and five
        FITS files.  On a test search of 660 px frames it took 0.36 s of the 0.84 s the main thread spent on a
        trial, and NOMIC's Procyon 8 search spent 0.26 to 0.88 s (a user's note of 2026-12-08).  Now it is made
        when its inputs (:meth:`_running_stitch_inputs`) changed since the last one, and the annulus'
        main-process lines count both (:meth:`_main_note`).

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.

        Returns
        -------
        _stitch_made : tuple
            The inputs of the last running stitch made, set once it is made without an exception, so one that
            failed is made again at its next turn (a review of 2026-12-09).
        _main_acc : dict
            Its ``stitch_made`` or ``stitch_kept`` counted, during a pipelined search.
        """
        now = self._running_stitch_inputs(ia)
        last = getattr(self, "_stitch_made", None)
        same = last is not None and len(last) == len(now) and all(
            (a == b) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else (a is b)
            for a, b in zip(last, now))
        acc = self._main_acc if isinstance(self._main_acc, dict) else None
        if same:
            if acc is not None:
                acc["stitch_kept"] = int(acc.get("stitch_kept", 0)) + 1
            return
        try:
            self._running_stitch(ia)
        except Exception as exc:                     # an optional stage, as _guard has it
            self.log(f"  running stitch skipped: {exc!r}")
            return
        self._stitch_made = now
        if acc is not None:
            acc["stitch_made"] = int(acc.get("stitch_made", 0)) + 1

    # ---------------------------------------------------------- verification hooks
    def _eval_injection_rows(self, annuli: Sequence[int]) -> List[Dict[str, Any]]:
        """Per-eval injected-source S/N samples (raw metric) of the given annuli from
        ``results.jsonl`` (last re-calibration segment of each), as ``verify`` injection rows."""
        path = os.path.join(self.run_dir, "results.jsonl")
        if not os.path.exists(path):
            return []
        by_ann: Dict[int, List[Dict[str, Any]]] = {}
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("annulus") in annuli:
                    by_ann.setdefault(int(r["annulus"]), []).append(r)
        rows = []
        for ia, recs in by_ann.items():
            starts = [i for i, r in enumerate(recs) if r.get("index") == 0]
            seg = recs[starts[-1]:] if starts else recs
            for r in seg:
                if r.get("meta", {}).get("failed"):
                    continue
                for s, v in zip(r.get("sources", []), r.get("raw_per_source", [])):
                    if v is None or not np.isfinite(v):
                        continue
                    rho = float(s[0])
                    rows.append({"kind": "injection", "index": len(rows) + 1, "rho": rho, "theta": float(s[1]),
                                 "contrast": float(r.get("contrast", np.nan)), "snr": float(v),
                                 "nap": int(np.floor(2 * np.pi * (rho / self.pxscale) / self.fwhm)), "annulus": ia})
        return rows

    def _verify_hook(self, ia: int, winner: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """``klip_tpe.verify`` on the winner's per-partition stacks (report) and the
        per-eval injection limit curve (``verify_curve.txt``, per annulus and run-level)."""
        from .verify import limit_tables, verify_candidates, write_curve_table, write_verify_table
        d = self._ann_dir(ia)
        out: Dict[str, Any] = {}
        ev_c, ev_i = winner.get("clean"), winner.get("inj")
        src = [s.as_tuple() for s in winner.get("sources") or []]
        known = [tuple(k) for k in getattr(self.sampler, "known", ()) or ()]
        rng = np.random.default_rng((int(self.cfg.seed or 0) + 1013 * (ia + 1)) % (2 ** 32))
        if ev_c is not None and ev_i is not None and src:
            stack = ev_c.stack if ev_c.stack is not None else ev_c.image[None]
            istack = ev_i.stack if ev_i.stack is not None else ev_i.image[None]
            ids = [str(p) for p in (ev_c.partitions or list(range(stack.shape[0])))]
            rows, maps = verify_candidates(stack, ids, list(known), self.fwhm, self.pxscale, known=known,
                                           injected=(istack, src), n_boot=int(self.cfg.verify_n_boot), rng=rng,
                                           weights=ev_c.weights if getattr(ev_c, "weight_maps", None) is None
                                           else ev_c.weight_maps, angle_convention=self.reducer.angle_convention,
                                           excl_fwhm=self._excl_fwhm(), return_maps=True,
                                           combined=ev_c.image, combined_inj=ev_i.image,
                                           path_a="the annulus' combined image (best_clean.fits, injected best_inj.fits)",
                                           sidelobes=self._verify_rule(), rules=self._ring_rules())
            path = os.path.join(d, "verify_report.txt")
            write_verify_table(path, rows, maps.get("limits"), header={"run": os.path.abspath(self.run_dir)})
            self._durable_later(path)              # the hook's checkpoint records it as done
            out.update(rows=rows, limits=maps.get("limits"), report=path)
        # per-eval injection limit curve of this annulus + the run-level accumulation
        rows_a = self._eval_injection_rows([ia])
        lim = limit_tables(rows_a, self.fwhm, self.pxscale) if rows_a else None
        if lim is not None:
            write_curve_table(os.path.join(d, "verify_curve.txt"), lim,
                              header=f"annulus {ia+1}: {len(rows_a)} injections from {self.cfg.per_annulus(self.cfg.n_iter, ia)} search evals")
            self._durable_later(os.path.join(d, "verify_curve.txt"))
            out["curve"] = lim
        done = [r.annulus for r in self.results if r is not None]
        rows_all = self._eval_injection_rows(done)
        lim_all = limit_tables(rows_all, self.fwhm, self.pxscale) if rows_all else None
        if lim_all is not None:
            write_curve_table(os.path.join(self.run_dir, "verify_curve.txt"), lim_all,
                              header=f"annuli {','.join(str(a+1) for a in done)}: {len(rows_all)} search-eval injections")
            self._durable_later(os.path.join(self.run_dir, "verify_curve.txt"))
        self._emit("on_verify", ia, "verify", out)
        return out

    def _param_verify_hook(self, ia: int, winner: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """``klip_tpe.param_verify`` on this annulus' history with a reduce_fn through the runner."""
        from .param_verify import param_verify
        cfg_w: Config = winner["config"]
        rlo, rhi = self._zone(ia, cfg_w)
        out_dir = os.path.join(self._ann_dir(ia), "param_verify")
        hist = self.annulus_history(ia)
        if hist is None:
            return None
        os.makedirs(out_dir, exist_ok=True)

        def reduce_fn(x, sources):
            # per-config reductions are cached on disk so an interrupted param_verify resumes
            # (the fixed injection set is deterministic, so the cache key is the config alone)
            import hashlib
            key = hashlib.sha1(np.asarray(x, float).round(9).tobytes()).hexdigest()[:12]
            cpath = os.path.join(out_dir, f"cache_{key}.npz")
            if os.path.exists(cpath):
                try:
                    with np.load(cpath) as z:
                        return z["clean"], z["inj"]
                except Exception:
                    pass                           # unreadable (cut short by a crash): reduce it again
            cfg = self.space.decode(np.asarray(x, float))
            if self.cfg.k_mode in SCAN_MODES:
                m = np.flatnonzero(np.all(np.abs(hist.X - np.asarray(x, float)[None, :]) < 1e-9, axis=1))
                if m.size:
                    cfg = self._apply_k_flag(cfg, hist.flags[int(m[-1])].get("k"))
            calls = [lambda: self._reduce(cfg, None, tag=f"a{ia+1}_pv_clean", zone=(rlo, rhi)),
                     lambda: self._reduce(cfg, sources, tag=f"a{ia+1}_pv_inj", zone=(rlo, rhi))]
            clean, inj = [r for _, r in self._run_ordered(calls, 2 if self._parallel_reducer() else 1)]
            for r in (clean, inj):
                if isinstance(r, BaseException):
                    raise r
            try:                                   # written whole, then renamed: configs run concurrently
                tmp = cpath + f".{os.getpid()}.{threading.get_ident()}.tmp.npz"
                np.savez(tmp, clean=clean.image, inj=inj.image)
                durable.fsync_file(tmp)            # the data on disk before the name
                os.replace(tmp, cpath)
                durable.fsync_dir(out_dir)
            except Exception:
                pass
            return clean.image, inj.image

        rng = np.random.default_rng((int(self.cfg.seed or 0) + 7919 * (ia + 1)) % (2 ** 32))
        # the fixed set comes from THE run's sampler (same geometry as search / calibration /
        # validation -- addendum 2 §2b: one placement function for every stage)
        blo, bhi = self._band(ia, cfg_w)
        fixed = self.sampler.sample(self._nsrc(ia), blo, bhi, rng, self.contrast)
        res = param_verify(hist, self.space, reduce_fn, self.fwhm, self.pxscale, rlo, rhi, out_dir,
                           fixed_sources=fixed,
                           ccal=self.contrast, tag=f"{ia+1:02d}", n_pv=int(self.cfg.n_pv),
                           pv_divmin=float(self.cfg.pv_divmin), n_init=self.cfg.per_annulus(self.cfg.n_init, ia),
                           nsrc=self._nsrc(ia), rng=rng, known=list(getattr(self.sampler, "known", ()) or ()),
                           angle_convention=self.reducer.angle_convention,
                           flatten=self.flatten_products, log=self.log, inner_fwhm=self._inner_fwhm(),
                           rules=self._ring_rules(),
                           # several configurations in flight, each its clean + injected pair
                           run_calls=lambda cs: self._run_ordered(
                               cs, max(1, self._reduction_window(len(cfg_w.selected)) // 2)))
        if res is not None:
            res["zone"] = (rlo, rhi)
            self._pv_results[ia] = res
            # the maps the final stitch reads back after a resume (_pv_stitched)
            self._durable_later(*[p for p in (res.get("files") or {}).values() if isinstance(p, str)])
        self._emit("on_verify", ia, "param_verify", res)
        return res

    def _pv_stitched(self) -> Optional[Dict[str, np.ndarray]]:
        """Merge the per-annulus param_verify maps (memory or disk) into run-level maps."""
        from .param_verify import PV_KINDS, stitch_param_maps
        from .stitch import read_fits
        maps, zones = [], []
        for r in self.results:
            if r is None:
                continue
            pv = self._pv_results.get(r.annulus)
            if pv is None:
                pdir = os.path.join(self.run_dir, f"annulus{r.annulus+1:02d}", "param_verify")
                pv = {k: read_fits(os.path.join(pdir, f"paramverify_{k}_{r.annulus+1:02d}.fits")) for k in PV_KINDS}
                pv = {k: v for k, v in pv.items() if v is not None}
                if not pv:
                    continue
            maps.append(pv)
            zones.append(tuple(pv.get("zone", (r.inrad, r.outrad))))
        if not maps:
            return None
        tiles = self._tiles(zones)
        return stitch_param_maps(maps, tiles, out_dir=self.run_dir, pads=self._tile_pads(tiles, pad=1.0, annuli=zones))

    def _candidates_hook(self, ia: int, final: bool = False, stitched: Optional[Dict[str, Any]] = None
                         ) -> Optional[List[Dict[str, Any]]]:
        """Blind candidate search (``klip_tpe.candidates``) on the running stitch after
        annulus ``ia`` (quick: ranked table only) or on the final stitch (top-N verified,
        plus the injection-recovery search on the injected stitch)."""
        from .candidates import coverage_rim, find_candidates, write_candidates
        st = stitched if stitched is not None else self._running_stitch(ia, True)
        if not st or st.get("clean") is None:
            return None
        cdir = os.path.join(self.run_dir, "cand")
        os.makedirs(cdir, exist_ok=True)
        edges = [z[0] for z in st["zones"]] + [st["zones"][-1][1]]
        ny, nx = st["clean"].shape
        iwa = max(edges[0], 1.2 * self.fwhm)
        owa = min(edges[-1], min(nx, ny) / 2.0 - 2.0)
        # where the frames stop covering the field, the pixels beside the gaps carry the edge's
        # artifacts: the search stays a FWHM inside the last ring every night covers in full
        # (the ring at the last edge is partly outside the zone in every run, so it is not asked)
        rim = coverage_rim(st["clean"], st.get("nights"), iwa, min(owa, edges[-1] - 1.0),
                           stack_from=edges[-2] + 1.0 if len(edges) > 2 else None)
        if rim is not None and rim - 1.0 - self.fwhm < owa:
            owa = max(rim - 1.0 - self.fwhm, iwa)
            self.log(f"  candidate search: OWA {owa:.1f} px, a FWHM inside {rim - 1.0:.0f} px, the last ring every "
                     f"night covers in full (the stitch reaches {edges[-1]:.1f} px)")
        known = [tuple(k) for k in getattr(self.sampler, "known", ()) or ()]
        rng = np.random.default_rng((int(self.cfg.seed or 0) + 4241 * (ia + 1)) % (2 ** 32))
        pmap = None
        if final:
            pvs = self._guard("param_verify stitch", self._pv_stitched)
            pmap = None if not pvs else pvs.get("stim")
        allsrc = []
        for ja in range(ia + 1):
            dj = self._annulus_images(ja)
            if dj:
                allsrc.extend(dj.get("sources") or [])
        kw = dict(iwa_px=iwa, owa_px=owa, snrmin=float(self.cfg.cand_snrmin), known=known, persistence_map=pmap,
                  angle_convention=self.reducer.angle_convention, sidelobes=self._verify_rule(),
                  rules=self._ring_rules())
        results = {}
        for label, img_key, snr_key, inj_key in (("", "clean", "snr", None), ("inj_blind_", "inj", "snr_inj", "inj")):
            img = st.get(img_key)
            if img is None:
                continue
            stack = st.get("nights_inj" if label else "nights")
            if stack is None:
                stack = img[None]
            ids = st.get("night_ids") if stack.ndim == 3 and stack.shape[0] > 1 else None
            rows = find_candidates(img, stack, self.fwhm, self.pxscale, snrmap=st.get(snr_key),
                                   injected=allsrc if label else (), night_ids=ids,
                                   verify_top=int(self.cfg.cand_verify_top) if (final and not label) else 0,
                                   verify_kwargs={"n_boot": int(self.cfg.verify_n_boot), "rng": rng},
                                   flatten=self.flatten_products, **kw)
            write_candidates(os.path.join(cdir, f"{label}candidates.txt"), rows,
                             source=("final " if final else f"running (annulus {ia+1}) ") + img_key + " stitch")
            results[label or "clean"] = rows
            if not final:
                break
        self._emit("on_verify", ia, "candidates", results)
        return results.get("clean")

    # --------------------------------------------------------------- run / io
    def write_setup(self) -> None:
        d = {
            "klip_tpe_version": __version__, "run_dir": os.path.abspath(self.run_dir),
            "config": self.cfg.to_dict(), "space": self.space.to_dict(),
            "reducer": self.reducer.describe(), "objective": self.objective.describe(),
            "sampler": self.sampler.describe(),
            "projection": getattr(self.space.project, "describe", lambda: None)() if self.space.project else None,
            "fwhm_px": self.fwhm, "pxscale": self.pxscale,
            "rotation": _rotation_info(),
            "partition_label": getattr(self.reducer, "partition_label", "night"),
        }
        with open(os.path.join(self.run_dir, "run_setup.json"), "w") as f:
            json.dump(d, f, indent=1, default=_json_default)
        # written once: a resume does not write them again, so on disk with the first checkpoint
        self._durable_later(os.path.join(self.run_dir, "run_setup.json"), os.path.join(self.run_dir, "run_setup.txt"))
        # the pixel mask every ring and map leaves out, for the products drawn after the run
        mask = self._pixel_mask()
        if mask is not None and np.ndim(mask) == 2:
            try:
                from astropy.io import fits
                fits.writeto(os.path.join(self.run_dir, "pixel_mask.fits"), np.asarray(mask, np.uint8), overwrite=True)
                self._durable_later(os.path.join(self.run_dir, "pixel_mask.fits"))
            except Exception as exc:              # noqa: BLE001 - the drawings do without it
                self.log(f"  pixel_mask.fits not written ({exc!r})")
        with open(os.path.join(self.run_dir, "run_setup.txt"), "w") as f:
            f.write(f"# KLIP-TPE run setup -- {time.ctime()}  (klip_tpe {__version__})\n")
            for k, v in self.cfg.to_dict().items():
                f.write(f"{k:<19s}: {v}\n")
            f.write(f"{'pxscale / fwhm(px)':<19s}: {self.pxscale} / {self.fwhm:.3f}\n")
            f.write(f"{'reducer':<19s}: {self.reducer.name}  angle_convention={self.reducer.angle_convention}\n")
            f.write(f"{'objective':<19s}: {self.objective.describe()}\n\n")
            f.write(self.space.setup_text() + "\n")
            f.write("\n# default (seed) configuration\n  " + " ".join(
                f"{n}={v:g}" for n, v in zip(self.space.names, self._default_vector())) + "\n")

    def _done(self, next_ia: int) -> bool:
        """True when no further annulus is due (fixed edges: ``nann`` reached; opt_width:
        the last committed edge reached ``r_cap``)."""
        if self.cfg.opt_width:
            e = self.cfg.ann_edges
            if next_ia < 1 or len(e) <= next_ia:
                return False
            w_lo = float(self.cfg.width_range[0]) if self.cfg.width_range else 0.0
            return (e[next_ia] >= self.cfg.r_cap - 0.5 or e[next_ia] <= e[next_ia - 1]   # cap reached / no progress
                    or self.cfg.r_cap - e[next_ia] < w_lo)                               # remaining ring < w_lo: stop
        return next_ia >= self.cfg.nann

    def run(self) -> List[AnnulusResult]:
        """Run the search to its end, or resume it, as the one writer of the run directory.

        The run takes the directory's lock first (:class:`klip_tpe.registry.RunLock`) and holds it to
        the end, so a second process cannot write the same run, a resume of it included.

        Returns
        -------
        results : list of AnnulusResult
            One per annulus.

        Raises
        ------
        RuntimeError
            If another process holds the run's lock.
        """
        lock = self._acquire_lock(self.run_dir)
        self._lock = lock
        try:
            return self._run_locked()
        finally:
            lock.release()
            self._lock = None

    @staticmethod
    def _acquire_lock(run_dir: str):
        """Take a run directory's lock, which makes this process its one writer.

        Parameters
        ----------
        run_dir : str
            The run directory.

        Returns
        -------
        lock : klip_tpe.registry.RunLock
            The lock, held until its ``release``.
        run.lock : file
            The lock's file in the run directory, with this process's pid.

        Raises
        ------
        RuntimeError
            If another process holds the run's lock.
        """
        from .registry import RunLock, lock_holder
        lock = RunLock(run_dir)
        if not lock.acquire():
            who = lock_holder(run_dir)
            raise RuntimeError(
                f"{os.path.basename(os.path.abspath(run_dir))} is being written by another process"
                + (f" (pid {who})" if who else "") + f", which holds {lock.path}.  Two writers on one run "
                f"directory would corrupt it.  klip-tpe runs shows what is running, and klip-tpe runs --stop "
                f"{os.path.abspath(run_dir)} stops it.")
        return lock

    @contextlib.contextmanager
    def _live(self):
        """Keep the run on the record and its heartbeat going while it writes its directory.

        :meth:`run` and :meth:`extend` hold it, with the run's lock taken.  It registers the run, starts the
        workers and then the heartbeat's thread, since a fork copies one thread, and the profiler when the
        environment asks for one.  A resume first sets aside the records written after its checkpoint
        (:meth:`_set_aside_records`).  Meanwhile a card on the side takes the jobs outside the search while it has
        a worker free (:attr:`_in_live`, :meth:`_card_free_on`).  On the way out it waits for the eval images still
        being written (:meth:`_flush_eval_images`), saves the last finished evaluation and stamps the heartbeat a
        last time, ``finished``, or the stage the run stopped in after an exception or a Ctrl-C.

        Yields
        ------
        None
            While the run does its work.
        runs.jsonl : file
            The run registry (:func:`klip_tpe.registry.registry_path`), with a line for this process.
        heartbeat.json : file
            Stamped every few seconds from the heartbeat's thread (:class:`klip_tpe.heartbeat.Heartbeat`).
        checkpoint.json : file
            Saved on the way out (:meth:`flush_checkpoint`).
        _in_live : bool
            True meanwhile, and False after.
        results.jsonl, results.txt : files
            At a resume, without the records written after its checkpoint (:meth:`_set_aside_records`).
        _card_jobs_there : bool
            Whether the run's directory has :attr:`CARD_JOBS` at the start (:meth:`_card_jobs_listed`).
        """
        self._register()
        self._start_workers()          # before the heartbeat thread: the fork copies one thread
        self.hb.start()                # from here on the directory says whether this is alive
        from .profiling import sampler_from_env
        prof = sampler_from_env(self.run_dir, log=self.log, status=lambda: (
            f"annulus {self.ia + 1}, evaluation {0 if self.history is None else len(self.history)}"))
        if self._resumed and getattr(self, "_ckpt_ia", None) is not None:
            self._set_aside_records(self._ckpt_ia, getattr(self, "_ckpt_last", None))
            self._ckpt_ia = None
        self._card_jobs_there = os.path.exists(os.path.join(self.run_dir, self.CARD_JOBS))
        self._in_live = True           # a free card takes the jobs outside the search (_card_free_on)
        try:
            yield
        except BaseException:
            self._in_live = False
            self._flush_eval_images(timeout=20.0)
            self.flush_checkpoint()    # the last FINISHED evaluation, not the interrupted one
            self.hb.stop()             # keep the stage it died in: that is the diagnosis
            if prof is not None:
                prof.stop()
            raise
        self._in_live = False
        self._flush_eval_images()
        self.flush_checkpoint()
        self.hb.stop("finished")
        if prof is not None:
            prof.stop()

    def _run_locked(self) -> List[AnnulusResult]:
        """Run the search, :meth:`run` holding the lock.

        Returns
        -------
        results : list of AnnulusResult
            One per annulus.
        """
        self._auto_resume()            # any run is resumable, however it was constructed
        if self._resumed and self._reproduce_of and self._repro is None:
            raise RuntimeError(f"{self.run_dir} holds a reproduction of {self._reproduce_of}, which a resume would go "
                               f"on as a search of its own.  A reproduction that stopped is made again with "
                               f"klip-tpe reproduce into a new directory")
        if not self._resumed:
            self._check_data_edits()   # a resume checked them as it adopted the checkpoint
            self._card_place_sync()    # a resume gave the reducer the checkpoint's
        self._note_unwrapped_angles()
        with self._live():
            out = self._run()
        return out

    def _liveness_preflight(self) -> None:
        """:attr:`RunConfig.liveness_check`: is every searched dimension doing something?
        Dead = moved alone and never changed the clean reduction -> logged as a warning, or
        SystemExit before any evaluation in strict mode.  Untested = the guards never let it
        move alone at the points tried -> logged, not fatal (not evidence of a bug).  The
        search RNG is put back, so a seeded run is the same run with or without the check."""
        from .liveness import check_live_dimensions, liveness_mode
        strict = liveness_mode(self.cfg.liveness_check) == "strict"
        self.hb.stage("liveness pre-flight", annulus=0)
        n_red = sum(1 for p in self.space.params if p.role == "reduction")
        self.log(f"liveness: moving each of the {n_red} searched reduction dimension(s) alone, annulus 1")
        st = self.rng.bit_generator.state
        try:
            status = check_live_dimensions(self, log=self.log)
        finally:
            self.rng.bit_generator.state = st
        dead = sorted(n for n, s in status.items() if not s["live"] and s["tested"])
        untested = sorted(n for n, s in status.items() if not s["live"] and not s["tested"])
        if untested:
            self.log(f"liveness: {len(untested)} dimension(s) could not be moved alone at the points tried "
                     f"(guards): {', '.join(untested)} -- not evidence of a bug; continuing")
        if dead and strict:
            raise SystemExit(
                f"liveness: searched dimension(s) that change nothing when moved alone: {', '.join(dead)} -- "
                f"not starting a search that would spend its budget on them.  Check that the reducer "
                f"receives them (docs/IDL_FINDINGS.md section 1 shows what this looks like), or drop "
                f"--strict-liveness to search anyway.")
        if dead:
            self.log(f"liveness: WARNING -- searched dimension(s) that changed nothing when moved alone: "
                     f"{', '.join(dead)}.  The search will spend part of its budget on them.  If the "
                     f"reducer should act on them, check that it receives them (docs/IDL_FINDINGS.md "
                     f"section 1); --strict-liveness stops a run here.")
            return
        self.log(f"liveness: all {n_red - len(untested)} tested reduction dimension(s) live")

    def _run(self) -> List[AnnulusResult]:
        from .version import describe
        self.log(describe())           # which code this is: a log then says if it matches the repository
        if not self._resumed:
            if liveness_mode(self.cfg.liveness_check) != "off":
                self._liveness_preflight()
            self.write_setup()
            self._emit("on_setup")
            start_ia, resume_index = 0, None
        else:
            self._emit("on_setup")          # callbacks set up their window / backend on a resume too
            start_ia, resume_index = self.ia, len(self.history) if self.history is not None else None
        ia = start_ia
        if self._resumed:
            for ja, res in enumerate(self.results):
                if resume_index is not None and ja >= start_ia:
                    continue            # this annulus is being re-run (resumed search / extend): its hooks follow
                if res is not None and self.hooks_pending(ja):
                    w = self._winner_from_disk(ja)
                    if w is not None:
                        self.log(f"  annulus {ja+1}: finishing interrupted hooks {self.hooks_pending(ja)}")
                        self._run_hooks(ja, w)
        from .reproduce import RecordsEnd
        try:
            while not self._done(ia) or (ia == start_ia and resume_index is not None):
                self.run_annulus(ia, resume_index if ia == start_ia else None)
                resume_index = None
                ia += 1
        except RecordsEnd as exc:                # a reproduction at the end of an interrupted run's records
            self.log(f"reproduce: {exc}, so the reproduction stops there")
            self._repro_report(complete=False)
            return [r for r in self.results if r is not None]
        self.finish()
        if self._repro is not None:
            self._repro_report(complete=True)
        return [r for r in self.results if r is not None]

    def finish(self) -> None:
        """Write the run's final products.

        The final-image grid comes first (:meth:`_final_grid`, ``RunConfig.final_grid``) and elects the
        winners the products take.  They are the sensitivity-weighted stitch with its seam patches, the
        injected, per-partition and S/N stitches, ``klip_stitched_params.txt``, the run's
        ``contrast_curve.txt``, ``final_results.json`` with the card's totals, each annulus' numbers and the
        run's time in all (``elapsed_s``, since 2026-12-14), the rows of ``bench_summary.txt``, and the final
        verification and candidate hooks.  Each step names itself in ``heartbeat.json`` (``final products:
        the final stitch`` and so on), which ``klip-tpe view`` reads.  The display's ``on_finish`` comes last.
        """
        self.hb.stall_after(None)                 # final products take as long as they take
        results = [r for r in self.results if r is not None]
        # the final-image grid elects the winners the products below take (on failure the
        # validation's winners stand, and the run says so)
        fcurve = None
        if results and self._final_grid_on():
            self.hb.stage("final grid")
            fcurve = self._guard("final grid", self._final_grid, results)
            # its records reach the checkpoint, from which a resume, rereduce and the re-score take the winners
            self.checkpoint(final_annulus=self._last_final)
            # and each annulus' winner.json, written when the annulus finished, so it does not say the stage
            # never ran (final_grid null) where it did
            for r in results:
                d = os.path.join(self.run_dir, f"annulus{int(r.annulus) + 1:02d}")
                if os.path.isdir(d):
                    self._guard(f"annulus {int(r.annulus) + 1} winner.json", _atomic_write, os.path.join(d, "winner.json"),
                                json.dumps(r.to_dict(), indent=1, default=_json_default))
        self.hb.stage("final products")
        out = {"annuli": [r.to_dict() for r in results], "seed": self.cfg.seed, "bench_tag": self.cfg.bench_tag}
        stitched = None
        if results and self.cfg.save_fits:
            self.hb.stage("final products: the final stitch")
            # RunConfig.stitch_injections "all": the winners reduced again with every annulus'
            # validation sources (on failure the stitch takes each annulus' own, and says so)
            imgs = self._guard("final injections", self._final_inj_images, results)
            stitched = self._guard("final stitch", self._final_stitch, results, images=imgs)
            if stitched is not None and stitched.get("weights") is not None:
                out["stitch_weights"] = [float(v) for v in stitched["weights"]]
                out["stitch_files"] = stitched.get("files", {})
            if stitched is not None and stitched.get("mosaic") is not None:
                # what the linear mosaic weighted each seam's band by, which a resume and the commands
                # that read the run take as measured (Runner._mosaic_store)
                out["stitch_mosaic"] = mosaic_record(stitched["mosaic"])
        if self.cfg.ann_extra and results:
            # the zones and the tiles the stitch took (rereduce checks its own against these)
            zs = [(float(r.inrad), float(r.outrad)) for r in results]
            out["zones"] = [list(z) for z in zs]
            out["tiles"] = [list(t) for t in self._tiles(zs)]
        if results:
            from .stitch import write_contrast_curve
            # each annulus' section over its tile (the zones themselves without overlaps)
            tl = self._tiles([(float(r.inrad), float(r.outrad)) for r in results])
            edges = [t[0] for t in tl] + [tl[-1][1]]
            self._guard("contrast_curve.txt", write_contrast_curve, os.path.join(self.run_dir, "contrast_curve.txt"),
                        [r.contrast_curve for r in results], edges, self.fwhm, self.pxscale,
                        legacy=self.cfg.legacy_stitch, contrasts=[r.contrast for r in results],
                        fm_curves=[r.fm_curve for r in results],
                        grid_curves=[getattr(r, "grid_curve", None) for r in results], final_curve=fcurve)
            self._durable_later(os.path.join(self.run_dir, "contrast_curve.txt"))
        # final_results.json says the run is finished (bench, klip-tpe runs): the products
        # above reach the disk first, and it is never left empty by a crash
        if stitched is not None:
            self._durable_later(*[p for p in (stitched.get("files") or {}).values() if isinstance(p, str)])
        self._sync_files()
        card = getattr(self.reducer, "card_summary", lambda: None)()
        if card:
            card = dict(card)
            card.pop("t", None)
            card["annuli"] = self._card_per_annulus(results)
            end = self._card_shares_now()
            if end is not None:                    # the automatic share, where it ended
                card["adapt_every"], card["shares_end"] = self._card_adaptive(), list(end)
            out["card"] = card
            self.log(f"  card: {card['jobs']} jobs, its workers busy {100 * card['busy_fraction']:.0f} % of the time "
                     f"since the pool started" + ("" if card["up"] else f" (left out: {card['why_down']})"))
        main = self._main_per_annulus(results)
        if main:
            out["main"] = main
        # the run's time in all, its resumes included (the finished run's panel)
        out["elapsed_s"] = round(time.time() - self.wall0 + self.wall_prev, 1)
        _atomic_write(os.path.join(self.run_dir, "final_results.json"), json.dumps(out, indent=1, default=_json_default))
        # append to the benchmark summary (run-tagged, one row per annulus)
        with open(os.path.join(self.run_dir, "bench_summary.txt"), "a") as f:
            for r in results:
                f.write(f"{self.cfg.search_mode:<8s} {r.annulus+1:3d} {self.cfg.nann:3d} "
                        f"{self.cfg.per_annulus(self.cfg.n_iter, r.annulus):5d} "
                        f"{self.cfg.per_annulus(self.cfg.n_init, r.annulus):4d} "
                        f"{r.search_best_score:9.3f} {r.winner_score:9.3f} {int(r.validated)} "
                        f"{self.cfg.bench_tag} {os.path.basename(os.path.abspath(self.run_dir))}\n")
            if card:
                # read for the next run's --gpu-share; '#' keeps it out of the rows
                said = ("lanes of their own (--gpu-place side)" if self._card_place() == "side" else
                        "share " + (f"auto, {_shares_text(card['shares_end'])} at the end" if card.get("shares_end")
                                    else _shares_text(card.get("shares") or [card["share"]])))
                f.write(f"# card: {said}, {card['workers']} workers, {card['jobs']} jobs, "
                        f"busy {100 * card['busy_fraction']:.0f} % of the time since the pool started"
                        + ("" if card["up"] else f", left out: {card['why_down']}") + "\n")
                for c in card["annuli"]:
                    each = c.get("cards_busy_fraction") or []
                    ln = c.get("lanes") or {}
                    f.write(f"# card annulus {int(c['annulus']):d}: {int(c['jobs'])} jobs of {int(c['marked'])} "
                            f"marked, busy {100 * float(c['busy_fraction']):.0f} % of the search's "
                            f"{float(c['search_s']):.0f} s" + (" since the resume" if c.get("since_resume") else "")
                            + (" (" + ", ".join(f"card {k} {100 * float(b):.0f} %" for k, b in enumerate(each)) + ")"
                               if len(each) > 1 else "")
                            + (f", trials on the lanes: CPU workers {int(ln.get('cpu', 0))}, "
                               + " and ".join(f"card {k} {int(v)}" for k, v in enumerate(ln.get("cards") or []))
                               + (f", {int(ln['dropped'])} dropped" if ln.get("dropped") else "") if ln else "")
                            + (f", share {_shares_text(c['shares_end'])} at its end" if c.get("shares_end") else "")
                            + "\n")
            for m in main:
                st = m.get("step_s") or {}
                f.write(f"# main annulus {int(m['annulus']):d}: busy {100 * float(m['busy_fraction']):.0f} % of the "
                        f"search's {float(m['search_s']):.0f} s"
                        + (" since the resume" if m.get("since_resume") else "")
                        + f", a trial waited {float(m['trial_wait_s']):.3f} s for it, "
                        f"{sum(float(v) for v in st.values()):.3f} s a trial ("
                        + ", ".join(f"{k} {float(v):.3f}" for k, v in st.items()) + ")\n")
        # final-layer hooks (guarded)
        if results and stitched is not None:
            if self.do_param_verify:
                self.hb.stage("final products: param_verify on the stitch")
                self._guard("param_verify stitch", self._pv_stitched)
            if self.cfg.verify:
                self.hb.stage("final products: the stitched verify")
                self._guard("final verify", self._final_verify, stitched)
            if self.cfg.candidates:
                self.hb.stage("final products: the candidate search")
                self._guard("final candidate search", self._candidates_hook, results[-1].annulus, True, stitched)
        self.log(f"run complete: {len(results)} annuli, {self.records_count} evaluations")
        self.hb.stage("final products: the display's last frames")
        self._emit("on_finish")

    def _final_grid_on(self) -> bool:
        """Tell whether the run elects its winners again on the final-image grid (``RunConfig.final_grid``).

        Returns
        -------
        on : bool
            True when the stage is on and the run neither searches the widths of its annuli nor scans k.
        """
        fc = getattr(self.cfg, "final_grid", None)
        return bool(fc is not None and fc.enabled and not self.cfg.opt_width and self.cfg.k_mode not in SCAN_MODES)

    def _final_grid(self, results: Sequence[AnnulusResult]) -> Optional[Dict[str, Any]]:
        """Run the final-image grid and take its winners for the final products.

        The stage starts from the validation's winners (:func:`klip_tpe.final_grid.run_final_grid`, in
        ``final_grid/``).  Each annulus' record goes to ``AnnulusResult.final_grid``, and each annulus
        whose winner changed gets the winner's images, clean and with the annulus' own sources, in
        ``final_grid/annulusNN_best_*.fits`` and in the images the final stitch takes.  The records and
        images are set only once all are made, so a failure leaves the validation's winners.  Each step
        of the stage goes to the callbacks' ``on_final_grid`` and to ``final_grid/progress.json``, from
        which the live display and ``klip-tpe view`` draw the stage as it runs (a user's note of
        2026-12-14).

        Parameters
        ----------
        results : sequence of AnnulusResult
            The annuli's results, every annulus done.

        Returns
        -------
        curve : dict or None
            The stage's curve (:meth:`klip_tpe.final_grid.FinalGrid.curve`), None without one.
        """
        from .final_grid import run_final_grid
        for r in results:
            if (r.final_grid or {}).get("changed"):
                self._ann_images.pop(r.annulus, None)      # the validation's winner's images again
            r.final_grid = None
        out_dir = os.path.join(self.run_dir, "final_grid")
        free_mark = self._card_free_mark() if self._card_free_on() else None
        rec = run_final_grid(self, out_dir, in_run=True, log=self.log,
                             stage=lambda s_: self.hb.stage(f"final grid: {s_}", write=False),
                             progress=lambda st: self._emit("on_final_grid", st))
        self._card_free_note("the final grid", free_mark)
        recs: Dict[int, Dict[str, Any]] = {}
        for r in results:
            a = rec["annuli"].get(str(r.annulus + 1))
            if a is None:
                continue
            w = a["winner"]
            recs[r.annulus] = {"changed": bool(a["changed"]), "run": w["run"], "kind": w["kind"],
                               "eval_index": w["eval_index"], "search_score": w.get("search_score"),
                               "validated_score": w.get("validated_score"),
                               "config": dict(w["config"]) if a["changed"] else None,
                               "change": a.get("last_change"), "held_out": a.get("held_out")}
        imgs = {}
        for r in results:
            if recs.get(r.annulus, {}).get("changed"):
                imgs[r.annulus] = self._final_grid_images(r, recs[r.annulus], out_dir)
        for r in results:
            r.final_grid = recs.get(r.annulus)
        self._ann_images.update(imgs)
        return rec.get("curve")

    def _final_grid_images(self, r: AnnulusResult, rec: Dict[str, Any], out_dir: str) -> Dict[str, Any]:
        """Reduce an annulus' final-image grid winner clean and with the annulus' own sources.

        With ``save_fits`` the images and their per-partition stacks go to ``out_dir`` as
        ``annulusNN_best_clean.fits``, ``annulusNN_best_inj.fits`` and their ``_partitions`` twins, which
        :meth:`_annulus_images` reads back.

        Parameters
        ----------
        r : AnnulusResult
            The annulus' result.
        rec : dict
            The annulus' record of the stage, with the winner's ``config``.
        out_dir : str
            Directory of the stage.

        Returns
        -------
        images : dict
            The annulus' images as :meth:`_annulus_images` returns them.

        Raises
        ------
        ValueError
            If a reduction returns no image.
        """
        ia = r.annulus
        cfg = self._config_from_dict(rec["config"])
        srcs = [Source(*(float(v) for v in s)) for s in r.winner_sources]
        zone = self._zone(ia, cfg)
        calls = [lambda: self._reduce(cfg, None, tag=f"a{ia + 1}_fg_clean", zone=zone, fm_sources=[])]
        if srcs:
            calls.append(lambda: self._reduce(cfg, srcs, tag=f"a{ia + 1}_fg_inj", zone=zone, fm_sources=[]))
        evs = []
        with contextlib.closing(self._run_ordered(calls, self._reduction_window(len(cfg.selected)))) as stream:
            for _, res in stream:
                if isinstance(res, BaseException):
                    raise res
                if res.image is None:
                    raise ValueError(f"annulus {ia + 1}: the final grid winner's reduction returned no image")
                evs.append(res)
        ev_c, ev_i = evs[0], (evs[1] if len(evs) > 1 else None)
        if self.cfg.save_fits:
            os.makedirs(out_dir, exist_ok=True)
            sc = rec.get("validated_score")
            score = float("nan") if sc is None else float(sc)
            more = {"FGRID": 1, "FGFROM": f"{rec['run']} {rec['kind']} eval "
                                          f"{'-' if rec['eval_index'] is None else int(rec['eval_index']) + 1}"[:68]}
            pre = os.path.join(out_dir, f"annulus{ia + 1:02d}_")
            noise = self._noise_of(ev_c)
            if noise is not None:
                hn = dict(self._fits_header(ia, cfg, score, True, "final grid", (), zone=zone), **more)
                hn["IMGTYPE"] = "expected noise of best_clean.fits (residual frames)"
                _write_fits(pre + "best_noise.fits", noise, hn)
            for key, ev, src in (("clean", ev_c, ()), ("inj", ev_i, srcs)):
                if ev is None:
                    continue
                h = dict(self._fits_header(ia, cfg, score, True, "final grid", src, zone=zone), **more)
                _write_fits(pre + f"best_{key}.fits", ev.image, h)
                if getattr(ev, "stack", None) is not None:
                    h2 = dict(h)
                    for j, pid in enumerate(ev.partitions or []):
                        h2[f"NIGHT{j+1}"] = str(pid)
                    _write_fits(pre + f"best_{key}_partitions.fits", ev.stack, h2)
            self._durable_later(*[pre + f"best_{k}{t}.fits" for k in ("clean", "inj") for t in ("", "_partitions")
                                  if os.path.exists(pre + f"best_{k}{t}.fits")]
                                + ([pre + "best_noise.fits"] if os.path.exists(pre + "best_noise.fits") else []))
        self.log(f"  final grid: annulus {ia + 1}'s winner reduced clean"
                 + (" and with its own sources" if srcs else "") + " for the final stitch")
        return {"clean": ev_c.image, "inj": None if ev_i is None else ev_i.image, "zone": zone,
                "noise": self._noise_of(ev_c),
                "clean_stack": getattr(ev_c, "stack", None), "inj_stack": None if ev_i is None else ev_i.stack,
                "parts": [str(p) for p in (ev_c.partitions or cfg.selected)],
                "sources": [s.as_tuple() for s in srcs], "contrast": r.contrast,
                "weights": getattr(ev_c, "weights", None)}

    def _final_inj_images(self, results: Sequence[AnnulusResult]) -> Optional[Dict[int, Dict[str, Any]]]:
        """Reduce each annulus' final configuration again with every annulus' validation sources, for the final stitch.

        Under ``RunConfig.stitch_injections`` "all" each annulus' injected image and per-partition images
        take the place of the validated ones.  The annuli's ``best_inj.fits`` are left as they are.

        Parameters
        ----------
        results : sequence of AnnulusResult
            The annuli's results.

        Returns
        -------
        images : dict of int to dict or None
            Each annulus' images (:meth:`_annulus_images`) with ``inj``, ``inj_stack`` and ``inj_sources``
            replaced, by 0-based annulus.  None under "own", and when each annulus' own injected image
            already holds every source (a single annulus).

        Raises
        ------
        ValueError
            If a reduction returns no image.
        """
        if str(getattr(self.cfg, "stitch_injections", "own")).lower() != "all":
            return None
        items = [(r, self._annulus_images(r.annulus)) for r in results]
        items = [(r, d) for r, d in items if d is not None and d.get("clean") is not None]
        allsrc = [tuple(float(v) for v in s) for _, d in items for s in (d.get("sources") or [])]
        if not allsrc or all(_same_sources(d.get("sources") or [], allsrc) for _, d in items):
            return None
        srcs = [Source(*s) for s in allsrc]
        self._log_close_pairs([d.get("sources") or [] for _, d in items], self.log)
        out: Dict[int, Dict[str, Any]] = {}
        t0 = time.time()
        ia_keep = self.ia
        try:
            for r, d in items:
                t1 = time.time()
                self.ia = r.annulus
                cfg = self._config_from_dict(r.final_config)
                # no KLIP-FM pass: the stitch takes the image alone
                ev = self._reduce(cfg, srcs, tag=f"a{r.annulus + 1}_final_inj", fm_sources=[])
                if ev.image is None:
                    raise ValueError(f"annulus {r.annulus + 1}: the winner's reduction returned no image")
                out[r.annulus] = dict(d, inj=ev.image, inj_stack=_in_order(ev.stack, ev.partitions, d.get("parts")),
                                      inj_sources=list(allsrc))
                self.log(f"  annulus {r.annulus + 1}: the winner reduced with all {len(srcs)} validation sources "
                         f"for the final stitch ({time.time() - t1:.1f} s)")
        finally:
            self.ia = ia_keep
        self.log(f"  final stitch: {len(out)} winner(s) reduced with every annulus' validation sources "
                 f"({time.time() - t0:.1f} s)")
        return out

    def _log_close_pairs(self, groups: Sequence[Sequence[Sequence[float]]], log: Callable[[str], None],
                         within_fwhm: float = 2.0) -> List[Tuple[Tuple[float, float], Tuple[float, float], float]]:
        """Pairs of sources from different annuli (``groups``, each annulus' ``(rho, PA, ...)``)
        within ``within_fwhm`` FWHM of each other, logged: in an image that holds both, each
        adds to the other's S/N.  Returns ``((rho, PA), (rho, PA), separation in FWHM)``."""
        conv = getattr(self.reducer, "angle_convention", "pa")
        pts = []
        for g, srcs in enumerate(groups):
            for s in srcs:
                x, y = source_xy([float(s[0])], [float(s[1])], self.pxscale, 0.0, 0.0, conv)
                pts.append((g, float(s[0]), float(s[1]), float(x[0]), float(y[0])))
        out = []
        for i, a in enumerate(pts):
            for b in pts[i + 1:]:
                d = float(np.hypot(a[3] - b[3], a[4] - b[4])) / float(self.fwhm)
                if a[0] != b[0] and d < within_fwhm:
                    out.append(((a[1], a[2]), (b[1], b[2]), d))
        if out:
            log(f"  {len(out)} pair(s) of validation sources from different annuli lie within {within_fwhm:g} FWHM "
                f"of each other, and each adds to the other's S/N where an image holds both: "
                + ", ".join(f"{p[0]:.3f}\"/{p[1]:.1f} and {q[0]:.3f}\"/{q[1]:.1f} ({dd:.2f} FWHM)"
                            for p, q, dd in out[:8]) + (" ..." if len(out) > 8 else ""))
        return out

    def _final_stitch(self, results: Sequence[AnnulusResult], weights: Optional[Sequence[float]] = None,
                      extra_header: Optional[Dict[str, Any]] = None,
                      images: Optional[Dict[int, Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
        """Build the final stitch of the annuli's final images and write its products.

        ``images`` replaces :meth:`_annulus_images` for the annuli it holds (:meth:`_final_inj_images`), and
        each annulus' ``inj_sources`` says which sources its injected image holds, its own when not given.
        Besides the stitches and their S/N maps it writes the tile-wise S/N maps: on each tile, the S/N map
        of the stitch with that tile's annulus image put in (:func:`~klip_tpe.stitch.put_tile_in`), put
        together by tiles (:func:`~klip_tpe.stitch.stitch_by_tiles`).

        Parameters
        ----------
        results : sequence of AnnulusResult
            The annuli's results.
        weights : sequence of float or None, default None
            The stitch weights in place of the sensitivity weights, as :meth:`rereduce` keeps the run's.
        extra_header : dict or None, default None
            Cards that go into every FITS header.
        images : dict of int to dict or None, default None
            Annuli's images in place of :meth:`_annulus_images`'s, by 0-based annulus.

        Returns
        -------
        stitched : dict or None
            The stitches (``clean``, ``snr``, ``inj``, the per-partition cubes and the tile-wise maps),
            ``weights``, ``zones``, ``tiles``, ``annuli`` (each as the stitch took it) and ``files``.  None
            without any annulus' clean image.
        """
        from .stitch import (_kept_mean, put_tile_in, seam_pixels, stitch_by_tiles, stitch_noise, stitch_stacks,
                             stitch_tiles, tile_index, tile_of, write_params_table)
        images = images or {}
        items = [(r, images.get(r.annulus) or self._annulus_images(r.annulus)) for r in results]
        items = [(r, d) for r, d in items if d is not None and d.get("clean") is not None]
        if not items:
            return None
        cleans = [d["clean"] for _, d in items]
        zones = [tuple(d["zone"]) for _, d in items]
        # the tiles: each radius from the annulus with the nearest center where annuli overlap,
        # the zones themselves where they do not (RunConfig.ann_extra)
        tiles = self._tiles(zones)
        edges = [t[0] for t in tiles] + [tiles[-1][1]]
        w = self._stitch_weights(cleans, zones) if weights is None else np.asarray(weights, float)
        pads = self._tile_pads(tiles, annuli=zones)
        itiles = self._image_tiles(tiles)       # the innermost and outermost annuli' whole zones
        # one weight per annulus, or under RunConfig.stitch_blend "mosaic" a map each, every seam's band
        # weighted by the two annuli' measured responses over their noise variance
        wst, mosaic = [float(v) for v in w], None
        if self._mosaic_on() and len(items) > 1:
            from .stitch import seam_weight_maps
            mosaic = self._mosaic_seams([self._mosaic_member(r, d) for r, d in items], tiles, pads)
            wst = seam_weight_maps(np.asarray(cleans[0]).shape, len(cleans), mosaic)
        st = stitch_tiles(cleans, itiles, wst, pads=pads)
        # the stitch's expected noise, stitched as the images are (RunConfig.snr_noise), for its S/N maps
        nst = stitch_noise([d.get("noise") for _, d in items], cleans, itiles, wst, pads=pads) \
            if bool(getattr(self.cfg, "snr_noise", False)) else None
        # seam patching: pixels inside the searched span left NaN -> a re-run of that annulus'
        # winner, its zone padded by 3 px on each edge shared with another annulus
        seam = seam_pixels(st, edges[0], edges[-1])
        npatch = 0
        t_seam = time.time()
        if seam.any():
            rr = np.hypot(*np.meshgrid(np.arange(st.shape[1]) - star_center(st.shape)[0],
                                       np.arange(st.shape[0]) - star_center(st.shape)[1]))
            ia_keep = self.ia
            for j, (r, d) in enumerate(items):
                lo, hi = edges[j], edges[j + 1]
                m = seam & (rr >= lo) & ((rr <= hi) if j == len(items) - 1 else (rr < hi))
                if not m.any():
                    continue
                try:
                    self.ia = r.annulus
                    cfg = self._config_from_dict(r.final_config)
                    pin, pout = self._pad_edges(*zones[j])
                    zone = (max(zones[j][0] - (3.0 if pin else 0.0), 0.0),
                            min(zones[j][1] + (3.0 if pout else 0.0), self.cfg.r_cap))
                    ev_p = self._reduce(cfg, None, tag=f"a{r.annulus+1}_seam", zone=zone)
                    img_p = ev_p.image
                    if img_p is not None and img_p.shape == st.shape:
                        st[m] = img_p[m]
                        npatch += int(m.sum())
                        if nst is not None:
                            n_p = self._noise_of(ev_p)
                            nst[m] = np.nan if n_p is None else n_p[m]
                except Exception as exc:
                    self.log(f"  seam patch of annulus {r.annulus+1} failed: {exc!r}")
            self.ia = ia_keep
            # The cost is one full re-reduction per annulus that has ANY seam pixel, so it
            # is set by the number of annuli, not by the number of pixels being filled --
            # a one-pixel seam costs as much as a five-hundred-pixel one.  Cheap on a
            # single annulus (0.1 s measured); worth seeing on a run with eight of them,
            # where the same line would hide eight reductions.
            self.log(f"  seam patching: {int(seam.sum())} pixel(s), {npatch} filled "
                     f"({time.time() - t_seam:.1f} s; one re-reduction per annulus with a seam)")
        st_f = self._maybe_flatten(st)
        hist = ["per-annulus best (edges px | k bin nang filt angsep anglemax | SNR | partitions):"]
        for r, d in items:
            p = r.final_config.get("params", {})
            ptxt = " ".join(f"{ab}{p[k]}" for k, ab in (("k_klip", "k"), ("bin", "b"), ("n_ang", "na"), ("filter", "f"),
                                                       ("angsep", "as"), ("anglemax", "am")) if p.get(k) is not None)
            # the KLIP's mean setting where it is not "none" (a user's note of 2026-12-16)
            mtxt = _kept_mean({"params": p, "per_partition": r.final_config.get("per_partition", {}),
                               "partitions": r.final_partitions})
            ptxt += "" if mtxt == "none" else f" mean {mtxt}"
            t = tiles[[rr.annulus for rr, _ in items].index(r.annulus)]
            ttxt = "" if tuple(t) == (float(r.inrad), float(r.outrad)) else f" tile [{t[0]:5.2f}-{t[1]:5.2f}]"
            hist.append(f"  a{r.annulus+1} [{r.inrad:5.1f}-{r.outrad:5.1f}]{ttxt} {ptxt} "
                        f"SNR{_final_score(r):6.2f} c{r.contrast:.2E} n={','.join(r.final_partitions) or 'all'}"
                        + (" (final grid)" if (r.final_grid or {}).get("changed") else ""))
        overlap = any(tuple(t) != tuple(z) for t, z in zip(tiles, zones))
        hdr = {"NANN": len(items), "PHASE": "final", "IMGTYPE": f"radially-optimized stitch{self._flat_tag}",
               "LEGACY": int(self.cfg.legacy_stitch), "NSEAM": int(seam.sum()), "NPATCH": npatch,
               "STBLEND": str(getattr(self.cfg, "stitch_blend", "weighted")),
               **({"MOSAIC": len(mosaic)} if mosaic is not None else {}),
               "EDGES": ",".join(f"{e:.1f}" for e in edges), "WEIGHTS": ",".join(f"{v:.3f}" for v in w),
               "METRIC": getattr(self.objective.metric, "name", "metric"), "KMODE": self.cfg.k_mode,
               "NITER": str(self.cfg.n_iter), "NINIT": str(self.cfg.n_init), "NVALID": self.cfg.validation.n_valid,
               "NTOP": self.cfg.validation.n_top, "GAMMA": self.cfg.gamma, "NCAND": self.cfg.ncand,
               "SEED": self.cfg.seed, "RUNDIR": os.path.basename(os.path.abspath(self.run_dir)),
               "OPTWIDTH": int(self.cfg.opt_width),
               # where annuli overlap: whether their tiles' shared edges were padded
               **({"OVLPADS": int(bool(getattr(self.cfg, "stitch_overlap_pads", True)))} if overlap else {})}
        hdr.update(self._north_header())
        hdr.update(extra_header or {})
        files = {"clean": os.path.join(self.run_dir, "klip_stitched.fits")}
        _write_fits(files["clean"], st_f, hdr, hist)
        if nst is not None:
            files["noise"] = os.path.join(self.run_dir, "klip_stitched_noise.fits")
            _write_fits(files["noise"], nst.astype(np.float32),
                        dict(hdr, IMGTYPE="expected noise of the stitch (residual frames), its S/N maps' noise map",
                             SNRMINCV=float(getattr(self.cfg, "snr_min_coverage", 0.05))), hist)
        snr, hs, sinfo = self._snr_product(st_f, dict(hdr, IMGTYPE="final stitched S/N map (per-pixel Mawet)"),
                                           noise=nst)
        files["snr"] = os.path.join(self.run_dir, "klip_stitched_snr.fits")
        _write_fits(files["snr"], snr, hs, hist)
        from .products import snr_widened_note
        if snr_widened_note(sinfo, self.pxscale):
            self.log(f"  stitched S/N map: {snr_widened_note(sinfo, self.pxscale)}")
        out: Dict[str, Any] = {"clean": st_f, "snr": snr, "weights": w, "zones": zones, "tiles": tiles, "files": files,
                               "mosaic": mosaic, "noise": nst}
        # validated-winner injected stitch
        allsrc = []
        for _, d in items:
            allsrc.extend(d.get("sources") or [])
        # the sources each annulus' injected image holds: its own, unless reduced again with all
        held = [[tuple(float(v) for v in s) for s in (d.get("inj_sources", d.get("sources")) or [])]
                for _, d in items]
        inj_all = all(_same_sources(h, allsrc) for h, (_, d) in zip(held, items) if d.get("inj") is not None)
        hi = None
        if any(d.get("inj") is not None for _, d in items):
            sti = self._maybe_flatten(stitch_tiles([d["inj"] if d.get("inj") is not None else d["clean"]
                                                    for _, d in items], itiles, wst, pads=pads))
            hi = dict(hdr, IMGTYPE=f"validated-winner injected stitch{self._flat_tag}", INJNSRC=len(allsrc),
                      INJALL=int(inj_all))
            for j, s in enumerate(allsrc):
                hi[f"INJRHO{j+1}"], hi[f"INJPA{j+1}"] = float(s[0]), float(s[1])
                if len(s) > 2:
                    hi[f"INJCON{j+1}"] = float(s[2])
            files["inj"] = os.path.join(self.run_dir, "klip_stitched_inj.fits")
            _write_fits(files["inj"], sti, hi, hist)
            files["snr_inj"] = os.path.join(self.run_dir, "klip_stitched_snr_inj.fits")
            si, hs, _ = self._snr_product(sti, dict(hi, IMGTYPE="validated injected stitched S/N map (per-pixel Mawet)"),
                                          exclude_xy=self._inj_xy(allsrc, sti.shape), noise=nst)
            _write_fits(files["snr_inj"], si, hs, hist)
            out["inj"] = sti
        # per-partition stacks on the union of partition ids
        for key, fname, label in (("clean_stack", "klip_stitched_nights.fits.gz", "nights"),
                                  ("inj_stack", "klip_stitched_nights_inj.fits.gz", "nights_inj")):
            stacks = [d.get(key) for _, d in items]
            if not any(s is not None for s in stacks):
                continue
            cube, ids = stitch_stacks(stacks, [d.get("parts") for _, d in items], itiles, wst, pads=pads)
            if cube is None:
                continue
            hc = dict(hdr, IMGTYPE=f"stitched per-partition cube ({'injected' if 'inj' in key else 'clean'})",
                      NNIGHT=len(ids), INJECTED=int("inj" in key))
            for j, p in enumerate(ids):
                hc[f"NIGHT{j+1}"] = p
            if "inj" in key:
                hc["INJNSRC"] = len(allsrc)
                for j, s in enumerate(allsrc):
                    hc[f"INJRHO{j+1}"], hc[f"INJPA{j+1}"] = float(s[0]), float(s[1])
            files[label] = os.path.join(self.run_dir, fname)
            _write_fits(files[label], cube, hc)
            out[label] = cube
            out["night_ids"] = ids
        # the annuli as the stitch took them, for the per-tile measure of the final verify
        annuli = []
        for (r, d), t, z, h in zip(items, tiles, zones, held):
            annuli.append({"annulus": int(r.annulus), "tile": (float(t[0]), float(t[1])),
                           "zone": (float(z[0]), float(z[1])), "clean": self._maybe_flatten(d["clean"]),
                           "noise": d.get("noise"),
                           "inj": None if d.get("inj") is None else self._maybe_flatten(d["inj"]),
                           "clean_stack": d.get("clean_stack"), "inj_stack": d.get("inj_stack"),
                           "parts": d.get("parts"), "inj_sources": h})
        out["annuli"] = annuli
        # the tile-wise S/N maps: on each tile, the S/N map of the stitch with that tile's annulus
        # image put in, put together by tiles with no blending (NEAR2 s7 note, 2026-11-02).  The
        # stitch around the tile gives the matched filter and the noise rings the neighbors'
        # residuals, where the annulus' image alone gave them zeros (NEAR2 note, 2026-11-04).
        from .products import snr_widened_header
        tidx = tile_index(st_f.shape, itiles)
        for key, fname, label, what in (("clean", "klip_stitched_snr_tiles.fits", "snr_tiles", "clean"),
                                        ("inj", "klip_stitched_snr_tiles_inj.fits", "snr_tiles_inj", "injected")):
            if not any(a[key] is not None for a in annuli) or (key == "inj" and hi is None):
                continue
            base = st_f if key == "clean" else out.get("inj")
            maps, winfo = [], {"widened": {}}
            for k, a in enumerate(annuli):
                if a[key] is None:
                    maps.append(None)
                    continue
                inf: Dict[str, Any] = {}
                img_k = put_tile_in(base, a[key], tidx == k)
                ex = self._inj_xy(list(allsrc) + list(a["inj_sources"] or []), img_k.shape) if key == "inj" else []
                # the noise map with the tile's annulus' own put in where its image is
                n_k = None if nst is None or a.get("noise") is None else \
                    np.where((tidx == k) & np.isfinite(a[key]), a["noise"], nst)
                maps.append(self._snr_map(img_k, info=inf, exclude_xy=ex, noise=n_k))
                winfo["widened"].update({rad: hw for rad, hw in (inf.get("widened") or {}).items()
                                         if tile_of(rad, itiles) == k})
            ht = dict(hi if key == "inj" else hdr, IMGTYPE=f"tile-wise S/N map ({what}), each tile put into the stitch",
                      **snr_widened_header(winfo))
            files[label] = os.path.join(self.run_dir, fname)
            out[label] = stitch_by_tiles(maps, itiles)
            _write_fits(files[label], out[label], ht, hist)
        # parameters table
        rows = []
        for (r, d), t in zip(items, tiles):
            rows.append({"ann": r.annulus + 1, "inner_px": r.inrad, "outer_px": r.outrad,
                         "params": r.final_config.get("params", {}), "best_SNR": _final_score(r),
                         "partitions": r.final_partitions, "per_partition": r.final_config.get("per_partition", {}),
                         "validated": r.validated, "contrast": r.contrast,
                         **({"tile_in_px": float(t[0]), "tile_out_px": float(t[1])} if overlap else {})})
        files["params"] = os.path.join(self.run_dir, "klip_stitched_params.txt")
        write_params_table(files["params"], rows)
        self._emit("on_stitch", "final", files)
        return out

    def _north_header(self) -> Dict[str, Any]:
        """The stitched headers' true north, from the reducer's ``provenance["north"]`` (NEAR):
        ``TRUENORT`` "per frame (ICRS)" when a night's frames carry their own north, else the
        one angle, and ``TN_<night>`` with each night's values.  Nothing for a reducer that
        records no north."""
        prov = getattr(self.reducer, "provenance", None)
        recs = prov.get("north") if isinstance(prov, dict) else None
        if not isinstance(recs, dict) or not recs:
            return {}
        recs = {k: (r if isinstance(r, dict) else {}) for k, r in recs.items()}
        h: Dict[str, Any] = {}
        if any(r.get("source") in ("file", "per frame") for r in recs.values()):
            h["TRUENORT"] = "per frame (ICRS)"
        else:
            vals = {float(r["deg"]) for r in recs.values() if r.get("deg") is not None}
            if len(vals) == 1:
                h["TRUENORT"] = vals.pop()
        for pid, r in recs.items():
            if r.get("min") is not None:
                txt = (f"{r['min']:.3f} deg, every frame" if r["min"] == r["max"] else
                       f"{r['median']:.3f} ({r['min']:.3f}-{r['max']:.3f}) deg")
                h[f"TN_{pid}"] = f"{txt}, {r.get('file') or 'per frame'}"
            elif r.get("deg") is not None:
                h[f"TN_{pid}"] = f"{float(r['deg']):g} deg, every frame"
        return h

    def _final_verify(self, stitched: Dict[str, Any], header: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """``near2_verify`` with the known sources as candidates and all validated injections
        as the calibration block.  Path A measures the final stitch itself (``klip_stitched.fits``
        and ``klip_stitched_inj.fits``), Path B the stitched per-partition cubes.  ``header``
        adds lines to the report's header.

        The per-tile measure follows (:meth:`_tile_verify`, ``tile_verify_report.txt``): each
        candidate and source on the stitch with the tile of the annulus that holds it put in.
        The stitched report closes with the two S/N side by side."""
        from .verify import tile_comparison_lines, verify_candidates, write_verify_table
        stack = stitched.get("nights")
        if stack is None:
            stack = stitched["clean"][None]
        istack = stitched.get("nights_inj")
        if istack is None and stitched.get("inj") is not None:
            istack = stitched["inj"][None]
        allsrc = []
        for r in self.results:
            if r is not None:
                allsrc.extend(r.winner_sources)
        known = [tuple(k) for k in getattr(self.sampler, "known", ()) or ()]
        rng = np.random.default_rng((int(self.cfg.seed or 0) + 31337) % (2 ** 32))
        injected = None if (istack is None or not allsrc) else (istack, allsrc)
        # Path A on the image the run made, not on the mean of the per-partition stitches: at an
        # edge between annuli those differ where the annuli keep different partitions (NEAR2,
        # 2026-10-20)
        clean_img, inj_img = stitched.get("clean"), stitched.get("inj")
        if injected is not None and inj_img is None:
            clean_img = None
        rows, maps = verify_candidates(stack, stitched.get("night_ids"), known, self.fwhm, self.pxscale, known=known,
                                       injected=injected, n_boot=int(self.cfg.verify_n_boot), rng=rng,
                                       angle_convention=self.reducer.angle_convention,
                                       excl_fwhm=self._excl_fwhm(), return_maps=True,
                                       combined=clean_img, combined_inj=None if injected is None else inj_img,
                                       path_a=None if clean_img is None else
                                       "the stitched image (klip_stitched.fits, injected klip_stitched_inj.fits)",
                                       sidelobes=self._verify_rule(), rules=self._ring_rules())
        hdr = dict({"run": os.path.abspath(self.run_dir)}, **(header or {}))
        tile = self._guard("per-tile verify", self._tile_verify, stitched, known, allsrc, hdr)
        path = os.path.join(self.run_dir, "stitched_verify_report.txt")
        write_verify_table(path, rows, maps.get("limits"), header=hdr,
                           extra_lines=tile_comparison_lines(rows, tile["rows"]) if tile else ())
        out = {"rows": rows, "limits": maps.get("limits"), "report": path}
        if tile:
            out["tiles"] = tile
        self._emit("on_verify", -1, "verify", out)
        return out

    def _tile_verify(self, stitched: Dict[str, Any], known: Sequence[Tuple[float, float]],
                     sources: Sequence[Sequence[float]], header: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """The per-tile measure (:func:`~klip_tpe.verify.verify_tiles`, NEAR2 s7 note,
        2026-11-02): each candidate and each source on the stitch with the tile of the annulus
        that holds it put in, the annulus as the stitch took it (``stitched["annuli"]``).  Since
        2026-11-04 the stitch is around the tile, where the annulus' image alone, NaN outside its
        zone, gave the matched filter and the noise ring zeros (NEAR2 note, 2026-11-04).  Writes
        ``tile_verify_report.txt``.  None when there is nothing to measure."""
        from .verify import verify_tiles, write_verify_table
        annuli = stitched.get("annuli")
        if not annuli or not (len(known) or len(sources)):
            return None
        rng = np.random.default_rng((int(self.cfg.seed or 0) + 31337 + 104729) % (2 ** 32))
        allsrc = [tuple(float(v) for v in s) for s in sources]
        st = {"clean": stitched.get("clean"), "inj": stitched.get("inj"), "nights": stitched.get("nights"),
              "nights_inj": stitched.get("nights_inj"), "night_ids": stitched.get("night_ids"),
              "inj_sources": allsrc if stitched.get("inj") is not None else []}
        rows, maps = verify_tiles(annuli, known, allsrc, self.fwhm,
                                  self.pxscale, known=known, n_boot=int(self.cfg.verify_n_boot), rng=rng,
                                  excl_fwhm=self._excl_fwhm(), angle_convention=self.reducer.angle_convention,
                                  sidelobes=self._verify_rule(), rules=self._ring_rules(), stitch=st)
        if not rows:
            return None
        path = os.path.join(self.run_dir, "tile_verify_report.txt")
        write_verify_table(path, rows, maps.get("limits"), header=header)
        absent = sum(1 for r in rows if r.get("absent"))
        if absent:
            self.log(f"  per-tile verify: {absent} source(s) lie in a tile whose annulus did not inject them "
                     f"(RunConfig.stitch_injections = {getattr(self.cfg, 'stitch_injections', 'own')!r}), "
                     f"listed without an S/N")
        return {"rows": rows, "limits": maps.get("limits"), "report": path}

    def rereduce(self, out_dir: str, *, verify_sources: Optional[Sequence[Any]] = None, verify: bool = True,
                 log: Optional[Callable[[str], None]] = None, stitch_injections: Optional[str] = None,
                 overlap_pads: Optional[bool] = None, winners: Optional[Dict[int, Any]] = None,
                 inputs: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Reduce a finished run's winners again on this runner's reducer, and write the final products to a directory.

        The point is other frames, a line subtracted or planets added (the reducer's ``data_edits``),
        without a new search.  Build the runner with :meth:`resume` and ``same_frames=False``.  Each
        annulus' final configuration (``AnnulusResult.final_config``, the final-image grid's winner where it
        changed the validation's) is reduced clean and with the injections of the verify's calibration
        block, the winners' validation sources or ``verify_sources``, all of them in every annulus'
        injected reduction.  Without a list, a run with ``RunConfig.stitch_injections`` "own" (saved
        before 2026-11-03) puts each annulus' own sources in its reduction alone, as it did.  The tiles
        are stitched with the run's weights (``final_results.json``, else worked out from its winner images
        as the run did), its pads and its seam patching, so on the run's own frames the products are the
        run's.  The run directory is only read.

        Parameters
        ----------
        out_dir : str
            Directory of the products, beside the run.
        verify_sources : sequence or None, default None
            Sources of the verify's calibration block, ``(rho_arcsec, pa_deg, contrast)`` or
            :class:`~klip_tpe.metrics.Source`, each listed under the annulus whose tile holds it.  None
            takes the winners' validation sources.
        verify : bool, default True
            Whether to run the final verify.
        log : callable or None, default None
            Function that takes each line of the log.  None takes the runner's.
        stitch_injections : {"all", "own"} or None, default None
            Which sources each annulus' injected reduction holds, in place of the run's.
        overlap_pads : bool or None, default None
            Whether overlapping annuli take pads between them, in place of
            ``RunConfig.stitch_overlap_pads``.
        winners : dict of int to Entrant or None, default None
            A composite, a candidate (from :func:`~klip_tpe.refine.resolve_picks`) per 0-based annulus whose
            configuration is reduced in place of the annulus' final configuration.  The run's verify
            injections, weights, tiles and pads stay, so the composite's verify pairs with the run's.
        inputs : sequence of dict or None, default None
            The data files the reducer was built from, each ``option``, ``path``, ``sha1``, ``given`` and
            ``run_record`` (:func:`klip_tpe.cli._data_inputs`).  Those typed that the run's record does not
            name, or all those typed without a record, name the frames in the log, the verify report's
            header and the record, which said "the default frames" of other files (a user's note of
            2026-12-14).

        Returns
        -------
        record : dict
            What ``rereduce.json`` holds: the frames, weights, injections, pads, composite, each annulus'
            reductions, the files and reports written and the time taken.

        Raises
        ------
        ValueError
            If an annulus of ``winners`` is not the run's, ``stitch_injections`` is neither "all" nor
            "own", ``verify_sources`` comes with "own", the run has not finished or kept no FITS
            products, ``out_dir`` lies inside the run, the run's tiles are not those its zones give now, or
            a source lies outside the annuli.

        Notes
        -----
        It writes ``klip_stitched.fits``, ``klip_stitched_snr.fits``, the injected and per-partition
        stitches, the tile-wise S/N maps, ``klip_stitched_params.txt``, ``stitched_verify_report.txt`` and
        ``tile_verify_report.txt`` (unless ``verify`` is False) and ``rereduce.json``.  Since 2026-11-16 an
        annulus without a composite candidate reduces its final configuration, the validation's winner
        before.
        """
        log = log or self.log
        t0 = time.time()
        winners = dict(winners or {})
        bad = sorted(a + 1 for a in winners if a not in {r.annulus for r in (self.results or []) if r is not None})
        if bad:
            raise ValueError(f"composite: annuli {bad} are not among the run's")
        mode = str(stitch_injections or getattr(self.cfg, "stitch_injections", "own")).lower()
        if mode not in ("all", "own"):
            raise ValueError(f"stitch_injections {stitch_injections!r}: all or own")
        if verify_sources is not None and str(stitch_injections or "").lower() == "own":
            raise ValueError("a list of verify sources goes into every annulus' injected reduction: "
                             "stitch_injections 'own' does not go with it")
        pads_run = bool(getattr(self.cfg, "stitch_overlap_pads", True))
        pads_now = pads_run if overlap_pads is None else bool(overlap_pads)
        results = [r for r in (self.results or []) if r is not None]
        src_run = os.path.abspath(self.run_dir)
        if not results or len(results) < self.cfg.nann:
            raise ValueError(f"{os.path.basename(src_run)} has not finished: {len(results)} of {self.cfg.nann} "
                             f"annuli have a winner")
        out_dir = os.path.abspath(out_dir)
        if out_dir == src_run or out_dir.startswith(src_run + os.sep):
            raise ValueError(f"{out_dir} is inside the run: rereduce writes beside it")
        # the run's own winner images, for the zones and the stitch weights
        items = [(r, self._annulus_images(r.annulus)) for r in results]
        if any(d is None or d.get("clean") is None for _, d in items):
            raise ValueError("an annulus' winner images are missing (the run kept no FITS products?)")
        zones = [tuple(float(v) for v in d["zone"]) for _, d in items]
        weights, w_from = None, ""
        rec_tiles = None
        try:
            with open(os.path.join(src_run, "final_results.json")) as f:
                fr = json.load(f)
            wl = fr.get("stitch_weights")
            rec_tiles = fr.get("tiles")
            if wl is not None and len(wl) == len(items):
                weights, w_from = [float(v) for v in wl], "final_results.json"
            # the seams' responses the run measured (RunConfig.stitch_blend "mosaic"), taken as they are for
            # the configurations the run reduced, as its weights are
            self._mosaic_absorb(fr.get("stitch_mosaic"))
        except (OSError, ValueError):
            pass
        tiles = self._tiles(zones)
        if rec_tiles is not None and (len(rec_tiles) != len(tiles) or not np.allclose(
                np.asarray(rec_tiles, float), np.asarray(tiles, float), rtol=0, atol=1e-9)):
            raise ValueError(f"the run's tiles ({rec_tiles}, final_results.json) are not the ones its zones give now "
                             f"({[list(t) for t in tiles]}): the stitch would not be the run's")
        if weights is None:
            weights = [float(v) for v in self._stitch_weights([d["clean"] for _, d in items], zones)]
            w_from = "the run's winner images"
        # the injections: per annulus, what goes in and what the verify lists under it
        if verify_sources is None:
            listed = {r.annulus: [Source(*(float(v) for v in s)) for s in r.winner_sources] for r, _ in items}
            if mode == "all":
                every = [s for r, _ in items for s in listed[r.annulus]]
                put_in = {r.annulus: list(every) for r, _ in items}
                v_from = "the winners' validation injections, all of them in every annulus"
                self._log_close_pairs([[s.as_tuple() for s in listed[r.annulus]] for r, _ in items], log)
            else:
                put_in = dict(listed)
                v_from = "the winners' validation injections, each annulus its own"
        else:
            from .stitch import tile_of
            vs = [s if isinstance(s, Source) else Source(*(float(v) for v in s)) for s in verify_sources]
            listed = {r.annulus: [] for r, _ in items}
            for s in vs:
                rp = float(s.rho) / self.pxscale
                # listed under the annulus whose tile holds it (its zone, without overlaps)
                k = tile_of(rp, tiles)
                if k is None:
                    raise ValueError(f"verify source at rho={s.rho:g}\" ({rp:.1f} px) lies outside the run's annuli "
                                     f"({zones[0][0]:.1f}-{zones[-1][1]:.1f} px)")
                listed[items[k][0].annulus].append(s)
            put_in = {r.annulus: list(vs) for r, _ in items}
            v_from = f"{len(vs)} given source(s)"
        edits = dict(getattr(self.reducer, "data_edits", None) or {})
        frames, run_frames = _describe_edits(_core_edits(edits)), _describe_edits(_core_edits(self.cfg.data_edits))
        named = _describe_inputs(inputs)
        if named:
            frames = named if not _core_edits(edits) else f"{named}, {frames}"
        log(f"rereduce {os.path.basename(src_run)}: {len(items)} annulus winner(s) on {frames} (the run was made on "
            f"{run_frames}), stitch weights from {w_from}, verify injections: {v_from}"
            + (f", pads between overlapping annuli {'on' if pads_now else 'off'} (the run's: "
               f"{'on' if pads_run else 'off'})" if pads_now != pads_run else ""))
        for a, w in sorted(winners.items()):
            log(f"  composite: annulus {a + 1} reduces {w.run} {w.kind} eval {w.eval_index} (counted from 0, as "
                f"rescore.json counts) in place of the run's winner")
        self._start_workers()
        new: Dict[int, Dict[str, Any]] = {}
        per_ann = []
        ia_keep = self.ia
        try:
            for (r, d), z in zip(items, zones):
                t1 = time.time()
                self.ia = r.annulus
                w = winners.get(r.annulus)
                fg = r.final_grid if (r.final_grid or {}).get("changed") else None
                cfg = self._config_from_dict(r.final_config if w is None else w.config)
                ev_c = self._reduce(cfg, None, tag=f"rereduce_a{r.annulus + 1}_clean")
                src = put_in[r.annulus]
                # no KLIP-FM pass: the stitch and the verify take the image alone
                ev_i = self._reduce(cfg, src, tag=f"rereduce_a{r.annulus + 1}_inj", fm_sources=[]) if src else None
                if ev_c.image is None or (ev_i is not None and ev_i.image is None):
                    raise ValueError(f"annulus {r.annulus + 1}: the winner's reduction returned no image")
                new[r.annulus] = {
                    "clean": ev_c.image, "inj": None if ev_i is None else ev_i.image, "zone": z, "config": cfg,
                    "noise": self._noise_of(ev_c),
                    "clean_stack": ev_c.stack, "inj_stack": None if ev_i is None else ev_i.stack,
                    "parts": [str(p) for p in (ev_c.partitions or r.final_partitions or cfg.selected)],
                    "sources": [s.as_tuple() for s in listed[r.annulus]], "contrast": d.get("contrast"),
                    "inj_sources": [s.as_tuple() for s in src], "weights": ev_c.weights}
                per_ann.append({"annulus": r.annulus + 1, "zone_px": list(z),
                                **({"tile_px": list(tiles[len(per_ann)])} if self.cfg.ann_extra else {}),
                                "winner_eval": int(r.winner_index) + 1 if w is None and fg is None else None,
                                **({} if w is None else {"winner_from": {"run": w.run, "kind": w.kind,
                                                                         "eval_index": w.eval_index}}),
                                **({} if fg is None or w is not None else
                                   {"final_grid": {"run": fg["run"], "kind": fg["kind"],
                                                   "eval_index": fg["eval_index"]}}),
                                "injected": len(src), "listed": len(listed[r.annulus]),
                                "seconds": round(time.time() - t1, 1)})
                who = (f"{w.run} {w.kind} eval {w.eval_index}" if w is not None else
                       f"the final grid's winner ({fg['run']} {fg['kind']} eval "
                       f"{'-' if fg['eval_index'] is None else int(fg['eval_index']) + 1})" if fg is not None else
                       f"the winner (eval {r.winner_index + 1})")
                log(f"  annulus {r.annulus + 1}: {who} reduced clean"
                    + (f" and with {len(src)} injection(s)" if src else "") + f" ({time.time() - t1:.1f} s)")
        finally:
            self.ia = ia_keep
        os.makedirs(out_dir, exist_ok=True)

        def _composite(r: AnnulusResult) -> AnnulusResult:
            w = winners.get(r.annulus)
            if w is None:
                return r
            sc = w.validated_score if w.validated_score is not None else w.search_score
            # the base run's final grid goes too, so that the final configuration, its partitions, its score and
            # its label are the pick's, in the seam patch, the params file, the headers and the mosaic's members
            # (a user's note of 2026-12-14)
            return replace(r, winner_config=dict(w.config), winner_index=-1 if w.eval_index is None else int(w.eval_index),
                           winner_score=float("nan") if sc is None else float(sc),
                           validated=w.validated_score is not None, final_grid=None,
                           partitions=[str(p) for p in (w.config.get("selected") or r.partitions)])
        mod = [replace(_composite(r), winner_sources=[s.as_tuple() for s in listed[r.annulus]]) for r in results]
        keep = (self.run_dir, self._ann_images, self.results, self.cfg.stitch_overlap_pads)
        nsub, nadd = len(edits.get("subtracted_sources") or []), len(edits.get("injected_sources") or [])
        ndrop = sum(len(v) for v in _dropped(edits.get("dropped_frames")).values())
        try:
            self.run_dir, self._ann_images, self.results = out_dir, new, list(mod)
            self.cfg.stitch_overlap_pads = pads_now
            stitched = self._final_stitch(mod, weights=weights, extra_header={
                "REREDUCE": 1, "FROMRUN": os.path.basename(src_run)[:60], "NSUBSRC": nsub, "NADDSRC": nadd,
                "NDROPFR": ndrop, **({"NCOMPOS": len(winners)} if winners else {})})
            ver = None
            if verify and stitched is not None:
                ver = self._final_verify(stitched, header={
                    "run": f"{out_dir} (the winners of {src_run} reduced again on {frames}"
                           + (f", annuli {', '.join(str(a + 1) for a in sorted(winners))} from the composite"
                              if winners else "") + ")"})
        finally:
            self.run_dir, self._ann_images, self.results, self.cfg.stitch_overlap_pads = keep
        rec = {"run_dir": src_run, "out_dir": out_dir, "frames": frames, "run_frames": run_frames,
               "data_edits": edits, "run_data_edits": dict(self.cfg.data_edits or {}),
               "stitch_weights": weights, "weights_from": w_from, "verify_injections": v_from,
               "stitch_blend": str(getattr(self.cfg, "stitch_blend", "weighted")),
               "stitch_mosaic": mosaic_record((stitched or {}).get("mosaic")),
               "verify_sources": None if verify_sources is None else [s.as_tuple() for s in vs],
               "stitch_injections": "all" if verify_sources is not None else mode,
               "overlap_pads": pads_now,
               "composite": {str(a + 1): {"run": w.run, "kind": w.kind, "eval_index": w.eval_index,
                                          "config": dict(w.config)} for a, w in sorted(winners.items())} or None,
               "annuli": per_ann, "files": dict((stitched or {}).get("files") or {}),
               "verify_report": None if ver is None else ver.get("report"),
               "tile_verify_report": None if not (ver or {}).get("tiles") else ver["tiles"].get("report"),
               # the data files read, with their SHA-1, and the rule of the binning's last bin
               "inputs": [dict(d) for d in inputs] if inputs else None,
               "bin_tail": str(getattr(self.cfg, "bin_tail", "keep")),
               # the instrument's constants this re-reduction used (the plate scale, the PSF library)
               "provenance": getattr(self.reducer, "provenance", None),
               "seconds": round(time.time() - t0, 1)}
        _atomic_write(os.path.join(out_dir, "rereduce.json"), json.dumps(rec, indent=1, default=_json_default))
        log(f"  wrote {out_dir} ({rec['seconds']:.0f} s)")
        return rec

    # ---------------------------------------------------------------- checkpoint
    #: Seconds between ROUTINE checkpoints (the save after each evaluation).  Rewriting the
    #: whole state after every evaluation of a fast run outran Dropbox: H2K (~1 s per
    #: evaluation, 2026-09-23) collected 49 "conflicted copies" of a 200 kB checkpoint.json in
    #: 20 minutes, and Dropbox once put its own older version back under the real name.
    CHECKPOINT_EVERY_S = 10.0
    #: the routine checkpoint's share of the main thread's time at most, which lengthens the interval
    #: between two writes as the history grows (:meth:`_checkpoint_interval`, NEAR2 note, 2026-11-17)
    CHECKPOINT_SHARE = 0.02
    #: the longest interval between two routine checkpoint writes, in seconds
    CHECKPOINT_MAX_S = 120.0

    def checkpoint(self, final_annulus: bool = False, routine: bool = False) -> None:
        """Save the search state to ``checkpoint.json``.

        ``routine`` marks the save after each evaluation.  It is taken every time, so it is
        exactly the state between two evaluations, but written at most every
        :attr:`CHECKPOINT_EVERY_S` seconds; one still held when the run stops, by Ctrl-C or
        an exception as much as by finishing, is written then (:meth:`flush_checkpoint`), so
        a resume is as exact as it always was.  Only a hard kill loses the held one, and
        then a resume replays those few seconds of evaluations from the same RNG state --
        the same configurations and draws at a fixed ``--batch`` -- after it sets aside the
        records they wrote (:meth:`_set_aside_records`).

        Taking a save is cheap (:meth:`_checkpoint_snapshot`).  It is serialized only when
        it is written: ``json.dumps`` of the whole history after every evaluation cost a
        time that grew with the history, on the thread that sets a pipelined search's pace
        (4.2 MB at 5040 evaluations of NEAR2, 2026-10-12).

        Every other save is written at once: the end of an annulus, each post-annulus hook
        (they are how a resume knows which hooks have run), and each validation candidate,
        whose pickles pair with the RNG state saved here.
        """
        self._last_final = bool(final_annulus)
        snap = self._checkpoint_snapshot(final_annulus)
        if routine and time.time() - getattr(self, "_ckpt_written", 0.0) < self._checkpoint_interval():
            self._ckpt_pending = snap
            return
        self._write_checkpoint(self._serialize_checkpoint(snap))

    def _checkpoint_interval(self) -> float:
        """Return the least time between two routine checkpoint writes.

        It is :attr:`CHECKPOINT_EVERY_S`, or longer when the last write took more than
        :attr:`CHECKPOINT_SHARE` of it: a history that has grown to many megabytes is written less often, so
        the writes keep that share of the main thread's time at most, up to :attr:`CHECKPOINT_MAX_S` between
        two of them.  0 writes every routine save, as before.

        Returns
        -------
        interval : float
            The interval, in seconds.
        """
        every = float(self.CHECKPOINT_EVERY_S)
        if every <= 0:
            return 0.0
        w = float((getattr(self, "_ckpt_stats", None) or {}).get("last_s", 0.0) or 0.0)
        return min(max(every, w / float(self.CHECKPOINT_SHARE)), max(float(self.CHECKPOINT_MAX_S), every))

    def _checkpoint_snapshot(self, final_annulus: bool) -> Dict[str, Any]:
        """Return the state between two evaluations, taken without serializing it.

        Scalars, the RNG state, the cards' share (:meth:`_card_shares_saved`) and the small lists are copied.
        The history and the finished annuli are kept by reference, with the history's length.  Until the next
        save written at once, which drops a held snapshot, the history only grows and the finished annuli stay
        as they are, so its first ``n_hist`` rows and those objects are this moment's state when
        :meth:`_serialize_checkpoint` reads them.

        Parameters
        ----------
        final_annulus : bool
            Whether the annulus is done.

        Returns
        -------
        snapshot : dict
            The state.
        """
        shares, auto = self._card_shares_saved()
        return {"config": self.cfg.to_dict(), "ia": self.ia, "contrast": self.contrast,
                "k_default": getattr(self, "_k_default", None), "recal_done": self._recal_done,
                "history": self.history, "n_hist": None if self.history is None else len(self.history),
                "annulus_done": final_annulus, "results": list(self.results),
                "rng_state": self.rng.bit_generator.state,
                "wall_s": time.time() - self.wall0 + self.wall_prev,
                "records_count": self.records_count,
                "hooks_done": {str(k): list(v) for k, v in self._hooks_done.items()},
                # proposals asked and dispatched but not yet in the history (RunConfig.batch_mode
                # "pipeline"): a resume reduces them again before it asks for anything new
                "pending": self._pending_state(),
                "lane_rngs": self._lane_rngs_saved(),       # the cards' lanes' generators (--gpu-place side)
                # and where their queues were under --gpu-queue auto
                "lane_queue": ([{"card": int(k), "queue": int(v)} for k, v in sorted(self._lane_queue.items())]
                               if self._card_queue_auto() and getattr(self, "_lane_queue", None) else None),
                "extends": int(getattr(self, "_extends", 0)),
                "card_shares": shares, "card_shares_auto": auto,
                "card_place": self._card_place(),
                "reproduce_of": None if self._repro is None else self._repro.run_dir}

    def _serialize_checkpoint(self, snap: Dict[str, Any]) -> str:
        """Return the JSON text of a snapshot from :meth:`_checkpoint_snapshot`.

        Parameters
        ----------
        snap : dict
            The snapshot.

        Returns
        -------
        text : str
            The checkpoint, ``card_shares`` and ``card_shares_auto`` among it with a card's share, ``card_place``,
            ``lane_rngs`` with the cards on lanes of their own, ``lane_queue`` under ``--gpu-queue auto``, and in a
            reproduction ``reproduce_of``.
        """
        h = snap["history"]
        st = {
            "version": self.CKPT_VERSION, "klip_tpe_version": __version__,
            "config": snap["config"], "space": self.space.to_dict(),
            "ia": snap["ia"], "contrast": snap["contrast"], "k_default": snap["k_default"],
            "recal_done": snap["recal_done"],
            "history": None if h is None else h.to_dict(snap["n_hist"]),
            "annulus_done": snap["annulus_done"],
            "results": [None if r is None else r.to_dict() for r in snap["results"]],
            "rng_state": snap["rng_state"], "wall_s": snap["wall_s"], "records_count": snap["records_count"],
            "hooks_done": snap["hooks_done"], "pending": snap["pending"], "extends": snap["extends"],
        }
        if snap.get("card_shares") is not None:
            st["card_shares"] = snap["card_shares"]
            st["card_shares_auto"] = bool(snap.get("card_shares_auto", True))
        if snap.get("card_place") is not None:
            st["card_place"] = snap["card_place"]
        if snap.get("lane_rngs"):
            st["lane_rngs"] = snap["lane_rngs"]
        if snap.get("lane_queue"):
            st["lane_queue"] = snap["lane_queue"]
        if snap.get("reproduce_of") is not None:
            st["reproduce_of"] = snap["reproduce_of"]
        t_s = time.time()
        text = json.dumps(st, default=_json_default)
        self._ckpt_serial_s = time.time() - t_s       # the write that follows counts it
        return text

    def _write_checkpoint(self, text: str) -> None:
        """Write a serialized checkpoint so that a crash of the machine, not only of the
        process, leaves one to resume from.

        What it counts goes to disk first (:meth:`_sync_files`): the lines of
        ``results.jsonl`` and ``results.txt`` behind ``records_count``, and the products of
        a finished annulus or hook.  Then ``checkpoint.json`` is replaced durably, and the
        save it replaces moves to ``checkpoint.prev.json`` -- when it is a readable
        checkpoint, so that a damaged one never displaces a good copy.
        """
        t_w = time.time()
        self._sync_files()
        main = os.path.join(self.run_dir, "checkpoint.json")
        ok = getattr(self, "_ckpt_main_ok", None)
        if ok is None:                 # first write of this process: look at what is there
            try:
                ok = bool(_read_checkpoint(main))
            except Exception:
                ok = False
        _atomic_write(main, text, keep=os.path.join(self.run_dir, CHECKPOINT_PREV) if ok else None)
        self._ckpt_main_ok = True
        self._ckpt_written = time.time()
        self._ckpt_pending = None
        st = self.__dict__.setdefault("_ckpt_stats", {"writes": 0, "write_s": 0.0, "last_s": 0.0, "mb": 0.0})
        took = (self._ckpt_written - t_w) + float(getattr(self, "_ckpt_serial_s", 0.0) or 0.0)
        st["writes"] = int(st.get("writes", 0)) + 1
        st["write_s"] = float(st.get("write_s", 0.0)) + took
        st["last_s"] = took
        st["mb"] = len(text) / 1e6
        self._ckpt_serial_s = 0.0

    def flush_checkpoint(self) -> None:
        """Write the routine checkpoint the throttle is holding, if any.  Never raises: it
        runs on the way out of an interrupted run."""
        snap = getattr(self, "_ckpt_pending", None)
        if snap is None:
            return
        try:
            self._write_checkpoint(snap if isinstance(snap, str) else self._serialize_checkpoint(snap))
        except Exception as exc:
            try:
                self.log(f"  (last checkpoint not written: {exc!r})")
            except Exception:
                pass

    def _load_history_jsonl(self, ia: int) -> Tuple[Optional[History], Optional[float]]:
        """Rebuild an annulus' search history from ``results.jsonl``.

        The history is the annulus' last one, from the last record that starts a history: an index 0, but
        for a resume's repeat of the record just before it, the same trial (:func:`klip_tpe.reproduce.
        starts_history`).  A re-calibration's restart at another contrast starts one.  Within it the first
        record of each index is kept, and the repeats are counted in the log, those holding another trial
        apart.

        Parameters
        ----------
        ia : int
            The annulus, counted from 0.

        Returns
        -------
        history : History or None
            The history, None without a record of the annulus in the file.
        contrast : float or None
            The contrast of the history's last record, else ``RunConfig.contrast0``, None without a
            record.
        """
        path = os.path.join(self.run_dir, "results.jsonl")
        if not os.path.exists(path):
            return None, None
        recs = []
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("annulus") == ia and len(r.get("x", [])) == self.space.ndim:
                    recs.append(r)
        if not recs:
            return None, None
        # a history starts at each index 0 but a resume's repeat of the record before (starts_history)
        from .reproduce import same_trial, starts_history
        starts = [k for k, r in enumerate(recs) if starts_history(recs[k - 1] if k else None, r)]
        seg = recs[starts[-1]:] if starts else recs
        # One evaluation must enter the history once.  results.jsonl is append-only and
        # nothing guarantees an index appears in it once: two processes on the same run
        # directory both append (the registry guard is best-effort, and a stale entry lets a
        # second one start), and a resume can re-log what it replayed.  A duplicated point
        # is not harmless -- TPE fits a density to these points, so a repeat doubles that
        # configuration's weight and pulls later proposals towards it.  Keep the FIRST
        # record of each index: it is the one whose wall_s was measured without the second
        # process competing for cores.  A resume's repeat under --batch auto or the cards'
        # lanes can hold another trial, whose later record is the run's, so those are counted
        # apart (a note from the GitHub agent, 2026-12-11).  On five resumed NOMIC runs the three
        # repeats were each the same trial (a user's note of 2026-12-14), so the first record stays
        # the rule.  Since 2026-12-11 a resume sets aside the records past its checkpoint
        # (_set_aside_records).
        seen, uniq, ndup = set(), [], 0
        first, ndiff = {}, 0
        for r in seg:
            key = r.get("index")
            if key in seen:
                ndup += 1
                ndiff += not same_trial(first[key], r)
                continue
            seen.add(key)
            first[key] = r
            uniq.append(r)
        if ndup:
            try:
                msg = (f"  results.jsonl: annulus {ia + 1} had {ndup} duplicated evaluation(s), the first of each "
                       f"kept ({len(uniq)} unique)")
                if ndiff:
                    msg += (f", {ndiff} of them another trial than the first record of its index, as a resume "
                            f"under --batch auto or the cards' lanes could log")
                self.log(msg + ".  scripts/dedup_results.py rewrites the file itself.")
            except Exception:
                pass
        seg = uniq
        h = History(self.space.ndim)
        for r in seg:
            h.append(np.asarray(r["x"], float), np.nan if r.get("score") is None else float(r["score"]),
                     {"phase": r.get("phase", "tpe"), "raw": r.get("raw_score"), "wall": r.get("wall_s"),
                      "sources": r.get("sources"), "k": r.get("k_used")})
        return h, float(seg[-1].get("contrast", self.cfg.contrast0))

    def annulus_history(self, ia: int) -> Optional[History]:
        """History of annulus ``ia``: the live one, a completed one kept in memory, or the
        one reconstructed from ``results.jsonl`` (resumed runs)."""
        if ia == self.ia and self.history is not None:
            return self.history
        h = self._ann_histories.get(ia)
        if h is None:
            h, _ = self._load_history_jsonl(ia)
            if h is not None:
                self._ann_histories[ia] = h
        return h

    def _register(self) -> None:
        """Put this run on the record, whoever started it.

        ``klip-tpe runs`` and a bare ``klip-tpe resume`` read that record, so a run built by
        a script rather than by the command line was invisible to both -- there was no way
        to see it was going, and no way to restart it without retyping how.  Best-effort:
        bookkeeping never stands between the user and a run.
        """
        try:
            from .registry import register
            register(self.run_dir)
        except Exception:
            pass

    def _apply_checkpoint(self, st: Dict[str, Any], project=None, same_frames: bool = True) -> None:
        """Adopt a checkpoint's state, and its configuration, onto this runner.

        The search configuration and space come from the checkpoint rather than from whatever the caller
        built, by design: the recorded history was produced under those settings and would not be comparable
        with evaluations made under any others.  A caller that wants different settings wants a new run
        directory.  The automatic share goes on from the checkpoint's share, the automatic share where it left
        it or the share as set it has been at (:meth:`_card_shares_resumed`).

        Parameters
        ----------
        st : dict
            The checkpoint.
        project : callable or None, default None
            The projection of the space, None to keep the space's.
        same_frames : bool, default True
            Whether to check that the reducer reduces the run's frames, False for a runner that only reads
            the run (:meth:`rereduce`).

        Raises
        ------
        ValueError
            If ``same_frames`` and the reducer's data edits are not the run's.
        """
        self.cfg = RunConfig.from_dict(st["config"])
        self._apply_sampler_config()
        self._install_sidelobes()
        self._install_fmmf_turn()
        self._install_rotation(from_checkpoint=True)
        self._install_eig_cut()
        self._install_nan_fit()
        self._install_ee_aperture()
        self._install_partition_combine()
        self.space = SearchSpace.from_dict(
            st["space"], project=project if project is not None else getattr(self.space, "project", None))
        self._install_bin_tail()                   # on the reducer, and on the guards of the space's projection
        self.rng.bit_generator.state = st["rng_state"]
        self.contrast = float(st["contrast"])
        self._k_default = st.get("k_default") or self.cfg.defaults.get("k_klip", 10)
        self._recal_done = int(st.get("recal_done", 0))
        self.records_count = int(st.get("records_count", 0))
        self._extends = int(st.get("extends") or 0)
        cs = st.get("card_shares")                 # the share where the run left it, automatic or as set
        self._card_shares = [float(v) for v in cs] if isinstance(cs, list) and cs else None
        self._card_shares_auto = st.get("card_shares_auto") is not False   # before 2026-12-06 the automatic one
        self._card_place_ckpt = st.get("card_place")    # None in a run saved before 2026-11-29
        self._card_place_saved = self._card_place_ckpt
        # where the cards' lanes' generators were (--gpu-place side), for the annulus the checkpoint is in
        self._lane_rngs = {}
        self._lane_rng_states = {(int(e["annulus"]), int(e["card"])): e["state"]
                                 for e in (st.get("lane_rngs") or []) if isinstance(e, dict) and "state" in e}
        # and their queues under --gpu-queue auto (since 2026-12-08)
        self._lane_queue = {int(e["card"]): int(e["queue"]) for e in (st.get("lane_queue") or [])
                            if isinstance(e, dict) and "card" in e and "queue" in e}
        self._reproduce_of = st.get("reproduce_of")      # the run this directory reproduces, if any
        self.wall_prev = float(st.get("wall_s", 0.0))
        # A crash can leave half a line at the end of the logs, past every line a checkpoint
        # counted.  The next record would fuse with it, so it goes before anything appends.
        for name in ("results.jsonl", "results.txt"):
            try:
                said = durable.repair_tail(os.path.join(self.run_dir, name))
            except OSError as exc:
                said = f"could not check its last line ({exc!r})"
            if said:
                self.log(f"  {name}: {said}")
        self.results = [None if d is None else AnnulusResult.from_dict(d) for d in st.get("results", [])]
        self._hooks_done = {int(k): list(v) for k, v in (st.get("hooks_done") or {}).items()}
        self.ia = int(st["ia"])
        # the records written after this checkpoint go aside once the run holds its lock (_live), the checkpoint's
        # last evaluation marking the last record it counts
        self._ckpt_ia = self.ia if "records_count" in st else None
        self.history = None if st["history"] is None else History.from_dict(st["history"])
        self._ckpt_last = (None if self.history is None or len(self.history) == 0
                           else (len(self.history) - 1, np.array(self.history.X[-1], float)))
        self._resume_pending = None if st.get("annulus_done") else st.get("pending")
        if st.get("annulus_done"):
            if self.history is not None:
                self._ann_histories[self.ia] = self.history
            self.ia += 1
            self.history = None
        for ia in range(self.ia):
            if ia not in self._ann_histories:
                h, _ = self._load_history_jsonl(ia)
                if h is not None:
                    self._ann_histories[ia] = h
        self._resumed = True
        self._card_place_sync()
        self._despike_sync()
        self.log(f"resumed {self.run_dir}: annulus {self.ia + 1}, "
                 f"{0 if self.history is None else len(self.history)} evaluations, "
                 f"contrast {self.contrast:.3e}")
        if same_frames:
            self._check_data_edits()

    def _check_data_edits(self) -> None:
        """The frames this runner reduces, against the run's record of them
        (:attr:`RunConfig.data_edits`).  A new run records what its reducer reports, so the
        checkpoint holds it.  A resumed run has to reduce the same frames its evaluations
        were made on, and a reducer whose ``data_edits`` differ is refused."""
        have = _core_edits(getattr(self.reducer, "data_edits", None))
        want = _core_edits(self.cfg.data_edits)
        if not self._resumed:
            if want and want != have:
                raise ValueError(f"RunConfig.data_edits asks for {_describe_edits(want)}, and the reducer holds "
                                 f"{_describe_edits(have)}: build the reducer with them "
                                 f"(near.make_reducer(cube_name=..., drop_frames=..., subtract_sources=..., "
                                 f"inject_sources=...), or "
                                 f"reducer.subtract_sources(...) and reducer.inject_sources(...))")
            if have:
                self.cfg.data_edits = dict(getattr(self.reducer, "data_edits", None) or {})
                self.log(f"  data: {_describe_edits(have)} (recorded in the run's configuration)")
            return
        if want != have:
            raise ValueError(f"this run's evaluations were made on {_describe_edits(want)}, and the reducer here "
                             f"holds {_describe_edits(have)}.  A resume cannot change the frames.  Build the "
                             f"reducer as the run was started (klip-tpe resume and extend read --cube-name, "
                             f"--drop-frames, --subtract-sources and --inject-sources from the checkpoint when "
                             f"they are not typed), or start a new run directory.  klip-tpe rereduce reduces a "
                             f"finished run's winners on other frames.")

    def _note_unwrapped_angles(self) -> List[str]:
        """Log each dataset whose angles crossed a branch cut and were put on one branch.

        A :class:`~klip_tpe.reducer.Dataset` moves such angles by whole turns as it is made
        (:func:`klip_tpe.klip.unwrap_angles`), which changes no derotation, and counts the frames it
        moved in ``meta["angles_unwrapped"]``.

        Returns
        -------
        lines : list of str
            The lines logged, one per dataset whose angles moved, empty when none did.
        """
        if isinstance(self.reducer, PartitionedReducer):
            reds = dict(getattr(self.reducer, "reducers", {}) or {})
        else:
            reds = {None: self.reducer}
        lines = []
        for pid, r in reds.items():
            data = getattr(r, "data", None)
            n = int((getattr(data, "meta", None) or {}).get("angles_unwrapped", 0) or 0)
            if not n:
                continue
            ang = np.asarray(data.angles, float)
            where = "" if pid is None else f" of partition {pid}"
            lines.append(f"  angles: {n} of {ang.size} frames{where} crossed +-180 or 0/360 deg and moved by whole "
                         f"turns onto one branch, {np.nanmin(ang):.2f} to {np.nanmax(ang):.2f} deg")
        for ln in lines:
            self.log(ln)
        return lines

    def _auto_resume(self) -> None:
        """Continue a check-pointed run in this directory, unless told not to.

        Every run is resumable, however it was built.  ``Runner.resume`` covers the command
        line, but a script that constructs a Runner directly used to start a fresh search
        over an interrupted one -- which looks like a resume, writes into the same
        directory, and throws the history away.
        """
        if self._resumed or self.resume_mode == "never":
            return
        if not checkpoint_candidates(self.run_dir):
            return
        st, _ = load_checkpoint(self.run_dir, log=self.log)
        if st is None:                                 # a truncated checkpoint is not fatal
            self.log(f"  no readable checkpoint in {self.run_dir}; starting fresh")
            return
        self._apply_checkpoint(st, project=getattr(self.space, "project", None))

    def render(self, out_dir: Optional[str] = None, **kw) -> List[str]:
        """Every evaluation's panel drawn again (:func:`klip_tpe.display.render_steps`), into
        ``out_dir`` (default ``<run>/steps_rebuilt``), with this runner's reducer drawing each
        frame's injected-PSF model: ``Runner.resume(run_dir, reducer, objective, sampler,
        same_frames=False).render()`` for a run started from a script, which ``klip-tpe render
        --with-data`` cannot rebuild.  ``kw``: ``render_steps``' (``annuli``, ``every``,
        ``dpi``, ``movie`` ...)."""
        from .display import render_steps
        out = out_dir or os.path.join(self.run_dir, "steps_rebuilt")
        kw.setdefault("movie_dir", out)
        return render_steps(self.run_dir, out_dir=out, reducer=self.reducer, **kw)

    def _install_eig_cut(self) -> None:
        """Give the reducer the run's eigenvalue cut of the KL modes (:attr:`RunConfig.klip_eig_cut`).

        The setting goes into each KLIP reducer's defaults (:func:`klip_tpe.reducer.set_eig_cut`), for a
        reduction made in this process outside :meth:`_reduce`, and a run that keeps the IDL
        predecessor's absolute cut says so in its log.  Every request :meth:`_reduce` makes carries the
        cut in its parameters, so worker processes forked before the runner was built take it too.
        """
        from .reducer import set_eig_cut
        mode = str(getattr(self.cfg, "klip_eig_cut", "relative") or "relative").lower()
        if set_eig_cut(self.reducer, mode) and mode == "absolute" and not getattr(self, "_eig_cut_said", False):
            self._eig_cut_said = True          # a resume installs it twice, as it builds and as it adopts
            self.log("  KLIP: the eigenvalue cut is the absolute 1e-6 of runs made before 2026-11-25 "
                     "(RunConfig.klip_eig_cut), under which frames of small values lose modes")

    def _install_nan_fit(self) -> None:
        """Give the reducer the run's NaN rule of the KLIP fit (:attr:`RunConfig.klip_nan_fit`).

        The setting goes into each KLIP reducer's defaults (:func:`klip_tpe.reducer.set_nan_fit`), for a
        reduction made in this process outside :meth:`_reduce`, and a run on frames that hold NaN that
        keeps the zero-filled fit says so in its log.  Every request :meth:`_reduce` makes carries it.
        :attr:`RunConfig.nw_var` and :attr:`RunConfig.frame_crop` go in the same way
        (:func:`klip_tpe.reducer.set_nw_var`, :func:`klip_tpe.reducer.set_frame_crop`).

        Returns
        -------
        defaults : dict
            Each KLIP reducer's, with the run's ``klip_nan_fit``, ``nw_var`` and ``frame_crop`` set in it.
        """
        from .reducer import set_frame_crop, set_nan_fit, set_nw_var
        mode = str(getattr(self.cfg, "klip_nan_fit", "zero") or "zero").lower()
        if (set_nan_fit(self.reducer, mode) and mode == "zero" and bool(getattr(self.reducer, "has_nan", False))
                and not getattr(self, "_nan_fit_said", False)):
            self._nan_fit_said = True
            self.log("  KLIP: NaN enter the fit as 0, as in runs made before 2026-11-28 (RunConfig.klip_nan_fit)")
        # and the noise-weighted combination's variance rule (RunConfig.nw_var), which the same runs keep
        set_nw_var(self.reducer, str(getattr(self.cfg, "nw_var", "all") or "all").lower())
        # and the frames' crop to the zone (RunConfig.frame_crop), which runs saved before 2026-12-01 go without
        set_frame_crop(self.reducer, bool(getattr(self.cfg, "frame_crop", False)))

    def _install_bin_tail(self) -> None:
        """Give the reducer and the guards the run's rule for a short last bin (:attr:`RunConfig.bin_tail`).

        It goes into each KLIP reducer's defaults (:func:`klip_tpe.reducer.set_bin_tail`), for a reduction
        made in this process outside :meth:`_reduce` and for the search's fold of ``k_klip``
        (:meth:`klip_tpe.reducer.KLIPReducer.reference_pool`), and into the guards that count the references
        of a binning (:func:`klip_tpe.feasibility.set_bin_tail`).  Every request :meth:`_reduce` makes carries
        it, so worker processes forked before the runner was built take it too.

        Returns
        -------
        defaults : dict
            Each KLIP reducer's, with the run's ``bin_tail`` set in it.
        bin_tail : str
            On each guard of the search space's projection that counts bins.
        """
        from .feasibility import set_bin_tail as guards_bin_tail
        from .reducer import set_bin_tail
        tail = str(getattr(self.cfg, "bin_tail", "keep") or "keep").lower()
        set_bin_tail(self.reducer, tail)
        guards_bin_tail(getattr(self.space, "project", None), tail)

    def _install_ee_aperture(self) -> List[Any]:
        """Normalize the reducer's injection models as the run does (:attr:`RunConfig.ee_aperture`).

        For what this process injects outside :meth:`_reduce`, such as a fit by negative injection.
        Each request :meth:`_reduce` makes carries the aperture too
        (:meth:`klip_tpe.reducer.KLIPReducer.use_ee_aperture`).

        Returns
        -------
        changed : list
            The partitions whose models changed, ``[None]`` for a single reducer.
        """
        mode = str(getattr(self.cfg, "ee_aperture", "exact") or "exact").lower()
        subs = getattr(self.reducer, "reducers", None)
        items = list(subs.items()) if isinstance(subs, dict) and subs else [(None, self.reducer)]
        return [pid for pid, r in items if callable(getattr(r, "use_ee_aperture", None)) and r.use_ee_aperture(mode)]

    def _install_rotation(self, from_checkpoint: bool = False) -> None:
        """Rotate the run's frames with its library (:attr:`RunConfig.rotation`,
        :func:`klip_tpe.klip.set_rotation_backend`).  A new run takes the process's choice
        (``KLIP_TPE_ROTATE``) and records it.  A run recorded before the field rotated with
        scipy and resumes with it, so its evaluations stay comparable.  Workers started
        afterwards inherit the choice."""
        from .klip import rotation_backend, set_rotation_backend
        want = self.cfg.rotation
        if want is None:
            want = "scipy" if from_checkpoint else rotation_backend()
        got = rotation_backend()
        if got != want:
            got = set_rotation_backend(want)
        if got != want:
            self.log(f"  rotation: the run rotates its frames with {want}, which is not usable here: {got} instead")
        self.cfg.rotation = want

    @classmethod
    def annulus_end_stitch(cls, run_dir: str, ia: int) -> Optional[Dict[str, Any]]:
        """Return the running stitch at the end of an annulus, which its annulus-done frame shows.

        Runs since 2026-11-10 keep it in the annulus' directory.  Otherwise the run's
        ``klip_stitched_running*.fits`` are it when their header says so (``ANNULUS`` and ``PHASE final``, the
        last annulus of a finished run).  Otherwise it is made again from the winners' products of the
        annuli up to this one (:meth:`_running_stitch_images`), with the run's tiles, pads and flattening as
        the code draws them now.  It reads only.

        Parameters
        ----------
        run_dir : str
            The run directory.
        ia : int
            The annulus, counted from 0.

        Returns
        -------
        stitch : dict or None
            ``clean``, ``inj``, ``sources``, ``edges`` (the radii of its tiles' edges in pixels, None when the
            file does not give them), ``how`` and ``noise`` (its expected noise, None when the run kept none),
            None when it cannot be had.
        """
        from types import SimpleNamespace
        from .stitch import read_fits
        res = None
        try:
            st, _ = load_checkpoint(run_dir, log=lambda m: None)
            res = [None if d is None else AnnulusResult.from_dict(d) for d in (st or {}).get("results", [])]
        except Exception:
            st = None
        src = []
        for r in (res or [])[:ia + 1]:
            if r is not None:
                src.extend(tuple(t) for t in (r.winner_sources or []))
        def edges(hd):
            try:
                e = [float(v) for v in str(hd.get("EDGES", "") or "").split(",") if v.strip()]
            except ValueError:
                return None
            return e if len(e) >= 2 else None

        d = os.path.join(run_dir, f"annulus{ia + 1:02d}")
        own = read_fits(os.path.join(d, "klip_stitched_running.fits"))
        if own is not None:
            try:
                from astropy.io import fits
                e_own = edges(fits.getheader(os.path.join(d, "klip_stitched_running.fits")))
            except Exception:
                e_own = None
            return {"clean": own, "inj": read_fits(os.path.join(d, "klip_stitched_running_inj.fits")),
                    "sources": src or None, "edges": e_own, "how": "kept at the annulus' end",
                    "noise": read_fits(os.path.join(d, "klip_stitched_running_noise.fits"))}
        try:
            from astropy.io import fits
            with fits.open(os.path.join(run_dir, "klip_stitched_running.fits")) as h:
                hd = h[0].header
                if int(hd.get("ANNULUS", 0)) == ia + 1 and str(hd.get("PHASE", "")) == "final":
                    return {"clean": np.asarray(h[0].data, float),
                            "inj": read_fits(os.path.join(run_dir, "klip_stitched_running_inj.fits")),
                            "sources": src or None, "edges": edges(hd),
                            "how": "the run's running stitch, of this annulus' end",
                            "noise": read_fits(os.path.join(run_dir, "klip_stitched_running_noise.fits"))}
        except Exception:
            pass
        if st is None or not res or ia >= len(res) or res[ia] is None:
            return None
        try:
            shell = cls.__new__(cls)
            shell.run_dir = run_dir
            shell.cfg = RunConfig.from_dict(st["config"])
            shell.results = res
            shell._ann_images, shell._best_images, shell.history = {}, {}, None
            setup = {}
            if os.path.exists(os.path.join(run_dir, "run_setup.json")):
                with open(os.path.join(run_dir, "run_setup.json")) as f:
                    setup = json.load(f)
            flat = bool((((setup.get("objective") or {}).get("metric")) or {}).get("flatten", False))
            shell.objective = SimpleNamespace(metric=SimpleNamespace(flatten=flat))
            im = shell._running_stitch_images(ia, at_end=True)
        except Exception:
            return None
        if im is None:
            return None
        tl = im["tiles"]
        return {"clean": im["clean"], "inj": im["inj"], "sources": [tuple(t) for t in im["sources"]] or None,
                "edges": [float(t[0]) for t in tl] + [float(tl[-1][1])] if tl else None,
                "how": "made again from the winners' products", "noise": im.get("noise")}

    @classmethod
    def resume(cls, run_dir: str, reducer: Reducer, objective: Objective, sampler: PositionSampler,
               project=None, throughput_fn=None, log=print, callbacks: Sequence[RunCallback] = (),
               same_frames: bool = True) -> "Runner":
        """Rebuild a runner from ``run_dir/checkpoint.json``.  The search configuration,
        space, contrast, RNG state and history come from the checkpoint -- no other
        keywords are accepted, by design.  Histories of already-completed annuli are
        reconstructed from ``results.jsonl`` on demand (:meth:`annulus_history`), so the
        final stitch / verification of a resumed multi-annulus run is complete.  The
        checkpoint is the furthest-along copy (:func:`load_checkpoint`).  The reducer has to
        reduce the frames the run was made on (:attr:`RunConfig.data_edits`), unless
        ``same_frames=False``: a runner that only reads a finished run, to reduce its winners
        on other frames (:meth:`rereduce`)."""
        st, _ = load_checkpoint(run_dir, log=log)
        if st is None:
            raise FileNotFoundError(f"no readable checkpoint in {run_dir} (checkpoint.json or a synced copy of it)")
        cfg = RunConfig.from_dict(st["config"])
        space = SearchSpace.from_dict(st["space"], project=project)
        r = cls(reducer, space, objective, sampler, cfg, run_dir, throughput_fn=throughput_fn, log=log,
                callbacks=callbacks, _from_checkpoint=True)
        r._apply_checkpoint(st, project=project, same_frames=same_frames)
        return r

    @classmethod
    def extend(cls, run_dir: str, reducer: Reducer, objective: Objective, sampler: PositionSampler,
               new_n_iter: Sequence[int], project=None, throughput_fn=None, log=print,
               callbacks: Sequence[RunCallback] = ()) -> "Runner":
        """Reopen a run with new per-annulus budgets (IDL ``extend_ann``, A §7.3).

        ``new_n_iter[ia]``: ``<= 0`` leaves annulus ``ia`` untouched; ``<= existing``
        re-validates the existing history in place (products rewritten); ``> existing``
        continues the search to the new total with the contrast frozen at the annulus'
        original value, splicing the history from the checkpoint (entry annulus) or
        from ``results.jsonl`` (last re-calibration segment) and re-scoring the prior
        best as the first continued evaluation.  The annulus' old contrast-curve samples
        are replaced by the re-validation (the run-level curve is rebuilt from the new
        :class:`AnnulusResult`).  Not available with ``opt_width``.  Finishes with the
        full stitch and returns the runner.

        It writes the run as :meth:`run` does, as its one writer: it takes the run's lock before it reads
        the checkpoint, puts the run on the record and keeps its heartbeat stamped (:meth:`_live`).  An
        extend went without all three before 2026-12-01, so a second resume or extend of the same run was
        not refused, and ``heartbeat.json`` changed only as a stage began (a user's note of 2026-12-01).

        Parameters
        ----------
        run_dir : str
            The run directory.
        reducer, objective, sampler
            As for :meth:`resume`.
        new_n_iter : sequence of int
            Each annulus' new number of evaluations.
        project, throughput_fn, log, callbacks
            As for :meth:`resume`.

        Returns
        -------
        runner : Runner
            The runner, finished.
        run.lock, runs.jsonl, heartbeat.json : file
            The run's lock while it runs, its line in the run registry and its heartbeat (:meth:`_live`).

        Raises
        ------
        RuntimeError
            If another process holds the run's lock.
        ValueError
            For an ``opt_width`` run.
        """
        lock = cls._acquire_lock(run_dir)       # before the checkpoint is read: the one writer
        r = None
        try:
            r = cls.resume(run_dir, reducer, objective, sampler, project=project, throughput_fn=throughput_fn,
                           log=log, callbacks=callbacks)
            r._lock = lock
            if r.cfg.opt_width:
                raise ValueError("extend is not supported for opt_width runs")
            r._note_unwrapped_angles()
            with r._live():
                r._extend_locked(new_n_iter)
        finally:
            lock.release()
            if r is not None:
                r._lock = None
        return r

    def _extend_locked(self, new_n_iter: Sequence[int]) -> None:
        """Run :meth:`extend`'s annuli and the final products, the run's lock held.

        Parameters
        ----------
        new_n_iter : sequence of int
            Each annulus' new number of evaluations (:meth:`extend`).

        Returns
        -------
        cfg : RunConfig
            Its ``n_iter`` and ``calibration.forced`` set to the annuli's new budgets and frozen contrasts.
        _extends : int
            One more, so this extend's saves outrank the finished run's (:meth:`_checkpoint_progress`).
        """
        r, log, run_dir = self, self.log, self.run_dir
        r._extends += 1                # its saves outrank the finished run's (_checkpoint_progress)
        st, _ = load_checkpoint(run_dir)               # the copy resume() just chose
        ck_ia = int(st["ia"])
        ck_hist = None if st.get("history") is None else History.from_dict(st["history"])
        nann = max(r.cfg.nann, len(new_n_iter))
        targets = [int(v) for v in new_n_iter] + [0] * (nann - len(new_n_iter))
        n_iter_list = [r.cfg.per_annulus(r.cfg.n_iter, ia) for ia in range(r.cfg.nann)]
        forced = list(r.cfg.calibration.forced or [])
        forced += [0.0] * (r.cfg.nann - len(forced))
        r._extend_mode = True
        for ia in range(r.cfg.nann):
            tgt = targets[ia]
            if tgt <= 0:
                log(f"----- annulus {ia+1}: left untouched (extend target <= 0) -----")
                continue
            if ia == ck_ia and ck_hist is not None:
                hist, contrast = ck_hist, float(st["contrast"])
            else:
                hist, contrast = r._load_history_jsonl(ia)
            if hist is None or len(hist) == 0:
                log(f"----- annulus {ia+1}: no prior evaluations -- running it fresh to {tgt} -----")
                n_iter_list[ia] = tgt
                r.cfg.n_iter = list(n_iter_list)
                r._extend_mode = False
                r.run_annulus(ia)
                r._extend_mode = True
                continue
            res_old = r.results[ia] if ia < len(r.results) else None
            if res_old is not None and res_old.contrast > 0:
                contrast = float(res_old.contrast)
            if contrast is None or contrast <= 0:
                contrast = float(r.cfg.contrast0)
            forced[ia] = float(contrast)
            r.cfg.calibration.forced = list(forced)
            kdef = None
            if res_old is not None:
                kdef = res_old.winner_config.get("params", {}).get("k_klip")
            if not kdef and isinstance(st.get("k_default"), (int, float)) and ia == ck_ia:
                kdef = st["k_default"]
            nprev = len(hist)
            mode = "validate" if tgt <= nprev else "continue"
            n_iter_list[ia] = max(nprev, tgt)
            r.cfg.n_iter = list(n_iter_list)
            r.run_annulus(ia, extend={"mode": mode, "history": hist, "contrast": contrast,
                                      "k_default": kdef or r.cfg.defaults.get("k_klip", 10)})
        r.finish()
