# Command-line reference

Generated from `klip-tpe <command> --help` (`python scripts/gen_cli_doc.py`).  `near` and
`generic` share the same search and protocol arguments, and `--instrument near | nomic | generic`
selects the data adapter (`klip-tpe generic` is `near --instrument generic`).  `resume`,
`extend`, `reproduce`, `fit-chain`, `rereduce`, `rescore`, `elect` and `extract` take the same data
arguments as the run they read.


## `klip-tpe generic`

```
usage: klip-tpe generic [-h] [--instrument {near,nomic,generic,ales}]
                        [--root ROOT [ROOT ...]] [--cube CUBE [CUBE ...]]
                        [--angles ANGLES [ANGLES ...]] [--psf PSF [PSF ...]]
                        [--ref-cube REF_CUBE [REF_CUBE ...]]
                        [--names NAMES [NAMES ...]]
                        [--star-flux STAR_FLUX [STAR_FLUX ...]]
                        [--pxscale PXSCALE] [--lam LAM] [--diam DIAM]
                        [--angle-sign ANGLE_SIGN] [--crop-half CROP_HALF]
                        [--center CENTER CENTER] [--wv-index WV_INDEX]
                        [--no-tags] [--forbidden-pa PA HALFWIDTH]
                        [--mask-line PA HALFWIDTH] [--ales-dataset NAME]
                        [--ales-nights NIGHT [NIGHT ...]] [--ales-target NAME]
                        [--ales-ref NAME] [--ales-reflib] [--ales-ref-bin N]
                        [--ales-reflib-science {all,searched}] [--ales-sdi]
                        [--ales-sdi-cap N] [--ales-sdi-lenders {all,selected}]
                        [--ales-groups N] [--ales-channels C0 C1]
                        [--ales-only gNN [gNN ...]] [--ales-max-excluded N]
                        [--ales-prefer-um UM] [--ales-representative gNN]
                        [--ales-angle-offset DEG] [--ales-tag-r-in PX]
                        [--ales-cache DIR]
                        [--ales-selection {binary,two_slot}]
                        [--nights NIGHTS [NIGHTS ...]]
                        [--backend {klip,pyklip,vip}]
                        [--rotate {auto,scipy,opencv}] [--obj OBJ [OBJ ...]]
                        [--frames FRAMES] [--binned] [--pre-bin PRE_BIN]
                        [--parang-sign PARANG_SIGN] [--truenorth TRUENORTH]
                        [--fwhm-px FWHM_PX] [--name NAME] [--r-ee R_EE]
                        [--groups GROUPS [GROUPS ...]]
                        [--group-min-frames GROUP_MIN_FRAMES]
                        [--group-smooth GROUP_SMOOTH]
                        [--max-frames MAX_FRAMES] [--workers WORKERS]
                        [--pool {auto,processes,threads}]
                        [--threads-per-job THREADS_PER_JOB]
                        [--job-thread-scale JOB_THREAD_SCALE]
                        [--gpu-share GPU_SHARE]
                        [--gpu-place {side,whole,split}]
                        [--gpu-queue GPU_QUEUE]
                        [--gpu-adapt-every GPU_ADAPT_EVERY]
                        [--gpu-workers GPU_WORKERS] [--gpu-device GPU_DEVICE]
                        [--weighting {equal,sqrt_texp}]
                        [--partition-combine {coverage,inverse_variance,scalar}]
                        [--fast] [--klip-gram {target,zone}] [--no-library]
                        [--no-clean-subtract] [--ladder-pair]
                        [--n-min-ref N_MIN_REF] [--ref-frac REF_FRAC]
                        [--bin-min N] [--bin-max N] [--known RHO PA]
                        [--psflib DIR] [--north {files,constant}]
                        [--cube-name NAME]
                        [--drop-frames NIGHT:INDEX[,INDEX...]]
                        [--subtract-sources FILE] [--subtract-line FILE]
                        [--inject-sources FILE] [--metric {mawet,fmmf}]
                        [--declip-isolated | --no-declip-isolated]
                        [--run-dir RUN_DIR]
                        [--ann-edges ANN_EDGES [ANN_EDGES ...]]
                        [--ann-extra IN:OUT [IN:OUT ...]]
                        [--n-iter N_ITER [N_ITER ...]]
                        [--n-init N_INIT [N_INIT ...]]
                        [--mode {tpe,random,grid}] [--blocks BLOCKS]
                        [--tpe-density {binned,exact}] [--seed SEED]
                        [--contrast0 CONTRAST0]
                        [--use-contrast USE_CONTRAST [USE_CONTRAST ...]]
                        [--cmax-cal CMAX_CAL] [--k-max K_MAX] [--n-top N_TOP]
                        [--n-valid N_VALID] [--n-rescore N]
                        [--validation-dedup {image,vector}] [--n-final K]
                        [--n-final-draws M]
                        [--contrast-grid {grid,random,off}] [--cg-pa N]
                        [--cg-samples N] [--cg-step FWHM] [--cg-target SNR]
                        [--cg-precision F] [--cg-snr {aperture,matched}]
                        [--cg-aperture {exact,whole}]
                        [--cg-sidelobe {off,rotation,fixed}]
                        [--cg-sidelobe-fwhm FWHM] [--final-grid {on,off}]
                        [--fg-pa N] [--fg-step FWHM] [--fg-cover FWHM]
                        [--fg-z Z] [--fg-sweeps N] [--fg-finalists N]
                        [--fg-entrants-from [RUN ...]]
                        [--fg-curve {grid,path_a,off}] [--min-coverage F]
                        [--inject-interp {linear,cubic,quintic}]
                        [--sidelobes {farthest,clean,off}] [--global-block]
                        [--no-framesel]
                        [--mean-sub {none,spatial,temporal,both,search}]
                        [--no-selection] [--max-drop MAX_DROP] [--tag TAG]
                        [--from-idl-setup RUN_SETUP_TXT] [--opt-width]
                        [--width-range W0 W1] [--r-cap R_CAP]
                        [--k-mode {search,scan_rescore,scan}]
                        [--k-scan-max K_SCAN_MAX]
                        [--stitch-every STITCH_EVERY] [--verify] [--no-verify]
                        [--verify-n-boot VERIFY_N_BOOT] [--param-verify]
                        [--no-param-verify] [--n-remeasure N]
                        [--score-floor S] [--verify-snr {search,idl}]
                        [--ee-aperture {exact,whole}]
                        [--klip-eig-cut {relative,absolute}]
                        [--klip-nan-fit {masked,zero}] [--snr-noise {on,off}]
                        [--snr-min-coverage SNR_MIN_COVERAGE]
                        [--nw-var {data,all}] [--frame-crop {on,off}]
                        [--bin-tail {fold,keep}]
                        [--verify-position {given,peak}] [--fmmf-fm-apertures]
                        [--n-sources N [N ...]] [--min-r-fwhm X] [--n-pv N_PV]
                        [--pv-divmin PV_DIVMIN] [--candidates]
                        [--write-setup-files] [--no-setup-files]
                        [--legacy-stitch] [--batch BATCH]
                        [--batch-mode {pipeline,sync}] [--score-threads N]
                        [--edge-padding {between,all}]
                        [--stitch-blend {mosaic,own,weighted}]
                        [--stitch-injections {all,own}] [--overlap-pads |
                        --no-overlap-pads] [--display] [--no-display]
                        [--display-every DISPLAY_EVERY]
                        [--pdf-every PDF_EVERY] [--pdf-force-every N]
                        [--movie-every MOVIE_EVERY] [--show [SHOW]] [--aliens]
                        [--window-scale WINDOW_SCALE]
                        [--stitch-scale {radial,tile,one}] [--no-fm-curve]
                        [--fm-preview] [--no-fm-preview]
                        [--no-liveness-check | --strict-liveness]

options:
  -h, --help            show this help message and exit
  --instrument {near,nomic,generic,ales}
                        near: NEAR campaign tree under --root; nomic: pyNOMIC
                        working directory under --root; generic: any
                        registered cube (--cube/--angles/--psf ...); ales: an
                        LBTI/ALES reduction's products under --root,
                        wavelength groups as partitions
  --root ROOT [ROOT ...]
                        NEAR: data root. nomic: pyNOMIC working directory (one
                        per --obj, or one for all). generic: optional base
                        directory for the run directory. ales: the reduction's
                        products directory, read only (the run goes to --run-
                        dir), or --ales-dataset
  --nights NIGHTS [NIGHTS ...]
  --backend {klip,pyklip,vip}
                        PSF-subtraction engine: built-in annular KLIP
                        (default), pyKLIP or VIP (must be installed)
  --rotate {auto,scipy,opencv}
                        the library a new run rotates its frames with: auto
                        (default, or KLIP_TPE_ROTATE): OpenCV 5 when
                        installed, about 5x faster, else scipy. A resumed run
                        keeps the one it recorded
  --max-frames MAX_FRAMES
                        use only the first N frames per night (tests)
  --workers WORKERS     worker budget, the threads the jobs running together
                        may use: 'auto' (default) = one per physical core,
                        less --threads-per-job for each card's lane under
                        --gpu-place side, 'all' = every logical CPU (hardware
                        threads included; 'auto' before 2026-10-27), an
                        integer pins it, -k = one per physical core less k
  --pool {auto,processes,threads}
                        how the budget is spent: forked worker processes
                        (default; the IDL bridges) or threads
  --threads-per-job THREADS_PER_JOB
                        threads per partition job on average (default 2, 4
                        before 2026-10-27). The pool gets workers / threads-
                        per-job processes, never fewer than min(workers, 2 x
                        partitions). A job expected to take long gets up to
                        --job-thread-scale times as many and a light one 1
  --job-thread-scale JOB_THREAD_SCALE
                        most threads a job expected to take long gets, as a
                        multiple of --threads-per-job (default 4). The jobs
                        running together can then hold well over --workers
                        threads. On a machine other users share, 2 or 1 holds
                        the load nearer --workers. The images do not depend on
                        it
  --gpu-share GPU_SHARE
                        whether each card (an NVIDIA GPU, through
                        klip_tpe.gpu_reducer) takes part, under --gpu-place
                        side, where any number above 0 turns it on. Under
                        whole, the percentage of the search's trials each card
                        reduces, the rest on the CPU workers, or of their
                        injected draws under split. 'auto' (the default for a
                        new run, where Linux shows a card and the module is
                        there, else 0): start at 50 of the trials (12 of the
                        draws under split) and re-balance every --gpu-adapt-
                        every trials from the work the cards and the CPU
                        workers do a second at full load, the jobs weighed by
                        their estimated cost, so that they keep pace (under
                        split: from the jobs, so that they finish the trials'
                        jobs together). A number, or one per card (12,8),
                        stays as set. A run keeps its share, and each trial's,
                        across resumes (card.json, the checkpoint)
  --gpu-place {side,whole,split}
                        where the search's trials go with a card. 'side' (the
                        default for a new run): each card a lane of its own
                        beside the CPU workers', keeping --gpu-queue trials
                        queued and asking for its next as it scores one, from
                        every trial scored so far, so the CPU workers' trials
                        go out and come in as they would with no card, and a
                        run with a card is never slower than the CPU alone.
                        Outside the search the card takes a job waiting for
                        the CPU workers whenever it has a worker free, the
                        validation's and the final grid's among them, and the
                        CPU workers back up what it still holds once they run
                        out of work (since 2026-12-08, card_jobs.jsonl).
                        'whole' (the default from 2026-11-29 to 2026-12-06):
                        each trial, clean reduction and all, to one card or to
                        the CPU workers, by the share and the hash of the
                        trial's tag. 'split': each trial sends a card its
                        share of its injected draws, lowest hash of the
                        evaluation, the draw and the night first, and its
                        clean reduction stays on the CPU, as runs started
                        before 2026-11-29 do. A run keeps its placement across
                        resumes (card.json, the checkpoint), and a change
                        starts the automatic share again
  --gpu-queue GPU_QUEUE
                        trials each card's lane keeps queued under --gpu-place
                        side. 'auto' (the default for a new run): start at 2,
                        one on the card and one waiting, and every 25 trials
                        queue one more when the card sat idle with nothing of
                        its own to do 10 % of the time or more, up to 8, and
                        one fewer when it was idle 2 % or less with a trial
                        and a half's jobs to spare. A number stays as set (2
                        before 2026-12-08). A run keeps its setting
                        (card.json)
  --gpu-adapt-every GPU_ADAPT_EVERY
                        trials between two re-balances of --gpu-share auto
                        under --gpu-place whole or split (default 25)
  --gpu-workers GPU_WORKERS
                        worker processes on each card (default 1, 3 before
                        2026-11-29, and a run keeps its number). Without MPS
                        the card runs their kernels in turns, so a second
                        worker only overlaps a job's host steps, which can pay
                        at large bins. At bin 1 one worker was fastest, and
                        each worker holds 1/N of the card's memory
  --gpu-device GPU_DEVICE
                        the card the card workers use, as CUDA_VISIBLE_DEVICES
                        takes it: an index in CUDA's order or a UUID (nvidia-
                        smi -L). Several, as 0,1, or 'all' use every card
                        named, each with its own workers and share. Default:
                        what the run has been using (card.json), else
                        CUDA_VISIBLE_DEVICES, which is then recorded, so a
                        resume keeps the card
  --weighting {equal,sqrt_texp}
  --partition-combine {coverage,inverse_variance,scalar}
                        how the partitions' images are combined
                        (RunConfig.partition_combine). 'coverage' (the default
                        for new runs) weights each partition at each pixel by
                        the fraction of its residual frames with data there,
                        so a partition's coverage edge draws no line and
                        frames without NaN combine as before, but where a turn
                        brings in a frame's corner. 'inverse_variance' weights
                        it by its frames there over its noise per frame, which
                        also weights partitions without NaN and can favor an
                        over-subtracted one. 'scalar' takes one weight per
                        partition, as runs made before 2026-11-28 do.
                        --weighting multiplies in. A resumed run keeps its
                        own, and rereduce, elect and rescore take it for their
                        reductions
  --fast                single-basis KLIP (angsep/anglemax not searched)
  --klip-gram {target,zone}
                        how the per-target KLIP forms each target's reference
                        covariance. 'target' (default) works from its
                        references' pixels and forms all modes. 'zone' reads
                        it off one Gram matrix per zone and projects the
                        target without forming the modes, the same KLIP to
                        float64 rounding but not to the bit, and about twice
                        as fast per target at small bins. A run keeps the mode
                        it was started or last resumed with (its
                        klip_gram.json) unless this is given
  --no-library
  --no-clean-subtract
  --ladder-pair         two-source annulus: use the pre-2026-09-05 two-rung
                        radial ladder instead of both sources at the annulus'
                        area-weighted mid radius (only to reproduce older IDL
                        runs)
  --n-min-ref N_MIN_REF
  --ref-frac REF_FRAC
  --bin-min N           generic / ales: floor of the temporal bin, as a
                        projection (MinBinGuard): a draw below it is evaluated
                        at N frames per bin. Cost, not correctness: on a long
                        sequence bin 1 costs tens of times more than bin 5
                        (default 1 = no floor)
  --bin-max N           generic / ales: top of the searched temporal-bin
                        range, frames per bin (default: ales 30, generic
                        nframes / 8). A winner sitting on it
                        (distance_to_bounds bin = 0) wants it higher
  --known RHO PA
  --psflib DIR          near: the PSF library's directory (default
                        ROOT/psflib), e.g. psflib_v2. Recorded in
                        run_setup.json and kept on resume, extend and rereduce
                        when not typed
  --north {files,constant}
                        near: each frame's true north at derotation and in the
                        injection azimuth. files (a new run's default): each
                        night's AB_truenorth_clean.txt, one number per frame,
                        where there is one, else 36.5 deg. constant: 36.5 deg
                        for every frame. Recorded in run_setup.json with each
                        file's SHA-1. resume, extend and rereduce keep the
                        run's own and refuse a recorded file that is gone or
                        has changed. A run made before 2026-11-01 used 36.5
  --cube-name NAME      near: the cube read in each night's directory (default
                        AB_cube_skysub_cen_clean.fits, or AB_cube_crop150.fits
                        where only that is there), e.g. a reduction's
                        AB_cube_skysub_cen_clean_abline.fits. Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --drop-frames NIGHT:INDEX[,INDEX...]
                        near: frames left out of a night at load, before the
                        frame tags, the frame cut, binning and the injections
                        see them: the night (n4 or 4), a colon and the frames'
                        indices in the night's cube, counted from 0, e.g.
                        n4:551. It may repeat, and 'none' drops nothing (on
                        rereduce, in place of the run's list). Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --subtract-sources FILE
                        point sources taken out of every frame once, at load:
                        one per line, rho (arcsec), PA (deg) and contrast,
                        each injected with the negative of its contrast by the
                        injection code, so placement, true north, center, flux
                        unit and throughput are a draw's. Every reduction sees
                        the edited frames, the KLIP-FM model cube does not.
                        Recorded in the run's checkpoint, and kept on resume
                        and extend when not typed
  --subtract-line FILE  a line through the star taken out of every frame once,
                        at load, from a node file: 'pa', 'step' (px) and
                        optional 'rho_max' lines, then |s| (arcsec) with the
                        ridge's peak contrast on each half-line. The chain is
                        a source every step px from the first node to rho_max
                        (default the crop edge), each at a(s) step / L, with L
                        the injection PSF's line integral; as --subtract-
                        sources otherwise (klip-tpe fit-chain --line-nodes
                        writes such a file)
  --inject-sources FILE
                        point sources added to every frame once, at load,
                        after any subtraction: one per line, rho (arcsec), PA
                        (deg) and contrast, by the code a draw's injection
                        uses, e.g. planets put on a line to see what its
                        subtraction does to them. Every reduction sees them,
                        the KLIP-FM model cube does not. Recorded in the run's
                        checkpoint, and kept on resume and extend when not
                        typed
  --metric {mawet,fmmf}
                        detection metric: 'mawet' (default) filters with the
                        injection PSF; 'fmmf' forward-models that PSF through
                        each configuration's own subtraction and filters with
                        the result (klip_tpe.fmmf)
  --declip-isolated     the despike before the matched filter spares a pixel
                        whose neighbors stand out with it, such as an
                        undersampled core, and still replaces a hot pixel (the
                        default for a new run). A command on a run takes the
                        run's own rule, and resume, extend and reproduce
                        refuse another
  --no-declip-isolated  despike as the IDL predecessor does, as runs made
                        before 2026-11-29 did (the default of compare, replay
                        and --from-idl-setup)
  --run-dir RUN_DIR     output directory (default:
                        <root>/comb/opt/run_YYYYMMDD_HHMMSS, the IDL layout;
                        generic and ales: ./runs/run_...)
  --ann-edges ANN_EDGES [ANN_EDGES ...]
  --ann-extra IN:OUT [IN:OUT ...]
                        annuli beside those of --ann-edges, each IN:OUT px,
                        which may overlap them, e.g. 6.85:16.16 16.16:25.47.
                        All are numbered by center and searched, validated and
                        verified over their own zones. Where annuli overlap,
                        the stitch takes each radius from the annulus with the
                        nearest center (their tiles, in final_results.json and
                        klip_stitched_params.txt). The per-annulus lists of
                        --n-iter, --n-init, --n-sources and --use-contrast
                        follow the numbering by center. The first three repeat
                        their last entry past their end, and an annulus past
                        the end of --use-contrast is calibrated
  --n-iter N_ITER [N_ITER ...]
  --n-init N_INIT [N_INIT ...]
  --mode {tpe,random,grid}
  --blocks BLOCKS       TPE density model: univariate (default; the IDL
                        reference) | partitions | full
  --tpe-density {binned,exact}
                        how a TPE proposal sums its univariate densities.
                        binned (the default) gathers the samples on a grid, at
                        the same cost at any history. exact sums over every
                        sample, at a cost that grows with the history. They
                        give the same proposal but where two candidates differ
                        by less than the grid's error, 1e-5 of a density
                        typically
  --seed SEED
  --contrast0 CONTRAST0
  --use-contrast USE_CONTRAST [USE_CONTRAST ...]
                        forced contrast per annulus, in the annuli's order (by
                        center with --ann-extra). 0 calibrates that annulus,
                        and so does every annulus past the end of the list.
                        Unlike --n-iter, the list does not repeat its last
                        entry
  --cmax-cal CMAX_CAL
  --k-max K_MAX
  --n-top N_TOP
  --n-valid N_VALID
  --n-rescore N         fresh trials for the elected winner, whose median is
                        then its validated score (default --n-valid, 0 with
                        --from-idl-setup). The election picks the largest of
                        noisy medians, so the winner's median on its own draws
                        is high. A lone candidate is not re-scored. 0 reports
                        the election's median, as the IDL does
  --validation-dedup {image,vector}
                        how validation candidates must differ. With image (the
                        default) a configuration whose clean image equals an
                        earlier candidate's is skipped for the next. With
                        vector (the default with --from-idl-setup) only the
                        parameter vectors must differ, as in the IDL
  --n-final K           a final round for a sharper election (default 0, off).
                        The K candidates with the largest validated medians
                        are scored on --n-final-draws common draws, the same
                        injections for each, and the largest median there is
                        elected. On common draws the candidates' scores move
                        together, so their medians' differences scatter far
                        less than on draws of their own. The run's own random
                        draws are untouched. A run with the final-image grid
                        on (--final-grid, the default) leaves it to that
                        stage, whose election replaces it
  --n-final-draws M     common draws of the final round (default 200)
  --contrast-grid {grid,random,off}
                        the contrast curve after validation (default grid).
                        One injected source per reduction at the winner
                        config, on a grid of separations and position angles
                        (grid) or at random positions (random), each iterated
                        on its contrast to the target S/N. The noise rings
                        leave out the source, the known companions and their
                        ADI sidelobes. off skips it
  --cg-pa N             position angles per separation (default 12)
  --cg-samples N        positions with --contrast-grid random (default 96)
  --cg-step FWHM        separation step of the grid in FWHM (default 1)
  --cg-target SNR       target S/N of the grid (default 5)
  --cg-precision F      how close to the target a position must come, as a
                        fraction of it (default 0.1)
  --cg-snr {aperture,matched}
                        the grid's S/N: the IDL contrast generators' aperture
                        photometry at the injected position (aperture, the
                        default) or the run's matched-filter Mawet S/N
                        (matched)
  --cg-aperture {exact,whole}
                        how the grid's aperture S/N sums an aperture: each
                        pixel by its exact area inside it, as the IDL contrast
                        generators' aper /exact (exact, the default), or the
                        whole pixels whose centers lie inside, as runs made
                        before 2026-11-25 do (whole), whose count moves with
                        the sub-pixel position
  --cg-sidelobe {off,rotation,fixed}
                        the grid's noise ring. off (the default) skips the
                        apertures within 1.5 FWHM of the source and the known
                        companions, as the IDL contrast generators skip the
                        source and the aperture each side. rotation also
                        leaves out the arc the field rotation sweeps, capped
                        by anglemax and never under --cg-sidelobe-fwhm of arc,
                        and fixed that width alone
  --cg-sidelobe-fwhm FWHM
                        the sidelobes' least half-width, in FWHM of arc
                        (default 2)
  --final-grid {on,off}
                        the final-image grid after the searches (default on).
                        Each annulus' finalists, the configurations its
                        validation scored, are elected again on single
                        injections measured on the stitch with the other
                        annuli at their current winners, and the elected
                        winners' curve on a second grid becomes the run's
                        contrast_curve.txt. It replaces --n-final
  --fg-pa N             position angles per separation of the final grid
                        (default 12)
  --fg-step FWHM        the widest radial band of a tile per separation of the
                        final grid, in FWHM (default 1). Each tile has an odd
                        number of separations, at least 3
  --fg-cover FWHM       how far beyond an annulus' part of the stitch a point
                        still counts toward its election, in FWHM (default
                        0.5)
  --fg-z Z              how many standard errors a finalist's mean paired gain
                        must exceed to replace the winner (default 2)
  --fg-sweeps N         sweeps of the election at most, inner to outer and
                        back (default 2)
  --fg-finalists N      each run's finalists per annulus, its winner and its
                        best by validated score (default 0, every
                        configuration its validation scored)
  --fg-entrants-from [RUN ...]
                        other finished runs of the same frames, annuli and
                        search space whose finalists enter the final grid too
  --fg-curve {grid,path_a,off}
                        how the final grid's curve is read: the contrast
                        grid's S/N (grid, the default, the IDL predecessor's
                        aperture photometry unless --cg-snr says otherwise),
                        the stitched verify's (path_a), or no curve (off)
  --min-coverage F      for frames that hold NaN, such as beyond a detector's
                        edge: the fewest of the frames, as a fraction, that
                        must hold data at a position for a source to be
                        injected there and for the noise to sample it (default
                        0.5, RunConfig.min_coverage). The run writes
                        coverage.fits
  --inject-interp {linear,cubic,quintic}
                        how each injected stamp goes to its sub-pixel
                        position: linear, the IDL predecessor's bilinear
                        fshift, which spreads the stamp so an injected source
                        has 6 to 9 % less peak than a real one at a FWHM of
                        2.5 to 3 px, or a cubic or quintic spline (default the
                        reducer's, linear, RunConfig.inject_interp, which a
                        resume keeps)
  --sidelobes {farthest,clean,off}
                        the noise rings of the search, calibration,
                        validation, verify and candidates. off (the default)
                        skips the apertures within 1.5 FWHM of each injected
                        source and known companion, as every run before
                        2026-10-31 and the IDL did. farthest and clean also
                        leave out the ADI sidelobes of the sources and
                        companions, +/- the data's PA coverage, and the source
                        count keeps 4 apertures outside them. Where fewer than
                        4 are left, farthest takes the 4 farthest from the
                        source and clean the clean reduction's ring. On NEAR
                        this left 1 to 3 apertures inside 0.93" and one source
                        a draw. The contrast grid has its own ring (--cg-
                        sidelobe)
  --global-block        one parameter block for all nights
  --no-framesel
  --mean-sub {none,spatial,temporal,both,search}
                        the KLIP's mean subtraction before the projection:
                        none (the default, as every run before 2026-12-17 and
                        the IDL predecessor), spatial (each frame's mean over
                        the zone), temporal (the references' mean frame) or
                        both. search makes it a parameter of each block, one
                        of the four, searched with the rest. A resume keeps
                        the run's own
  --no-selection        no drop1/drop2 night-selection dims
  --max-drop MAX_DROP   drop slots of the partition selection (2 = IDL
                        drop1/drop2; more for nights x groups)
  --tag TAG
  --from-idl-setup RUN_SETUP_TXT
                        mirror an IDL run's settings (annulus, budget,
                        contrast, validation, TPE) for a matched Python run
  --opt-width           adaptive annuli: --ann-edges gives the first inner
                        edge; 'width' becomes a searched dim
  --width-range W0 W1
  --r-cap R_CAP         outer radius cap (px) for --opt-width
  --k-mode {search,scan_rescore,scan}
                        search: k_klip searched; scan/scan_rescore: per-eval
                        k-scan (k not searched)
  --k-scan-max K_SCAN_MAX
  --stitch-every STITCH_EVERY
                        running-stitch cadence (evals); 0 = annulus end only
  --verify              klip_tpe.verify report + limit curve after each
                        annulus
  --no-verify
  --verify-n-boot VERIFY_N_BOOT
  --param-verify        parameter-ensemble persistence stage (default: on when
                        per-night blocks exist)
  --no-param-verify
  --n-remeasure N       score each trial as the MEAN of N independent
                        injection draws (default 1). The objective's per-draw
                        scatter is ~0.9 S/N on typical data, so N=3 divides it
                        by sqrt(3) and roughly halves the optimism of the
                        reported best; see docs/BUDGET.md
  --score-floor S       the lowest score a trial takes (default 0). A trial's
                        score is the mean of its draws, and a mean below the
                        floor is recorded as the floor, with the mean beside
                        it. The draws keep their own scores, and the
                        calibration and the validation are not floored. TPE
                        ranks the trials, so a floor of 0 changes the search
                        only where most trials score below 0. off sets no
                        floor, as before 2026-11-01 and with --from-idl-setup
  --verify-snr {search,idl}
                        how the verify, the candidate search and param_verify
                        measure (default search: with the search's own S/N
                        under the run's rules, and every ring and map without
                        the pixel mask). idl measures as before 2026-11-01,
                        with the IDL verify's S/N (a Gaussian kernel, no
                        despike or radial band) and the pixel mask in the
                        search's rings alone, as --from-idl-setup does
  --ee-aperture {exact,whole}
                        how the injection models normalize their stamps in
                        their aperture (default exact: each pixel by its area
                        inside, as the star's flux is measured, so a source
                        carries the flux its contrast asks for). whole sums
                        the pixels whose centers lie inside, as runs made
                        before 2026-11-25 do. It matters only for a model
                        normalized inside a radius (--r-ee, a PSF library)
  --klip-eig-cut {relative,absolute}
                        the eigenvalue cut of the KL modes (default relative:
                        only the eigenvalues at or below the round-off floor
                        of the decomposition are dropped, whatever the data's
                        units). absolute drops those below 1e-6, as the IDL
                        predecessor and runs made before 2026-11-25 do, under
                        which frames of small values, such as a cube in units
                        of the star's peak, lose modes
  --klip-nan-fit {masked,zero}
                        how the KLIP fit treats NaN in the frames (default
                        masked: each target, zone by zone, on the pixels where
                        it and every one of its references hold data, the
                        zone's other pixels NaN for it). zero takes NaN as 0,
                        as runs made before 2026-11-28 do, which gives a
                        reference's NaN edge a step to 0 in the basis. Frames
                        without NaN get the same fit either way
  --snr-noise {on,off}  whether the S/N maps divide each image by its expected
                        noise from the residual frames' counts before the
                        matched filter (default on: the annuli'
                        best_noise.fits, the stitches'
                        klip_stitched_noise.fits, the tile-wise maps and the
                        live display). off takes one noise per radius alone,
                        as runs made before 2026-11-28 do, which reads false
                        features where few frames hold data
  --snr-min-coverage SNR_MIN_COVERAGE
                        least fraction of the residual frames that must hold
                        data at a pixel for the S/N maps to give it a value
                        (default 0.05, RunConfig.snr_min_coverage)
  --nw-var {data,all}   over which frames the noise-weighted combination takes
                        each pixel's variance (default data: the frames that
                        hold data at the pixel, when the frames hold NaN). all
                        takes it over every frame with NaN as 0, as runs made
                        before 2026-11-28 do, which weights up the edge pixels
                        of frames that cover a pixel in part. Frames without
                        NaN combine the same either way
  --frame-crop {on,off}
                        whether each reduction works on frames cropped to what
                        its zone needs, centered on the star by whole pixels,
                        and puts its images back in the full frame (default
                        on). Inside the zone the images are the full frames'
                        to float precision under the scipy rotation. off
                        reduces on the full frames, as runs made before
                        2026-12-01 do. A resume keeps the run's own
  --bin-tail {fold,keep}
                        what the binning does with a last bin of fewer than
                        half --bin frames (default fold: into the bin before
                        it where their span of parallactic angle stays within
                        the bin's limit, else the two bins' frames shared
                        evenly between them). keep leaves them a bin of their
                        own, a noisier frame in every target's model, as the
                        IDL predecessor, --from-idl-setup and runs made before
                        2026-12-15 do. A resume keeps the run's own
  --verify-position {given,peak}
                        where the verify, the final grid and the candidate
                        search read a source (default given: a known companion
                        or an injection at its given position, so its FAP
                        holds, and a candidate the blind search found at its
                        peak within FWHM/2, with its FAP over the field from
                        random-field theory). peak reads every source at its
                        peak within 1.5 px and corrects the field by the count
                        of resolution elements, as the IDL predecessor and
                        runs made before 2026-11-25 do. --verify-snr idl
                        implies peak
  --fmmf-fm-apertures   with --metric fmmf, each noise aperture takes a
                        forward model of its own, from a forward-model pass
                        with a source alone there, and a sample between two
                        apertures their two models weighted by azimuth, the
                        template a source there has where the PSF is not round
                        about the star. For the noise of the source's own
                        filter, turning its template (the default) is exact
                        where the noise is round about the star, this where
                        the noise changes as the PSF does. It costs a pass per
                        aperture, about 2 pi r / FWHM per source, on every
                        image the metric scores (default off)
  --n-sources N [N ...]
                        injected sources per annulus, the last value repeating
                        (default: klip-tpe's rule by the annulus' outer edge,
                        and 0 asks for the rule in that annulus). The cap that
                        keeps each source's noise ring clean still applies,
                        and the log says when it binds
  --min-r-fwhm X        no injection inside X FWHM of the star, in every stage
                        (default 1.5). On NEAR 1.0 FWHM is 1.0 lambda/D to
                        half a percent
  --n-pv N_PV
  --pv-divmin PV_DIVMIN
  --candidates          blind candidate search on the running/final stitch
  --write-setup-files
  --no-setup-files
  --legacy-stitch       equal-weight stitch, no contrast-curve seam trim
  --batch BATCH         trials in flight at once. 'auto' (the default for a
                        new run) starts at 16 and adjusts the number every 25
                        trials between 8 and 64, from how long the main thread
                        waited for the oldest trial and how idle the workers
                        were, and the trajectory then depends on the machine's
                        timing (klip-tpe reproduce reproduces such a run from
                        its records). A number stays as set, 1 for one trial
                        at a time. TPE proposes from a posterior a few trials
                        old, which changes the search's trajectory. A run
                        keeps its batch across resumes, and klip-tpe resume
                        --batch changes it
  --batch-mode {pipeline,sync}
                        with --batch: send the next proposal as soon as the
                        oldest trial is in (pipeline, the default), or propose
                        whole batches from one posterior and wait for all of a
                        batch (sync)
  --score-threads N     with trials in flight on parallel workers, the most
                        reduction threads that score their draws at once
                        (default 0, no cap). Where the trials are cheap, many
                        threads scoring at once keep the main thread waiting
                        for the interpreter before it can propose the next
                        trial. A cap changes no score, and the log's main-
                        process lines show the threads' wait for a slot. klip-
                        tpe resume --score-threads changes it
  --edge-padding {between,all}
                        pad annulus edges only where two annuli meet (between,
                        the default) or on every edge including the innermost
                        and outermost (all, as the IDL does)
  --stitch-blend {mosaic,own,weighted}
                        how the stitch treats an edge two annuli share.
                        mosaic: a 2 px band on each side, each pixel weighted
                        by each annulus' response to a point source over its
                        noise variance there, the responses measured at the
                        end by injecting sources across the band (the radio
                        linear mosaic). own: each pixel from the annulus whose
                        tile holds it, as pyKLIP and VIP assign pixels to
                        zones. weighted: the band blended by 1/sigma^2 per
                        annulus, which can give the last 2 px of a tile to a
                        neighbor that keeps none of a source there (default:
                        mosaic)
  --stitch-injections {all,own}
                        what the final stitch's injected images hold. all:
                        each annulus' winner reduced once more with every
                        annulus' validation sources, so the final verify
                        measures each source on the injected twin of the
                        stitch, whichever tiles its footprint takes. own: each
                        annulus' validated image, with its own sources only
                        (default: all)
  --overlap-pads        pad the stitch's tile edges between overlapping annuli
                        (--ann-extra), as runs saved before 2026-11-03 did.
                        Such an edge lies inside both zones, and by default
                        the tiles meet sharply there
  --no-overlap-pads     no pads between overlapping annuli, the default for a
                        new run
  --display             live display: per-eval step panels, books, progress
                        movie (default on)
  --no-display
  --display-every DISPLAY_EVERY
                        render cadence in evaluations
  --pdf-every PDF_EVERY
                        write annulusNN/eval_NNNN_panel.pdf every N
                        evaluations and at each annulus' last (0 = none,
                        forced ones included). One due while a panel is being
                        drawn goes with the next panel drawn, so the run never
                        waits for them. klip-tpe render --pdf-every N draws
                        them all afterwards
  --pdf-force-every N   draw the step PDF every N evaluations even while
                        another panel is being drawn, as each annulus' last
                        always is, so a run faster than its PDFs still has
                        those (0 = none forced). One waits for the panel being
                        drawn, and the next is forced only once it is drawn
  --movie-every MOVIE_EVERY
                        rebuild annulusNN/progress.gif + .mp4 every N
                        evaluations (default: --pdf-every; 0 = annulus end
                        only)
  --show [SHOW]         live panel on screen: --show (a matplotlib window),
                        --show inline (update a Jupyter output cell in place),
                        --show auto (inline inside a notebook, window
                        otherwise)
  --aliens              play the IDL launch movie during the first calibration
                        (+ intro.gif)
  --window-scale WINDOW_SCALE
                        live window size as a fraction of the 1850x990 panel
                        (1.0 = the IDL window, 1:1 pixels), shrunk to fit a
                        smaller screen; the window keeps this size
  --stitch-scale {radial,tile,one}
                        how the stitched image cells are scaled: radial (the
                        default) puts the stitch's noise on one power law in
                        radius, tile divides each annulus by its own sigma,
                        one draws one stretch; the S/N cells are the stitch's
                        own
  --no-fm-curve         skip the KLIP-FM cross-check curve after each annulus
                        (A 9.1)
  --fm-preview          live KLIP-FM preview at each new best (A 9.3, one
                        extra reduction per new best, made in the background
                        during a search on parallel workers). Default on
  --no-fm-preview
  --no-liveness-check   skip the pre-flight that moves each searched reduction
                        dimension alone and warns when one changes nothing
                        (klip_tpe.liveness; ~1 + ndim reductions, new runs
                        only)
  --strict-liveness     stop before the first evaluation when the pre-flight
                        finds a dimension that changes nothing, instead of
                        warning

generic cubes (--instrument generic / klip-tpe generic):
  --cube CUBE [CUBE ...]
                        registered cube(s), (n, ny, nx) FITS; one per
                        partition
  --angles ANGLES [ANGLES ...]
                        derotation angles FITS (one per cube; CCW to North-up)
  --psf PSF [PSF ...]   generic: off-axis PSF template FITS (one, or one per
                        cube); nomic: airy (default) | frame | gaussian
  --ref-cube REF_CUBE [REF_CUBE ...]
                        PSF-reference cube(s) for RDI/ARDI (one per cube)
  --names NAMES [NAMES ...]
                        partition names (default: cube file stems)
  --star-flux STAR_FLUX [STAR_FLUX ...]
                        star flux per cube, in the science frames' own units
                        and in the template's normalization aperture; omit it
                        and the contrast axis is in template units
  --pxscale PXSCALE     arcsec / px. generic: the cubes' scale. near: the
                        plate scale the pixel constants follow (lambda/D, the
                        FWHM). A new run takes 0.0445, the scale of the 2026
                        astrometry. A run keeps the scale it was made with
                        (run_setup.json), and one made before 2026-11-01,
                        which did not record it, 0.0456
  --lam LAM             wavelength (m)
  --diam DIAM           aperture diameter (m) for lambda/D
  --angle-sign ANGLE_SIGN
                        -1 flips the derotation-angle sign
  --crop-half CROP_HALF
                        crop to 2h+1 px around --center (generic default: full
                        frame; nomic default: 75)
  --center CENTER CENTER
                        star pixel (x y); default: array center
  --wv-index WV_INDEX   channel of a 4-d IFS cube
  --no-tags             no data-derived frame-quality tags (no frame
                        selection)
  --forbidden-pa PA HALFWIDTH
                        near / generic / ales: no injection within HALFWIDTH
                        deg of position angle PA (a known companion's azimuth,
                        a disk, a line through the star); may repeat
  --mask-line PA HALFWIDTH
                        near / generic / ales: leave the pixels within
                        HALFWIDTH px of the line through the star at position
                        angle PA (both sides) out of the noise apertures; may
                        repeat. Pair it with --forbidden-pa on the same PA and
                        PA+180, so injections stay off it too

LBTI/ALES (--instrument ales):
  --ales-dataset NAME   a public ALES data set in the release layout,
                        downloaded once into $KLIP_TPE_DATA
                        (klip_tpe.datasets: lbti_ales_mwc758), one partition
                        per night and wavelength group, in place of --root
  --ales-nights NIGHT [NIGHT ...]
                        with --ales-dataset: the nights to load, as dates
                        (20191114) or labels (n1), all by default
  --ales-target NAME    prefix of the product files under --root
                        (NAME_cube_cen_clean.fits ...; default TARGET)
  --ales-ref NAME       reference star whose products sit beside the target's
                        (e.g. REF): its group means become each group's RDI
                        library (default: none, RDI off)
  --ales-reflib         search the reference star as a library: nkeep_psfref,
                        the reference means most correlated with each target
                        frame, searched from 0 (plain ADI, to the bit) to the
                        whole pool, on top of the ADI references (needs
                        --ales-ref)
  --ales-ref-bin N      the reference star's frames in consecutive means of N
                        before anything else (default 5; 1 = every frame)
  --ales-reflib-science {all,searched}
                        the science pool of the searched library: every frame
                        the ADI rule admits (default) or a searched count too,
                        nkeep_altroll, whose 0 is pure RDI
  --ales-sdi            ADI, SDI and RDI in one KLIP step: the other groups'
                        frames, rescaled to each group's wavelength, join its
                        library as a pool; nkeep_sdi (the rows most correlated
                        with each target frame among those the displacement
                        rule admits) is searched from 0 (no SDI) to --ales-
                        sdi-cap. A reference star given (--ales-ref) is the
                        library's third pool, searched. nkeep_sdi =
                        nkeep_psfref = 0 is plain ADI, to the bit
  --ales-sdi-cap N      most-correlated SDI rows a target frame may take, the
                        top of nkeep_sdi (default 100; the per-target cost
                        grows with the square of the basis)
  --ales-sdi-lenders {all,selected}
                        which groups lend SDI rows: every group, excluded ones
                        too (default), or only the groups the configuration
                        includes
  --ales-groups N       wavelength groups over the usable channels, equally
                        spaced in ln(lambda) (default 20; 15 = one R = 40
                        resolution element each)
  --ales-channels C0 C1
                        first and last usable channel, inclusive (default 6
                        88)
  --ales-only gNN [gNN ...]
                        load these groups only (checks and short runs)
  --ales-max-excluded N
                        the group flags may switch off at most N groups; a
                        proposal past that has groups switched back on,
                        nearest --ales-prefer-um first (default 10; -1 = no
                        bound)
  --ales-prefer-um UM   wavelength the group bound restores groups towards
                        (default 3.7)
  --ales-representative gNN
                        the group whose FWHM and matched filter stand for the
                        combined image (default: the group at the mean
                        wavelength)
  --ales-angle-offset DEG
                        added to LBT_PARA once: the derotation is CCW by
                        LBT_PARA + this (default 180)
  --ales-tag-r-in PX    inner radius of the frame-quality tags' annulus
                        (default 2 spaxels: the star's core and halo; 6, the
                        generic default, is background-dominated here)
  --ales-cache DIR      directory for the group cubes as .npy, written once
                        and read back after (a group mean reads the whole
                        cube, which may sit on a slow volume)
  --ales-selection {binary,two_slot}
                        group flags: one 0/1 dimension per group (default) or
                        --max-drop drop slots

pyNOMIC (--instrument nomic):
  --obj OBJ [OBJ ...]   pyNOMIC object name(s) (the <obj>_NOMIC_*.npz prefix)
  --frames FRAMES       frame directory under the working dir (masked |
                        aligned)
  --binned              use pyNOMIC's <obj>_NOMIC_binned_evaluated.npz frames
  --pre-bin PRE_BIN     mean-bin every N frames at load time (memory)
  --parang-sign PARANG_SIGN
                        -1 flips the parallactic-angle sign
  --truenorth TRUENORTH
  --fwhm-px FWHM_PX     override the FWHM (default: Airy fit / 1.028 l/D)
  --name NAME           partition-name prefix (default: --obj)
  --r-ee R_EE           core radius (px) for the frame PSF normalization (1.5
                        l/D)
  --groups GROUPS [GROUPS ...]
                        image groups as partitions: 'auto' (pyNOMIC's star-
                        position split), JD split times, or @file with one
                        integer label per frame; default: no grouping
                        (partitions = chop states)
  --group-min-frames GROUP_MIN_FRAMES
                        groups with fewer frames are left out
  --group-smooth GROUP_SMOOTH
                        smoothing kernel (frames) of the auto split
```

## `klip-tpe near`

```
usage: klip-tpe near [-h] [--instrument {near,nomic,generic,ales}]
                     [--root ROOT [ROOT ...]] [--cube CUBE [CUBE ...]]
                     [--angles ANGLES [ANGLES ...]] [--psf PSF [PSF ...]]
                     [--ref-cube REF_CUBE [REF_CUBE ...]]
                     [--names NAMES [NAMES ...]]
                     [--star-flux STAR_FLUX [STAR_FLUX ...]]
                     [--pxscale PXSCALE] [--lam LAM] [--diam DIAM]
                     [--angle-sign ANGLE_SIGN] [--crop-half CROP_HALF]
                     [--center CENTER CENTER] [--wv-index WV_INDEX]
                     [--no-tags] [--forbidden-pa PA HALFWIDTH]
                     [--mask-line PA HALFWIDTH] [--ales-dataset NAME]
                     [--ales-nights NIGHT [NIGHT ...]] [--ales-target NAME]
                     [--ales-ref NAME] [--ales-reflib] [--ales-ref-bin N]
                     [--ales-reflib-science {all,searched}] [--ales-sdi]
                     [--ales-sdi-cap N] [--ales-sdi-lenders {all,selected}]
                     [--ales-groups N] [--ales-channels C0 C1]
                     [--ales-only gNN [gNN ...]] [--ales-max-excluded N]
                     [--ales-prefer-um UM] [--ales-representative gNN]
                     [--ales-angle-offset DEG] [--ales-tag-r-in PX]
                     [--ales-cache DIR] [--ales-selection {binary,two_slot}]
                     [--nights NIGHTS [NIGHTS ...]]
                     [--backend {klip,pyklip,vip}]
                     [--rotate {auto,scipy,opencv}] [--obj OBJ [OBJ ...]]
                     [--frames FRAMES] [--binned] [--pre-bin PRE_BIN]
                     [--parang-sign PARANG_SIGN] [--truenorth TRUENORTH]
                     [--fwhm-px FWHM_PX] [--name NAME] [--r-ee R_EE]
                     [--groups GROUPS [GROUPS ...]]
                     [--group-min-frames GROUP_MIN_FRAMES]
                     [--group-smooth GROUP_SMOOTH] [--max-frames MAX_FRAMES]
                     [--workers WORKERS] [--pool {auto,processes,threads}]
                     [--threads-per-job THREADS_PER_JOB]
                     [--job-thread-scale JOB_THREAD_SCALE]
                     [--gpu-share GPU_SHARE] [--gpu-place {side,whole,split}]
                     [--gpu-queue GPU_QUEUE]
                     [--gpu-adapt-every GPU_ADAPT_EVERY]
                     [--gpu-workers GPU_WORKERS] [--gpu-device GPU_DEVICE]
                     [--weighting {equal,sqrt_texp}]
                     [--partition-combine {coverage,inverse_variance,scalar}]
                     [--fast] [--klip-gram {target,zone}] [--no-library]
                     [--no-clean-subtract] [--ladder-pair]
                     [--n-min-ref N_MIN_REF] [--ref-frac REF_FRAC]
                     [--bin-min N] [--bin-max N] [--known RHO PA]
                     [--psflib DIR] [--north {files,constant}]
                     [--cube-name NAME] [--drop-frames NIGHT:INDEX[,INDEX...]]
                     [--subtract-sources FILE] [--subtract-line FILE]
                     [--inject-sources FILE] [--metric {mawet,fmmf}]
                     [--declip-isolated | --no-declip-isolated]
                     [--run-dir RUN_DIR]
                     [--ann-edges ANN_EDGES [ANN_EDGES ...]]
                     [--ann-extra IN:OUT [IN:OUT ...]]
                     [--n-iter N_ITER [N_ITER ...]]
                     [--n-init N_INIT [N_INIT ...]] [--mode {tpe,random,grid}]
                     [--blocks BLOCKS] [--tpe-density {binned,exact}]
                     [--seed SEED] [--contrast0 CONTRAST0]
                     [--use-contrast USE_CONTRAST [USE_CONTRAST ...]]
                     [--cmax-cal CMAX_CAL] [--k-max K_MAX] [--n-top N_TOP]
                     [--n-valid N_VALID] [--n-rescore N]
                     [--validation-dedup {image,vector}] [--n-final K]
                     [--n-final-draws M] [--contrast-grid {grid,random,off}]
                     [--cg-pa N] [--cg-samples N] [--cg-step FWHM]
                     [--cg-target SNR] [--cg-precision F]
                     [--cg-snr {aperture,matched}]
                     [--cg-aperture {exact,whole}]
                     [--cg-sidelobe {off,rotation,fixed}]
                     [--cg-sidelobe-fwhm FWHM] [--final-grid {on,off}]
                     [--fg-pa N] [--fg-step FWHM] [--fg-cover FWHM] [--fg-z Z]
                     [--fg-sweeps N] [--fg-finalists N]
                     [--fg-entrants-from [RUN ...]]
                     [--fg-curve {grid,path_a,off}] [--min-coverage F]
                     [--inject-interp {linear,cubic,quintic}]
                     [--sidelobes {farthest,clean,off}] [--global-block]
                     [--no-framesel]
                     [--mean-sub {none,spatial,temporal,both,search}]
                     [--no-selection] [--max-drop MAX_DROP] [--tag TAG]
                     [--from-idl-setup RUN_SETUP_TXT] [--opt-width]
                     [--width-range W0 W1] [--r-cap R_CAP]
                     [--k-mode {search,scan_rescore,scan}]
                     [--k-scan-max K_SCAN_MAX] [--stitch-every STITCH_EVERY]
                     [--verify] [--no-verify] [--verify-n-boot VERIFY_N_BOOT]
                     [--param-verify] [--no-param-verify] [--n-remeasure N]
                     [--score-floor S] [--verify-snr {search,idl}]
                     [--ee-aperture {exact,whole}]
                     [--klip-eig-cut {relative,absolute}]
                     [--klip-nan-fit {masked,zero}] [--snr-noise {on,off}]
                     [--snr-min-coverage SNR_MIN_COVERAGE]
                     [--nw-var {data,all}] [--frame-crop {on,off}]
                     [--bin-tail {fold,keep}] [--verify-position {given,peak}]
                     [--fmmf-fm-apertures] [--n-sources N [N ...]]
                     [--min-r-fwhm X] [--n-pv N_PV] [--pv-divmin PV_DIVMIN]
                     [--candidates] [--write-setup-files] [--no-setup-files]
                     [--legacy-stitch] [--batch BATCH]
                     [--batch-mode {pipeline,sync}] [--score-threads N]
                     [--edge-padding {between,all}]
                     [--stitch-blend {mosaic,own,weighted}]
                     [--stitch-injections {all,own}] [--overlap-pads |
                     --no-overlap-pads] [--display] [--no-display]
                     [--display-every DISPLAY_EVERY] [--pdf-every PDF_EVERY]
                     [--pdf-force-every N] [--movie-every MOVIE_EVERY]
                     [--show [SHOW]] [--aliens] [--window-scale WINDOW_SCALE]
                     [--stitch-scale {radial,tile,one}] [--no-fm-curve]
                     [--fm-preview] [--no-fm-preview] [--no-liveness-check |
                     --strict-liveness]

options:
  -h, --help            show this help message and exit
  --instrument {near,nomic,generic,ales}
                        near: NEAR campaign tree under --root; nomic: pyNOMIC
                        working directory under --root; generic: any
                        registered cube (--cube/--angles/--psf ...); ales: an
                        LBTI/ALES reduction's products under --root,
                        wavelength groups as partitions
  --root ROOT [ROOT ...]
                        NEAR: data root. nomic: pyNOMIC working directory (one
                        per --obj, or one for all). generic: optional base
                        directory for the run directory. ales: the reduction's
                        products directory, read only (the run goes to --run-
                        dir), or --ales-dataset
  --nights NIGHTS [NIGHTS ...]
  --backend {klip,pyklip,vip}
                        PSF-subtraction engine: built-in annular KLIP
                        (default), pyKLIP or VIP (must be installed)
  --rotate {auto,scipy,opencv}
                        the library a new run rotates its frames with: auto
                        (default, or KLIP_TPE_ROTATE): OpenCV 5 when
                        installed, about 5x faster, else scipy. A resumed run
                        keeps the one it recorded
  --max-frames MAX_FRAMES
                        use only the first N frames per night (tests)
  --workers WORKERS     worker budget, the threads the jobs running together
                        may use: 'auto' (default) = one per physical core,
                        less --threads-per-job for each card's lane under
                        --gpu-place side, 'all' = every logical CPU (hardware
                        threads included; 'auto' before 2026-10-27), an
                        integer pins it, -k = one per physical core less k
  --pool {auto,processes,threads}
                        how the budget is spent: forked worker processes
                        (default; the IDL bridges) or threads
  --threads-per-job THREADS_PER_JOB
                        threads per partition job on average (default 2, 4
                        before 2026-10-27). The pool gets workers / threads-
                        per-job processes, never fewer than min(workers, 2 x
                        partitions). A job expected to take long gets up to
                        --job-thread-scale times as many and a light one 1
  --job-thread-scale JOB_THREAD_SCALE
                        most threads a job expected to take long gets, as a
                        multiple of --threads-per-job (default 4). The jobs
                        running together can then hold well over --workers
                        threads. On a machine other users share, 2 or 1 holds
                        the load nearer --workers. The images do not depend on
                        it
  --gpu-share GPU_SHARE
                        whether each card (an NVIDIA GPU, through
                        klip_tpe.gpu_reducer) takes part, under --gpu-place
                        side, where any number above 0 turns it on. Under
                        whole, the percentage of the search's trials each card
                        reduces, the rest on the CPU workers, or of their
                        injected draws under split. 'auto' (the default for a
                        new run, where Linux shows a card and the module is
                        there, else 0): start at 50 of the trials (12 of the
                        draws under split) and re-balance every --gpu-adapt-
                        every trials from the work the cards and the CPU
                        workers do a second at full load, the jobs weighed by
                        their estimated cost, so that they keep pace (under
                        split: from the jobs, so that they finish the trials'
                        jobs together). A number, or one per card (12,8),
                        stays as set. A run keeps its share, and each trial's,
                        across resumes (card.json, the checkpoint)
  --gpu-place {side,whole,split}
                        where the search's trials go with a card. 'side' (the
                        default for a new run): each card a lane of its own
                        beside the CPU workers', keeping --gpu-queue trials
                        queued and asking for its next as it scores one, from
                        every trial scored so far, so the CPU workers' trials
                        go out and come in as they would with no card, and a
                        run with a card is never slower than the CPU alone.
                        Outside the search the card takes a job waiting for
                        the CPU workers whenever it has a worker free, the
                        validation's and the final grid's among them, and the
                        CPU workers back up what it still holds once they run
                        out of work (since 2026-12-08, card_jobs.jsonl).
                        'whole' (the default from 2026-11-29 to 2026-12-06):
                        each trial, clean reduction and all, to one card or to
                        the CPU workers, by the share and the hash of the
                        trial's tag. 'split': each trial sends a card its
                        share of its injected draws, lowest hash of the
                        evaluation, the draw and the night first, and its
                        clean reduction stays on the CPU, as runs started
                        before 2026-11-29 do. A run keeps its placement across
                        resumes (card.json, the checkpoint), and a change
                        starts the automatic share again
  --gpu-queue GPU_QUEUE
                        trials each card's lane keeps queued under --gpu-place
                        side. 'auto' (the default for a new run): start at 2,
                        one on the card and one waiting, and every 25 trials
                        queue one more when the card sat idle with nothing of
                        its own to do 10 % of the time or more, up to 8, and
                        one fewer when it was idle 2 % or less with a trial
                        and a half's jobs to spare. A number stays as set (2
                        before 2026-12-08). A run keeps its setting
                        (card.json)
  --gpu-adapt-every GPU_ADAPT_EVERY
                        trials between two re-balances of --gpu-share auto
                        under --gpu-place whole or split (default 25)
  --gpu-workers GPU_WORKERS
                        worker processes on each card (default 1, 3 before
                        2026-11-29, and a run keeps its number). Without MPS
                        the card runs their kernels in turns, so a second
                        worker only overlaps a job's host steps, which can pay
                        at large bins. At bin 1 one worker was fastest, and
                        each worker holds 1/N of the card's memory
  --gpu-device GPU_DEVICE
                        the card the card workers use, as CUDA_VISIBLE_DEVICES
                        takes it: an index in CUDA's order or a UUID (nvidia-
                        smi -L). Several, as 0,1, or 'all' use every card
                        named, each with its own workers and share. Default:
                        what the run has been using (card.json), else
                        CUDA_VISIBLE_DEVICES, which is then recorded, so a
                        resume keeps the card
  --weighting {equal,sqrt_texp}
  --partition-combine {coverage,inverse_variance,scalar}
                        how the partitions' images are combined
                        (RunConfig.partition_combine). 'coverage' (the default
                        for new runs) weights each partition at each pixel by
                        the fraction of its residual frames with data there,
                        so a partition's coverage edge draws no line and
                        frames without NaN combine as before, but where a turn
                        brings in a frame's corner. 'inverse_variance' weights
                        it by its frames there over its noise per frame, which
                        also weights partitions without NaN and can favor an
                        over-subtracted one. 'scalar' takes one weight per
                        partition, as runs made before 2026-11-28 do.
                        --weighting multiplies in. A resumed run keeps its
                        own, and rereduce, elect and rescore take it for their
                        reductions
  --fast                single-basis KLIP (angsep/anglemax not searched)
  --klip-gram {target,zone}
                        how the per-target KLIP forms each target's reference
                        covariance. 'target' (default) works from its
                        references' pixels and forms all modes. 'zone' reads
                        it off one Gram matrix per zone and projects the
                        target without forming the modes, the same KLIP to
                        float64 rounding but not to the bit, and about twice
                        as fast per target at small bins. A run keeps the mode
                        it was started or last resumed with (its
                        klip_gram.json) unless this is given
  --no-library
  --no-clean-subtract
  --ladder-pair         two-source annulus: use the pre-2026-09-05 two-rung
                        radial ladder instead of both sources at the annulus'
                        area-weighted mid radius (only to reproduce older IDL
                        runs)
  --n-min-ref N_MIN_REF
  --ref-frac REF_FRAC
  --bin-min N           generic / ales: floor of the temporal bin, as a
                        projection (MinBinGuard): a draw below it is evaluated
                        at N frames per bin. Cost, not correctness: on a long
                        sequence bin 1 costs tens of times more than bin 5
                        (default 1 = no floor)
  --bin-max N           generic / ales: top of the searched temporal-bin
                        range, frames per bin (default: ales 30, generic
                        nframes / 8). A winner sitting on it
                        (distance_to_bounds bin = 0) wants it higher
  --known RHO PA
  --psflib DIR          near: the PSF library's directory (default
                        ROOT/psflib), e.g. psflib_v2. Recorded in
                        run_setup.json and kept on resume, extend and rereduce
                        when not typed
  --north {files,constant}
                        near: each frame's true north at derotation and in the
                        injection azimuth. files (a new run's default): each
                        night's AB_truenorth_clean.txt, one number per frame,
                        where there is one, else 36.5 deg. constant: 36.5 deg
                        for every frame. Recorded in run_setup.json with each
                        file's SHA-1. resume, extend and rereduce keep the
                        run's own and refuse a recorded file that is gone or
                        has changed. A run made before 2026-11-01 used 36.5
  --cube-name NAME      near: the cube read in each night's directory (default
                        AB_cube_skysub_cen_clean.fits, or AB_cube_crop150.fits
                        where only that is there), e.g. a reduction's
                        AB_cube_skysub_cen_clean_abline.fits. Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --drop-frames NIGHT:INDEX[,INDEX...]
                        near: frames left out of a night at load, before the
                        frame tags, the frame cut, binning and the injections
                        see them: the night (n4 or 4), a colon and the frames'
                        indices in the night's cube, counted from 0, e.g.
                        n4:551. It may repeat, and 'none' drops nothing (on
                        rereduce, in place of the run's list). Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --subtract-sources FILE
                        point sources taken out of every frame once, at load:
                        one per line, rho (arcsec), PA (deg) and contrast,
                        each injected with the negative of its contrast by the
                        injection code, so placement, true north, center, flux
                        unit and throughput are a draw's. Every reduction sees
                        the edited frames, the KLIP-FM model cube does not.
                        Recorded in the run's checkpoint, and kept on resume
                        and extend when not typed
  --subtract-line FILE  a line through the star taken out of every frame once,
                        at load, from a node file: 'pa', 'step' (px) and
                        optional 'rho_max' lines, then |s| (arcsec) with the
                        ridge's peak contrast on each half-line. The chain is
                        a source every step px from the first node to rho_max
                        (default the crop edge), each at a(s) step / L, with L
                        the injection PSF's line integral; as --subtract-
                        sources otherwise (klip-tpe fit-chain --line-nodes
                        writes such a file)
  --inject-sources FILE
                        point sources added to every frame once, at load,
                        after any subtraction: one per line, rho (arcsec), PA
                        (deg) and contrast, by the code a draw's injection
                        uses, e.g. planets put on a line to see what its
                        subtraction does to them. Every reduction sees them,
                        the KLIP-FM model cube does not. Recorded in the run's
                        checkpoint, and kept on resume and extend when not
                        typed
  --metric {mawet,fmmf}
                        detection metric: 'mawet' (default) filters with the
                        injection PSF; 'fmmf' forward-models that PSF through
                        each configuration's own subtraction and filters with
                        the result (klip_tpe.fmmf)
  --declip-isolated     the despike before the matched filter spares a pixel
                        whose neighbors stand out with it, such as an
                        undersampled core, and still replaces a hot pixel (the
                        default for a new run). A command on a run takes the
                        run's own rule, and resume, extend and reproduce
                        refuse another
  --no-declip-isolated  despike as the IDL predecessor does, as runs made
                        before 2026-11-29 did (the default of compare, replay
                        and --from-idl-setup)
  --run-dir RUN_DIR     output directory (default:
                        <root>/comb/opt/run_YYYYMMDD_HHMMSS, the IDL layout;
                        generic and ales: ./runs/run_...)
  --ann-edges ANN_EDGES [ANN_EDGES ...]
  --ann-extra IN:OUT [IN:OUT ...]
                        annuli beside those of --ann-edges, each IN:OUT px,
                        which may overlap them, e.g. 6.85:16.16 16.16:25.47.
                        All are numbered by center and searched, validated and
                        verified over their own zones. Where annuli overlap,
                        the stitch takes each radius from the annulus with the
                        nearest center (their tiles, in final_results.json and
                        klip_stitched_params.txt). The per-annulus lists of
                        --n-iter, --n-init, --n-sources and --use-contrast
                        follow the numbering by center. The first three repeat
                        their last entry past their end, and an annulus past
                        the end of --use-contrast is calibrated
  --n-iter N_ITER [N_ITER ...]
  --n-init N_INIT [N_INIT ...]
  --mode {tpe,random,grid}
  --blocks BLOCKS       TPE density model: univariate (default; the IDL
                        reference) | partitions | full
  --tpe-density {binned,exact}
                        how a TPE proposal sums its univariate densities.
                        binned (the default) gathers the samples on a grid, at
                        the same cost at any history. exact sums over every
                        sample, at a cost that grows with the history. They
                        give the same proposal but where two candidates differ
                        by less than the grid's error, 1e-5 of a density
                        typically
  --seed SEED
  --contrast0 CONTRAST0
  --use-contrast USE_CONTRAST [USE_CONTRAST ...]
                        forced contrast per annulus, in the annuli's order (by
                        center with --ann-extra). 0 calibrates that annulus,
                        and so does every annulus past the end of the list.
                        Unlike --n-iter, the list does not repeat its last
                        entry
  --cmax-cal CMAX_CAL
  --k-max K_MAX
  --n-top N_TOP
  --n-valid N_VALID
  --n-rescore N         fresh trials for the elected winner, whose median is
                        then its validated score (default --n-valid, 0 with
                        --from-idl-setup). The election picks the largest of
                        noisy medians, so the winner's median on its own draws
                        is high. A lone candidate is not re-scored. 0 reports
                        the election's median, as the IDL does
  --validation-dedup {image,vector}
                        how validation candidates must differ. With image (the
                        default) a configuration whose clean image equals an
                        earlier candidate's is skipped for the next. With
                        vector (the default with --from-idl-setup) only the
                        parameter vectors must differ, as in the IDL
  --n-final K           a final round for a sharper election (default 0, off).
                        The K candidates with the largest validated medians
                        are scored on --n-final-draws common draws, the same
                        injections for each, and the largest median there is
                        elected. On common draws the candidates' scores move
                        together, so their medians' differences scatter far
                        less than on draws of their own. The run's own random
                        draws are untouched. A run with the final-image grid
                        on (--final-grid, the default) leaves it to that
                        stage, whose election replaces it
  --n-final-draws M     common draws of the final round (default 200)
  --contrast-grid {grid,random,off}
                        the contrast curve after validation (default grid).
                        One injected source per reduction at the winner
                        config, on a grid of separations and position angles
                        (grid) or at random positions (random), each iterated
                        on its contrast to the target S/N. The noise rings
                        leave out the source, the known companions and their
                        ADI sidelobes. off skips it
  --cg-pa N             position angles per separation (default 12)
  --cg-samples N        positions with --contrast-grid random (default 96)
  --cg-step FWHM        separation step of the grid in FWHM (default 1)
  --cg-target SNR       target S/N of the grid (default 5)
  --cg-precision F      how close to the target a position must come, as a
                        fraction of it (default 0.1)
  --cg-snr {aperture,matched}
                        the grid's S/N: the IDL contrast generators' aperture
                        photometry at the injected position (aperture, the
                        default) or the run's matched-filter Mawet S/N
                        (matched)
  --cg-aperture {exact,whole}
                        how the grid's aperture S/N sums an aperture: each
                        pixel by its exact area inside it, as the IDL contrast
                        generators' aper /exact (exact, the default), or the
                        whole pixels whose centers lie inside, as runs made
                        before 2026-11-25 do (whole), whose count moves with
                        the sub-pixel position
  --cg-sidelobe {off,rotation,fixed}
                        the grid's noise ring. off (the default) skips the
                        apertures within 1.5 FWHM of the source and the known
                        companions, as the IDL contrast generators skip the
                        source and the aperture each side. rotation also
                        leaves out the arc the field rotation sweeps, capped
                        by anglemax and never under --cg-sidelobe-fwhm of arc,
                        and fixed that width alone
  --cg-sidelobe-fwhm FWHM
                        the sidelobes' least half-width, in FWHM of arc
                        (default 2)
  --final-grid {on,off}
                        the final-image grid after the searches (default on).
                        Each annulus' finalists, the configurations its
                        validation scored, are elected again on single
                        injections measured on the stitch with the other
                        annuli at their current winners, and the elected
                        winners' curve on a second grid becomes the run's
                        contrast_curve.txt. It replaces --n-final
  --fg-pa N             position angles per separation of the final grid
                        (default 12)
  --fg-step FWHM        the widest radial band of a tile per separation of the
                        final grid, in FWHM (default 1). Each tile has an odd
                        number of separations, at least 3
  --fg-cover FWHM       how far beyond an annulus' part of the stitch a point
                        still counts toward its election, in FWHM (default
                        0.5)
  --fg-z Z              how many standard errors a finalist's mean paired gain
                        must exceed to replace the winner (default 2)
  --fg-sweeps N         sweeps of the election at most, inner to outer and
                        back (default 2)
  --fg-finalists N      each run's finalists per annulus, its winner and its
                        best by validated score (default 0, every
                        configuration its validation scored)
  --fg-entrants-from [RUN ...]
                        other finished runs of the same frames, annuli and
                        search space whose finalists enter the final grid too
  --fg-curve {grid,path_a,off}
                        how the final grid's curve is read: the contrast
                        grid's S/N (grid, the default, the IDL predecessor's
                        aperture photometry unless --cg-snr says otherwise),
                        the stitched verify's (path_a), or no curve (off)
  --min-coverage F      for frames that hold NaN, such as beyond a detector's
                        edge: the fewest of the frames, as a fraction, that
                        must hold data at a position for a source to be
                        injected there and for the noise to sample it (default
                        0.5, RunConfig.min_coverage). The run writes
                        coverage.fits
  --inject-interp {linear,cubic,quintic}
                        how each injected stamp goes to its sub-pixel
                        position: linear, the IDL predecessor's bilinear
                        fshift, which spreads the stamp so an injected source
                        has 6 to 9 % less peak than a real one at a FWHM of
                        2.5 to 3 px, or a cubic or quintic spline (default the
                        reducer's, linear, RunConfig.inject_interp, which a
                        resume keeps)
  --sidelobes {farthest,clean,off}
                        the noise rings of the search, calibration,
                        validation, verify and candidates. off (the default)
                        skips the apertures within 1.5 FWHM of each injected
                        source and known companion, as every run before
                        2026-10-31 and the IDL did. farthest and clean also
                        leave out the ADI sidelobes of the sources and
                        companions, +/- the data's PA coverage, and the source
                        count keeps 4 apertures outside them. Where fewer than
                        4 are left, farthest takes the 4 farthest from the
                        source and clean the clean reduction's ring. On NEAR
                        this left 1 to 3 apertures inside 0.93" and one source
                        a draw. The contrast grid has its own ring (--cg-
                        sidelobe)
  --global-block        one parameter block for all nights
  --no-framesel
  --mean-sub {none,spatial,temporal,both,search}
                        the KLIP's mean subtraction before the projection:
                        none (the default, as every run before 2026-12-17 and
                        the IDL predecessor), spatial (each frame's mean over
                        the zone), temporal (the references' mean frame) or
                        both. search makes it a parameter of each block, one
                        of the four, searched with the rest. A resume keeps
                        the run's own
  --no-selection        no drop1/drop2 night-selection dims
  --max-drop MAX_DROP   drop slots of the partition selection (2 = IDL
                        drop1/drop2; more for nights x groups)
  --tag TAG
  --from-idl-setup RUN_SETUP_TXT
                        mirror an IDL run's settings (annulus, budget,
                        contrast, validation, TPE) for a matched Python run
  --opt-width           adaptive annuli: --ann-edges gives the first inner
                        edge; 'width' becomes a searched dim
  --width-range W0 W1
  --r-cap R_CAP         outer radius cap (px) for --opt-width
  --k-mode {search,scan_rescore,scan}
                        search: k_klip searched; scan/scan_rescore: per-eval
                        k-scan (k not searched)
  --k-scan-max K_SCAN_MAX
  --stitch-every STITCH_EVERY
                        running-stitch cadence (evals); 0 = annulus end only
  --verify              klip_tpe.verify report + limit curve after each
                        annulus
  --no-verify
  --verify-n-boot VERIFY_N_BOOT
  --param-verify        parameter-ensemble persistence stage (default: on when
                        per-night blocks exist)
  --no-param-verify
  --n-remeasure N       score each trial as the MEAN of N independent
                        injection draws (default 1). The objective's per-draw
                        scatter is ~0.9 S/N on typical data, so N=3 divides it
                        by sqrt(3) and roughly halves the optimism of the
                        reported best; see docs/BUDGET.md
  --score-floor S       the lowest score a trial takes (default 0). A trial's
                        score is the mean of its draws, and a mean below the
                        floor is recorded as the floor, with the mean beside
                        it. The draws keep their own scores, and the
                        calibration and the validation are not floored. TPE
                        ranks the trials, so a floor of 0 changes the search
                        only where most trials score below 0. off sets no
                        floor, as before 2026-11-01 and with --from-idl-setup
  --verify-snr {search,idl}
                        how the verify, the candidate search and param_verify
                        measure (default search: with the search's own S/N
                        under the run's rules, and every ring and map without
                        the pixel mask). idl measures as before 2026-11-01,
                        with the IDL verify's S/N (a Gaussian kernel, no
                        despike or radial band) and the pixel mask in the
                        search's rings alone, as --from-idl-setup does
  --ee-aperture {exact,whole}
                        how the injection models normalize their stamps in
                        their aperture (default exact: each pixel by its area
                        inside, as the star's flux is measured, so a source
                        carries the flux its contrast asks for). whole sums
                        the pixels whose centers lie inside, as runs made
                        before 2026-11-25 do. It matters only for a model
                        normalized inside a radius (--r-ee, a PSF library)
  --klip-eig-cut {relative,absolute}
                        the eigenvalue cut of the KL modes (default relative:
                        only the eigenvalues at or below the round-off floor
                        of the decomposition are dropped, whatever the data's
                        units). absolute drops those below 1e-6, as the IDL
                        predecessor and runs made before 2026-11-25 do, under
                        which frames of small values, such as a cube in units
                        of the star's peak, lose modes
  --klip-nan-fit {masked,zero}
                        how the KLIP fit treats NaN in the frames (default
                        masked: each target, zone by zone, on the pixels where
                        it and every one of its references hold data, the
                        zone's other pixels NaN for it). zero takes NaN as 0,
                        as runs made before 2026-11-28 do, which gives a
                        reference's NaN edge a step to 0 in the basis. Frames
                        without NaN get the same fit either way
  --snr-noise {on,off}  whether the S/N maps divide each image by its expected
                        noise from the residual frames' counts before the
                        matched filter (default on: the annuli'
                        best_noise.fits, the stitches'
                        klip_stitched_noise.fits, the tile-wise maps and the
                        live display). off takes one noise per radius alone,
                        as runs made before 2026-11-28 do, which reads false
                        features where few frames hold data
  --snr-min-coverage SNR_MIN_COVERAGE
                        least fraction of the residual frames that must hold
                        data at a pixel for the S/N maps to give it a value
                        (default 0.05, RunConfig.snr_min_coverage)
  --nw-var {data,all}   over which frames the noise-weighted combination takes
                        each pixel's variance (default data: the frames that
                        hold data at the pixel, when the frames hold NaN). all
                        takes it over every frame with NaN as 0, as runs made
                        before 2026-11-28 do, which weights up the edge pixels
                        of frames that cover a pixel in part. Frames without
                        NaN combine the same either way
  --frame-crop {on,off}
                        whether each reduction works on frames cropped to what
                        its zone needs, centered on the star by whole pixels,
                        and puts its images back in the full frame (default
                        on). Inside the zone the images are the full frames'
                        to float precision under the scipy rotation. off
                        reduces on the full frames, as runs made before
                        2026-12-01 do. A resume keeps the run's own
  --bin-tail {fold,keep}
                        what the binning does with a last bin of fewer than
                        half --bin frames (default fold: into the bin before
                        it where their span of parallactic angle stays within
                        the bin's limit, else the two bins' frames shared
                        evenly between them). keep leaves them a bin of their
                        own, a noisier frame in every target's model, as the
                        IDL predecessor, --from-idl-setup and runs made before
                        2026-12-15 do. A resume keeps the run's own
  --verify-position {given,peak}
                        where the verify, the final grid and the candidate
                        search read a source (default given: a known companion
                        or an injection at its given position, so its FAP
                        holds, and a candidate the blind search found at its
                        peak within FWHM/2, with its FAP over the field from
                        random-field theory). peak reads every source at its
                        peak within 1.5 px and corrects the field by the count
                        of resolution elements, as the IDL predecessor and
                        runs made before 2026-11-25 do. --verify-snr idl
                        implies peak
  --fmmf-fm-apertures   with --metric fmmf, each noise aperture takes a
                        forward model of its own, from a forward-model pass
                        with a source alone there, and a sample between two
                        apertures their two models weighted by azimuth, the
                        template a source there has where the PSF is not round
                        about the star. For the noise of the source's own
                        filter, turning its template (the default) is exact
                        where the noise is round about the star, this where
                        the noise changes as the PSF does. It costs a pass per
                        aperture, about 2 pi r / FWHM per source, on every
                        image the metric scores (default off)
  --n-sources N [N ...]
                        injected sources per annulus, the last value repeating
                        (default: klip-tpe's rule by the annulus' outer edge,
                        and 0 asks for the rule in that annulus). The cap that
                        keeps each source's noise ring clean still applies,
                        and the log says when it binds
  --min-r-fwhm X        no injection inside X FWHM of the star, in every stage
                        (default 1.5). On NEAR 1.0 FWHM is 1.0 lambda/D to
                        half a percent
  --n-pv N_PV
  --pv-divmin PV_DIVMIN
  --candidates          blind candidate search on the running/final stitch
  --write-setup-files
  --no-setup-files
  --legacy-stitch       equal-weight stitch, no contrast-curve seam trim
  --batch BATCH         trials in flight at once. 'auto' (the default for a
                        new run) starts at 16 and adjusts the number every 25
                        trials between 8 and 64, from how long the main thread
                        waited for the oldest trial and how idle the workers
                        were, and the trajectory then depends on the machine's
                        timing (klip-tpe reproduce reproduces such a run from
                        its records). A number stays as set, 1 for one trial
                        at a time. TPE proposes from a posterior a few trials
                        old, which changes the search's trajectory. A run
                        keeps its batch across resumes, and klip-tpe resume
                        --batch changes it
  --batch-mode {pipeline,sync}
                        with --batch: send the next proposal as soon as the
                        oldest trial is in (pipeline, the default), or propose
                        whole batches from one posterior and wait for all of a
                        batch (sync)
  --score-threads N     with trials in flight on parallel workers, the most
                        reduction threads that score their draws at once
                        (default 0, no cap). Where the trials are cheap, many
                        threads scoring at once keep the main thread waiting
                        for the interpreter before it can propose the next
                        trial. A cap changes no score, and the log's main-
                        process lines show the threads' wait for a slot. klip-
                        tpe resume --score-threads changes it
  --edge-padding {between,all}
                        pad annulus edges only where two annuli meet (between,
                        the default) or on every edge including the innermost
                        and outermost (all, as the IDL does)
  --stitch-blend {mosaic,own,weighted}
                        how the stitch treats an edge two annuli share.
                        mosaic: a 2 px band on each side, each pixel weighted
                        by each annulus' response to a point source over its
                        noise variance there, the responses measured at the
                        end by injecting sources across the band (the radio
                        linear mosaic). own: each pixel from the annulus whose
                        tile holds it, as pyKLIP and VIP assign pixels to
                        zones. weighted: the band blended by 1/sigma^2 per
                        annulus, which can give the last 2 px of a tile to a
                        neighbor that keeps none of a source there (default:
                        mosaic)
  --stitch-injections {all,own}
                        what the final stitch's injected images hold. all:
                        each annulus' winner reduced once more with every
                        annulus' validation sources, so the final verify
                        measures each source on the injected twin of the
                        stitch, whichever tiles its footprint takes. own: each
                        annulus' validated image, with its own sources only
                        (default: all)
  --overlap-pads        pad the stitch's tile edges between overlapping annuli
                        (--ann-extra), as runs saved before 2026-11-03 did.
                        Such an edge lies inside both zones, and by default
                        the tiles meet sharply there
  --no-overlap-pads     no pads between overlapping annuli, the default for a
                        new run
  --display             live display: per-eval step panels, books, progress
                        movie (default on)
  --no-display
  --display-every DISPLAY_EVERY
                        render cadence in evaluations
  --pdf-every PDF_EVERY
                        write annulusNN/eval_NNNN_panel.pdf every N
                        evaluations and at each annulus' last (0 = none,
                        forced ones included). One due while a panel is being
                        drawn goes with the next panel drawn, so the run never
                        waits for them. klip-tpe render --pdf-every N draws
                        them all afterwards
  --pdf-force-every N   draw the step PDF every N evaluations even while
                        another panel is being drawn, as each annulus' last
                        always is, so a run faster than its PDFs still has
                        those (0 = none forced). One waits for the panel being
                        drawn, and the next is forced only once it is drawn
  --movie-every MOVIE_EVERY
                        rebuild annulusNN/progress.gif + .mp4 every N
                        evaluations (default: --pdf-every; 0 = annulus end
                        only)
  --show [SHOW]         live panel on screen: --show (a matplotlib window),
                        --show inline (update a Jupyter output cell in place),
                        --show auto (inline inside a notebook, window
                        otherwise)
  --aliens              play the IDL launch movie during the first calibration
                        (+ intro.gif)
  --window-scale WINDOW_SCALE
                        live window size as a fraction of the 1850x990 panel
                        (1.0 = the IDL window, 1:1 pixels), shrunk to fit a
                        smaller screen; the window keeps this size
  --stitch-scale {radial,tile,one}
                        how the stitched image cells are scaled: radial (the
                        default) puts the stitch's noise on one power law in
                        radius, tile divides each annulus by its own sigma,
                        one draws one stretch; the S/N cells are the stitch's
                        own
  --no-fm-curve         skip the KLIP-FM cross-check curve after each annulus
                        (A 9.1)
  --fm-preview          live KLIP-FM preview at each new best (A 9.3, one
                        extra reduction per new best, made in the background
                        during a search on parallel workers). Default on
  --no-fm-preview
  --no-liveness-check   skip the pre-flight that moves each searched reduction
                        dimension alone and warns when one changes nothing
                        (klip_tpe.liveness; ~1 + ndim reductions, new runs
                        only)
  --strict-liveness     stop before the first evaluation when the pre-flight
                        finds a dimension that changes nothing, instead of
                        warning

generic cubes (--instrument generic / klip-tpe generic):
  --cube CUBE [CUBE ...]
                        registered cube(s), (n, ny, nx) FITS; one per
                        partition
  --angles ANGLES [ANGLES ...]
                        derotation angles FITS (one per cube; CCW to North-up)
  --psf PSF [PSF ...]   generic: off-axis PSF template FITS (one, or one per
                        cube); nomic: airy (default) | frame | gaussian
  --ref-cube REF_CUBE [REF_CUBE ...]
                        PSF-reference cube(s) for RDI/ARDI (one per cube)
  --names NAMES [NAMES ...]
                        partition names (default: cube file stems)
  --star-flux STAR_FLUX [STAR_FLUX ...]
                        star flux per cube, in the science frames' own units
                        and in the template's normalization aperture; omit it
                        and the contrast axis is in template units
  --pxscale PXSCALE     arcsec / px. generic: the cubes' scale. near: the
                        plate scale the pixel constants follow (lambda/D, the
                        FWHM). A new run takes 0.0445, the scale of the 2026
                        astrometry. A run keeps the scale it was made with
                        (run_setup.json), and one made before 2026-11-01,
                        which did not record it, 0.0456
  --lam LAM             wavelength (m)
  --diam DIAM           aperture diameter (m) for lambda/D
  --angle-sign ANGLE_SIGN
                        -1 flips the derotation-angle sign
  --crop-half CROP_HALF
                        crop to 2h+1 px around --center (generic default: full
                        frame; nomic default: 75)
  --center CENTER CENTER
                        star pixel (x y); default: array center
  --wv-index WV_INDEX   channel of a 4-d IFS cube
  --no-tags             no data-derived frame-quality tags (no frame
                        selection)
  --forbidden-pa PA HALFWIDTH
                        near / generic / ales: no injection within HALFWIDTH
                        deg of position angle PA (a known companion's azimuth,
                        a disk, a line through the star); may repeat
  --mask-line PA HALFWIDTH
                        near / generic / ales: leave the pixels within
                        HALFWIDTH px of the line through the star at position
                        angle PA (both sides) out of the noise apertures; may
                        repeat. Pair it with --forbidden-pa on the same PA and
                        PA+180, so injections stay off it too

LBTI/ALES (--instrument ales):
  --ales-dataset NAME   a public ALES data set in the release layout,
                        downloaded once into $KLIP_TPE_DATA
                        (klip_tpe.datasets: lbti_ales_mwc758), one partition
                        per night and wavelength group, in place of --root
  --ales-nights NIGHT [NIGHT ...]
                        with --ales-dataset: the nights to load, as dates
                        (20191114) or labels (n1), all by default
  --ales-target NAME    prefix of the product files under --root
                        (NAME_cube_cen_clean.fits ...; default TARGET)
  --ales-ref NAME       reference star whose products sit beside the target's
                        (e.g. REF): its group means become each group's RDI
                        library (default: none, RDI off)
  --ales-reflib         search the reference star as a library: nkeep_psfref,
                        the reference means most correlated with each target
                        frame, searched from 0 (plain ADI, to the bit) to the
                        whole pool, on top of the ADI references (needs
                        --ales-ref)
  --ales-ref-bin N      the reference star's frames in consecutive means of N
                        before anything else (default 5; 1 = every frame)
  --ales-reflib-science {all,searched}
                        the science pool of the searched library: every frame
                        the ADI rule admits (default) or a searched count too,
                        nkeep_altroll, whose 0 is pure RDI
  --ales-sdi            ADI, SDI and RDI in one KLIP step: the other groups'
                        frames, rescaled to each group's wavelength, join its
                        library as a pool; nkeep_sdi (the rows most correlated
                        with each target frame among those the displacement
                        rule admits) is searched from 0 (no SDI) to --ales-
                        sdi-cap. A reference star given (--ales-ref) is the
                        library's third pool, searched. nkeep_sdi =
                        nkeep_psfref = 0 is plain ADI, to the bit
  --ales-sdi-cap N      most-correlated SDI rows a target frame may take, the
                        top of nkeep_sdi (default 100; the per-target cost
                        grows with the square of the basis)
  --ales-sdi-lenders {all,selected}
                        which groups lend SDI rows: every group, excluded ones
                        too (default), or only the groups the configuration
                        includes
  --ales-groups N       wavelength groups over the usable channels, equally
                        spaced in ln(lambda) (default 20; 15 = one R = 40
                        resolution element each)
  --ales-channels C0 C1
                        first and last usable channel, inclusive (default 6
                        88)
  --ales-only gNN [gNN ...]
                        load these groups only (checks and short runs)
  --ales-max-excluded N
                        the group flags may switch off at most N groups; a
                        proposal past that has groups switched back on,
                        nearest --ales-prefer-um first (default 10; -1 = no
                        bound)
  --ales-prefer-um UM   wavelength the group bound restores groups towards
                        (default 3.7)
  --ales-representative gNN
                        the group whose FWHM and matched filter stand for the
                        combined image (default: the group at the mean
                        wavelength)
  --ales-angle-offset DEG
                        added to LBT_PARA once: the derotation is CCW by
                        LBT_PARA + this (default 180)
  --ales-tag-r-in PX    inner radius of the frame-quality tags' annulus
                        (default 2 spaxels: the star's core and halo; 6, the
                        generic default, is background-dominated here)
  --ales-cache DIR      directory for the group cubes as .npy, written once
                        and read back after (a group mean reads the whole
                        cube, which may sit on a slow volume)
  --ales-selection {binary,two_slot}
                        group flags: one 0/1 dimension per group (default) or
                        --max-drop drop slots

pyNOMIC (--instrument nomic):
  --obj OBJ [OBJ ...]   pyNOMIC object name(s) (the <obj>_NOMIC_*.npz prefix)
  --frames FRAMES       frame directory under the working dir (masked |
                        aligned)
  --binned              use pyNOMIC's <obj>_NOMIC_binned_evaluated.npz frames
  --pre-bin PRE_BIN     mean-bin every N frames at load time (memory)
  --parang-sign PARANG_SIGN
                        -1 flips the parallactic-angle sign
  --truenorth TRUENORTH
  --fwhm-px FWHM_PX     override the FWHM (default: Airy fit / 1.028 l/D)
  --name NAME           partition-name prefix (default: --obj)
  --r-ee R_EE           core radius (px) for the frame PSF normalization (1.5
                        l/D)
  --groups GROUPS [GROUPS ...]
                        image groups as partitions: 'auto' (pyNOMIC's star-
                        position split), JD split times, or @file with one
                        integer label per frame; default: no grouping
                        (partitions = chop states)
  --group-min-frames GROUP_MIN_FRAMES
                        groups with fewer frames are left out
  --group-smooth GROUP_SMOOTH
                        smoothing kernel (frames) of the auto split
```

## `klip-tpe resume`

```
usage: klip-tpe resume [-h] [--instrument {near,nomic,generic,ales}]
                       [--root ROOT [ROOT ...]] [--cube CUBE [CUBE ...]]
                       [--angles ANGLES [ANGLES ...]] [--psf PSF [PSF ...]]
                       [--ref-cube REF_CUBE [REF_CUBE ...]]
                       [--names NAMES [NAMES ...]]
                       [--star-flux STAR_FLUX [STAR_FLUX ...]]
                       [--pxscale PXSCALE] [--lam LAM] [--diam DIAM]
                       [--angle-sign ANGLE_SIGN] [--crop-half CROP_HALF]
                       [--center CENTER CENTER] [--wv-index WV_INDEX]
                       [--no-tags] [--forbidden-pa PA HALFWIDTH]
                       [--mask-line PA HALFWIDTH] [--ales-dataset NAME]
                       [--ales-nights NIGHT [NIGHT ...]] [--ales-target NAME]
                       [--ales-ref NAME] [--ales-reflib] [--ales-ref-bin N]
                       [--ales-reflib-science {all,searched}] [--ales-sdi]
                       [--ales-sdi-cap N] [--ales-sdi-lenders {all,selected}]
                       [--ales-groups N] [--ales-channels C0 C1]
                       [--ales-only gNN [gNN ...]] [--ales-max-excluded N]
                       [--ales-prefer-um UM] [--ales-representative gNN]
                       [--ales-angle-offset DEG] [--ales-tag-r-in PX]
                       [--ales-cache DIR] [--ales-selection {binary,two_slot}]
                       [--nights NIGHTS [NIGHTS ...]]
                       [--backend {klip,pyklip,vip}]
                       [--rotate {auto,scipy,opencv}] [--obj OBJ [OBJ ...]]
                       [--frames FRAMES] [--binned] [--pre-bin PRE_BIN]
                       [--parang-sign PARANG_SIGN] [--truenorth TRUENORTH]
                       [--fwhm-px FWHM_PX] [--name NAME] [--r-ee R_EE]
                       [--groups GROUPS [GROUPS ...]]
                       [--group-min-frames GROUP_MIN_FRAMES]
                       [--group-smooth GROUP_SMOOTH] [--max-frames MAX_FRAMES]
                       [--workers WORKERS] [--pool {auto,processes,threads}]
                       [--threads-per-job THREADS_PER_JOB]
                       [--job-thread-scale JOB_THREAD_SCALE]
                       [--gpu-share GPU_SHARE]
                       [--gpu-place {side,whole,split}]
                       [--gpu-queue GPU_QUEUE]
                       [--gpu-adapt-every GPU_ADAPT_EVERY]
                       [--gpu-workers GPU_WORKERS] [--gpu-device GPU_DEVICE]
                       [--weighting {equal,sqrt_texp}]
                       [--partition-combine {coverage,inverse_variance,scalar}]
                       [--fast] [--klip-gram {target,zone}] [--no-library]
                       [--no-clean-subtract] [--ladder-pair]
                       [--n-min-ref N_MIN_REF] [--ref-frac REF_FRAC]
                       [--bin-min N] [--bin-max N] [--known RHO PA]
                       [--psflib DIR] [--north {files,constant}]
                       [--cube-name NAME]
                       [--drop-frames NIGHT:INDEX[,INDEX...]]
                       [--subtract-sources FILE] [--subtract-line FILE]
                       [--inject-sources FILE] [--metric {mawet,fmmf}]
                       [--declip-isolated | --no-declip-isolated]
                       [--run-dir RUN_DIR] [--batch BATCH] [--fm-preview]
                       [--no-fm-preview] [--score-threads N] [--display]
                       [--no-display] [--display-every DISPLAY_EVERY]
                       [--pdf-every PDF_EVERY]
                       [--pdf-force-every PDF_FORCE_EVERY]
                       [--movie-every MOVIE_EVERY] [--show [SHOW]] [--aliens]
                       [--window-scale WINDOW_SCALE]
                       [--stitch-scale {radial,tile,one}]

options:
  -h, --help            show this help message and exit
  --instrument {near,nomic,generic,ales}
                        near: NEAR campaign tree under --root; nomic: pyNOMIC
                        working directory under --root; generic: any
                        registered cube (--cube/--angles/--psf ...); ales: an
                        LBTI/ALES reduction's products under --root,
                        wavelength groups as partitions
  --root ROOT [ROOT ...]
                        NEAR: data root. nomic: pyNOMIC working directory (one
                        per --obj, or one for all). generic: optional base
                        directory for the run directory. ales: the reduction's
                        products directory, read only (the run goes to --run-
                        dir), or --ales-dataset
  --nights NIGHTS [NIGHTS ...]
  --backend {klip,pyklip,vip}
                        PSF-subtraction engine: built-in annular KLIP
                        (default), pyKLIP or VIP (must be installed)
  --rotate {auto,scipy,opencv}
                        the library a new run rotates its frames with: auto
                        (default, or KLIP_TPE_ROTATE): OpenCV 5 when
                        installed, about 5x faster, else scipy. A resumed run
                        keeps the one it recorded
  --max-frames MAX_FRAMES
                        use only the first N frames per night (tests)
  --workers WORKERS     worker budget, the threads the jobs running together
                        may use: 'auto' (default) = one per physical core,
                        less --threads-per-job for each card's lane under
                        --gpu-place side, 'all' = every logical CPU (hardware
                        threads included; 'auto' before 2026-10-27), an
                        integer pins it, -k = one per physical core less k
  --pool {auto,processes,threads}
                        how the budget is spent: forked worker processes
                        (default; the IDL bridges) or threads
  --threads-per-job THREADS_PER_JOB
                        threads per partition job on average (default 2, 4
                        before 2026-10-27). The pool gets workers / threads-
                        per-job processes, never fewer than min(workers, 2 x
                        partitions). A job expected to take long gets up to
                        --job-thread-scale times as many and a light one 1
  --job-thread-scale JOB_THREAD_SCALE
                        most threads a job expected to take long gets, as a
                        multiple of --threads-per-job (default 4). The jobs
                        running together can then hold well over --workers
                        threads. On a machine other users share, 2 or 1 holds
                        the load nearer --workers. The images do not depend on
                        it
  --gpu-share GPU_SHARE
                        whether each card (an NVIDIA GPU, through
                        klip_tpe.gpu_reducer) takes part, under --gpu-place
                        side, where any number above 0 turns it on. Under
                        whole, the percentage of the search's trials each card
                        reduces, the rest on the CPU workers, or of their
                        injected draws under split. 'auto' (the default for a
                        new run, where Linux shows a card and the module is
                        there, else 0): start at 50 of the trials (12 of the
                        draws under split) and re-balance every --gpu-adapt-
                        every trials from the work the cards and the CPU
                        workers do a second at full load, the jobs weighed by
                        their estimated cost, so that they keep pace (under
                        split: from the jobs, so that they finish the trials'
                        jobs together). A number, or one per card (12,8),
                        stays as set. A run keeps its share, and each trial's,
                        across resumes (card.json, the checkpoint)
  --gpu-place {side,whole,split}
                        where the search's trials go with a card. 'side' (the
                        default for a new run): each card a lane of its own
                        beside the CPU workers', keeping --gpu-queue trials
                        queued and asking for its next as it scores one, from
                        every trial scored so far, so the CPU workers' trials
                        go out and come in as they would with no card, and a
                        run with a card is never slower than the CPU alone.
                        Outside the search the card takes a job waiting for
                        the CPU workers whenever it has a worker free, the
                        validation's and the final grid's among them, and the
                        CPU workers back up what it still holds once they run
                        out of work (since 2026-12-08, card_jobs.jsonl).
                        'whole' (the default from 2026-11-29 to 2026-12-06):
                        each trial, clean reduction and all, to one card or to
                        the CPU workers, by the share and the hash of the
                        trial's tag. 'split': each trial sends a card its
                        share of its injected draws, lowest hash of the
                        evaluation, the draw and the night first, and its
                        clean reduction stays on the CPU, as runs started
                        before 2026-11-29 do. A run keeps its placement across
                        resumes (card.json, the checkpoint), and a change
                        starts the automatic share again
  --gpu-queue GPU_QUEUE
                        trials each card's lane keeps queued under --gpu-place
                        side. 'auto' (the default for a new run): start at 2,
                        one on the card and one waiting, and every 25 trials
                        queue one more when the card sat idle with nothing of
                        its own to do 10 % of the time or more, up to 8, and
                        one fewer when it was idle 2 % or less with a trial
                        and a half's jobs to spare. A number stays as set (2
                        before 2026-12-08). A run keeps its setting
                        (card.json)
  --gpu-adapt-every GPU_ADAPT_EVERY
                        trials between two re-balances of --gpu-share auto
                        under --gpu-place whole or split (default 25)
  --gpu-workers GPU_WORKERS
                        worker processes on each card (default 1, 3 before
                        2026-11-29, and a run keeps its number). Without MPS
                        the card runs their kernels in turns, so a second
                        worker only overlaps a job's host steps, which can pay
                        at large bins. At bin 1 one worker was fastest, and
                        each worker holds 1/N of the card's memory
  --gpu-device GPU_DEVICE
                        the card the card workers use, as CUDA_VISIBLE_DEVICES
                        takes it: an index in CUDA's order or a UUID (nvidia-
                        smi -L). Several, as 0,1, or 'all' use every card
                        named, each with its own workers and share. Default:
                        what the run has been using (card.json), else
                        CUDA_VISIBLE_DEVICES, which is then recorded, so a
                        resume keeps the card
  --weighting {equal,sqrt_texp}
  --partition-combine {coverage,inverse_variance,scalar}
                        how the partitions' images are combined
                        (RunConfig.partition_combine). 'coverage' (the default
                        for new runs) weights each partition at each pixel by
                        the fraction of its residual frames with data there,
                        so a partition's coverage edge draws no line and
                        frames without NaN combine as before, but where a turn
                        brings in a frame's corner. 'inverse_variance' weights
                        it by its frames there over its noise per frame, which
                        also weights partitions without NaN and can favor an
                        over-subtracted one. 'scalar' takes one weight per
                        partition, as runs made before 2026-11-28 do.
                        --weighting multiplies in. A resumed run keeps its
                        own, and rereduce, elect and rescore take it for their
                        reductions
  --fast                single-basis KLIP (angsep/anglemax not searched)
  --klip-gram {target,zone}
                        how the per-target KLIP forms each target's reference
                        covariance. 'target' (default) works from its
                        references' pixels and forms all modes. 'zone' reads
                        it off one Gram matrix per zone and projects the
                        target without forming the modes, the same KLIP to
                        float64 rounding but not to the bit, and about twice
                        as fast per target at small bins. A run keeps the mode
                        it was started or last resumed with (its
                        klip_gram.json) unless this is given
  --no-library
  --no-clean-subtract
  --ladder-pair         two-source annulus: use the pre-2026-09-05 two-rung
                        radial ladder instead of both sources at the annulus'
                        area-weighted mid radius (only to reproduce older IDL
                        runs)
  --n-min-ref N_MIN_REF
  --ref-frac REF_FRAC
  --bin-min N           generic / ales: floor of the temporal bin, as a
                        projection (MinBinGuard): a draw below it is evaluated
                        at N frames per bin. Cost, not correctness: on a long
                        sequence bin 1 costs tens of times more than bin 5
                        (default 1 = no floor)
  --bin-max N           generic / ales: top of the searched temporal-bin
                        range, frames per bin (default: ales 30, generic
                        nframes / 8). A winner sitting on it
                        (distance_to_bounds bin = 0) wants it higher
  --known RHO PA
  --psflib DIR          near: the PSF library's directory (default
                        ROOT/psflib), e.g. psflib_v2. Recorded in
                        run_setup.json and kept on resume, extend and rereduce
                        when not typed
  --north {files,constant}
                        near: each frame's true north at derotation and in the
                        injection azimuth. files (a new run's default): each
                        night's AB_truenorth_clean.txt, one number per frame,
                        where there is one, else 36.5 deg. constant: 36.5 deg
                        for every frame. Recorded in run_setup.json with each
                        file's SHA-1. resume, extend and rereduce keep the
                        run's own and refuse a recorded file that is gone or
                        has changed. A run made before 2026-11-01 used 36.5
  --cube-name NAME      near: the cube read in each night's directory (default
                        AB_cube_skysub_cen_clean.fits, or AB_cube_crop150.fits
                        where only that is there), e.g. a reduction's
                        AB_cube_skysub_cen_clean_abline.fits. Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --drop-frames NIGHT:INDEX[,INDEX...]
                        near: frames left out of a night at load, before the
                        frame tags, the frame cut, binning and the injections
                        see them: the night (n4 or 4), a colon and the frames'
                        indices in the night's cube, counted from 0, e.g.
                        n4:551. It may repeat, and 'none' drops nothing (on
                        rereduce, in place of the run's list). Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --subtract-sources FILE
                        point sources taken out of every frame once, at load:
                        one per line, rho (arcsec), PA (deg) and contrast,
                        each injected with the negative of its contrast by the
                        injection code, so placement, true north, center, flux
                        unit and throughput are a draw's. Every reduction sees
                        the edited frames, the KLIP-FM model cube does not.
                        Recorded in the run's checkpoint, and kept on resume
                        and extend when not typed
  --subtract-line FILE  a line through the star taken out of every frame once,
                        at load, from a node file: 'pa', 'step' (px) and
                        optional 'rho_max' lines, then |s| (arcsec) with the
                        ridge's peak contrast on each half-line. The chain is
                        a source every step px from the first node to rho_max
                        (default the crop edge), each at a(s) step / L, with L
                        the injection PSF's line integral; as --subtract-
                        sources otherwise (klip-tpe fit-chain --line-nodes
                        writes such a file)
  --inject-sources FILE
                        point sources added to every frame once, at load,
                        after any subtraction: one per line, rho (arcsec), PA
                        (deg) and contrast, by the code a draw's injection
                        uses, e.g. planets put on a line to see what its
                        subtraction does to them. Every reduction sees them,
                        the KLIP-FM model cube does not. Recorded in the run's
                        checkpoint, and kept on resume and extend when not
                        typed
  --metric {mawet,fmmf}
                        detection metric: 'mawet' (default) filters with the
                        injection PSF; 'fmmf' forward-models that PSF through
                        each configuration's own subtraction and filters with
                        the result (klip_tpe.fmmf)
  --declip-isolated     the despike before the matched filter spares a pixel
                        whose neighbors stand out with it, such as an
                        undersampled core, and still replaces a hot pixel (the
                        default for a new run). A command on a run takes the
                        run's own rule, and resume, extend and reproduce
                        refuse another
  --no-declip-isolated  despike as the IDL predecessor does, as runs made
                        before 2026-11-29 did (the default of compare, replay
                        and --from-idl-setup)
  --run-dir RUN_DIR     run directory, or 'last' (default) for the newest
                        run_* under <root>/comb/opt
  --batch BATCH         change the trials in flight from here on: a number, or
                        auto (adjusted every 25 trials between 8 and 64,
                        starting from the run's number). Default: the run's
                        own. A change goes to the log and to batch.jsonl, and
                        the checkpoint keeps it
  --fm-preview          turn the live KLIP-FM preview at each new best on from
                        here on (A 9.3, one more reduction a new best, made in
                        the background during a search). Default: the run's
                        own. A change goes to the log, and the checkpoint
                        keeps it
  --no-fm-preview       turn it off from here on
  --score-threads N     change the most reduction threads that score draws at
                        once from here on, 0 for no cap. Default: the run's
                        own. A change goes to the log, and the checkpoint
                        keeps it
  --display
  --no-display
  --display-every DISPLAY_EVERY
  --pdf-every PDF_EVERY
  --pdf-force-every PDF_FORCE_EVERY
  --movie-every MOVIE_EVERY
  --show [SHOW]
  --aliens
  --window-scale WINDOW_SCALE
  --stitch-scale {radial,tile,one}
                        how the stitched image cells are scaled (as for the
                        run commands)

generic cubes (--instrument generic / klip-tpe generic):
  --cube CUBE [CUBE ...]
                        registered cube(s), (n, ny, nx) FITS; one per
                        partition
  --angles ANGLES [ANGLES ...]
                        derotation angles FITS (one per cube; CCW to North-up)
  --psf PSF [PSF ...]   generic: off-axis PSF template FITS (one, or one per
                        cube); nomic: airy (default) | frame | gaussian
  --ref-cube REF_CUBE [REF_CUBE ...]
                        PSF-reference cube(s) for RDI/ARDI (one per cube)
  --names NAMES [NAMES ...]
                        partition names (default: cube file stems)
  --star-flux STAR_FLUX [STAR_FLUX ...]
                        star flux per cube, in the science frames' own units
                        and in the template's normalization aperture; omit it
                        and the contrast axis is in template units
  --pxscale PXSCALE     arcsec / px. generic: the cubes' scale. near: the
                        plate scale the pixel constants follow (lambda/D, the
                        FWHM). A new run takes 0.0445, the scale of the 2026
                        astrometry. A run keeps the scale it was made with
                        (run_setup.json), and one made before 2026-11-01,
                        which did not record it, 0.0456
  --lam LAM             wavelength (m)
  --diam DIAM           aperture diameter (m) for lambda/D
  --angle-sign ANGLE_SIGN
                        -1 flips the derotation-angle sign
  --crop-half CROP_HALF
                        crop to 2h+1 px around --center (generic default: full
                        frame; nomic default: 75)
  --center CENTER CENTER
                        star pixel (x y); default: array center
  --wv-index WV_INDEX   channel of a 4-d IFS cube
  --no-tags             no data-derived frame-quality tags (no frame
                        selection)
  --forbidden-pa PA HALFWIDTH
                        near / generic / ales: no injection within HALFWIDTH
                        deg of position angle PA (a known companion's azimuth,
                        a disk, a line through the star); may repeat
  --mask-line PA HALFWIDTH
                        near / generic / ales: leave the pixels within
                        HALFWIDTH px of the line through the star at position
                        angle PA (both sides) out of the noise apertures; may
                        repeat. Pair it with --forbidden-pa on the same PA and
                        PA+180, so injections stay off it too

LBTI/ALES (--instrument ales):
  --ales-dataset NAME   a public ALES data set in the release layout,
                        downloaded once into $KLIP_TPE_DATA
                        (klip_tpe.datasets: lbti_ales_mwc758), one partition
                        per night and wavelength group, in place of --root
  --ales-nights NIGHT [NIGHT ...]
                        with --ales-dataset: the nights to load, as dates
                        (20191114) or labels (n1), all by default
  --ales-target NAME    prefix of the product files under --root
                        (NAME_cube_cen_clean.fits ...; default TARGET)
  --ales-ref NAME       reference star whose products sit beside the target's
                        (e.g. REF): its group means become each group's RDI
                        library (default: none, RDI off)
  --ales-reflib         search the reference star as a library: nkeep_psfref,
                        the reference means most correlated with each target
                        frame, searched from 0 (plain ADI, to the bit) to the
                        whole pool, on top of the ADI references (needs
                        --ales-ref)
  --ales-ref-bin N      the reference star's frames in consecutive means of N
                        before anything else (default 5; 1 = every frame)
  --ales-reflib-science {all,searched}
                        the science pool of the searched library: every frame
                        the ADI rule admits (default) or a searched count too,
                        nkeep_altroll, whose 0 is pure RDI
  --ales-sdi            ADI, SDI and RDI in one KLIP step: the other groups'
                        frames, rescaled to each group's wavelength, join its
                        library as a pool; nkeep_sdi (the rows most correlated
                        with each target frame among those the displacement
                        rule admits) is searched from 0 (no SDI) to --ales-
                        sdi-cap. A reference star given (--ales-ref) is the
                        library's third pool, searched. nkeep_sdi =
                        nkeep_psfref = 0 is plain ADI, to the bit
  --ales-sdi-cap N      most-correlated SDI rows a target frame may take, the
                        top of nkeep_sdi (default 100; the per-target cost
                        grows with the square of the basis)
  --ales-sdi-lenders {all,selected}
                        which groups lend SDI rows: every group, excluded ones
                        too (default), or only the groups the configuration
                        includes
  --ales-groups N       wavelength groups over the usable channels, equally
                        spaced in ln(lambda) (default 20; 15 = one R = 40
                        resolution element each)
  --ales-channels C0 C1
                        first and last usable channel, inclusive (default 6
                        88)
  --ales-only gNN [gNN ...]
                        load these groups only (checks and short runs)
  --ales-max-excluded N
                        the group flags may switch off at most N groups; a
                        proposal past that has groups switched back on,
                        nearest --ales-prefer-um first (default 10; -1 = no
                        bound)
  --ales-prefer-um UM   wavelength the group bound restores groups towards
                        (default 3.7)
  --ales-representative gNN
                        the group whose FWHM and matched filter stand for the
                        combined image (default: the group at the mean
                        wavelength)
  --ales-angle-offset DEG
                        added to LBT_PARA once: the derotation is CCW by
                        LBT_PARA + this (default 180)
  --ales-tag-r-in PX    inner radius of the frame-quality tags' annulus
                        (default 2 spaxels: the star's core and halo; 6, the
                        generic default, is background-dominated here)
  --ales-cache DIR      directory for the group cubes as .npy, written once
                        and read back after (a group mean reads the whole
                        cube, which may sit on a slow volume)
  --ales-selection {binary,two_slot}
                        group flags: one 0/1 dimension per group (default) or
                        --max-drop drop slots

pyNOMIC (--instrument nomic):
  --obj OBJ [OBJ ...]   pyNOMIC object name(s) (the <obj>_NOMIC_*.npz prefix)
  --frames FRAMES       frame directory under the working dir (masked |
                        aligned)
  --binned              use pyNOMIC's <obj>_NOMIC_binned_evaluated.npz frames
  --pre-bin PRE_BIN     mean-bin every N frames at load time (memory)
  --parang-sign PARANG_SIGN
                        -1 flips the parallactic-angle sign
  --truenorth TRUENORTH
  --fwhm-px FWHM_PX     override the FWHM (default: Airy fit / 1.028 l/D)
  --name NAME           partition-name prefix (default: --obj)
  --r-ee R_EE           core radius (px) for the frame PSF normalization (1.5
                        l/D)
  --groups GROUPS [GROUPS ...]
                        image groups as partitions: 'auto' (pyNOMIC's star-
                        position split), JD split times, or @file with one
                        integer label per frame; default: no grouping
                        (partitions = chop states)
  --group-min-frames GROUP_MIN_FRAMES
                        groups with fewer frames are left out
  --group-smooth GROUP_SMOOTH
                        smoothing kernel (frames) of the auto split
```

## `klip-tpe extend`

```
usage: klip-tpe extend [-h] [--instrument {near,nomic,generic,ales}]
                       [--root ROOT [ROOT ...]] [--cube CUBE [CUBE ...]]
                       [--angles ANGLES [ANGLES ...]] [--psf PSF [PSF ...]]
                       [--ref-cube REF_CUBE [REF_CUBE ...]]
                       [--names NAMES [NAMES ...]]
                       [--star-flux STAR_FLUX [STAR_FLUX ...]]
                       [--pxscale PXSCALE] [--lam LAM] [--diam DIAM]
                       [--angle-sign ANGLE_SIGN] [--crop-half CROP_HALF]
                       [--center CENTER CENTER] [--wv-index WV_INDEX]
                       [--no-tags] [--forbidden-pa PA HALFWIDTH]
                       [--mask-line PA HALFWIDTH] [--ales-dataset NAME]
                       [--ales-nights NIGHT [NIGHT ...]] [--ales-target NAME]
                       [--ales-ref NAME] [--ales-reflib] [--ales-ref-bin N]
                       [--ales-reflib-science {all,searched}] [--ales-sdi]
                       [--ales-sdi-cap N] [--ales-sdi-lenders {all,selected}]
                       [--ales-groups N] [--ales-channels C0 C1]
                       [--ales-only gNN [gNN ...]] [--ales-max-excluded N]
                       [--ales-prefer-um UM] [--ales-representative gNN]
                       [--ales-angle-offset DEG] [--ales-tag-r-in PX]
                       [--ales-cache DIR] [--ales-selection {binary,two_slot}]
                       [--nights NIGHTS [NIGHTS ...]]
                       [--backend {klip,pyklip,vip}]
                       [--rotate {auto,scipy,opencv}] [--obj OBJ [OBJ ...]]
                       [--frames FRAMES] [--binned] [--pre-bin PRE_BIN]
                       [--parang-sign PARANG_SIGN] [--truenorth TRUENORTH]
                       [--fwhm-px FWHM_PX] [--name NAME] [--r-ee R_EE]
                       [--groups GROUPS [GROUPS ...]]
                       [--group-min-frames GROUP_MIN_FRAMES]
                       [--group-smooth GROUP_SMOOTH] [--max-frames MAX_FRAMES]
                       [--workers WORKERS] [--pool {auto,processes,threads}]
                       [--threads-per-job THREADS_PER_JOB]
                       [--job-thread-scale JOB_THREAD_SCALE]
                       [--gpu-share GPU_SHARE]
                       [--gpu-place {side,whole,split}]
                       [--gpu-queue GPU_QUEUE]
                       [--gpu-adapt-every GPU_ADAPT_EVERY]
                       [--gpu-workers GPU_WORKERS] [--gpu-device GPU_DEVICE]
                       [--weighting {equal,sqrt_texp}]
                       [--partition-combine {coverage,inverse_variance,scalar}]
                       [--fast] [--klip-gram {target,zone}] [--no-library]
                       [--no-clean-subtract] [--ladder-pair]
                       [--n-min-ref N_MIN_REF] [--ref-frac REF_FRAC]
                       [--bin-min N] [--bin-max N] [--known RHO PA]
                       [--psflib DIR] [--north {files,constant}]
                       [--cube-name NAME]
                       [--drop-frames NIGHT:INDEX[,INDEX...]]
                       [--subtract-sources FILE] [--subtract-line FILE]
                       [--inject-sources FILE] [--metric {mawet,fmmf}]
                       [--declip-isolated | --no-declip-isolated]
                       --run-dir RUN_DIR --n-iter N_ITER [N_ITER ...]

options:
  -h, --help            show this help message and exit
  --instrument {near,nomic,generic,ales}
                        near: NEAR campaign tree under --root; nomic: pyNOMIC
                        working directory under --root; generic: any
                        registered cube (--cube/--angles/--psf ...); ales: an
                        LBTI/ALES reduction's products under --root,
                        wavelength groups as partitions
  --root ROOT [ROOT ...]
                        NEAR: data root. nomic: pyNOMIC working directory (one
                        per --obj, or one for all). generic: optional base
                        directory for the run directory. ales: the reduction's
                        products directory, read only (the run goes to --run-
                        dir), or --ales-dataset
  --nights NIGHTS [NIGHTS ...]
  --backend {klip,pyklip,vip}
                        PSF-subtraction engine: built-in annular KLIP
                        (default), pyKLIP or VIP (must be installed)
  --rotate {auto,scipy,opencv}
                        the library a new run rotates its frames with: auto
                        (default, or KLIP_TPE_ROTATE): OpenCV 5 when
                        installed, about 5x faster, else scipy. A resumed run
                        keeps the one it recorded
  --max-frames MAX_FRAMES
                        use only the first N frames per night (tests)
  --workers WORKERS     worker budget, the threads the jobs running together
                        may use: 'auto' (default) = one per physical core,
                        less --threads-per-job for each card's lane under
                        --gpu-place side, 'all' = every logical CPU (hardware
                        threads included; 'auto' before 2026-10-27), an
                        integer pins it, -k = one per physical core less k
  --pool {auto,processes,threads}
                        how the budget is spent: forked worker processes
                        (default; the IDL bridges) or threads
  --threads-per-job THREADS_PER_JOB
                        threads per partition job on average (default 2, 4
                        before 2026-10-27). The pool gets workers / threads-
                        per-job processes, never fewer than min(workers, 2 x
                        partitions). A job expected to take long gets up to
                        --job-thread-scale times as many and a light one 1
  --job-thread-scale JOB_THREAD_SCALE
                        most threads a job expected to take long gets, as a
                        multiple of --threads-per-job (default 4). The jobs
                        running together can then hold well over --workers
                        threads. On a machine other users share, 2 or 1 holds
                        the load nearer --workers. The images do not depend on
                        it
  --gpu-share GPU_SHARE
                        whether each card (an NVIDIA GPU, through
                        klip_tpe.gpu_reducer) takes part, under --gpu-place
                        side, where any number above 0 turns it on. Under
                        whole, the percentage of the search's trials each card
                        reduces, the rest on the CPU workers, or of their
                        injected draws under split. 'auto' (the default for a
                        new run, where Linux shows a card and the module is
                        there, else 0): start at 50 of the trials (12 of the
                        draws under split) and re-balance every --gpu-adapt-
                        every trials from the work the cards and the CPU
                        workers do a second at full load, the jobs weighed by
                        their estimated cost, so that they keep pace (under
                        split: from the jobs, so that they finish the trials'
                        jobs together). A number, or one per card (12,8),
                        stays as set. A run keeps its share, and each trial's,
                        across resumes (card.json, the checkpoint)
  --gpu-place {side,whole,split}
                        where the search's trials go with a card. 'side' (the
                        default for a new run): each card a lane of its own
                        beside the CPU workers', keeping --gpu-queue trials
                        queued and asking for its next as it scores one, from
                        every trial scored so far, so the CPU workers' trials
                        go out and come in as they would with no card, and a
                        run with a card is never slower than the CPU alone.
                        Outside the search the card takes a job waiting for
                        the CPU workers whenever it has a worker free, the
                        validation's and the final grid's among them, and the
                        CPU workers back up what it still holds once they run
                        out of work (since 2026-12-08, card_jobs.jsonl).
                        'whole' (the default from 2026-11-29 to 2026-12-06):
                        each trial, clean reduction and all, to one card or to
                        the CPU workers, by the share and the hash of the
                        trial's tag. 'split': each trial sends a card its
                        share of its injected draws, lowest hash of the
                        evaluation, the draw and the night first, and its
                        clean reduction stays on the CPU, as runs started
                        before 2026-11-29 do. A run keeps its placement across
                        resumes (card.json, the checkpoint), and a change
                        starts the automatic share again
  --gpu-queue GPU_QUEUE
                        trials each card's lane keeps queued under --gpu-place
                        side. 'auto' (the default for a new run): start at 2,
                        one on the card and one waiting, and every 25 trials
                        queue one more when the card sat idle with nothing of
                        its own to do 10 % of the time or more, up to 8, and
                        one fewer when it was idle 2 % or less with a trial
                        and a half's jobs to spare. A number stays as set (2
                        before 2026-12-08). A run keeps its setting
                        (card.json)
  --gpu-adapt-every GPU_ADAPT_EVERY
                        trials between two re-balances of --gpu-share auto
                        under --gpu-place whole or split (default 25)
  --gpu-workers GPU_WORKERS
                        worker processes on each card (default 1, 3 before
                        2026-11-29, and a run keeps its number). Without MPS
                        the card runs their kernels in turns, so a second
                        worker only overlaps a job's host steps, which can pay
                        at large bins. At bin 1 one worker was fastest, and
                        each worker holds 1/N of the card's memory
  --gpu-device GPU_DEVICE
                        the card the card workers use, as CUDA_VISIBLE_DEVICES
                        takes it: an index in CUDA's order or a UUID (nvidia-
                        smi -L). Several, as 0,1, or 'all' use every card
                        named, each with its own workers and share. Default:
                        what the run has been using (card.json), else
                        CUDA_VISIBLE_DEVICES, which is then recorded, so a
                        resume keeps the card
  --weighting {equal,sqrt_texp}
  --partition-combine {coverage,inverse_variance,scalar}
                        how the partitions' images are combined
                        (RunConfig.partition_combine). 'coverage' (the default
                        for new runs) weights each partition at each pixel by
                        the fraction of its residual frames with data there,
                        so a partition's coverage edge draws no line and
                        frames without NaN combine as before, but where a turn
                        brings in a frame's corner. 'inverse_variance' weights
                        it by its frames there over its noise per frame, which
                        also weights partitions without NaN and can favor an
                        over-subtracted one. 'scalar' takes one weight per
                        partition, as runs made before 2026-11-28 do.
                        --weighting multiplies in. A resumed run keeps its
                        own, and rereduce, elect and rescore take it for their
                        reductions
  --fast                single-basis KLIP (angsep/anglemax not searched)
  --klip-gram {target,zone}
                        how the per-target KLIP forms each target's reference
                        covariance. 'target' (default) works from its
                        references' pixels and forms all modes. 'zone' reads
                        it off one Gram matrix per zone and projects the
                        target without forming the modes, the same KLIP to
                        float64 rounding but not to the bit, and about twice
                        as fast per target at small bins. A run keeps the mode
                        it was started or last resumed with (its
                        klip_gram.json) unless this is given
  --no-library
  --no-clean-subtract
  --ladder-pair         two-source annulus: use the pre-2026-09-05 two-rung
                        radial ladder instead of both sources at the annulus'
                        area-weighted mid radius (only to reproduce older IDL
                        runs)
  --n-min-ref N_MIN_REF
  --ref-frac REF_FRAC
  --bin-min N           generic / ales: floor of the temporal bin, as a
                        projection (MinBinGuard): a draw below it is evaluated
                        at N frames per bin. Cost, not correctness: on a long
                        sequence bin 1 costs tens of times more than bin 5
                        (default 1 = no floor)
  --bin-max N           generic / ales: top of the searched temporal-bin
                        range, frames per bin (default: ales 30, generic
                        nframes / 8). A winner sitting on it
                        (distance_to_bounds bin = 0) wants it higher
  --known RHO PA
  --psflib DIR          near: the PSF library's directory (default
                        ROOT/psflib), e.g. psflib_v2. Recorded in
                        run_setup.json and kept on resume, extend and rereduce
                        when not typed
  --north {files,constant}
                        near: each frame's true north at derotation and in the
                        injection azimuth. files (a new run's default): each
                        night's AB_truenorth_clean.txt, one number per frame,
                        where there is one, else 36.5 deg. constant: 36.5 deg
                        for every frame. Recorded in run_setup.json with each
                        file's SHA-1. resume, extend and rereduce keep the
                        run's own and refuse a recorded file that is gone or
                        has changed. A run made before 2026-11-01 used 36.5
  --cube-name NAME      near: the cube read in each night's directory (default
                        AB_cube_skysub_cen_clean.fits, or AB_cube_crop150.fits
                        where only that is there), e.g. a reduction's
                        AB_cube_skysub_cen_clean_abline.fits. Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --drop-frames NIGHT:INDEX[,INDEX...]
                        near: frames left out of a night at load, before the
                        frame tags, the frame cut, binning and the injections
                        see them: the night (n4 or 4), a colon and the frames'
                        indices in the night's cube, counted from 0, e.g.
                        n4:551. It may repeat, and 'none' drops nothing (on
                        rereduce, in place of the run's list). Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --subtract-sources FILE
                        point sources taken out of every frame once, at load:
                        one per line, rho (arcsec), PA (deg) and contrast,
                        each injected with the negative of its contrast by the
                        injection code, so placement, true north, center, flux
                        unit and throughput are a draw's. Every reduction sees
                        the edited frames, the KLIP-FM model cube does not.
                        Recorded in the run's checkpoint, and kept on resume
                        and extend when not typed
  --subtract-line FILE  a line through the star taken out of every frame once,
                        at load, from a node file: 'pa', 'step' (px) and
                        optional 'rho_max' lines, then |s| (arcsec) with the
                        ridge's peak contrast on each half-line. The chain is
                        a source every step px from the first node to rho_max
                        (default the crop edge), each at a(s) step / L, with L
                        the injection PSF's line integral; as --subtract-
                        sources otherwise (klip-tpe fit-chain --line-nodes
                        writes such a file)
  --inject-sources FILE
                        point sources added to every frame once, at load,
                        after any subtraction: one per line, rho (arcsec), PA
                        (deg) and contrast, by the code a draw's injection
                        uses, e.g. planets put on a line to see what its
                        subtraction does to them. Every reduction sees them,
                        the KLIP-FM model cube does not. Recorded in the run's
                        checkpoint, and kept on resume and extend when not
                        typed
  --metric {mawet,fmmf}
                        detection metric: 'mawet' (default) filters with the
                        injection PSF; 'fmmf' forward-models that PSF through
                        each configuration's own subtraction and filters with
                        the result (klip_tpe.fmmf)
  --declip-isolated     the despike before the matched filter spares a pixel
                        whose neighbors stand out with it, such as an
                        undersampled core, and still replaces a hot pixel (the
                        default for a new run). A command on a run takes the
                        run's own rule, and resume, extend and reproduce
                        refuse another
  --no-declip-isolated  despike as the IDL predecessor does, as runs made
                        before 2026-11-29 did (the default of compare, replay
                        and --from-idl-setup)
  --run-dir RUN_DIR
  --n-iter N_ITER [N_ITER ...]
                        new total evaluations per annulus

generic cubes (--instrument generic / klip-tpe generic):
  --cube CUBE [CUBE ...]
                        registered cube(s), (n, ny, nx) FITS; one per
                        partition
  --angles ANGLES [ANGLES ...]
                        derotation angles FITS (one per cube; CCW to North-up)
  --psf PSF [PSF ...]   generic: off-axis PSF template FITS (one, or one per
                        cube); nomic: airy (default) | frame | gaussian
  --ref-cube REF_CUBE [REF_CUBE ...]
                        PSF-reference cube(s) for RDI/ARDI (one per cube)
  --names NAMES [NAMES ...]
                        partition names (default: cube file stems)
  --star-flux STAR_FLUX [STAR_FLUX ...]
                        star flux per cube, in the science frames' own units
                        and in the template's normalization aperture; omit it
                        and the contrast axis is in template units
  --pxscale PXSCALE     arcsec / px. generic: the cubes' scale. near: the
                        plate scale the pixel constants follow (lambda/D, the
                        FWHM). A new run takes 0.0445, the scale of the 2026
                        astrometry. A run keeps the scale it was made with
                        (run_setup.json), and one made before 2026-11-01,
                        which did not record it, 0.0456
  --lam LAM             wavelength (m)
  --diam DIAM           aperture diameter (m) for lambda/D
  --angle-sign ANGLE_SIGN
                        -1 flips the derotation-angle sign
  --crop-half CROP_HALF
                        crop to 2h+1 px around --center (generic default: full
                        frame; nomic default: 75)
  --center CENTER CENTER
                        star pixel (x y); default: array center
  --wv-index WV_INDEX   channel of a 4-d IFS cube
  --no-tags             no data-derived frame-quality tags (no frame
                        selection)
  --forbidden-pa PA HALFWIDTH
                        near / generic / ales: no injection within HALFWIDTH
                        deg of position angle PA (a known companion's azimuth,
                        a disk, a line through the star); may repeat
  --mask-line PA HALFWIDTH
                        near / generic / ales: leave the pixels within
                        HALFWIDTH px of the line through the star at position
                        angle PA (both sides) out of the noise apertures; may
                        repeat. Pair it with --forbidden-pa on the same PA and
                        PA+180, so injections stay off it too

LBTI/ALES (--instrument ales):
  --ales-dataset NAME   a public ALES data set in the release layout,
                        downloaded once into $KLIP_TPE_DATA
                        (klip_tpe.datasets: lbti_ales_mwc758), one partition
                        per night and wavelength group, in place of --root
  --ales-nights NIGHT [NIGHT ...]
                        with --ales-dataset: the nights to load, as dates
                        (20191114) or labels (n1), all by default
  --ales-target NAME    prefix of the product files under --root
                        (NAME_cube_cen_clean.fits ...; default TARGET)
  --ales-ref NAME       reference star whose products sit beside the target's
                        (e.g. REF): its group means become each group's RDI
                        library (default: none, RDI off)
  --ales-reflib         search the reference star as a library: nkeep_psfref,
                        the reference means most correlated with each target
                        frame, searched from 0 (plain ADI, to the bit) to the
                        whole pool, on top of the ADI references (needs
                        --ales-ref)
  --ales-ref-bin N      the reference star's frames in consecutive means of N
                        before anything else (default 5; 1 = every frame)
  --ales-reflib-science {all,searched}
                        the science pool of the searched library: every frame
                        the ADI rule admits (default) or a searched count too,
                        nkeep_altroll, whose 0 is pure RDI
  --ales-sdi            ADI, SDI and RDI in one KLIP step: the other groups'
                        frames, rescaled to each group's wavelength, join its
                        library as a pool; nkeep_sdi (the rows most correlated
                        with each target frame among those the displacement
                        rule admits) is searched from 0 (no SDI) to --ales-
                        sdi-cap. A reference star given (--ales-ref) is the
                        library's third pool, searched. nkeep_sdi =
                        nkeep_psfref = 0 is plain ADI, to the bit
  --ales-sdi-cap N      most-correlated SDI rows a target frame may take, the
                        top of nkeep_sdi (default 100; the per-target cost
                        grows with the square of the basis)
  --ales-sdi-lenders {all,selected}
                        which groups lend SDI rows: every group, excluded ones
                        too (default), or only the groups the configuration
                        includes
  --ales-groups N       wavelength groups over the usable channels, equally
                        spaced in ln(lambda) (default 20; 15 = one R = 40
                        resolution element each)
  --ales-channels C0 C1
                        first and last usable channel, inclusive (default 6
                        88)
  --ales-only gNN [gNN ...]
                        load these groups only (checks and short runs)
  --ales-max-excluded N
                        the group flags may switch off at most N groups; a
                        proposal past that has groups switched back on,
                        nearest --ales-prefer-um first (default 10; -1 = no
                        bound)
  --ales-prefer-um UM   wavelength the group bound restores groups towards
                        (default 3.7)
  --ales-representative gNN
                        the group whose FWHM and matched filter stand for the
                        combined image (default: the group at the mean
                        wavelength)
  --ales-angle-offset DEG
                        added to LBT_PARA once: the derotation is CCW by
                        LBT_PARA + this (default 180)
  --ales-tag-r-in PX    inner radius of the frame-quality tags' annulus
                        (default 2 spaxels: the star's core and halo; 6, the
                        generic default, is background-dominated here)
  --ales-cache DIR      directory for the group cubes as .npy, written once
                        and read back after (a group mean reads the whole
                        cube, which may sit on a slow volume)
  --ales-selection {binary,two_slot}
                        group flags: one 0/1 dimension per group (default) or
                        --max-drop drop slots

pyNOMIC (--instrument nomic):
  --obj OBJ [OBJ ...]   pyNOMIC object name(s) (the <obj>_NOMIC_*.npz prefix)
  --frames FRAMES       frame directory under the working dir (masked |
                        aligned)
  --binned              use pyNOMIC's <obj>_NOMIC_binned_evaluated.npz frames
  --pre-bin PRE_BIN     mean-bin every N frames at load time (memory)
  --parang-sign PARANG_SIGN
                        -1 flips the parallactic-angle sign
  --truenorth TRUENORTH
  --fwhm-px FWHM_PX     override the FWHM (default: Airy fit / 1.028 l/D)
  --name NAME           partition-name prefix (default: --obj)
  --r-ee R_EE           core radius (px) for the frame PSF normalization (1.5
                        l/D)
  --groups GROUPS [GROUPS ...]
                        image groups as partitions: 'auto' (pyNOMIC's star-
                        position split), JD split times, or @file with one
                        integer label per frame; default: no grouping
                        (partitions = chop states)
  --group-min-frames GROUP_MIN_FRAMES
                        groups with fewer frames are left out
  --group-smooth GROUP_SMOOTH
                        smoothing kernel (frames) of the auto split
```

## `klip-tpe reproduce`

```
usage: klip-tpe reproduce [-h] [--instrument {near,nomic,generic,ales}]
                          [--root ROOT [ROOT ...]] [--cube CUBE [CUBE ...]]
                          [--angles ANGLES [ANGLES ...]] [--psf PSF [PSF ...]]
                          [--ref-cube REF_CUBE [REF_CUBE ...]]
                          [--names NAMES [NAMES ...]]
                          [--star-flux STAR_FLUX [STAR_FLUX ...]]
                          [--pxscale PXSCALE] [--lam LAM] [--diam DIAM]
                          [--angle-sign ANGLE_SIGN] [--crop-half CROP_HALF]
                          [--center CENTER CENTER] [--wv-index WV_INDEX]
                          [--no-tags] [--forbidden-pa PA HALFWIDTH]
                          [--mask-line PA HALFWIDTH] [--ales-dataset NAME]
                          [--ales-nights NIGHT [NIGHT ...]]
                          [--ales-target NAME] [--ales-ref NAME]
                          [--ales-reflib] [--ales-ref-bin N]
                          [--ales-reflib-science {all,searched}] [--ales-sdi]
                          [--ales-sdi-cap N]
                          [--ales-sdi-lenders {all,selected}]
                          [--ales-groups N] [--ales-channels C0 C1]
                          [--ales-only gNN [gNN ...]] [--ales-max-excluded N]
                          [--ales-prefer-um UM] [--ales-representative gNN]
                          [--ales-angle-offset DEG] [--ales-tag-r-in PX]
                          [--ales-cache DIR]
                          [--ales-selection {binary,two_slot}]
                          [--nights NIGHTS [NIGHTS ...]]
                          [--backend {klip,pyklip,vip}]
                          [--rotate {auto,scipy,opencv}] [--obj OBJ [OBJ ...]]
                          [--frames FRAMES] [--binned] [--pre-bin PRE_BIN]
                          [--parang-sign PARANG_SIGN] [--truenorth TRUENORTH]
                          [--fwhm-px FWHM_PX] [--name NAME] [--r-ee R_EE]
                          [--groups GROUPS [GROUPS ...]]
                          [--group-min-frames GROUP_MIN_FRAMES]
                          [--group-smooth GROUP_SMOOTH]
                          [--max-frames MAX_FRAMES] [--workers WORKERS]
                          [--pool {auto,processes,threads}]
                          [--threads-per-job THREADS_PER_JOB]
                          [--job-thread-scale JOB_THREAD_SCALE]
                          [--gpu-share GPU_SHARE]
                          [--gpu-place {side,whole,split}]
                          [--gpu-queue GPU_QUEUE]
                          [--gpu-adapt-every GPU_ADAPT_EVERY]
                          [--gpu-workers GPU_WORKERS]
                          [--gpu-device GPU_DEVICE]
                          [--weighting {equal,sqrt_texp}]
                          [--partition-combine {coverage,inverse_variance,scalar}]
                          [--fast] [--klip-gram {target,zone}] [--no-library]
                          [--no-clean-subtract] [--ladder-pair]
                          [--n-min-ref N_MIN_REF] [--ref-frac REF_FRAC]
                          [--bin-min N] [--bin-max N] [--known RHO PA]
                          [--psflib DIR] [--north {files,constant}]
                          [--cube-name NAME]
                          [--drop-frames NIGHT:INDEX[,INDEX...]]
                          [--subtract-sources FILE] [--subtract-line FILE]
                          [--inject-sources FILE] [--metric {mawet,fmmf}]
                          [--declip-isolated | --no-declip-isolated]
                          [--run-dir RUN_DIR] [--out OUT] [--batch BATCH]
                          [--display] [--no-display]
                          [--display-every DISPLAY_EVERY]
                          [--pdf-every PDF_EVERY]
                          [--pdf-force-every PDF_FORCE_EVERY]
                          [--movie-every MOVIE_EVERY] [--show [SHOW]]
                          [--aliens] [--window-scale WINDOW_SCALE]
                          [--stitch-scale {radial,tile,one}]

options:
  -h, --help            show this help message and exit
  --instrument {near,nomic,generic,ales}
                        near: NEAR campaign tree under --root; nomic: pyNOMIC
                        working directory under --root; generic: any
                        registered cube (--cube/--angles/--psf ...); ales: an
                        LBTI/ALES reduction's products under --root,
                        wavelength groups as partitions
  --root ROOT [ROOT ...]
                        NEAR: data root. nomic: pyNOMIC working directory (one
                        per --obj, or one for all). generic: optional base
                        directory for the run directory. ales: the reduction's
                        products directory, read only (the run goes to --run-
                        dir), or --ales-dataset
  --nights NIGHTS [NIGHTS ...]
  --backend {klip,pyklip,vip}
                        PSF-subtraction engine: built-in annular KLIP
                        (default), pyKLIP or VIP (must be installed)
  --rotate {auto,scipy,opencv}
                        the library a new run rotates its frames with: auto
                        (default, or KLIP_TPE_ROTATE): OpenCV 5 when
                        installed, about 5x faster, else scipy. A resumed run
                        keeps the one it recorded
  --max-frames MAX_FRAMES
                        use only the first N frames per night (tests)
  --workers WORKERS     worker budget, the threads the jobs running together
                        may use: 'auto' (default) = one per physical core,
                        less --threads-per-job for each card's lane under
                        --gpu-place side, 'all' = every logical CPU (hardware
                        threads included; 'auto' before 2026-10-27), an
                        integer pins it, -k = one per physical core less k
  --pool {auto,processes,threads}
                        how the budget is spent: forked worker processes
                        (default; the IDL bridges) or threads
  --threads-per-job THREADS_PER_JOB
                        threads per partition job on average (default 2, 4
                        before 2026-10-27). The pool gets workers / threads-
                        per-job processes, never fewer than min(workers, 2 x
                        partitions). A job expected to take long gets up to
                        --job-thread-scale times as many and a light one 1
  --job-thread-scale JOB_THREAD_SCALE
                        most threads a job expected to take long gets, as a
                        multiple of --threads-per-job (default 4). The jobs
                        running together can then hold well over --workers
                        threads. On a machine other users share, 2 or 1 holds
                        the load nearer --workers. The images do not depend on
                        it
  --gpu-share GPU_SHARE
                        whether each card (an NVIDIA GPU, through
                        klip_tpe.gpu_reducer) takes part, under --gpu-place
                        side, where any number above 0 turns it on. Under
                        whole, the percentage of the search's trials each card
                        reduces, the rest on the CPU workers, or of their
                        injected draws under split. 'auto' (the default for a
                        new run, where Linux shows a card and the module is
                        there, else 0): start at 50 of the trials (12 of the
                        draws under split) and re-balance every --gpu-adapt-
                        every trials from the work the cards and the CPU
                        workers do a second at full load, the jobs weighed by
                        their estimated cost, so that they keep pace (under
                        split: from the jobs, so that they finish the trials'
                        jobs together). A number, or one per card (12,8),
                        stays as set. A run keeps its share, and each trial's,
                        across resumes (card.json, the checkpoint)
  --gpu-place {side,whole,split}
                        where the search's trials go with a card. 'side' (the
                        default for a new run): each card a lane of its own
                        beside the CPU workers', keeping --gpu-queue trials
                        queued and asking for its next as it scores one, from
                        every trial scored so far, so the CPU workers' trials
                        go out and come in as they would with no card, and a
                        run with a card is never slower than the CPU alone.
                        Outside the search the card takes a job waiting for
                        the CPU workers whenever it has a worker free, the
                        validation's and the final grid's among them, and the
                        CPU workers back up what it still holds once they run
                        out of work (since 2026-12-08, card_jobs.jsonl).
                        'whole' (the default from 2026-11-29 to 2026-12-06):
                        each trial, clean reduction and all, to one card or to
                        the CPU workers, by the share and the hash of the
                        trial's tag. 'split': each trial sends a card its
                        share of its injected draws, lowest hash of the
                        evaluation, the draw and the night first, and its
                        clean reduction stays on the CPU, as runs started
                        before 2026-11-29 do. A run keeps its placement across
                        resumes (card.json, the checkpoint), and a change
                        starts the automatic share again
  --gpu-queue GPU_QUEUE
                        trials each card's lane keeps queued under --gpu-place
                        side. 'auto' (the default for a new run): start at 2,
                        one on the card and one waiting, and every 25 trials
                        queue one more when the card sat idle with nothing of
                        its own to do 10 % of the time or more, up to 8, and
                        one fewer when it was idle 2 % or less with a trial
                        and a half's jobs to spare. A number stays as set (2
                        before 2026-12-08). A run keeps its setting
                        (card.json)
  --gpu-adapt-every GPU_ADAPT_EVERY
                        trials between two re-balances of --gpu-share auto
                        under --gpu-place whole or split (default 25)
  --gpu-workers GPU_WORKERS
                        worker processes on each card (default 1, 3 before
                        2026-11-29, and a run keeps its number). Without MPS
                        the card runs their kernels in turns, so a second
                        worker only overlaps a job's host steps, which can pay
                        at large bins. At bin 1 one worker was fastest, and
                        each worker holds 1/N of the card's memory
  --gpu-device GPU_DEVICE
                        the card the card workers use, as CUDA_VISIBLE_DEVICES
                        takes it: an index in CUDA's order or a UUID (nvidia-
                        smi -L). Several, as 0,1, or 'all' use every card
                        named, each with its own workers and share. Default:
                        what the run has been using (card.json), else
                        CUDA_VISIBLE_DEVICES, which is then recorded, so a
                        resume keeps the card
  --weighting {equal,sqrt_texp}
  --partition-combine {coverage,inverse_variance,scalar}
                        how the partitions' images are combined
                        (RunConfig.partition_combine). 'coverage' (the default
                        for new runs) weights each partition at each pixel by
                        the fraction of its residual frames with data there,
                        so a partition's coverage edge draws no line and
                        frames without NaN combine as before, but where a turn
                        brings in a frame's corner. 'inverse_variance' weights
                        it by its frames there over its noise per frame, which
                        also weights partitions without NaN and can favor an
                        over-subtracted one. 'scalar' takes one weight per
                        partition, as runs made before 2026-11-28 do.
                        --weighting multiplies in. A resumed run keeps its
                        own, and rereduce, elect and rescore take it for their
                        reductions
  --fast                single-basis KLIP (angsep/anglemax not searched)
  --klip-gram {target,zone}
                        how the per-target KLIP forms each target's reference
                        covariance. 'target' (default) works from its
                        references' pixels and forms all modes. 'zone' reads
                        it off one Gram matrix per zone and projects the
                        target without forming the modes, the same KLIP to
                        float64 rounding but not to the bit, and about twice
                        as fast per target at small bins. A run keeps the mode
                        it was started or last resumed with (its
                        klip_gram.json) unless this is given
  --no-library
  --no-clean-subtract
  --ladder-pair         two-source annulus: use the pre-2026-09-05 two-rung
                        radial ladder instead of both sources at the annulus'
                        area-weighted mid radius (only to reproduce older IDL
                        runs)
  --n-min-ref N_MIN_REF
  --ref-frac REF_FRAC
  --bin-min N           generic / ales: floor of the temporal bin, as a
                        projection (MinBinGuard): a draw below it is evaluated
                        at N frames per bin. Cost, not correctness: on a long
                        sequence bin 1 costs tens of times more than bin 5
                        (default 1 = no floor)
  --bin-max N           generic / ales: top of the searched temporal-bin
                        range, frames per bin (default: ales 30, generic
                        nframes / 8). A winner sitting on it
                        (distance_to_bounds bin = 0) wants it higher
  --known RHO PA
  --psflib DIR          near: the PSF library's directory (default
                        ROOT/psflib), e.g. psflib_v2. Recorded in
                        run_setup.json and kept on resume, extend and rereduce
                        when not typed
  --north {files,constant}
                        near: each frame's true north at derotation and in the
                        injection azimuth. files (a new run's default): each
                        night's AB_truenorth_clean.txt, one number per frame,
                        where there is one, else 36.5 deg. constant: 36.5 deg
                        for every frame. Recorded in run_setup.json with each
                        file's SHA-1. resume, extend and rereduce keep the
                        run's own and refuse a recorded file that is gone or
                        has changed. A run made before 2026-11-01 used 36.5
  --cube-name NAME      near: the cube read in each night's directory (default
                        AB_cube_skysub_cen_clean.fits, or AB_cube_crop150.fits
                        where only that is there), e.g. a reduction's
                        AB_cube_skysub_cen_clean_abline.fits. Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --drop-frames NIGHT:INDEX[,INDEX...]
                        near: frames left out of a night at load, before the
                        frame tags, the frame cut, binning and the injections
                        see them: the night (n4 or 4), a colon and the frames'
                        indices in the night's cube, counted from 0, e.g.
                        n4:551. It may repeat, and 'none' drops nothing (on
                        rereduce, in place of the run's list). Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --subtract-sources FILE
                        point sources taken out of every frame once, at load:
                        one per line, rho (arcsec), PA (deg) and contrast,
                        each injected with the negative of its contrast by the
                        injection code, so placement, true north, center, flux
                        unit and throughput are a draw's. Every reduction sees
                        the edited frames, the KLIP-FM model cube does not.
                        Recorded in the run's checkpoint, and kept on resume
                        and extend when not typed
  --subtract-line FILE  a line through the star taken out of every frame once,
                        at load, from a node file: 'pa', 'step' (px) and
                        optional 'rho_max' lines, then |s| (arcsec) with the
                        ridge's peak contrast on each half-line. The chain is
                        a source every step px from the first node to rho_max
                        (default the crop edge), each at a(s) step / L, with L
                        the injection PSF's line integral; as --subtract-
                        sources otherwise (klip-tpe fit-chain --line-nodes
                        writes such a file)
  --inject-sources FILE
                        point sources added to every frame once, at load,
                        after any subtraction: one per line, rho (arcsec), PA
                        (deg) and contrast, by the code a draw's injection
                        uses, e.g. planets put on a line to see what its
                        subtraction does to them. Every reduction sees them,
                        the KLIP-FM model cube does not. Recorded in the run's
                        checkpoint, and kept on resume and extend when not
                        typed
  --metric {mawet,fmmf}
                        detection metric: 'mawet' (default) filters with the
                        injection PSF; 'fmmf' forward-models that PSF through
                        each configuration's own subtraction and filters with
                        the result (klip_tpe.fmmf)
  --declip-isolated     the despike before the matched filter spares a pixel
                        whose neighbors stand out with it, such as an
                        undersampled core, and still replaces a hot pixel (the
                        default for a new run). A command on a run takes the
                        run's own rule, and resume, extend and reproduce
                        refuse another
  --no-declip-isolated  despike as the IDL predecessor does, as runs made
                        before 2026-11-29 did (the default of compare, replay
                        and --from-idl-setup)
  --run-dir RUN_DIR     the run to reproduce, or 'last' (default) for the
                        newest on record
  --out OUT             the reproduction's run directory (default <run-
                        dir>_reproduced)
  --batch BATCH         trials in flight while reproducing, which changes no
                        result (default: the run's last)
  --display
  --no-display
  --display-every DISPLAY_EVERY
  --pdf-every PDF_EVERY
  --pdf-force-every PDF_FORCE_EVERY
  --movie-every MOVIE_EVERY
  --show [SHOW]
  --aliens
  --window-scale WINDOW_SCALE
  --stitch-scale {radial,tile,one}
                        how the stitched image cells are scaled (as for the
                        run commands)

generic cubes (--instrument generic / klip-tpe generic):
  --cube CUBE [CUBE ...]
                        registered cube(s), (n, ny, nx) FITS; one per
                        partition
  --angles ANGLES [ANGLES ...]
                        derotation angles FITS (one per cube; CCW to North-up)
  --psf PSF [PSF ...]   generic: off-axis PSF template FITS (one, or one per
                        cube); nomic: airy (default) | frame | gaussian
  --ref-cube REF_CUBE [REF_CUBE ...]
                        PSF-reference cube(s) for RDI/ARDI (one per cube)
  --names NAMES [NAMES ...]
                        partition names (default: cube file stems)
  --star-flux STAR_FLUX [STAR_FLUX ...]
                        star flux per cube, in the science frames' own units
                        and in the template's normalization aperture; omit it
                        and the contrast axis is in template units
  --pxscale PXSCALE     arcsec / px. generic: the cubes' scale. near: the
                        plate scale the pixel constants follow (lambda/D, the
                        FWHM). A new run takes 0.0445, the scale of the 2026
                        astrometry. A run keeps the scale it was made with
                        (run_setup.json), and one made before 2026-11-01,
                        which did not record it, 0.0456
  --lam LAM             wavelength (m)
  --diam DIAM           aperture diameter (m) for lambda/D
  --angle-sign ANGLE_SIGN
                        -1 flips the derotation-angle sign
  --crop-half CROP_HALF
                        crop to 2h+1 px around --center (generic default: full
                        frame; nomic default: 75)
  --center CENTER CENTER
                        star pixel (x y); default: array center
  --wv-index WV_INDEX   channel of a 4-d IFS cube
  --no-tags             no data-derived frame-quality tags (no frame
                        selection)
  --forbidden-pa PA HALFWIDTH
                        near / generic / ales: no injection within HALFWIDTH
                        deg of position angle PA (a known companion's azimuth,
                        a disk, a line through the star); may repeat
  --mask-line PA HALFWIDTH
                        near / generic / ales: leave the pixels within
                        HALFWIDTH px of the line through the star at position
                        angle PA (both sides) out of the noise apertures; may
                        repeat. Pair it with --forbidden-pa on the same PA and
                        PA+180, so injections stay off it too

LBTI/ALES (--instrument ales):
  --ales-dataset NAME   a public ALES data set in the release layout,
                        downloaded once into $KLIP_TPE_DATA
                        (klip_tpe.datasets: lbti_ales_mwc758), one partition
                        per night and wavelength group, in place of --root
  --ales-nights NIGHT [NIGHT ...]
                        with --ales-dataset: the nights to load, as dates
                        (20191114) or labels (n1), all by default
  --ales-target NAME    prefix of the product files under --root
                        (NAME_cube_cen_clean.fits ...; default TARGET)
  --ales-ref NAME       reference star whose products sit beside the target's
                        (e.g. REF): its group means become each group's RDI
                        library (default: none, RDI off)
  --ales-reflib         search the reference star as a library: nkeep_psfref,
                        the reference means most correlated with each target
                        frame, searched from 0 (plain ADI, to the bit) to the
                        whole pool, on top of the ADI references (needs
                        --ales-ref)
  --ales-ref-bin N      the reference star's frames in consecutive means of N
                        before anything else (default 5; 1 = every frame)
  --ales-reflib-science {all,searched}
                        the science pool of the searched library: every frame
                        the ADI rule admits (default) or a searched count too,
                        nkeep_altroll, whose 0 is pure RDI
  --ales-sdi            ADI, SDI and RDI in one KLIP step: the other groups'
                        frames, rescaled to each group's wavelength, join its
                        library as a pool; nkeep_sdi (the rows most correlated
                        with each target frame among those the displacement
                        rule admits) is searched from 0 (no SDI) to --ales-
                        sdi-cap. A reference star given (--ales-ref) is the
                        library's third pool, searched. nkeep_sdi =
                        nkeep_psfref = 0 is plain ADI, to the bit
  --ales-sdi-cap N      most-correlated SDI rows a target frame may take, the
                        top of nkeep_sdi (default 100; the per-target cost
                        grows with the square of the basis)
  --ales-sdi-lenders {all,selected}
                        which groups lend SDI rows: every group, excluded ones
                        too (default), or only the groups the configuration
                        includes
  --ales-groups N       wavelength groups over the usable channels, equally
                        spaced in ln(lambda) (default 20; 15 = one R = 40
                        resolution element each)
  --ales-channels C0 C1
                        first and last usable channel, inclusive (default 6
                        88)
  --ales-only gNN [gNN ...]
                        load these groups only (checks and short runs)
  --ales-max-excluded N
                        the group flags may switch off at most N groups; a
                        proposal past that has groups switched back on,
                        nearest --ales-prefer-um first (default 10; -1 = no
                        bound)
  --ales-prefer-um UM   wavelength the group bound restores groups towards
                        (default 3.7)
  --ales-representative gNN
                        the group whose FWHM and matched filter stand for the
                        combined image (default: the group at the mean
                        wavelength)
  --ales-angle-offset DEG
                        added to LBT_PARA once: the derotation is CCW by
                        LBT_PARA + this (default 180)
  --ales-tag-r-in PX    inner radius of the frame-quality tags' annulus
                        (default 2 spaxels: the star's core and halo; 6, the
                        generic default, is background-dominated here)
  --ales-cache DIR      directory for the group cubes as .npy, written once
                        and read back after (a group mean reads the whole
                        cube, which may sit on a slow volume)
  --ales-selection {binary,two_slot}
                        group flags: one 0/1 dimension per group (default) or
                        --max-drop drop slots

pyNOMIC (--instrument nomic):
  --obj OBJ [OBJ ...]   pyNOMIC object name(s) (the <obj>_NOMIC_*.npz prefix)
  --frames FRAMES       frame directory under the working dir (masked |
                        aligned)
  --binned              use pyNOMIC's <obj>_NOMIC_binned_evaluated.npz frames
  --pre-bin PRE_BIN     mean-bin every N frames at load time (memory)
  --parang-sign PARANG_SIGN
                        -1 flips the parallactic-angle sign
  --truenorth TRUENORTH
  --fwhm-px FWHM_PX     override the FWHM (default: Airy fit / 1.028 l/D)
  --name NAME           partition-name prefix (default: --obj)
  --r-ee R_EE           core radius (px) for the frame PSF normalization (1.5
                        l/D)
  --groups GROUPS [GROUPS ...]
                        image groups as partitions: 'auto' (pyNOMIC's star-
                        position split), JD split times, or @file with one
                        integer label per frame; default: no grouping
                        (partitions = chop states)
  --group-min-frames GROUP_MIN_FRAMES
                        groups with fewer frames are left out
  --group-smooth GROUP_SMOOTH
                        smoothing kernel (frames) of the auto split
```

## `klip-tpe fit-chain`

```
usage: klip-tpe fit-chain [-h] [--instrument {near,nomic,generic,ales}]
                          [--root ROOT [ROOT ...]] [--cube CUBE [CUBE ...]]
                          [--angles ANGLES [ANGLES ...]] [--psf PSF [PSF ...]]
                          [--ref-cube REF_CUBE [REF_CUBE ...]]
                          [--names NAMES [NAMES ...]]
                          [--star-flux STAR_FLUX [STAR_FLUX ...]]
                          [--pxscale PXSCALE] [--lam LAM] [--diam DIAM]
                          [--angle-sign ANGLE_SIGN] [--crop-half CROP_HALF]
                          [--center CENTER CENTER] [--wv-index WV_INDEX]
                          [--no-tags] [--forbidden-pa PA HALFWIDTH]
                          [--mask-line PA HALFWIDTH] [--ales-dataset NAME]
                          [--ales-nights NIGHT [NIGHT ...]]
                          [--ales-target NAME] [--ales-ref NAME]
                          [--ales-reflib] [--ales-ref-bin N]
                          [--ales-reflib-science {all,searched}] [--ales-sdi]
                          [--ales-sdi-cap N]
                          [--ales-sdi-lenders {all,selected}]
                          [--ales-groups N] [--ales-channels C0 C1]
                          [--ales-only gNN [gNN ...]] [--ales-max-excluded N]
                          [--ales-prefer-um UM] [--ales-representative gNN]
                          [--ales-angle-offset DEG] [--ales-tag-r-in PX]
                          [--ales-cache DIR]
                          [--ales-selection {binary,two_slot}]
                          [--nights NIGHTS [NIGHTS ...]]
                          [--backend {klip,pyklip,vip}]
                          [--rotate {auto,scipy,opencv}] [--obj OBJ [OBJ ...]]
                          [--frames FRAMES] [--binned] [--pre-bin PRE_BIN]
                          [--parang-sign PARANG_SIGN] [--truenorth TRUENORTH]
                          [--fwhm-px FWHM_PX] [--name NAME] [--r-ee R_EE]
                          [--groups GROUPS [GROUPS ...]]
                          [--group-min-frames GROUP_MIN_FRAMES]
                          [--group-smooth GROUP_SMOOTH]
                          [--max-frames MAX_FRAMES] [--workers WORKERS]
                          [--pool {auto,processes,threads}]
                          [--threads-per-job THREADS_PER_JOB]
                          [--job-thread-scale JOB_THREAD_SCALE]
                          [--gpu-share GPU_SHARE]
                          [--gpu-place {side,whole,split}]
                          [--gpu-queue GPU_QUEUE]
                          [--gpu-adapt-every GPU_ADAPT_EVERY]
                          [--gpu-workers GPU_WORKERS]
                          [--gpu-device GPU_DEVICE]
                          [--weighting {equal,sqrt_texp}]
                          [--partition-combine {coverage,inverse_variance,scalar}]
                          [--fast] [--klip-gram {target,zone}] [--no-library]
                          [--no-clean-subtract] [--ladder-pair]
                          [--n-min-ref N_MIN_REF] [--ref-frac REF_FRAC]
                          [--bin-min N] [--bin-max N] [--known RHO PA]
                          [--psflib DIR] [--north {files,constant}]
                          [--cube-name NAME]
                          [--drop-frames NIGHT:INDEX[,INDEX...]]
                          [--subtract-sources FILE] [--subtract-line FILE]
                          [--inject-sources FILE] [--metric {mawet,fmmf}]
                          [--declip-isolated | --no-declip-isolated]
                          [--run-dir RUN_DIR] [--chain FILE]
                          [--line-nodes FILE] [--per-night] [--line-pa PA]
                          [--halfwidth PX] [--rho-range RMIN RMAX]
                          [--mask RHO PA RADIUS] [--mask-candidates TIERS]
                          [--no-mask-known] [--out DIR]

options:
  -h, --help            show this help message and exit
  --instrument {near,nomic,generic,ales}
                        near: NEAR campaign tree under --root; nomic: pyNOMIC
                        working directory under --root; generic: any
                        registered cube (--cube/--angles/--psf ...); ales: an
                        LBTI/ALES reduction's products under --root,
                        wavelength groups as partitions
  --root ROOT [ROOT ...]
                        NEAR: data root. nomic: pyNOMIC working directory (one
                        per --obj, or one for all). generic: optional base
                        directory for the run directory. ales: the reduction's
                        products directory, read only (the run goes to --run-
                        dir), or --ales-dataset
  --nights NIGHTS [NIGHTS ...]
  --backend {klip,pyklip,vip}
                        PSF-subtraction engine: built-in annular KLIP
                        (default), pyKLIP or VIP (must be installed)
  --rotate {auto,scipy,opencv}
                        the library a new run rotates its frames with: auto
                        (default, or KLIP_TPE_ROTATE): OpenCV 5 when
                        installed, about 5x faster, else scipy. A resumed run
                        keeps the one it recorded
  --max-frames MAX_FRAMES
                        use only the first N frames per night (tests)
  --workers WORKERS     worker budget, the threads the jobs running together
                        may use: 'auto' (default) = one per physical core,
                        less --threads-per-job for each card's lane under
                        --gpu-place side, 'all' = every logical CPU (hardware
                        threads included; 'auto' before 2026-10-27), an
                        integer pins it, -k = one per physical core less k
  --pool {auto,processes,threads}
                        how the budget is spent: forked worker processes
                        (default; the IDL bridges) or threads
  --threads-per-job THREADS_PER_JOB
                        threads per partition job on average (default 2, 4
                        before 2026-10-27). The pool gets workers / threads-
                        per-job processes, never fewer than min(workers, 2 x
                        partitions). A job expected to take long gets up to
                        --job-thread-scale times as many and a light one 1
  --job-thread-scale JOB_THREAD_SCALE
                        most threads a job expected to take long gets, as a
                        multiple of --threads-per-job (default 4). The jobs
                        running together can then hold well over --workers
                        threads. On a machine other users share, 2 or 1 holds
                        the load nearer --workers. The images do not depend on
                        it
  --gpu-share GPU_SHARE
                        whether each card (an NVIDIA GPU, through
                        klip_tpe.gpu_reducer) takes part, under --gpu-place
                        side, where any number above 0 turns it on. Under
                        whole, the percentage of the search's trials each card
                        reduces, the rest on the CPU workers, or of their
                        injected draws under split. 'auto' (the default for a
                        new run, where Linux shows a card and the module is
                        there, else 0): start at 50 of the trials (12 of the
                        draws under split) and re-balance every --gpu-adapt-
                        every trials from the work the cards and the CPU
                        workers do a second at full load, the jobs weighed by
                        their estimated cost, so that they keep pace (under
                        split: from the jobs, so that they finish the trials'
                        jobs together). A number, or one per card (12,8),
                        stays as set. A run keeps its share, and each trial's,
                        across resumes (card.json, the checkpoint)
  --gpu-place {side,whole,split}
                        where the search's trials go with a card. 'side' (the
                        default for a new run): each card a lane of its own
                        beside the CPU workers', keeping --gpu-queue trials
                        queued and asking for its next as it scores one, from
                        every trial scored so far, so the CPU workers' trials
                        go out and come in as they would with no card, and a
                        run with a card is never slower than the CPU alone.
                        Outside the search the card takes a job waiting for
                        the CPU workers whenever it has a worker free, the
                        validation's and the final grid's among them, and the
                        CPU workers back up what it still holds once they run
                        out of work (since 2026-12-08, card_jobs.jsonl).
                        'whole' (the default from 2026-11-29 to 2026-12-06):
                        each trial, clean reduction and all, to one card or to
                        the CPU workers, by the share and the hash of the
                        trial's tag. 'split': each trial sends a card its
                        share of its injected draws, lowest hash of the
                        evaluation, the draw and the night first, and its
                        clean reduction stays on the CPU, as runs started
                        before 2026-11-29 do. A run keeps its placement across
                        resumes (card.json, the checkpoint), and a change
                        starts the automatic share again
  --gpu-queue GPU_QUEUE
                        trials each card's lane keeps queued under --gpu-place
                        side. 'auto' (the default for a new run): start at 2,
                        one on the card and one waiting, and every 25 trials
                        queue one more when the card sat idle with nothing of
                        its own to do 10 % of the time or more, up to 8, and
                        one fewer when it was idle 2 % or less with a trial
                        and a half's jobs to spare. A number stays as set (2
                        before 2026-12-08). A run keeps its setting
                        (card.json)
  --gpu-adapt-every GPU_ADAPT_EVERY
                        trials between two re-balances of --gpu-share auto
                        under --gpu-place whole or split (default 25)
  --gpu-workers GPU_WORKERS
                        worker processes on each card (default 1, 3 before
                        2026-11-29, and a run keeps its number). Without MPS
                        the card runs their kernels in turns, so a second
                        worker only overlaps a job's host steps, which can pay
                        at large bins. At bin 1 one worker was fastest, and
                        each worker holds 1/N of the card's memory
  --gpu-device GPU_DEVICE
                        the card the card workers use, as CUDA_VISIBLE_DEVICES
                        takes it: an index in CUDA's order or a UUID (nvidia-
                        smi -L). Several, as 0,1, or 'all' use every card
                        named, each with its own workers and share. Default:
                        what the run has been using (card.json), else
                        CUDA_VISIBLE_DEVICES, which is then recorded, so a
                        resume keeps the card
  --weighting {equal,sqrt_texp}
  --partition-combine {coverage,inverse_variance,scalar}
                        how the partitions' images are combined
                        (RunConfig.partition_combine). 'coverage' (the default
                        for new runs) weights each partition at each pixel by
                        the fraction of its residual frames with data there,
                        so a partition's coverage edge draws no line and
                        frames without NaN combine as before, but where a turn
                        brings in a frame's corner. 'inverse_variance' weights
                        it by its frames there over its noise per frame, which
                        also weights partitions without NaN and can favor an
                        over-subtracted one. 'scalar' takes one weight per
                        partition, as runs made before 2026-11-28 do.
                        --weighting multiplies in. A resumed run keeps its
                        own, and rereduce, elect and rescore take it for their
                        reductions
  --fast                single-basis KLIP (angsep/anglemax not searched)
  --klip-gram {target,zone}
                        how the per-target KLIP forms each target's reference
                        covariance. 'target' (default) works from its
                        references' pixels and forms all modes. 'zone' reads
                        it off one Gram matrix per zone and projects the
                        target without forming the modes, the same KLIP to
                        float64 rounding but not to the bit, and about twice
                        as fast per target at small bins. A run keeps the mode
                        it was started or last resumed with (its
                        klip_gram.json) unless this is given
  --no-library
  --no-clean-subtract
  --ladder-pair         two-source annulus: use the pre-2026-09-05 two-rung
                        radial ladder instead of both sources at the annulus'
                        area-weighted mid radius (only to reproduce older IDL
                        runs)
  --n-min-ref N_MIN_REF
  --ref-frac REF_FRAC
  --bin-min N           generic / ales: floor of the temporal bin, as a
                        projection (MinBinGuard): a draw below it is evaluated
                        at N frames per bin. Cost, not correctness: on a long
                        sequence bin 1 costs tens of times more than bin 5
                        (default 1 = no floor)
  --bin-max N           generic / ales: top of the searched temporal-bin
                        range, frames per bin (default: ales 30, generic
                        nframes / 8). A winner sitting on it
                        (distance_to_bounds bin = 0) wants it higher
  --known RHO PA
  --psflib DIR          near: the PSF library's directory (default
                        ROOT/psflib), e.g. psflib_v2. Recorded in
                        run_setup.json and kept on resume, extend and rereduce
                        when not typed
  --north {files,constant}
                        near: each frame's true north at derotation and in the
                        injection azimuth. files (a new run's default): each
                        night's AB_truenorth_clean.txt, one number per frame,
                        where there is one, else 36.5 deg. constant: 36.5 deg
                        for every frame. Recorded in run_setup.json with each
                        file's SHA-1. resume, extend and rereduce keep the
                        run's own and refuse a recorded file that is gone or
                        has changed. A run made before 2026-11-01 used 36.5
  --cube-name NAME      near: the cube read in each night's directory (default
                        AB_cube_skysub_cen_clean.fits, or AB_cube_crop150.fits
                        where only that is there), e.g. a reduction's
                        AB_cube_skysub_cen_clean_abline.fits. Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --drop-frames NIGHT:INDEX[,INDEX...]
                        near: frames left out of a night at load, before the
                        frame tags, the frame cut, binning and the injections
                        see them: the night (n4 or 4), a colon and the frames'
                        indices in the night's cube, counted from 0, e.g.
                        n4:551. It may repeat, and 'none' drops nothing (on
                        rereduce, in place of the run's list). Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --subtract-sources FILE
                        point sources taken out of every frame once, at load:
                        one per line, rho (arcsec), PA (deg) and contrast,
                        each injected with the negative of its contrast by the
                        injection code, so placement, true north, center, flux
                        unit and throughput are a draw's. Every reduction sees
                        the edited frames, the KLIP-FM model cube does not.
                        Recorded in the run's checkpoint, and kept on resume
                        and extend when not typed
  --subtract-line FILE  a line through the star taken out of every frame once,
                        at load, from a node file: 'pa', 'step' (px) and
                        optional 'rho_max' lines, then |s| (arcsec) with the
                        ridge's peak contrast on each half-line. The chain is
                        a source every step px from the first node to rho_max
                        (default the crop edge), each at a(s) step / L, with L
                        the injection PSF's line integral; as --subtract-
                        sources otherwise (klip-tpe fit-chain --line-nodes
                        writes such a file)
  --inject-sources FILE
                        point sources added to every frame once, at load,
                        after any subtraction: one per line, rho (arcsec), PA
                        (deg) and contrast, by the code a draw's injection
                        uses, e.g. planets put on a line to see what its
                        subtraction does to them. Every reduction sees them,
                        the KLIP-FM model cube does not. Recorded in the run's
                        checkpoint, and kept on resume and extend when not
                        typed
  --metric {mawet,fmmf}
                        detection metric: 'mawet' (default) filters with the
                        injection PSF; 'fmmf' forward-models that PSF through
                        each configuration's own subtraction and filters with
                        the result (klip_tpe.fmmf)
  --declip-isolated     the despike before the matched filter spares a pixel
                        whose neighbors stand out with it, such as an
                        undersampled core, and still replaces a hot pixel (the
                        default for a new run). A command on a run takes the
                        run's own rule, and resume, extend and reproduce
                        refuse another
  --no-declip-isolated  despike as the IDL predecessor does, as runs made
                        before 2026-11-29 did (the default of compare, replay
                        and --from-idl-setup)
  --run-dir RUN_DIR     the finished run (default: the newest on record)
  --chain FILE          one source per line: rho (arcsec), PA (deg), contrast
                        per unit node value, and a node label; a source shared
                        by two nodes is on two lines. Without labels the whole
                        chain is one node and the fit scales it
  --line-nodes FILE     in place of --chain: a node file (as --subtract-line
                        reads), one basis per node and half-line, piecewise
                        linear and held at the last node to rho_max; the
                        fitted ridge contrasts go to line_fitted.txt, ready
                        for --subtract-line
  --per-night           then one amplitude per night for the fitted chain, its
                        shape held fixed (per_night.json)
  --line-pa PA          PA of the line the fit region follows (default: the
                        chain's own line)
  --halfwidth PX        fit the pixels within PX of the line (default 12)
  --rho-range RMIN RMAX
                        fit only the pixels RMIN-RMAX arcsec from the star,
                        e.g. 0.95 3.07 (default: the run's annuli)
  --mask RHO PA RADIUS  leave a circle out of the fit and the noise: RHO
                        (arcsec), PA (deg), RADIUS (px; 0 for 1.5 FWHM); may
                        repeat
  --mask-candidates TIERS
                        also leave out the run's candidates
                        (cand/candidates.txt) of these tiers, e.g. A or AB.
                        The line's own peaks can be listed as candidates, so
                        name only tiers that are not it
  --no-mask-known       keep the run's known sources in the fit
  --out DIR             output directory (default <run>_chainfit beside the
                        run, which is left as it is)

generic cubes (--instrument generic / klip-tpe generic):
  --cube CUBE [CUBE ...]
                        registered cube(s), (n, ny, nx) FITS; one per
                        partition
  --angles ANGLES [ANGLES ...]
                        derotation angles FITS (one per cube; CCW to North-up)
  --psf PSF [PSF ...]   generic: off-axis PSF template FITS (one, or one per
                        cube); nomic: airy (default) | frame | gaussian
  --ref-cube REF_CUBE [REF_CUBE ...]
                        PSF-reference cube(s) for RDI/ARDI (one per cube)
  --names NAMES [NAMES ...]
                        partition names (default: cube file stems)
  --star-flux STAR_FLUX [STAR_FLUX ...]
                        star flux per cube, in the science frames' own units
                        and in the template's normalization aperture; omit it
                        and the contrast axis is in template units
  --pxscale PXSCALE     arcsec / px. generic: the cubes' scale. near: the
                        plate scale the pixel constants follow (lambda/D, the
                        FWHM). A new run takes 0.0445, the scale of the 2026
                        astrometry. A run keeps the scale it was made with
                        (run_setup.json), and one made before 2026-11-01,
                        which did not record it, 0.0456
  --lam LAM             wavelength (m)
  --diam DIAM           aperture diameter (m) for lambda/D
  --angle-sign ANGLE_SIGN
                        -1 flips the derotation-angle sign
  --crop-half CROP_HALF
                        crop to 2h+1 px around --center (generic default: full
                        frame; nomic default: 75)
  --center CENTER CENTER
                        star pixel (x y); default: array center
  --wv-index WV_INDEX   channel of a 4-d IFS cube
  --no-tags             no data-derived frame-quality tags (no frame
                        selection)
  --forbidden-pa PA HALFWIDTH
                        near / generic / ales: no injection within HALFWIDTH
                        deg of position angle PA (a known companion's azimuth,
                        a disk, a line through the star); may repeat
  --mask-line PA HALFWIDTH
                        near / generic / ales: leave the pixels within
                        HALFWIDTH px of the line through the star at position
                        angle PA (both sides) out of the noise apertures; may
                        repeat. Pair it with --forbidden-pa on the same PA and
                        PA+180, so injections stay off it too

LBTI/ALES (--instrument ales):
  --ales-dataset NAME   a public ALES data set in the release layout,
                        downloaded once into $KLIP_TPE_DATA
                        (klip_tpe.datasets: lbti_ales_mwc758), one partition
                        per night and wavelength group, in place of --root
  --ales-nights NIGHT [NIGHT ...]
                        with --ales-dataset: the nights to load, as dates
                        (20191114) or labels (n1), all by default
  --ales-target NAME    prefix of the product files under --root
                        (NAME_cube_cen_clean.fits ...; default TARGET)
  --ales-ref NAME       reference star whose products sit beside the target's
                        (e.g. REF): its group means become each group's RDI
                        library (default: none, RDI off)
  --ales-reflib         search the reference star as a library: nkeep_psfref,
                        the reference means most correlated with each target
                        frame, searched from 0 (plain ADI, to the bit) to the
                        whole pool, on top of the ADI references (needs
                        --ales-ref)
  --ales-ref-bin N      the reference star's frames in consecutive means of N
                        before anything else (default 5; 1 = every frame)
  --ales-reflib-science {all,searched}
                        the science pool of the searched library: every frame
                        the ADI rule admits (default) or a searched count too,
                        nkeep_altroll, whose 0 is pure RDI
  --ales-sdi            ADI, SDI and RDI in one KLIP step: the other groups'
                        frames, rescaled to each group's wavelength, join its
                        library as a pool; nkeep_sdi (the rows most correlated
                        with each target frame among those the displacement
                        rule admits) is searched from 0 (no SDI) to --ales-
                        sdi-cap. A reference star given (--ales-ref) is the
                        library's third pool, searched. nkeep_sdi =
                        nkeep_psfref = 0 is plain ADI, to the bit
  --ales-sdi-cap N      most-correlated SDI rows a target frame may take, the
                        top of nkeep_sdi (default 100; the per-target cost
                        grows with the square of the basis)
  --ales-sdi-lenders {all,selected}
                        which groups lend SDI rows: every group, excluded ones
                        too (default), or only the groups the configuration
                        includes
  --ales-groups N       wavelength groups over the usable channels, equally
                        spaced in ln(lambda) (default 20; 15 = one R = 40
                        resolution element each)
  --ales-channels C0 C1
                        first and last usable channel, inclusive (default 6
                        88)
  --ales-only gNN [gNN ...]
                        load these groups only (checks and short runs)
  --ales-max-excluded N
                        the group flags may switch off at most N groups; a
                        proposal past that has groups switched back on,
                        nearest --ales-prefer-um first (default 10; -1 = no
                        bound)
  --ales-prefer-um UM   wavelength the group bound restores groups towards
                        (default 3.7)
  --ales-representative gNN
                        the group whose FWHM and matched filter stand for the
                        combined image (default: the group at the mean
                        wavelength)
  --ales-angle-offset DEG
                        added to LBT_PARA once: the derotation is CCW by
                        LBT_PARA + this (default 180)
  --ales-tag-r-in PX    inner radius of the frame-quality tags' annulus
                        (default 2 spaxels: the star's core and halo; 6, the
                        generic default, is background-dominated here)
  --ales-cache DIR      directory for the group cubes as .npy, written once
                        and read back after (a group mean reads the whole
                        cube, which may sit on a slow volume)
  --ales-selection {binary,two_slot}
                        group flags: one 0/1 dimension per group (default) or
                        --max-drop drop slots

pyNOMIC (--instrument nomic):
  --obj OBJ [OBJ ...]   pyNOMIC object name(s) (the <obj>_NOMIC_*.npz prefix)
  --frames FRAMES       frame directory under the working dir (masked |
                        aligned)
  --binned              use pyNOMIC's <obj>_NOMIC_binned_evaluated.npz frames
  --pre-bin PRE_BIN     mean-bin every N frames at load time (memory)
  --parang-sign PARANG_SIGN
                        -1 flips the parallactic-angle sign
  --truenorth TRUENORTH
  --fwhm-px FWHM_PX     override the FWHM (default: Airy fit / 1.028 l/D)
  --name NAME           partition-name prefix (default: --obj)
  --r-ee R_EE           core radius (px) for the frame PSF normalization (1.5
                        l/D)
  --groups GROUPS [GROUPS ...]
                        image groups as partitions: 'auto' (pyNOMIC's star-
                        position split), JD split times, or @file with one
                        integer label per frame; default: no grouping
                        (partitions = chop states)
  --group-min-frames GROUP_MIN_FRAMES
                        groups with fewer frames are left out
  --group-smooth GROUP_SMOOTH
                        smoothing kernel (frames) of the auto split
```

## `klip-tpe rereduce`

```
usage: klip-tpe rereduce [-h] [--instrument {near,nomic,generic,ales}]
                         [--root ROOT [ROOT ...]] [--cube CUBE [CUBE ...]]
                         [--angles ANGLES [ANGLES ...]] [--psf PSF [PSF ...]]
                         [--ref-cube REF_CUBE [REF_CUBE ...]]
                         [--names NAMES [NAMES ...]]
                         [--star-flux STAR_FLUX [STAR_FLUX ...]]
                         [--pxscale PXSCALE] [--lam LAM] [--diam DIAM]
                         [--angle-sign ANGLE_SIGN] [--crop-half CROP_HALF]
                         [--center CENTER CENTER] [--wv-index WV_INDEX]
                         [--no-tags] [--forbidden-pa PA HALFWIDTH]
                         [--mask-line PA HALFWIDTH] [--ales-dataset NAME]
                         [--ales-nights NIGHT [NIGHT ...]]
                         [--ales-target NAME] [--ales-ref NAME]
                         [--ales-reflib] [--ales-ref-bin N]
                         [--ales-reflib-science {all,searched}] [--ales-sdi]
                         [--ales-sdi-cap N]
                         [--ales-sdi-lenders {all,selected}] [--ales-groups N]
                         [--ales-channels C0 C1] [--ales-only gNN [gNN ...]]
                         [--ales-max-excluded N] [--ales-prefer-um UM]
                         [--ales-representative gNN] [--ales-angle-offset DEG]
                         [--ales-tag-r-in PX] [--ales-cache DIR]
                         [--ales-selection {binary,two_slot}]
                         [--nights NIGHTS [NIGHTS ...]]
                         [--backend {klip,pyklip,vip}]
                         [--rotate {auto,scipy,opencv}] [--obj OBJ [OBJ ...]]
                         [--frames FRAMES] [--binned] [--pre-bin PRE_BIN]
                         [--parang-sign PARANG_SIGN] [--truenorth TRUENORTH]
                         [--fwhm-px FWHM_PX] [--name NAME] [--r-ee R_EE]
                         [--groups GROUPS [GROUPS ...]]
                         [--group-min-frames GROUP_MIN_FRAMES]
                         [--group-smooth GROUP_SMOOTH]
                         [--max-frames MAX_FRAMES] [--workers WORKERS]
                         [--pool {auto,processes,threads}]
                         [--threads-per-job THREADS_PER_JOB]
                         [--job-thread-scale JOB_THREAD_SCALE]
                         [--gpu-share GPU_SHARE]
                         [--gpu-place {side,whole,split}]
                         [--gpu-queue GPU_QUEUE]
                         [--gpu-adapt-every GPU_ADAPT_EVERY]
                         [--gpu-workers GPU_WORKERS] [--gpu-device GPU_DEVICE]
                         [--weighting {equal,sqrt_texp}]
                         [--partition-combine {coverage,inverse_variance,scalar}]
                         [--fast] [--klip-gram {target,zone}] [--no-library]
                         [--no-clean-subtract] [--ladder-pair]
                         [--n-min-ref N_MIN_REF] [--ref-frac REF_FRAC]
                         [--bin-min N] [--bin-max N] [--known RHO PA]
                         [--psflib DIR] [--north {files,constant}]
                         [--cube-name NAME]
                         [--drop-frames NIGHT:INDEX[,INDEX...]]
                         [--subtract-sources FILE] [--subtract-line FILE]
                         [--inject-sources FILE] [--metric {mawet,fmmf}]
                         [--declip-isolated | --no-declip-isolated]
                         [--run-dir RUN_DIR] [--verify-sources FILE]
                         [--stitch-blend {mosaic,own,weighted}]
                         [--stitch-injections {all,own}] [--overlap-pads |
                         --no-overlap-pads] [--klip-nan-fit {masked,zero}]
                         [--nw-var {data,all}] [--snr-noise {on,off}]
                         [--snr-min-coverage SNR_MIN_COVERAGE]
                         [--bin-tail {fold,keep}] [--no-verify]
                         [--verify-snr {search,idl}]
                         [--verify-position {given,peak}]
                         [--base-winners FILE] [--out DIR] [--overwrite]

options:
  -h, --help            show this help message and exit
  --instrument {near,nomic,generic,ales}
                        near: NEAR campaign tree under --root; nomic: pyNOMIC
                        working directory under --root; generic: any
                        registered cube (--cube/--angles/--psf ...); ales: an
                        LBTI/ALES reduction's products under --root,
                        wavelength groups as partitions
  --root ROOT [ROOT ...]
                        NEAR: data root. nomic: pyNOMIC working directory (one
                        per --obj, or one for all). generic: optional base
                        directory for the run directory. ales: the reduction's
                        products directory, read only (the run goes to --run-
                        dir), or --ales-dataset
  --nights NIGHTS [NIGHTS ...]
  --backend {klip,pyklip,vip}
                        PSF-subtraction engine: built-in annular KLIP
                        (default), pyKLIP or VIP (must be installed)
  --rotate {auto,scipy,opencv}
                        the library a new run rotates its frames with: auto
                        (default, or KLIP_TPE_ROTATE): OpenCV 5 when
                        installed, about 5x faster, else scipy. A resumed run
                        keeps the one it recorded
  --max-frames MAX_FRAMES
                        use only the first N frames per night (tests)
  --workers WORKERS     worker budget, the threads the jobs running together
                        may use: 'auto' (default) = one per physical core,
                        less --threads-per-job for each card's lane under
                        --gpu-place side, 'all' = every logical CPU (hardware
                        threads included; 'auto' before 2026-10-27), an
                        integer pins it, -k = one per physical core less k
  --pool {auto,processes,threads}
                        how the budget is spent: forked worker processes
                        (default; the IDL bridges) or threads
  --threads-per-job THREADS_PER_JOB
                        threads per partition job on average (default 2, 4
                        before 2026-10-27). The pool gets workers / threads-
                        per-job processes, never fewer than min(workers, 2 x
                        partitions). A job expected to take long gets up to
                        --job-thread-scale times as many and a light one 1
  --job-thread-scale JOB_THREAD_SCALE
                        most threads a job expected to take long gets, as a
                        multiple of --threads-per-job (default 4). The jobs
                        running together can then hold well over --workers
                        threads. On a machine other users share, 2 or 1 holds
                        the load nearer --workers. The images do not depend on
                        it
  --gpu-share GPU_SHARE
                        whether each card (an NVIDIA GPU, through
                        klip_tpe.gpu_reducer) takes part, under --gpu-place
                        side, where any number above 0 turns it on. Under
                        whole, the percentage of the search's trials each card
                        reduces, the rest on the CPU workers, or of their
                        injected draws under split. 'auto' (the default for a
                        new run, where Linux shows a card and the module is
                        there, else 0): start at 50 of the trials (12 of the
                        draws under split) and re-balance every --gpu-adapt-
                        every trials from the work the cards and the CPU
                        workers do a second at full load, the jobs weighed by
                        their estimated cost, so that they keep pace (under
                        split: from the jobs, so that they finish the trials'
                        jobs together). A number, or one per card (12,8),
                        stays as set. A run keeps its share, and each trial's,
                        across resumes (card.json, the checkpoint)
  --gpu-place {side,whole,split}
                        where the search's trials go with a card. 'side' (the
                        default for a new run): each card a lane of its own
                        beside the CPU workers', keeping --gpu-queue trials
                        queued and asking for its next as it scores one, from
                        every trial scored so far, so the CPU workers' trials
                        go out and come in as they would with no card, and a
                        run with a card is never slower than the CPU alone.
                        Outside the search the card takes a job waiting for
                        the CPU workers whenever it has a worker free, the
                        validation's and the final grid's among them, and the
                        CPU workers back up what it still holds once they run
                        out of work (since 2026-12-08, card_jobs.jsonl).
                        'whole' (the default from 2026-11-29 to 2026-12-06):
                        each trial, clean reduction and all, to one card or to
                        the CPU workers, by the share and the hash of the
                        trial's tag. 'split': each trial sends a card its
                        share of its injected draws, lowest hash of the
                        evaluation, the draw and the night first, and its
                        clean reduction stays on the CPU, as runs started
                        before 2026-11-29 do. A run keeps its placement across
                        resumes (card.json, the checkpoint), and a change
                        starts the automatic share again
  --gpu-queue GPU_QUEUE
                        trials each card's lane keeps queued under --gpu-place
                        side. 'auto' (the default for a new run): start at 2,
                        one on the card and one waiting, and every 25 trials
                        queue one more when the card sat idle with nothing of
                        its own to do 10 % of the time or more, up to 8, and
                        one fewer when it was idle 2 % or less with a trial
                        and a half's jobs to spare. A number stays as set (2
                        before 2026-12-08). A run keeps its setting
                        (card.json)
  --gpu-adapt-every GPU_ADAPT_EVERY
                        trials between two re-balances of --gpu-share auto
                        under --gpu-place whole or split (default 25)
  --gpu-workers GPU_WORKERS
                        worker processes on each card (default 1, 3 before
                        2026-11-29, and a run keeps its number). Without MPS
                        the card runs their kernels in turns, so a second
                        worker only overlaps a job's host steps, which can pay
                        at large bins. At bin 1 one worker was fastest, and
                        each worker holds 1/N of the card's memory
  --gpu-device GPU_DEVICE
                        the card the card workers use, as CUDA_VISIBLE_DEVICES
                        takes it: an index in CUDA's order or a UUID (nvidia-
                        smi -L). Several, as 0,1, or 'all' use every card
                        named, each with its own workers and share. Default:
                        what the run has been using (card.json), else
                        CUDA_VISIBLE_DEVICES, which is then recorded, so a
                        resume keeps the card
  --weighting {equal,sqrt_texp}
  --partition-combine {coverage,inverse_variance,scalar}
                        how the partitions' images are combined
                        (RunConfig.partition_combine). 'coverage' (the default
                        for new runs) weights each partition at each pixel by
                        the fraction of its residual frames with data there,
                        so a partition's coverage edge draws no line and
                        frames without NaN combine as before, but where a turn
                        brings in a frame's corner. 'inverse_variance' weights
                        it by its frames there over its noise per frame, which
                        also weights partitions without NaN and can favor an
                        over-subtracted one. 'scalar' takes one weight per
                        partition, as runs made before 2026-11-28 do.
                        --weighting multiplies in. A resumed run keeps its
                        own, and rereduce, elect and rescore take it for their
                        reductions
  --fast                single-basis KLIP (angsep/anglemax not searched)
  --klip-gram {target,zone}
                        how the per-target KLIP forms each target's reference
                        covariance. 'target' (default) works from its
                        references' pixels and forms all modes. 'zone' reads
                        it off one Gram matrix per zone and projects the
                        target without forming the modes, the same KLIP to
                        float64 rounding but not to the bit, and about twice
                        as fast per target at small bins. A run keeps the mode
                        it was started or last resumed with (its
                        klip_gram.json) unless this is given
  --no-library
  --no-clean-subtract
  --ladder-pair         two-source annulus: use the pre-2026-09-05 two-rung
                        radial ladder instead of both sources at the annulus'
                        area-weighted mid radius (only to reproduce older IDL
                        runs)
  --n-min-ref N_MIN_REF
  --ref-frac REF_FRAC
  --bin-min N           generic / ales: floor of the temporal bin, as a
                        projection (MinBinGuard): a draw below it is evaluated
                        at N frames per bin. Cost, not correctness: on a long
                        sequence bin 1 costs tens of times more than bin 5
                        (default 1 = no floor)
  --bin-max N           generic / ales: top of the searched temporal-bin
                        range, frames per bin (default: ales 30, generic
                        nframes / 8). A winner sitting on it
                        (distance_to_bounds bin = 0) wants it higher
  --known RHO PA
  --psflib DIR          near: the PSF library's directory (default
                        ROOT/psflib), e.g. psflib_v2. Recorded in
                        run_setup.json and kept on resume, extend and rereduce
                        when not typed
  --north {files,constant}
                        near: each frame's true north at derotation and in the
                        injection azimuth. files (a new run's default): each
                        night's AB_truenorth_clean.txt, one number per frame,
                        where there is one, else 36.5 deg. constant: 36.5 deg
                        for every frame. Recorded in run_setup.json with each
                        file's SHA-1. resume, extend and rereduce keep the
                        run's own and refuse a recorded file that is gone or
                        has changed. A run made before 2026-11-01 used 36.5
  --cube-name NAME      near: the cube read in each night's directory (default
                        AB_cube_skysub_cen_clean.fits, or AB_cube_crop150.fits
                        where only that is there), e.g. a reduction's
                        AB_cube_skysub_cen_clean_abline.fits. Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --drop-frames NIGHT:INDEX[,INDEX...]
                        near: frames left out of a night at load, before the
                        frame tags, the frame cut, binning and the injections
                        see them: the night (n4 or 4), a colon and the frames'
                        indices in the night's cube, counted from 0, e.g.
                        n4:551. It may repeat, and 'none' drops nothing (on
                        rereduce, in place of the run's list). Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --subtract-sources FILE
                        point sources taken out of every frame once, at load:
                        one per line, rho (arcsec), PA (deg) and contrast,
                        each injected with the negative of its contrast by the
                        injection code, so placement, true north, center, flux
                        unit and throughput are a draw's. Every reduction sees
                        the edited frames, the KLIP-FM model cube does not.
                        Recorded in the run's checkpoint, and kept on resume
                        and extend when not typed
  --subtract-line FILE  a line through the star taken out of every frame once,
                        at load, from a node file: 'pa', 'step' (px) and
                        optional 'rho_max' lines, then |s| (arcsec) with the
                        ridge's peak contrast on each half-line. The chain is
                        a source every step px from the first node to rho_max
                        (default the crop edge), each at a(s) step / L, with L
                        the injection PSF's line integral; as --subtract-
                        sources otherwise (klip-tpe fit-chain --line-nodes
                        writes such a file)
  --inject-sources FILE
                        point sources added to every frame once, at load,
                        after any subtraction: one per line, rho (arcsec), PA
                        (deg) and contrast, by the code a draw's injection
                        uses, e.g. planets put on a line to see what its
                        subtraction does to them. Every reduction sees them,
                        the KLIP-FM model cube does not. Recorded in the run's
                        checkpoint, and kept on resume and extend when not
                        typed
  --metric {mawet,fmmf}
                        detection metric: 'mawet' (default) filters with the
                        injection PSF; 'fmmf' forward-models that PSF through
                        each configuration's own subtraction and filters with
                        the result (klip_tpe.fmmf)
  --declip-isolated     the despike before the matched filter spares a pixel
                        whose neighbors stand out with it, such as an
                        undersampled core, and still replaces a hot pixel (the
                        default for a new run). A command on a run takes the
                        run's own rule, and resume, extend and reproduce
                        refuse another
  --no-declip-isolated  despike as the IDL predecessor does, as runs made
                        before 2026-11-29 did (the default of compare, replay
                        and --from-idl-setup)
  --run-dir RUN_DIR     the finished run (default: the newest on record)
  --verify-sources FILE
                        the final verify's injections: one per line, rho
                        (arcsec), PA (deg) and contrast, all of them in every
                        annulus' injected reduction (default: the winners'
                        validation injections, as the run stitched them, see
                        --stitch-injections)
  --stitch-blend {mosaic,own,weighted}
                        how the stitch treats an edge two annuli share.
                        mosaic: a 2 px band on each side, each pixel weighted
                        by each annulus' response to a point source over its
                        noise variance there, the responses measured at the
                        end by injecting sources across the band (the radio
                        linear mosaic). own: each pixel from the annulus whose
                        tile holds it, as pyKLIP and VIP assign pixels to
                        zones. weighted: the band blended by 1/sigma^2 per
                        annulus, which can give the last 2 px of a tile to a
                        neighbor that keeps none of a source there (default:
                        the run's: weighted for a run made before 2026-11-25,
                        own for one made to 2026-11-27)
  --stitch-injections {all,own}
                        what the final stitch's injected images hold. all:
                        each annulus' winner reduced once more with every
                        annulus' validation sources, so the final verify
                        measures each source on the injected twin of the
                        stitch, whichever tiles its footprint takes. own: each
                        annulus' validated image, with its own sources only
                        (default: the run's, all for a run made since
                        2026-11-03 and own before)
  --overlap-pads        pad the stitch's tile edges between overlapping annuli
                        (--ann-extra), as runs saved before 2026-11-03 did
                        (default: the run's pads)
  --no-overlap-pads     no pads between overlapping annuli, the default for a
                        new run. For a run that had them, the stitch is then
                        not the run's
  --klip-nan-fit {masked,zero}
                        how the command's KLIP fits treat NaN, as near --klip-
                        nan-fit (default: the run's, zero for a run made
                        before 2026-11-28)
  --nw-var {data,all}   over which frames the noise-weighted combination takes
                        each pixel's variance, as near --nw-var (default: the
                        run's, all for a run made before 2026-11-28)
  --snr-noise {on,off}  whether the command's S/N maps take each image's
                        expected noise, as near --snr-noise (default: the
                        run's, off for a run made before 2026-11-28)
  --snr-min-coverage SNR_MIN_COVERAGE
                        least fraction of the residual frames with data for an
                        S/N map's pixel (default: the run's)
  --bin-tail {fold,keep}
                        what the command's binning does with a last bin of
                        fewer than half --bin frames, as near --bin-tail
                        (default: the run's, keep for a run made before
                        2026-12-15)
  --no-verify           the stitch and its S/N map only
  --verify-snr {search,idl}
                        how the verify and the S/N map measure (default: as
                        the run did, idl for a run saved before 2026-11-01).
                        search: the search's own S/N under the run's rules and
                        the pixel mask in every ring and map. idl: the IDL
                        verify's S/N and no mask outside the search
  --verify-position {given,peak}
                        where the verify reads a source (default: as the run
                        did, peak for a run made before 2026-11-25). given:
                        each injection and known companion at its position.
                        peak: at the peak within 1.5 px, as the IDL
                        predecessor
  --base-winners FILE   a composite: each listed annulus reduces another
                        configuration in place of the run's winner. One per
                        line: the annulus (from 1), the run (a directory, or a
                        run beside this one) and the evaluation (from 0, as
                        rescore.json counts). The run's verify injections,
                        weights, tiles and pads stay
  --out DIR             output directory (default <run>_rereduce beside the
                        run, which is left as it is, or <run>_composite with
                        --base-winners)
  --overwrite           write over an earlier re-reduction in --out

generic cubes (--instrument generic / klip-tpe generic):
  --cube CUBE [CUBE ...]
                        registered cube(s), (n, ny, nx) FITS; one per
                        partition
  --angles ANGLES [ANGLES ...]
                        derotation angles FITS (one per cube; CCW to North-up)
  --psf PSF [PSF ...]   generic: off-axis PSF template FITS (one, or one per
                        cube); nomic: airy (default) | frame | gaussian
  --ref-cube REF_CUBE [REF_CUBE ...]
                        PSF-reference cube(s) for RDI/ARDI (one per cube)
  --names NAMES [NAMES ...]
                        partition names (default: cube file stems)
  --star-flux STAR_FLUX [STAR_FLUX ...]
                        star flux per cube, in the science frames' own units
                        and in the template's normalization aperture; omit it
                        and the contrast axis is in template units
  --pxscale PXSCALE     arcsec / px. generic: the cubes' scale. near: the
                        plate scale the pixel constants follow (lambda/D, the
                        FWHM). A new run takes 0.0445, the scale of the 2026
                        astrometry. A run keeps the scale it was made with
                        (run_setup.json), and one made before 2026-11-01,
                        which did not record it, 0.0456
  --lam LAM             wavelength (m)
  --diam DIAM           aperture diameter (m) for lambda/D
  --angle-sign ANGLE_SIGN
                        -1 flips the derotation-angle sign
  --crop-half CROP_HALF
                        crop to 2h+1 px around --center (generic default: full
                        frame; nomic default: 75)
  --center CENTER CENTER
                        star pixel (x y); default: array center
  --wv-index WV_INDEX   channel of a 4-d IFS cube
  --no-tags             no data-derived frame-quality tags (no frame
                        selection)
  --forbidden-pa PA HALFWIDTH
                        near / generic / ales: no injection within HALFWIDTH
                        deg of position angle PA (a known companion's azimuth,
                        a disk, a line through the star); may repeat
  --mask-line PA HALFWIDTH
                        near / generic / ales: leave the pixels within
                        HALFWIDTH px of the line through the star at position
                        angle PA (both sides) out of the noise apertures; may
                        repeat. Pair it with --forbidden-pa on the same PA and
                        PA+180, so injections stay off it too

LBTI/ALES (--instrument ales):
  --ales-dataset NAME   a public ALES data set in the release layout,
                        downloaded once into $KLIP_TPE_DATA
                        (klip_tpe.datasets: lbti_ales_mwc758), one partition
                        per night and wavelength group, in place of --root
  --ales-nights NIGHT [NIGHT ...]
                        with --ales-dataset: the nights to load, as dates
                        (20191114) or labels (n1), all by default
  --ales-target NAME    prefix of the product files under --root
                        (NAME_cube_cen_clean.fits ...; default TARGET)
  --ales-ref NAME       reference star whose products sit beside the target's
                        (e.g. REF): its group means become each group's RDI
                        library (default: none, RDI off)
  --ales-reflib         search the reference star as a library: nkeep_psfref,
                        the reference means most correlated with each target
                        frame, searched from 0 (plain ADI, to the bit) to the
                        whole pool, on top of the ADI references (needs
                        --ales-ref)
  --ales-ref-bin N      the reference star's frames in consecutive means of N
                        before anything else (default 5; 1 = every frame)
  --ales-reflib-science {all,searched}
                        the science pool of the searched library: every frame
                        the ADI rule admits (default) or a searched count too,
                        nkeep_altroll, whose 0 is pure RDI
  --ales-sdi            ADI, SDI and RDI in one KLIP step: the other groups'
                        frames, rescaled to each group's wavelength, join its
                        library as a pool; nkeep_sdi (the rows most correlated
                        with each target frame among those the displacement
                        rule admits) is searched from 0 (no SDI) to --ales-
                        sdi-cap. A reference star given (--ales-ref) is the
                        library's third pool, searched. nkeep_sdi =
                        nkeep_psfref = 0 is plain ADI, to the bit
  --ales-sdi-cap N      most-correlated SDI rows a target frame may take, the
                        top of nkeep_sdi (default 100; the per-target cost
                        grows with the square of the basis)
  --ales-sdi-lenders {all,selected}
                        which groups lend SDI rows: every group, excluded ones
                        too (default), or only the groups the configuration
                        includes
  --ales-groups N       wavelength groups over the usable channels, equally
                        spaced in ln(lambda) (default 20; 15 = one R = 40
                        resolution element each)
  --ales-channels C0 C1
                        first and last usable channel, inclusive (default 6
                        88)
  --ales-only gNN [gNN ...]
                        load these groups only (checks and short runs)
  --ales-max-excluded N
                        the group flags may switch off at most N groups; a
                        proposal past that has groups switched back on,
                        nearest --ales-prefer-um first (default 10; -1 = no
                        bound)
  --ales-prefer-um UM   wavelength the group bound restores groups towards
                        (default 3.7)
  --ales-representative gNN
                        the group whose FWHM and matched filter stand for the
                        combined image (default: the group at the mean
                        wavelength)
  --ales-angle-offset DEG
                        added to LBT_PARA once: the derotation is CCW by
                        LBT_PARA + this (default 180)
  --ales-tag-r-in PX    inner radius of the frame-quality tags' annulus
                        (default 2 spaxels: the star's core and halo; 6, the
                        generic default, is background-dominated here)
  --ales-cache DIR      directory for the group cubes as .npy, written once
                        and read back after (a group mean reads the whole
                        cube, which may sit on a slow volume)
  --ales-selection {binary,two_slot}
                        group flags: one 0/1 dimension per group (default) or
                        --max-drop drop slots

pyNOMIC (--instrument nomic):
  --obj OBJ [OBJ ...]   pyNOMIC object name(s) (the <obj>_NOMIC_*.npz prefix)
  --frames FRAMES       frame directory under the working dir (masked |
                        aligned)
  --binned              use pyNOMIC's <obj>_NOMIC_binned_evaluated.npz frames
  --pre-bin PRE_BIN     mean-bin every N frames at load time (memory)
  --parang-sign PARANG_SIGN
                        -1 flips the parallactic-angle sign
  --truenorth TRUENORTH
  --fwhm-px FWHM_PX     override the FWHM (default: Airy fit / 1.028 l/D)
  --name NAME           partition-name prefix (default: --obj)
  --r-ee R_EE           core radius (px) for the frame PSF normalization (1.5
                        l/D)
  --groups GROUPS [GROUPS ...]
                        image groups as partitions: 'auto' (pyNOMIC's star-
                        position split), JD split times, or @file with one
                        integer label per frame; default: no grouping
                        (partitions = chop states)
  --group-min-frames GROUP_MIN_FRAMES
                        groups with fewer frames are left out
  --group-smooth GROUP_SMOOTH
                        smoothing kernel (frames) of the auto split
```

## `klip-tpe rescore`

```
usage: klip-tpe rescore [-h] [--instrument {near,nomic,generic,ales}]
                        [--root ROOT [ROOT ...]] [--cube CUBE [CUBE ...]]
                        [--angles ANGLES [ANGLES ...]] [--psf PSF [PSF ...]]
                        [--ref-cube REF_CUBE [REF_CUBE ...]]
                        [--names NAMES [NAMES ...]]
                        [--star-flux STAR_FLUX [STAR_FLUX ...]]
                        [--pxscale PXSCALE] [--lam LAM] [--diam DIAM]
                        [--angle-sign ANGLE_SIGN] [--crop-half CROP_HALF]
                        [--center CENTER CENTER] [--wv-index WV_INDEX]
                        [--no-tags] [--forbidden-pa PA HALFWIDTH]
                        [--mask-line PA HALFWIDTH] [--ales-dataset NAME]
                        [--ales-nights NIGHT [NIGHT ...]] [--ales-target NAME]
                        [--ales-ref NAME] [--ales-reflib] [--ales-ref-bin N]
                        [--ales-reflib-science {all,searched}] [--ales-sdi]
                        [--ales-sdi-cap N] [--ales-sdi-lenders {all,selected}]
                        [--ales-groups N] [--ales-channels C0 C1]
                        [--ales-only gNN [gNN ...]] [--ales-max-excluded N]
                        [--ales-prefer-um UM] [--ales-representative gNN]
                        [--ales-angle-offset DEG] [--ales-tag-r-in PX]
                        [--ales-cache DIR]
                        [--ales-selection {binary,two_slot}]
                        [--nights NIGHTS [NIGHTS ...]]
                        [--backend {klip,pyklip,vip}]
                        [--rotate {auto,scipy,opencv}] [--obj OBJ [OBJ ...]]
                        [--frames FRAMES] [--binned] [--pre-bin PRE_BIN]
                        [--parang-sign PARANG_SIGN] [--truenorth TRUENORTH]
                        [--fwhm-px FWHM_PX] [--name NAME] [--r-ee R_EE]
                        [--groups GROUPS [GROUPS ...]]
                        [--group-min-frames GROUP_MIN_FRAMES]
                        [--group-smooth GROUP_SMOOTH]
                        [--max-frames MAX_FRAMES] [--workers WORKERS]
                        [--pool {auto,processes,threads}]
                        [--threads-per-job THREADS_PER_JOB]
                        [--job-thread-scale JOB_THREAD_SCALE]
                        [--gpu-share GPU_SHARE]
                        [--gpu-place {side,whole,split}]
                        [--gpu-queue GPU_QUEUE]
                        [--gpu-adapt-every GPU_ADAPT_EVERY]
                        [--gpu-workers GPU_WORKERS] [--gpu-device GPU_DEVICE]
                        [--weighting {equal,sqrt_texp}]
                        [--partition-combine {coverage,inverse_variance,scalar}]
                        [--fast] [--klip-gram {target,zone}] [--no-library]
                        [--no-clean-subtract] [--ladder-pair]
                        [--n-min-ref N_MIN_REF] [--ref-frac REF_FRAC]
                        [--bin-min N] [--bin-max N] [--known RHO PA]
                        [--psflib DIR] [--north {files,constant}]
                        [--cube-name NAME]
                        [--drop-frames NIGHT:INDEX[,INDEX...]]
                        [--subtract-sources FILE] [--subtract-line FILE]
                        [--inject-sources FILE] [--metric {mawet,fmmf}]
                        [--declip-isolated | --no-declip-isolated]
                        [--run-dir RUN_DIR] [--entrants-from [RUN ...]]
                        [--annuli ANNULI] [--draws DRAWS]
                        [--tiles {apart,together}] [--base-winners FILE]
                        [--candidates FILE] [--draws-from DIR] [--top TOP]
                        [--target LO HI] [--n-cal N_CAL] [--seed SEED]
                        [--sources-per-tile N] [--clear-fwhm F]
                        [--window WINDOW] [--overlap-pads | --no-overlap-pads]
                        [--stitch-blend {mosaic,own,weighted}]
                        [--klip-nan-fit {masked,zero}] [--nw-var {data,all}]
                        [--snr-noise {on,off}]
                        [--snr-min-coverage SNR_MIN_COVERAGE]
                        [--bin-tail {fold,keep}] [--verify-snr {search,idl}]
                        [--verify-position {given,peak}] [--out DIR] [--card]
                        [--plan]

options:
  -h, --help            show this help message and exit
  --instrument {near,nomic,generic,ales}
                        near: NEAR campaign tree under --root; nomic: pyNOMIC
                        working directory under --root; generic: any
                        registered cube (--cube/--angles/--psf ...); ales: an
                        LBTI/ALES reduction's products under --root,
                        wavelength groups as partitions
  --root ROOT [ROOT ...]
                        NEAR: data root. nomic: pyNOMIC working directory (one
                        per --obj, or one for all). generic: optional base
                        directory for the run directory. ales: the reduction's
                        products directory, read only (the run goes to --run-
                        dir), or --ales-dataset
  --nights NIGHTS [NIGHTS ...]
  --backend {klip,pyklip,vip}
                        PSF-subtraction engine: built-in annular KLIP
                        (default), pyKLIP or VIP (must be installed)
  --rotate {auto,scipy,opencv}
                        the library a new run rotates its frames with: auto
                        (default, or KLIP_TPE_ROTATE): OpenCV 5 when
                        installed, about 5x faster, else scipy. A resumed run
                        keeps the one it recorded
  --max-frames MAX_FRAMES
                        use only the first N frames per night (tests)
  --workers WORKERS     worker budget, the threads the jobs running together
                        may use: 'auto' (default) = one per physical core,
                        less --threads-per-job for each card's lane under
                        --gpu-place side, 'all' = every logical CPU (hardware
                        threads included; 'auto' before 2026-10-27), an
                        integer pins it, -k = one per physical core less k
  --pool {auto,processes,threads}
                        how the budget is spent: forked worker processes
                        (default; the IDL bridges) or threads
  --threads-per-job THREADS_PER_JOB
                        threads per partition job on average (default 2, 4
                        before 2026-10-27). The pool gets workers / threads-
                        per-job processes, never fewer than min(workers, 2 x
                        partitions). A job expected to take long gets up to
                        --job-thread-scale times as many and a light one 1
  --job-thread-scale JOB_THREAD_SCALE
                        most threads a job expected to take long gets, as a
                        multiple of --threads-per-job (default 4). The jobs
                        running together can then hold well over --workers
                        threads. On a machine other users share, 2 or 1 holds
                        the load nearer --workers. The images do not depend on
                        it
  --gpu-share GPU_SHARE
                        whether each card (an NVIDIA GPU, through
                        klip_tpe.gpu_reducer) takes part, under --gpu-place
                        side, where any number above 0 turns it on. Under
                        whole, the percentage of the search's trials each card
                        reduces, the rest on the CPU workers, or of their
                        injected draws under split. 'auto' (the default for a
                        new run, where Linux shows a card and the module is
                        there, else 0): start at 50 of the trials (12 of the
                        draws under split) and re-balance every --gpu-adapt-
                        every trials from the work the cards and the CPU
                        workers do a second at full load, the jobs weighed by
                        their estimated cost, so that they keep pace (under
                        split: from the jobs, so that they finish the trials'
                        jobs together). A number, or one per card (12,8),
                        stays as set. A run keeps its share, and each trial's,
                        across resumes (card.json, the checkpoint)
  --gpu-place {side,whole,split}
                        where the search's trials go with a card. 'side' (the
                        default for a new run): each card a lane of its own
                        beside the CPU workers', keeping --gpu-queue trials
                        queued and asking for its next as it scores one, from
                        every trial scored so far, so the CPU workers' trials
                        go out and come in as they would with no card, and a
                        run with a card is never slower than the CPU alone.
                        Outside the search the card takes a job waiting for
                        the CPU workers whenever it has a worker free, the
                        validation's and the final grid's among them, and the
                        CPU workers back up what it still holds once they run
                        out of work (since 2026-12-08, card_jobs.jsonl).
                        'whole' (the default from 2026-11-29 to 2026-12-06):
                        each trial, clean reduction and all, to one card or to
                        the CPU workers, by the share and the hash of the
                        trial's tag. 'split': each trial sends a card its
                        share of its injected draws, lowest hash of the
                        evaluation, the draw and the night first, and its
                        clean reduction stays on the CPU, as runs started
                        before 2026-11-29 do. A run keeps its placement across
                        resumes (card.json, the checkpoint), and a change
                        starts the automatic share again
  --gpu-queue GPU_QUEUE
                        trials each card's lane keeps queued under --gpu-place
                        side. 'auto' (the default for a new run): start at 2,
                        one on the card and one waiting, and every 25 trials
                        queue one more when the card sat idle with nothing of
                        its own to do 10 % of the time or more, up to 8, and
                        one fewer when it was idle 2 % or less with a trial
                        and a half's jobs to spare. A number stays as set (2
                        before 2026-12-08). A run keeps its setting
                        (card.json)
  --gpu-adapt-every GPU_ADAPT_EVERY
                        trials between two re-balances of --gpu-share auto
                        under --gpu-place whole or split (default 25)
  --gpu-workers GPU_WORKERS
                        worker processes on each card (default 1, 3 before
                        2026-11-29, and a run keeps its number). Without MPS
                        the card runs their kernels in turns, so a second
                        worker only overlaps a job's host steps, which can pay
                        at large bins. At bin 1 one worker was fastest, and
                        each worker holds 1/N of the card's memory
  --gpu-device GPU_DEVICE
                        the card the card workers use, as CUDA_VISIBLE_DEVICES
                        takes it: an index in CUDA's order or a UUID (nvidia-
                        smi -L). Several, as 0,1, or 'all' use every card
                        named, each with its own workers and share. Default:
                        what the run has been using (card.json), else
                        CUDA_VISIBLE_DEVICES, which is then recorded, so a
                        resume keeps the card
  --weighting {equal,sqrt_texp}
  --partition-combine {coverage,inverse_variance,scalar}
                        how the partitions' images are combined
                        (RunConfig.partition_combine). 'coverage' (the default
                        for new runs) weights each partition at each pixel by
                        the fraction of its residual frames with data there,
                        so a partition's coverage edge draws no line and
                        frames without NaN combine as before, but where a turn
                        brings in a frame's corner. 'inverse_variance' weights
                        it by its frames there over its noise per frame, which
                        also weights partitions without NaN and can favor an
                        over-subtracted one. 'scalar' takes one weight per
                        partition, as runs made before 2026-11-28 do.
                        --weighting multiplies in. A resumed run keeps its
                        own, and rereduce, elect and rescore take it for their
                        reductions
  --fast                single-basis KLIP (angsep/anglemax not searched)
  --klip-gram {target,zone}
                        how the per-target KLIP forms each target's reference
                        covariance. 'target' (default) works from its
                        references' pixels and forms all modes. 'zone' reads
                        it off one Gram matrix per zone and projects the
                        target without forming the modes, the same KLIP to
                        float64 rounding but not to the bit, and about twice
                        as fast per target at small bins. A run keeps the mode
                        it was started or last resumed with (its
                        klip_gram.json) unless this is given
  --no-library
  --no-clean-subtract
  --ladder-pair         two-source annulus: use the pre-2026-09-05 two-rung
                        radial ladder instead of both sources at the annulus'
                        area-weighted mid radius (only to reproduce older IDL
                        runs)
  --n-min-ref N_MIN_REF
  --ref-frac REF_FRAC
  --bin-min N           generic / ales: floor of the temporal bin, as a
                        projection (MinBinGuard): a draw below it is evaluated
                        at N frames per bin. Cost, not correctness: on a long
                        sequence bin 1 costs tens of times more than bin 5
                        (default 1 = no floor)
  --bin-max N           generic / ales: top of the searched temporal-bin
                        range, frames per bin (default: ales 30, generic
                        nframes / 8). A winner sitting on it
                        (distance_to_bounds bin = 0) wants it higher
  --known RHO PA
  --psflib DIR          near: the PSF library's directory (default
                        ROOT/psflib), e.g. psflib_v2. Recorded in
                        run_setup.json and kept on resume, extend and rereduce
                        when not typed
  --north {files,constant}
                        near: each frame's true north at derotation and in the
                        injection azimuth. files (a new run's default): each
                        night's AB_truenorth_clean.txt, one number per frame,
                        where there is one, else 36.5 deg. constant: 36.5 deg
                        for every frame. Recorded in run_setup.json with each
                        file's SHA-1. resume, extend and rereduce keep the
                        run's own and refuse a recorded file that is gone or
                        has changed. A run made before 2026-11-01 used 36.5
  --cube-name NAME      near: the cube read in each night's directory (default
                        AB_cube_skysub_cen_clean.fits, or AB_cube_crop150.fits
                        where only that is there), e.g. a reduction's
                        AB_cube_skysub_cen_clean_abline.fits. Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --drop-frames NIGHT:INDEX[,INDEX...]
                        near: frames left out of a night at load, before the
                        frame tags, the frame cut, binning and the injections
                        see them: the night (n4 or 4), a colon and the frames'
                        indices in the night's cube, counted from 0, e.g.
                        n4:551. It may repeat, and 'none' drops nothing (on
                        rereduce, in place of the run's list). Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --subtract-sources FILE
                        point sources taken out of every frame once, at load:
                        one per line, rho (arcsec), PA (deg) and contrast,
                        each injected with the negative of its contrast by the
                        injection code, so placement, true north, center, flux
                        unit and throughput are a draw's. Every reduction sees
                        the edited frames, the KLIP-FM model cube does not.
                        Recorded in the run's checkpoint, and kept on resume
                        and extend when not typed
  --subtract-line FILE  a line through the star taken out of every frame once,
                        at load, from a node file: 'pa', 'step' (px) and
                        optional 'rho_max' lines, then |s| (arcsec) with the
                        ridge's peak contrast on each half-line. The chain is
                        a source every step px from the first node to rho_max
                        (default the crop edge), each at a(s) step / L, with L
                        the injection PSF's line integral; as --subtract-
                        sources otherwise (klip-tpe fit-chain --line-nodes
                        writes such a file)
  --inject-sources FILE
                        point sources added to every frame once, at load,
                        after any subtraction: one per line, rho (arcsec), PA
                        (deg) and contrast, by the code a draw's injection
                        uses, e.g. planets put on a line to see what its
                        subtraction does to them. Every reduction sees them,
                        the KLIP-FM model cube does not. Recorded in the run's
                        checkpoint, and kept on resume and extend when not
                        typed
  --metric {mawet,fmmf}
                        detection metric: 'mawet' (default) filters with the
                        injection PSF; 'fmmf' forward-models that PSF through
                        each configuration's own subtraction and filters with
                        the result (klip_tpe.fmmf)
  --declip-isolated     the despike before the matched filter spares a pixel
                        whose neighbors stand out with it, such as an
                        undersampled core, and still replaces a hot pixel (the
                        default for a new run). A command on a run takes the
                        run's own rule, and resume, extend and reproduce
                        refuse another
  --no-declip-isolated  despike as the IDL predecessor does, as runs made
                        before 2026-11-29 did (the default of compare, replay
                        and --from-idl-setup)
  --run-dir RUN_DIR     the base run, whose stitch and winners the candidates
                        are scored in (default: the newest on record)
  --entrants-from [RUN ...]
                        other finished runs of the same frames, annuli and
                        search space, whose candidates enter too (the base
                        run's always do)
  --annuli ANNULI       the annuli to score, 1-based: 1-7, 2,3,5 or all
                        (default all)
  --draws DRAWS         common draws per annulus (default 50, or all of
                        --draws-from's)
  --tiles {apart,together}
                        apart: each tile's sources reduced and stitched on
                        their own and measured there, at the contrast set with
                        them alone (the default for a new directory).
                        together: all of a draw's sources in each reduction,
                        as re-scores before 2026-11-11 did. A directory
                        started before keeps its own, and with --draws-from
                        the default is that re-score's
  --base-winners FILE   a composite base: each listed annulus' base winner is
                        another configuration, for the stitch, the neighbors'
                        reductions and the paired differences, and the base
                        run's own winner enters as a candidate. One per line:
                        the annulus (from 1), the run (a directory, the base
                        run, a run of --entrants-from or a run beside the base
                        run) and the evaluation (from 0, as rescore.json
                        counts)
  --candidates FILE     only these candidates enter (lines as --base-winners),
                        with each annulus' base winner. An annulus without a
                        line scores its base winner alone
  --draws-from DIR      an earlier re-score of the same base run: its draws,
                        their rule and its contrasts, without a calibration,
                        its first --draws of each annulus. Each annulus' base
                        winner is then compared with DIR's, draw for draw and
                        tile by tile
  --top TOP             each run's best N configurations of its history also
                        enter (default 0: the winners and the validation's
                        entrants)
  --target LO HI        the median S/N the base winners should read on the
                        stitch at each tile's contrast (default 5 8)
  --n-cal N_CAL         draws per step of each tile's contrast calibration
                        (default 8)
  --seed SEED           seed of the draws (default 1)
  --sources-per-tile N  at most N sources in each tile of a draw (default: the
                        run's number in each tile)
  --clear-fwhm F        the distance between the tiles' sources, in FWHM
                        (default: the run's sampler's, 2). Without either
                        option, an annulus whose draws find no place falls
                        back to 1.5 FWHM, then to one source in each
                        neighbor's tile
  --window WINDOW       reductions in flight (default: enough to fill the
                        reducer's workers)
  --overlap-pads        pad the stitch's tile edges between overlapping annuli
                        (default: the base run's pads)
  --no-overlap-pads     no pads between overlapping annuli, as rereduce --no-
                        overlap-pads
  --stitch-blend {mosaic,own,weighted}
                        how the stitch treats an edge two annuli share, as
                        rereduce --stitch-blend (default: the base run's:
                        weighted for a run made before 2026-11-25, own for one
                        made to 2026-11-27)
  --klip-nan-fit {masked,zero}
                        how the command's KLIP fits treat NaN, as near --klip-
                        nan-fit (default: the run's, zero for a run made
                        before 2026-11-28)
  --nw-var {data,all}   over which frames the noise-weighted combination takes
                        each pixel's variance, as near --nw-var (default: the
                        run's, all for a run made before 2026-11-28)
  --snr-noise {on,off}  whether the command's S/N maps take each image's
                        expected noise, as near --snr-noise (default: the
                        run's, off for a run made before 2026-11-28)
  --snr-min-coverage SNR_MIN_COVERAGE
                        least fraction of the residual frames with data for an
                        S/N map's pixel (default: the run's)
  --bin-tail {fold,keep}
                        what the command's binning does with a last bin of
                        fewer than half --bin frames, as near --bin-tail
                        (default: the run's, keep for a run made before
                        2026-12-15)
  --verify-snr {search,idl}
                        how each source is measured (default: as the base
                        run's verify)
  --verify-position {given,peak}
                        where each source is read, as rereduce --verify-
                        position (default: as the base run's verify, peak for
                        a run made before 2026-11-25)
  --out DIR             output directory (default <run>_rescore beside the
                        run). A re-score started again on the same directory
                        resumes
  --card                the injected reductions may go to the card workers, as
                        the search's draws do (default: the CPU workers, as
                        rereduce)
  --plan                count the candidates and the reductions, reduce
                        nothing

generic cubes (--instrument generic / klip-tpe generic):
  --cube CUBE [CUBE ...]
                        registered cube(s), (n, ny, nx) FITS; one per
                        partition
  --angles ANGLES [ANGLES ...]
                        derotation angles FITS (one per cube; CCW to North-up)
  --psf PSF [PSF ...]   generic: off-axis PSF template FITS (one, or one per
                        cube); nomic: airy (default) | frame | gaussian
  --ref-cube REF_CUBE [REF_CUBE ...]
                        PSF-reference cube(s) for RDI/ARDI (one per cube)
  --names NAMES [NAMES ...]
                        partition names (default: cube file stems)
  --star-flux STAR_FLUX [STAR_FLUX ...]
                        star flux per cube, in the science frames' own units
                        and in the template's normalization aperture; omit it
                        and the contrast axis is in template units
  --pxscale PXSCALE     arcsec / px. generic: the cubes' scale. near: the
                        plate scale the pixel constants follow (lambda/D, the
                        FWHM). A new run takes 0.0445, the scale of the 2026
                        astrometry. A run keeps the scale it was made with
                        (run_setup.json), and one made before 2026-11-01,
                        which did not record it, 0.0456
  --lam LAM             wavelength (m)
  --diam DIAM           aperture diameter (m) for lambda/D
  --angle-sign ANGLE_SIGN
                        -1 flips the derotation-angle sign
  --crop-half CROP_HALF
                        crop to 2h+1 px around --center (generic default: full
                        frame; nomic default: 75)
  --center CENTER CENTER
                        star pixel (x y); default: array center
  --wv-index WV_INDEX   channel of a 4-d IFS cube
  --no-tags             no data-derived frame-quality tags (no frame
                        selection)
  --forbidden-pa PA HALFWIDTH
                        near / generic / ales: no injection within HALFWIDTH
                        deg of position angle PA (a known companion's azimuth,
                        a disk, a line through the star); may repeat
  --mask-line PA HALFWIDTH
                        near / generic / ales: leave the pixels within
                        HALFWIDTH px of the line through the star at position
                        angle PA (both sides) out of the noise apertures; may
                        repeat. Pair it with --forbidden-pa on the same PA and
                        PA+180, so injections stay off it too

LBTI/ALES (--instrument ales):
  --ales-dataset NAME   a public ALES data set in the release layout,
                        downloaded once into $KLIP_TPE_DATA
                        (klip_tpe.datasets: lbti_ales_mwc758), one partition
                        per night and wavelength group, in place of --root
  --ales-nights NIGHT [NIGHT ...]
                        with --ales-dataset: the nights to load, as dates
                        (20191114) or labels (n1), all by default
  --ales-target NAME    prefix of the product files under --root
                        (NAME_cube_cen_clean.fits ...; default TARGET)
  --ales-ref NAME       reference star whose products sit beside the target's
                        (e.g. REF): its group means become each group's RDI
                        library (default: none, RDI off)
  --ales-reflib         search the reference star as a library: nkeep_psfref,
                        the reference means most correlated with each target
                        frame, searched from 0 (plain ADI, to the bit) to the
                        whole pool, on top of the ADI references (needs
                        --ales-ref)
  --ales-ref-bin N      the reference star's frames in consecutive means of N
                        before anything else (default 5; 1 = every frame)
  --ales-reflib-science {all,searched}
                        the science pool of the searched library: every frame
                        the ADI rule admits (default) or a searched count too,
                        nkeep_altroll, whose 0 is pure RDI
  --ales-sdi            ADI, SDI and RDI in one KLIP step: the other groups'
                        frames, rescaled to each group's wavelength, join its
                        library as a pool; nkeep_sdi (the rows most correlated
                        with each target frame among those the displacement
                        rule admits) is searched from 0 (no SDI) to --ales-
                        sdi-cap. A reference star given (--ales-ref) is the
                        library's third pool, searched. nkeep_sdi =
                        nkeep_psfref = 0 is plain ADI, to the bit
  --ales-sdi-cap N      most-correlated SDI rows a target frame may take, the
                        top of nkeep_sdi (default 100; the per-target cost
                        grows with the square of the basis)
  --ales-sdi-lenders {all,selected}
                        which groups lend SDI rows: every group, excluded ones
                        too (default), or only the groups the configuration
                        includes
  --ales-groups N       wavelength groups over the usable channels, equally
                        spaced in ln(lambda) (default 20; 15 = one R = 40
                        resolution element each)
  --ales-channels C0 C1
                        first and last usable channel, inclusive (default 6
                        88)
  --ales-only gNN [gNN ...]
                        load these groups only (checks and short runs)
  --ales-max-excluded N
                        the group flags may switch off at most N groups; a
                        proposal past that has groups switched back on,
                        nearest --ales-prefer-um first (default 10; -1 = no
                        bound)
  --ales-prefer-um UM   wavelength the group bound restores groups towards
                        (default 3.7)
  --ales-representative gNN
                        the group whose FWHM and matched filter stand for the
                        combined image (default: the group at the mean
                        wavelength)
  --ales-angle-offset DEG
                        added to LBT_PARA once: the derotation is CCW by
                        LBT_PARA + this (default 180)
  --ales-tag-r-in PX    inner radius of the frame-quality tags' annulus
                        (default 2 spaxels: the star's core and halo; 6, the
                        generic default, is background-dominated here)
  --ales-cache DIR      directory for the group cubes as .npy, written once
                        and read back after (a group mean reads the whole
                        cube, which may sit on a slow volume)
  --ales-selection {binary,two_slot}
                        group flags: one 0/1 dimension per group (default) or
                        --max-drop drop slots

pyNOMIC (--instrument nomic):
  --obj OBJ [OBJ ...]   pyNOMIC object name(s) (the <obj>_NOMIC_*.npz prefix)
  --frames FRAMES       frame directory under the working dir (masked |
                        aligned)
  --binned              use pyNOMIC's <obj>_NOMIC_binned_evaluated.npz frames
  --pre-bin PRE_BIN     mean-bin every N frames at load time (memory)
  --parang-sign PARANG_SIGN
                        -1 flips the parallactic-angle sign
  --truenorth TRUENORTH
  --fwhm-px FWHM_PX     override the FWHM (default: Airy fit / 1.028 l/D)
  --name NAME           partition-name prefix (default: --obj)
  --r-ee R_EE           core radius (px) for the frame PSF normalization (1.5
                        l/D)
  --groups GROUPS [GROUPS ...]
                        image groups as partitions: 'auto' (pyNOMIC's star-
                        position split), JD split times, or @file with one
                        integer label per frame; default: no grouping
                        (partitions = chop states)
  --group-min-frames GROUP_MIN_FRAMES
                        groups with fewer frames are left out
  --group-smooth GROUP_SMOOTH
                        smoothing kernel (frames) of the auto split
```

## `klip-tpe elect`

```
usage: klip-tpe elect [-h] [--instrument {near,nomic,generic,ales}]
                      [--root ROOT [ROOT ...]] [--cube CUBE [CUBE ...]]
                      [--angles ANGLES [ANGLES ...]] [--psf PSF [PSF ...]]
                      [--ref-cube REF_CUBE [REF_CUBE ...]]
                      [--names NAMES [NAMES ...]]
                      [--star-flux STAR_FLUX [STAR_FLUX ...]]
                      [--pxscale PXSCALE] [--lam LAM] [--diam DIAM]
                      [--angle-sign ANGLE_SIGN] [--crop-half CROP_HALF]
                      [--center CENTER CENTER] [--wv-index WV_INDEX]
                      [--no-tags] [--forbidden-pa PA HALFWIDTH]
                      [--mask-line PA HALFWIDTH] [--ales-dataset NAME]
                      [--ales-nights NIGHT [NIGHT ...]] [--ales-target NAME]
                      [--ales-ref NAME] [--ales-reflib] [--ales-ref-bin N]
                      [--ales-reflib-science {all,searched}] [--ales-sdi]
                      [--ales-sdi-cap N] [--ales-sdi-lenders {all,selected}]
                      [--ales-groups N] [--ales-channels C0 C1]
                      [--ales-only gNN [gNN ...]] [--ales-max-excluded N]
                      [--ales-prefer-um UM] [--ales-representative gNN]
                      [--ales-angle-offset DEG] [--ales-tag-r-in PX]
                      [--ales-cache DIR] [--ales-selection {binary,two_slot}]
                      [--nights NIGHTS [NIGHTS ...]]
                      [--backend {klip,pyklip,vip}]
                      [--rotate {auto,scipy,opencv}] [--obj OBJ [OBJ ...]]
                      [--frames FRAMES] [--binned] [--pre-bin PRE_BIN]
                      [--parang-sign PARANG_SIGN] [--truenorth TRUENORTH]
                      [--fwhm-px FWHM_PX] [--name NAME] [--r-ee R_EE]
                      [--groups GROUPS [GROUPS ...]]
                      [--group-min-frames GROUP_MIN_FRAMES]
                      [--group-smooth GROUP_SMOOTH] [--max-frames MAX_FRAMES]
                      [--workers WORKERS] [--pool {auto,processes,threads}]
                      [--threads-per-job THREADS_PER_JOB]
                      [--job-thread-scale JOB_THREAD_SCALE]
                      [--gpu-share GPU_SHARE] [--gpu-place {side,whole,split}]
                      [--gpu-queue GPU_QUEUE]
                      [--gpu-adapt-every GPU_ADAPT_EVERY]
                      [--gpu-workers GPU_WORKERS] [--gpu-device GPU_DEVICE]
                      [--weighting {equal,sqrt_texp}]
                      [--partition-combine {coverage,inverse_variance,scalar}]
                      [--fast] [--klip-gram {target,zone}] [--no-library]
                      [--no-clean-subtract] [--ladder-pair]
                      [--n-min-ref N_MIN_REF] [--ref-frac REF_FRAC]
                      [--bin-min N] [--bin-max N] [--known RHO PA]
                      [--psflib DIR] [--north {files,constant}]
                      [--cube-name NAME]
                      [--drop-frames NIGHT:INDEX[,INDEX...]]
                      [--subtract-sources FILE] [--subtract-line FILE]
                      [--inject-sources FILE] [--metric {mawet,fmmf}]
                      [--declip-isolated | --no-declip-isolated]
                      [--run-dir RUN_DIR] [--entrants-from [RUN ...]]
                      [--out DIR] [--pa N] [--step FWHM] [--cover FWHM]
                      [--z Z] [--sweeps SWEEPS] [--finalists N]
                      [--target LO HI] [--n-cal N_CAL]
                      [--curve {grid,path_a,off}]
                      [--verify-position {given,peak}]
                      [--stitch-blend {mosaic,own,weighted}]
                      [--stitch-injections {all,own}] [--overlap-pads |
                      --no-overlap-pads] [--klip-nan-fit {masked,zero}]
                      [--nw-var {data,all}] [--snr-noise {on,off}]
                      [--snr-min-coverage SNR_MIN_COVERAGE]
                      [--bin-tail {fold,keep}] [--window WINDOW] [--card]
                      [--no-products] [--plan]

options:
  -h, --help            show this help message and exit
  --instrument {near,nomic,generic,ales}
                        near: NEAR campaign tree under --root; nomic: pyNOMIC
                        working directory under --root; generic: any
                        registered cube (--cube/--angles/--psf ...); ales: an
                        LBTI/ALES reduction's products under --root,
                        wavelength groups as partitions
  --root ROOT [ROOT ...]
                        NEAR: data root. nomic: pyNOMIC working directory (one
                        per --obj, or one for all). generic: optional base
                        directory for the run directory. ales: the reduction's
                        products directory, read only (the run goes to --run-
                        dir), or --ales-dataset
  --nights NIGHTS [NIGHTS ...]
  --backend {klip,pyklip,vip}
                        PSF-subtraction engine: built-in annular KLIP
                        (default), pyKLIP or VIP (must be installed)
  --rotate {auto,scipy,opencv}
                        the library a new run rotates its frames with: auto
                        (default, or KLIP_TPE_ROTATE): OpenCV 5 when
                        installed, about 5x faster, else scipy. A resumed run
                        keeps the one it recorded
  --max-frames MAX_FRAMES
                        use only the first N frames per night (tests)
  --workers WORKERS     worker budget, the threads the jobs running together
                        may use: 'auto' (default) = one per physical core,
                        less --threads-per-job for each card's lane under
                        --gpu-place side, 'all' = every logical CPU (hardware
                        threads included; 'auto' before 2026-10-27), an
                        integer pins it, -k = one per physical core less k
  --pool {auto,processes,threads}
                        how the budget is spent: forked worker processes
                        (default; the IDL bridges) or threads
  --threads-per-job THREADS_PER_JOB
                        threads per partition job on average (default 2, 4
                        before 2026-10-27). The pool gets workers / threads-
                        per-job processes, never fewer than min(workers, 2 x
                        partitions). A job expected to take long gets up to
                        --job-thread-scale times as many and a light one 1
  --job-thread-scale JOB_THREAD_SCALE
                        most threads a job expected to take long gets, as a
                        multiple of --threads-per-job (default 4). The jobs
                        running together can then hold well over --workers
                        threads. On a machine other users share, 2 or 1 holds
                        the load nearer --workers. The images do not depend on
                        it
  --gpu-share GPU_SHARE
                        whether each card (an NVIDIA GPU, through
                        klip_tpe.gpu_reducer) takes part, under --gpu-place
                        side, where any number above 0 turns it on. Under
                        whole, the percentage of the search's trials each card
                        reduces, the rest on the CPU workers, or of their
                        injected draws under split. 'auto' (the default for a
                        new run, where Linux shows a card and the module is
                        there, else 0): start at 50 of the trials (12 of the
                        draws under split) and re-balance every --gpu-adapt-
                        every trials from the work the cards and the CPU
                        workers do a second at full load, the jobs weighed by
                        their estimated cost, so that they keep pace (under
                        split: from the jobs, so that they finish the trials'
                        jobs together). A number, or one per card (12,8),
                        stays as set. A run keeps its share, and each trial's,
                        across resumes (card.json, the checkpoint)
  --gpu-place {side,whole,split}
                        where the search's trials go with a card. 'side' (the
                        default for a new run): each card a lane of its own
                        beside the CPU workers', keeping --gpu-queue trials
                        queued and asking for its next as it scores one, from
                        every trial scored so far, so the CPU workers' trials
                        go out and come in as they would with no card, and a
                        run with a card is never slower than the CPU alone.
                        Outside the search the card takes a job waiting for
                        the CPU workers whenever it has a worker free, the
                        validation's and the final grid's among them, and the
                        CPU workers back up what it still holds once they run
                        out of work (since 2026-12-08, card_jobs.jsonl).
                        'whole' (the default from 2026-11-29 to 2026-12-06):
                        each trial, clean reduction and all, to one card or to
                        the CPU workers, by the share and the hash of the
                        trial's tag. 'split': each trial sends a card its
                        share of its injected draws, lowest hash of the
                        evaluation, the draw and the night first, and its
                        clean reduction stays on the CPU, as runs started
                        before 2026-11-29 do. A run keeps its placement across
                        resumes (card.json, the checkpoint), and a change
                        starts the automatic share again
  --gpu-queue GPU_QUEUE
                        trials each card's lane keeps queued under --gpu-place
                        side. 'auto' (the default for a new run): start at 2,
                        one on the card and one waiting, and every 25 trials
                        queue one more when the card sat idle with nothing of
                        its own to do 10 % of the time or more, up to 8, and
                        one fewer when it was idle 2 % or less with a trial
                        and a half's jobs to spare. A number stays as set (2
                        before 2026-12-08). A run keeps its setting
                        (card.json)
  --gpu-adapt-every GPU_ADAPT_EVERY
                        trials between two re-balances of --gpu-share auto
                        under --gpu-place whole or split (default 25)
  --gpu-workers GPU_WORKERS
                        worker processes on each card (default 1, 3 before
                        2026-11-29, and a run keeps its number). Without MPS
                        the card runs their kernels in turns, so a second
                        worker only overlaps a job's host steps, which can pay
                        at large bins. At bin 1 one worker was fastest, and
                        each worker holds 1/N of the card's memory
  --gpu-device GPU_DEVICE
                        the card the card workers use, as CUDA_VISIBLE_DEVICES
                        takes it: an index in CUDA's order or a UUID (nvidia-
                        smi -L). Several, as 0,1, or 'all' use every card
                        named, each with its own workers and share. Default:
                        what the run has been using (card.json), else
                        CUDA_VISIBLE_DEVICES, which is then recorded, so a
                        resume keeps the card
  --weighting {equal,sqrt_texp}
  --partition-combine {coverage,inverse_variance,scalar}
                        how the partitions' images are combined
                        (RunConfig.partition_combine). 'coverage' (the default
                        for new runs) weights each partition at each pixel by
                        the fraction of its residual frames with data there,
                        so a partition's coverage edge draws no line and
                        frames without NaN combine as before, but where a turn
                        brings in a frame's corner. 'inverse_variance' weights
                        it by its frames there over its noise per frame, which
                        also weights partitions without NaN and can favor an
                        over-subtracted one. 'scalar' takes one weight per
                        partition, as runs made before 2026-11-28 do.
                        --weighting multiplies in. A resumed run keeps its
                        own, and rereduce, elect and rescore take it for their
                        reductions
  --fast                single-basis KLIP (angsep/anglemax not searched)
  --klip-gram {target,zone}
                        how the per-target KLIP forms each target's reference
                        covariance. 'target' (default) works from its
                        references' pixels and forms all modes. 'zone' reads
                        it off one Gram matrix per zone and projects the
                        target without forming the modes, the same KLIP to
                        float64 rounding but not to the bit, and about twice
                        as fast per target at small bins. A run keeps the mode
                        it was started or last resumed with (its
                        klip_gram.json) unless this is given
  --no-library
  --no-clean-subtract
  --ladder-pair         two-source annulus: use the pre-2026-09-05 two-rung
                        radial ladder instead of both sources at the annulus'
                        area-weighted mid radius (only to reproduce older IDL
                        runs)
  --n-min-ref N_MIN_REF
  --ref-frac REF_FRAC
  --bin-min N           generic / ales: floor of the temporal bin, as a
                        projection (MinBinGuard): a draw below it is evaluated
                        at N frames per bin. Cost, not correctness: on a long
                        sequence bin 1 costs tens of times more than bin 5
                        (default 1 = no floor)
  --bin-max N           generic / ales: top of the searched temporal-bin
                        range, frames per bin (default: ales 30, generic
                        nframes / 8). A winner sitting on it
                        (distance_to_bounds bin = 0) wants it higher
  --known RHO PA
  --psflib DIR          near: the PSF library's directory (default
                        ROOT/psflib), e.g. psflib_v2. Recorded in
                        run_setup.json and kept on resume, extend and rereduce
                        when not typed
  --north {files,constant}
                        near: each frame's true north at derotation and in the
                        injection azimuth. files (a new run's default): each
                        night's AB_truenorth_clean.txt, one number per frame,
                        where there is one, else 36.5 deg. constant: 36.5 deg
                        for every frame. Recorded in run_setup.json with each
                        file's SHA-1. resume, extend and rereduce keep the
                        run's own and refuse a recorded file that is gone or
                        has changed. A run made before 2026-11-01 used 36.5
  --cube-name NAME      near: the cube read in each night's directory (default
                        AB_cube_skysub_cen_clean.fits, or AB_cube_crop150.fits
                        where only that is there), e.g. a reduction's
                        AB_cube_skysub_cen_clean_abline.fits. Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --drop-frames NIGHT:INDEX[,INDEX...]
                        near: frames left out of a night at load, before the
                        frame tags, the frame cut, binning and the injections
                        see them: the night (n4 or 4), a colon and the frames'
                        indices in the night's cube, counted from 0, e.g.
                        n4:551. It may repeat, and 'none' drops nothing (on
                        rereduce, in place of the run's list). Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --subtract-sources FILE
                        point sources taken out of every frame once, at load:
                        one per line, rho (arcsec), PA (deg) and contrast,
                        each injected with the negative of its contrast by the
                        injection code, so placement, true north, center, flux
                        unit and throughput are a draw's. Every reduction sees
                        the edited frames, the KLIP-FM model cube does not.
                        Recorded in the run's checkpoint, and kept on resume
                        and extend when not typed
  --subtract-line FILE  a line through the star taken out of every frame once,
                        at load, from a node file: 'pa', 'step' (px) and
                        optional 'rho_max' lines, then |s| (arcsec) with the
                        ridge's peak contrast on each half-line. The chain is
                        a source every step px from the first node to rho_max
                        (default the crop edge), each at a(s) step / L, with L
                        the injection PSF's line integral; as --subtract-
                        sources otherwise (klip-tpe fit-chain --line-nodes
                        writes such a file)
  --inject-sources FILE
                        point sources added to every frame once, at load,
                        after any subtraction: one per line, rho (arcsec), PA
                        (deg) and contrast, by the code a draw's injection
                        uses, e.g. planets put on a line to see what its
                        subtraction does to them. Every reduction sees them,
                        the KLIP-FM model cube does not. Recorded in the run's
                        checkpoint, and kept on resume and extend when not
                        typed
  --metric {mawet,fmmf}
                        detection metric: 'mawet' (default) filters with the
                        injection PSF; 'fmmf' forward-models that PSF through
                        each configuration's own subtraction and filters with
                        the result (klip_tpe.fmmf)
  --declip-isolated     the despike before the matched filter spares a pixel
                        whose neighbors stand out with it, such as an
                        undersampled core, and still replaces a hot pixel (the
                        default for a new run). A command on a run takes the
                        run's own rule, and resume, extend and reproduce
                        refuse another
  --no-declip-isolated  despike as the IDL predecessor does, as runs made
                        before 2026-11-29 did (the default of compare, replay
                        and --from-idl-setup)
  --run-dir RUN_DIR     the finished run (default: the newest on record)
  --entrants-from [RUN ...]
                        other finished runs of the same frames, annuli and
                        search space, whose finalists enter too (the run's own
                        always do)
  --out DIR             output directory (default <run>_elect beside the run).
                        An election started again on the same directory
                        resumes
  --pa N                position angles per separation (default 12)
  --step FWHM           the widest radial band of a tile per separation, in
                        FWHM (default 1)
  --cover FWHM          how far beyond an annulus' part of the stitch a point
                        still counts toward its election, in FWHM (default
                        0.5)
  --z Z                 how many standard errors a finalist's mean paired gain
                        must exceed to replace the winner (default 2)
  --sweeps SWEEPS       sweeps of the election at most (default 2)
  --finalists N         each run's finalists per annulus, its winner and its
                        best by validated score (default 0, every
                        configuration its validation scored)
  --target LO HI        the median S/N the starting winners should read on
                        each tile's calibration points (default 5 8)
  --n-cal N_CAL         points of each tile's calibration (default 12)
  --curve {grid,path_a,off}
                        how the curve is read: the contrast grid's S/N (grid,
                        the default), the stitched verify's (path_a), or no
                        curve (off)
  --verify-position {given,peak}
                        where the grid's points and the verify read a source,
                        as rereduce --verify-position (default: as the run
                        did, peak for a run made before 2026-11-25)
  --stitch-blend {mosaic,own,weighted}
                        how the stitch treats an edge two annuli share.
                        mosaic: a 2 px band on each side, each pixel weighted
                        by each annulus' response to a point source over its
                        noise variance there, the responses measured at the
                        end by injecting sources across the band (the radio
                        linear mosaic). own: each pixel from the annulus whose
                        tile holds it, as pyKLIP and VIP assign pixels to
                        zones. weighted: the band blended by 1/sigma^2 per
                        annulus, which can give the last 2 px of a tile to a
                        neighbor that keeps none of a source there (default:
                        the run's: weighted for a run made before 2026-11-25,
                        own for one made to 2026-11-27)
  --stitch-injections {all,own}
                        what the final stitch's injected images hold. all:
                        each annulus' winner reduced once more with every
                        annulus' validation sources, so the final verify
                        measures each source on the injected twin of the
                        stitch, whichever tiles its footprint takes. own: each
                        annulus' validated image, with its own sources only
                        (default: the run's, all for a run made since
                        2026-11-03 and own before)
  --overlap-pads        pad the stitch's tile edges between overlapping annuli
                        (--ann-extra), as runs saved before 2026-11-03 did
                        (default: the run's pads)
  --no-overlap-pads     no pads between overlapping annuli, the default for a
                        new run. For a run that had them, the stitch is then
                        not the run's
  --klip-nan-fit {masked,zero}
                        how the command's KLIP fits treat NaN, as near --klip-
                        nan-fit (default: the run's, zero for a run made
                        before 2026-11-28)
  --nw-var {data,all}   over which frames the noise-weighted combination takes
                        each pixel's variance, as near --nw-var (default: the
                        run's, all for a run made before 2026-11-28)
  --snr-noise {on,off}  whether the command's S/N maps take each image's
                        expected noise, as near --snr-noise (default: the
                        run's, off for a run made before 2026-11-28)
  --snr-min-coverage SNR_MIN_COVERAGE
                        least fraction of the residual frames with data for an
                        S/N map's pixel (default: the run's)
  --bin-tail {fold,keep}
                        what the command's binning does with a last bin of
                        fewer than half --bin frames, as near --bin-tail
                        (default: the run's, keep for a run made before
                        2026-12-15)
  --window WINDOW       reductions in flight (default: enough to fill the
                        reducer's workers)
  --card                the injected reductions may go to the card workers, as
                        the search's draws do (default: the CPU workers)
  --no-products         the election and the curve alone, without the elected
                        winners' stitch, verify and contrast_curve.txt
  --plan                count the finalists, points and reductions, reduce
                        nothing

generic cubes (--instrument generic / klip-tpe generic):
  --cube CUBE [CUBE ...]
                        registered cube(s), (n, ny, nx) FITS; one per
                        partition
  --angles ANGLES [ANGLES ...]
                        derotation angles FITS (one per cube; CCW to North-up)
  --psf PSF [PSF ...]   generic: off-axis PSF template FITS (one, or one per
                        cube); nomic: airy (default) | frame | gaussian
  --ref-cube REF_CUBE [REF_CUBE ...]
                        PSF-reference cube(s) for RDI/ARDI (one per cube)
  --names NAMES [NAMES ...]
                        partition names (default: cube file stems)
  --star-flux STAR_FLUX [STAR_FLUX ...]
                        star flux per cube, in the science frames' own units
                        and in the template's normalization aperture; omit it
                        and the contrast axis is in template units
  --pxscale PXSCALE     arcsec / px. generic: the cubes' scale. near: the
                        plate scale the pixel constants follow (lambda/D, the
                        FWHM). A new run takes 0.0445, the scale of the 2026
                        astrometry. A run keeps the scale it was made with
                        (run_setup.json), and one made before 2026-11-01,
                        which did not record it, 0.0456
  --lam LAM             wavelength (m)
  --diam DIAM           aperture diameter (m) for lambda/D
  --angle-sign ANGLE_SIGN
                        -1 flips the derotation-angle sign
  --crop-half CROP_HALF
                        crop to 2h+1 px around --center (generic default: full
                        frame; nomic default: 75)
  --center CENTER CENTER
                        star pixel (x y); default: array center
  --wv-index WV_INDEX   channel of a 4-d IFS cube
  --no-tags             no data-derived frame-quality tags (no frame
                        selection)
  --forbidden-pa PA HALFWIDTH
                        near / generic / ales: no injection within HALFWIDTH
                        deg of position angle PA (a known companion's azimuth,
                        a disk, a line through the star); may repeat
  --mask-line PA HALFWIDTH
                        near / generic / ales: leave the pixels within
                        HALFWIDTH px of the line through the star at position
                        angle PA (both sides) out of the noise apertures; may
                        repeat. Pair it with --forbidden-pa on the same PA and
                        PA+180, so injections stay off it too

LBTI/ALES (--instrument ales):
  --ales-dataset NAME   a public ALES data set in the release layout,
                        downloaded once into $KLIP_TPE_DATA
                        (klip_tpe.datasets: lbti_ales_mwc758), one partition
                        per night and wavelength group, in place of --root
  --ales-nights NIGHT [NIGHT ...]
                        with --ales-dataset: the nights to load, as dates
                        (20191114) or labels (n1), all by default
  --ales-target NAME    prefix of the product files under --root
                        (NAME_cube_cen_clean.fits ...; default TARGET)
  --ales-ref NAME       reference star whose products sit beside the target's
                        (e.g. REF): its group means become each group's RDI
                        library (default: none, RDI off)
  --ales-reflib         search the reference star as a library: nkeep_psfref,
                        the reference means most correlated with each target
                        frame, searched from 0 (plain ADI, to the bit) to the
                        whole pool, on top of the ADI references (needs
                        --ales-ref)
  --ales-ref-bin N      the reference star's frames in consecutive means of N
                        before anything else (default 5; 1 = every frame)
  --ales-reflib-science {all,searched}
                        the science pool of the searched library: every frame
                        the ADI rule admits (default) or a searched count too,
                        nkeep_altroll, whose 0 is pure RDI
  --ales-sdi            ADI, SDI and RDI in one KLIP step: the other groups'
                        frames, rescaled to each group's wavelength, join its
                        library as a pool; nkeep_sdi (the rows most correlated
                        with each target frame among those the displacement
                        rule admits) is searched from 0 (no SDI) to --ales-
                        sdi-cap. A reference star given (--ales-ref) is the
                        library's third pool, searched. nkeep_sdi =
                        nkeep_psfref = 0 is plain ADI, to the bit
  --ales-sdi-cap N      most-correlated SDI rows a target frame may take, the
                        top of nkeep_sdi (default 100; the per-target cost
                        grows with the square of the basis)
  --ales-sdi-lenders {all,selected}
                        which groups lend SDI rows: every group, excluded ones
                        too (default), or only the groups the configuration
                        includes
  --ales-groups N       wavelength groups over the usable channels, equally
                        spaced in ln(lambda) (default 20; 15 = one R = 40
                        resolution element each)
  --ales-channels C0 C1
                        first and last usable channel, inclusive (default 6
                        88)
  --ales-only gNN [gNN ...]
                        load these groups only (checks and short runs)
  --ales-max-excluded N
                        the group flags may switch off at most N groups; a
                        proposal past that has groups switched back on,
                        nearest --ales-prefer-um first (default 10; -1 = no
                        bound)
  --ales-prefer-um UM   wavelength the group bound restores groups towards
                        (default 3.7)
  --ales-representative gNN
                        the group whose FWHM and matched filter stand for the
                        combined image (default: the group at the mean
                        wavelength)
  --ales-angle-offset DEG
                        added to LBT_PARA once: the derotation is CCW by
                        LBT_PARA + this (default 180)
  --ales-tag-r-in PX    inner radius of the frame-quality tags' annulus
                        (default 2 spaxels: the star's core and halo; 6, the
                        generic default, is background-dominated here)
  --ales-cache DIR      directory for the group cubes as .npy, written once
                        and read back after (a group mean reads the whole
                        cube, which may sit on a slow volume)
  --ales-selection {binary,two_slot}
                        group flags: one 0/1 dimension per group (default) or
                        --max-drop drop slots

pyNOMIC (--instrument nomic):
  --obj OBJ [OBJ ...]   pyNOMIC object name(s) (the <obj>_NOMIC_*.npz prefix)
  --frames FRAMES       frame directory under the working dir (masked |
                        aligned)
  --binned              use pyNOMIC's <obj>_NOMIC_binned_evaluated.npz frames
  --pre-bin PRE_BIN     mean-bin every N frames at load time (memory)
  --parang-sign PARANG_SIGN
                        -1 flips the parallactic-angle sign
  --truenorth TRUENORTH
  --fwhm-px FWHM_PX     override the FWHM (default: Airy fit / 1.028 l/D)
  --name NAME           partition-name prefix (default: --obj)
  --r-ee R_EE           core radius (px) for the frame PSF normalization (1.5
                        l/D)
  --groups GROUPS [GROUPS ...]
                        image groups as partitions: 'auto' (pyNOMIC's star-
                        position split), JD split times, or @file with one
                        integer label per frame; default: no grouping
                        (partitions = chop states)
  --group-min-frames GROUP_MIN_FRAMES
                        groups with fewer frames are left out
  --group-smooth GROUP_SMOOTH
                        smoothing kernel (frames) of the auto split
```

## `klip-tpe extract`

```
usage: klip-tpe extract [-h] [--instrument {near,nomic,generic,ales}]
                        [--root ROOT [ROOT ...]] [--cube CUBE [CUBE ...]]
                        [--angles ANGLES [ANGLES ...]] [--psf PSF [PSF ...]]
                        [--ref-cube REF_CUBE [REF_CUBE ...]]
                        [--names NAMES [NAMES ...]]
                        [--star-flux STAR_FLUX [STAR_FLUX ...]]
                        [--pxscale PXSCALE] [--lam LAM] [--diam DIAM]
                        [--angle-sign ANGLE_SIGN] [--crop-half CROP_HALF]
                        [--center CENTER CENTER] [--wv-index WV_INDEX]
                        [--no-tags] [--forbidden-pa PA HALFWIDTH]
                        [--mask-line PA HALFWIDTH] [--ales-dataset NAME]
                        [--ales-nights NIGHT [NIGHT ...]] [--ales-target NAME]
                        [--ales-ref NAME] [--ales-reflib] [--ales-ref-bin N]
                        [--ales-reflib-science {all,searched}] [--ales-sdi]
                        [--ales-sdi-cap N] [--ales-sdi-lenders {all,selected}]
                        [--ales-groups N] [--ales-channels C0 C1]
                        [--ales-only gNN [gNN ...]] [--ales-max-excluded N]
                        [--ales-prefer-um UM] [--ales-representative gNN]
                        [--ales-angle-offset DEG] [--ales-tag-r-in PX]
                        [--ales-cache DIR]
                        [--ales-selection {binary,two_slot}]
                        [--nights NIGHTS [NIGHTS ...]]
                        [--backend {klip,pyklip,vip}]
                        [--rotate {auto,scipy,opencv}] [--obj OBJ [OBJ ...]]
                        [--frames FRAMES] [--binned] [--pre-bin PRE_BIN]
                        [--parang-sign PARANG_SIGN] [--truenorth TRUENORTH]
                        [--fwhm-px FWHM_PX] [--name NAME] [--r-ee R_EE]
                        [--groups GROUPS [GROUPS ...]]
                        [--group-min-frames GROUP_MIN_FRAMES]
                        [--group-smooth GROUP_SMOOTH]
                        [--max-frames MAX_FRAMES] [--workers WORKERS]
                        [--pool {auto,processes,threads}]
                        [--threads-per-job THREADS_PER_JOB]
                        [--job-thread-scale JOB_THREAD_SCALE]
                        [--gpu-share GPU_SHARE]
                        [--gpu-place {side,whole,split}]
                        [--gpu-queue GPU_QUEUE]
                        [--gpu-adapt-every GPU_ADAPT_EVERY]
                        [--gpu-workers GPU_WORKERS] [--gpu-device GPU_DEVICE]
                        [--weighting {equal,sqrt_texp}]
                        [--partition-combine {coverage,inverse_variance,scalar}]
                        [--fast] [--klip-gram {target,zone}] [--no-library]
                        [--no-clean-subtract] [--ladder-pair]
                        [--n-min-ref N_MIN_REF] [--ref-frac REF_FRAC]
                        [--bin-min N] [--bin-max N] [--known RHO PA]
                        [--psflib DIR] [--north {files,constant}]
                        [--cube-name NAME]
                        [--drop-frames NIGHT:INDEX[,INDEX...]]
                        [--subtract-sources FILE] [--subtract-line FILE]
                        [--inject-sources FILE] [--metric {mawet,fmmf}]
                        [--declip-isolated | --no-declip-isolated]
                        [--run-dir RUN_DIR] [--rho AS] [--pa DEG]
                        [--contrast CONTRAST] [--annulus N] [--config EVAL]
                        [--out DIR] [--label LABEL] [--box-rho AS]
                        [--box-pa DEG] [--box-contrast LO HI] [--patch FWHM]
                        [--n-iter N] [--n-init N] [--gamma GAMMA] [--ncand N]
                        [--explore EXPLORE] [--best-frac BEST_FRAC] [--nref N]
                        [--fakes N] [--fake-iter N] [--no-groups]
                        [--group-positions] [--group-iter N] [--group-box F]
                        [--group-fake-iter N] [--seed SEED]
                        [--inject-interp {cubic,quintic,linear}]
                        [--set KEY=VALUE] [--display] [--no-display]
                        [--display-every N] [--reference RHO PA]
                        [--render DIR]

options:
  -h, --help            show this help message and exit
  --instrument {near,nomic,generic,ales}
                        near: NEAR campaign tree under --root; nomic: pyNOMIC
                        working directory under --root; generic: any
                        registered cube (--cube/--angles/--psf ...); ales: an
                        LBTI/ALES reduction's products under --root,
                        wavelength groups as partitions
  --root ROOT [ROOT ...]
                        NEAR: data root. nomic: pyNOMIC working directory (one
                        per --obj, or one for all). generic: optional base
                        directory for the run directory. ales: the reduction's
                        products directory, read only (the run goes to --run-
                        dir), or --ales-dataset
  --nights NIGHTS [NIGHTS ...]
  --backend {klip,pyklip,vip}
                        PSF-subtraction engine: built-in annular KLIP
                        (default), pyKLIP or VIP (must be installed)
  --rotate {auto,scipy,opencv}
                        the library a new run rotates its frames with: auto
                        (default, or KLIP_TPE_ROTATE): OpenCV 5 when
                        installed, about 5x faster, else scipy. A resumed run
                        keeps the one it recorded
  --max-frames MAX_FRAMES
                        use only the first N frames per night (tests)
  --workers WORKERS     worker budget, the threads the jobs running together
                        may use: 'auto' (default) = one per physical core,
                        less --threads-per-job for each card's lane under
                        --gpu-place side, 'all' = every logical CPU (hardware
                        threads included; 'auto' before 2026-10-27), an
                        integer pins it, -k = one per physical core less k
  --pool {auto,processes,threads}
                        how the budget is spent: forked worker processes
                        (default; the IDL bridges) or threads
  --threads-per-job THREADS_PER_JOB
                        threads per partition job on average (default 2, 4
                        before 2026-10-27). The pool gets workers / threads-
                        per-job processes, never fewer than min(workers, 2 x
                        partitions). A job expected to take long gets up to
                        --job-thread-scale times as many and a light one 1
  --job-thread-scale JOB_THREAD_SCALE
                        most threads a job expected to take long gets, as a
                        multiple of --threads-per-job (default 4). The jobs
                        running together can then hold well over --workers
                        threads. On a machine other users share, 2 or 1 holds
                        the load nearer --workers. The images do not depend on
                        it
  --gpu-share GPU_SHARE
                        whether each card (an NVIDIA GPU, through
                        klip_tpe.gpu_reducer) takes part, under --gpu-place
                        side, where any number above 0 turns it on. Under
                        whole, the percentage of the search's trials each card
                        reduces, the rest on the CPU workers, or of their
                        injected draws under split. 'auto' (the default for a
                        new run, where Linux shows a card and the module is
                        there, else 0): start at 50 of the trials (12 of the
                        draws under split) and re-balance every --gpu-adapt-
                        every trials from the work the cards and the CPU
                        workers do a second at full load, the jobs weighed by
                        their estimated cost, so that they keep pace (under
                        split: from the jobs, so that they finish the trials'
                        jobs together). A number, or one per card (12,8),
                        stays as set. A run keeps its share, and each trial's,
                        across resumes (card.json, the checkpoint)
  --gpu-place {side,whole,split}
                        where the search's trials go with a card. 'side' (the
                        default for a new run): each card a lane of its own
                        beside the CPU workers', keeping --gpu-queue trials
                        queued and asking for its next as it scores one, from
                        every trial scored so far, so the CPU workers' trials
                        go out and come in as they would with no card, and a
                        run with a card is never slower than the CPU alone.
                        Outside the search the card takes a job waiting for
                        the CPU workers whenever it has a worker free, the
                        validation's and the final grid's among them, and the
                        CPU workers back up what it still holds once they run
                        out of work (since 2026-12-08, card_jobs.jsonl).
                        'whole' (the default from 2026-11-29 to 2026-12-06):
                        each trial, clean reduction and all, to one card or to
                        the CPU workers, by the share and the hash of the
                        trial's tag. 'split': each trial sends a card its
                        share of its injected draws, lowest hash of the
                        evaluation, the draw and the night first, and its
                        clean reduction stays on the CPU, as runs started
                        before 2026-11-29 do. A run keeps its placement across
                        resumes (card.json, the checkpoint), and a change
                        starts the automatic share again
  --gpu-queue GPU_QUEUE
                        trials each card's lane keeps queued under --gpu-place
                        side. 'auto' (the default for a new run): start at 2,
                        one on the card and one waiting, and every 25 trials
                        queue one more when the card sat idle with nothing of
                        its own to do 10 % of the time or more, up to 8, and
                        one fewer when it was idle 2 % or less with a trial
                        and a half's jobs to spare. A number stays as set (2
                        before 2026-12-08). A run keeps its setting
                        (card.json)
  --gpu-adapt-every GPU_ADAPT_EVERY
                        trials between two re-balances of --gpu-share auto
                        under --gpu-place whole or split (default 25)
  --gpu-workers GPU_WORKERS
                        worker processes on each card (default 1, 3 before
                        2026-11-29, and a run keeps its number). Without MPS
                        the card runs their kernels in turns, so a second
                        worker only overlaps a job's host steps, which can pay
                        at large bins. At bin 1 one worker was fastest, and
                        each worker holds 1/N of the card's memory
  --gpu-device GPU_DEVICE
                        the card the card workers use, as CUDA_VISIBLE_DEVICES
                        takes it: an index in CUDA's order or a UUID (nvidia-
                        smi -L). Several, as 0,1, or 'all' use every card
                        named, each with its own workers and share. Default:
                        what the run has been using (card.json), else
                        CUDA_VISIBLE_DEVICES, which is then recorded, so a
                        resume keeps the card
  --weighting {equal,sqrt_texp}
  --partition-combine {coverage,inverse_variance,scalar}
                        how the partitions' images are combined
                        (RunConfig.partition_combine). 'coverage' (the default
                        for new runs) weights each partition at each pixel by
                        the fraction of its residual frames with data there,
                        so a partition's coverage edge draws no line and
                        frames without NaN combine as before, but where a turn
                        brings in a frame's corner. 'inverse_variance' weights
                        it by its frames there over its noise per frame, which
                        also weights partitions without NaN and can favor an
                        over-subtracted one. 'scalar' takes one weight per
                        partition, as runs made before 2026-11-28 do.
                        --weighting multiplies in. A resumed run keeps its
                        own, and rereduce, elect and rescore take it for their
                        reductions
  --fast                single-basis KLIP (angsep/anglemax not searched)
  --klip-gram {target,zone}
                        how the per-target KLIP forms each target's reference
                        covariance. 'target' (default) works from its
                        references' pixels and forms all modes. 'zone' reads
                        it off one Gram matrix per zone and projects the
                        target without forming the modes, the same KLIP to
                        float64 rounding but not to the bit, and about twice
                        as fast per target at small bins. A run keeps the mode
                        it was started or last resumed with (its
                        klip_gram.json) unless this is given
  --no-library
  --no-clean-subtract
  --ladder-pair         two-source annulus: use the pre-2026-09-05 two-rung
                        radial ladder instead of both sources at the annulus'
                        area-weighted mid radius (only to reproduce older IDL
                        runs)
  --n-min-ref N_MIN_REF
  --ref-frac REF_FRAC
  --bin-min N           generic / ales: floor of the temporal bin, as a
                        projection (MinBinGuard): a draw below it is evaluated
                        at N frames per bin. Cost, not correctness: on a long
                        sequence bin 1 costs tens of times more than bin 5
                        (default 1 = no floor)
  --bin-max N           generic / ales: top of the searched temporal-bin
                        range, frames per bin (default: ales 30, generic
                        nframes / 8). A winner sitting on it
                        (distance_to_bounds bin = 0) wants it higher
  --known RHO PA
  --psflib DIR          near: the PSF library's directory (default
                        ROOT/psflib), e.g. psflib_v2. Recorded in
                        run_setup.json and kept on resume, extend and rereduce
                        when not typed
  --north {files,constant}
                        near: each frame's true north at derotation and in the
                        injection azimuth. files (a new run's default): each
                        night's AB_truenorth_clean.txt, one number per frame,
                        where there is one, else 36.5 deg. constant: 36.5 deg
                        for every frame. Recorded in run_setup.json with each
                        file's SHA-1. resume, extend and rereduce keep the
                        run's own and refuse a recorded file that is gone or
                        has changed. A run made before 2026-11-01 used 36.5
  --cube-name NAME      near: the cube read in each night's directory (default
                        AB_cube_skysub_cen_clean.fits, or AB_cube_crop150.fits
                        where only that is there), e.g. a reduction's
                        AB_cube_skysub_cen_clean_abline.fits. Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --drop-frames NIGHT:INDEX[,INDEX...]
                        near: frames left out of a night at load, before the
                        frame tags, the frame cut, binning and the injections
                        see them: the night (n4 or 4), a colon and the frames'
                        indices in the night's cube, counted from 0, e.g.
                        n4:551. It may repeat, and 'none' drops nothing (on
                        rereduce, in place of the run's list). Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --subtract-sources FILE
                        point sources taken out of every frame once, at load:
                        one per line, rho (arcsec), PA (deg) and contrast,
                        each injected with the negative of its contrast by the
                        injection code, so placement, true north, center, flux
                        unit and throughput are a draw's. Every reduction sees
                        the edited frames, the KLIP-FM model cube does not.
                        Recorded in the run's checkpoint, and kept on resume
                        and extend when not typed
  --subtract-line FILE  a line through the star taken out of every frame once,
                        at load, from a node file: 'pa', 'step' (px) and
                        optional 'rho_max' lines, then |s| (arcsec) with the
                        ridge's peak contrast on each half-line. The chain is
                        a source every step px from the first node to rho_max
                        (default the crop edge), each at a(s) step / L, with L
                        the injection PSF's line integral; as --subtract-
                        sources otherwise (klip-tpe fit-chain --line-nodes
                        writes such a file)
  --inject-sources FILE
                        point sources added to every frame once, at load,
                        after any subtraction: one per line, rho (arcsec), PA
                        (deg) and contrast, by the code a draw's injection
                        uses, e.g. planets put on a line to see what its
                        subtraction does to them. Every reduction sees them,
                        the KLIP-FM model cube does not. Recorded in the run's
                        checkpoint, and kept on resume and extend when not
                        typed
  --metric {mawet,fmmf}
                        detection metric: 'mawet' (default) filters with the
                        injection PSF; 'fmmf' forward-models that PSF through
                        each configuration's own subtraction and filters with
                        the result (klip_tpe.fmmf)
  --declip-isolated     the despike before the matched filter spares a pixel
                        whose neighbors stand out with it, such as an
                        undersampled core, and still replaces a hot pixel (the
                        default for a new run). A command on a run takes the
                        run's own rule, and resume, extend and reproduce
                        refuse another
  --no-declip-isolated  despike as the IDL predecessor does, as runs made
                        before 2026-11-29 did (the default of compare, replay
                        and --from-idl-setup)
  --run-dir RUN_DIR     the finished run (default: the newest on record)
  --rho AS              the companion's starting separation, in arcsec
                        (required but with --render)
  --pa DEG              its starting position angle, in degrees East of North
                        (required but with --render)
  --contrast CONTRAST   its starting contrast, in the injection model's flux
                        unit (required but with --render)
  --annulus N           the annulus whose configuration reduces, counted from
                        1 (default: the one that holds --rho)
  --config EVAL         the evaluation of that annulus whose configuration
                        reduces, numbered as the run's log numbers it
                        (default: the annulus' elected winner)
  --out DIR             output directory (default <run>_extract beside the
                        run, <run>_extract_LABEL with --label)
  --label LABEL         the companion's name, for the summary and the default
                        directory
  --box-rho AS          half-width of the search box in separation, in arcsec
                        (default 0.5 FWHM)
  --box-pa DEG          half-width of the box in angle, in degrees (default
                        0.5 FWHM along the arc)
  --box-contrast LO HI  the box in contrast, as factors on --contrast (default
                        0.5 2)
  --patch FWHM          radius of the patch the residual is read in, in FWHM
                        (default 2)
  --n-iter N            trials of the search (default 1000)
  --n-init N            random trials first (default 100)
  --gamma GAMMA         fraction of the trials the TPE takes as good (default
                        0.15)
  --ncand N             candidates per TPE proposal (default 24)
  --explore EXPLORE     fraction of the guided trials drawn at random instead
                        (default 0.15)
  --best-frac BEST_FRAC
                        fraction of the trials, the best, that the quadratic
                        is fitted to (default 0.4)
  --nref N              profile scans of 4 N + 1 points per parameter, below 3
                        for none (default 5)
  --fakes N             fake sources of the recovery check, 0 for none
                        (default 5)
  --fake-iter N         trials of each fake source's fit (default --n-iter)
  --no-groups           skip each partition's contrast with the position held
  --group-positions     also fit each partition's own position and contrast,
                        with its profiles and fakes: a chromatic check of the
                        position
  --group-iter N        trials of each partition's position fit (default 300)
  --group-box F         each partition's box, as a fraction of the combined
                        fit's in separation and angle (default 0.5)
  --group-fake-iter N   trials of each fake source's fit in a partition
                        (default --group-iter)
  --seed SEED           seed of the random draws
  --inject-interp {cubic,quintic,linear}
                        how the negatives and the fakes go to their sub-pixel
                        positions: cubic, a cubic spline (default), quintic, a
                        spline of order 5, or linear, the run's bilinear
                        fshift, which spreads each stamp and fits a real
                        companion 6 to 9 % high at a FWHM of 2.5 to 3 px
  --set KEY=VALUE       a reduction parameter that overrides the
                        configuration's in every partition, recorded in the
                        summary's configuration line, such as --set
                        nkeep_altroll=0 for a searched library's RDI point.
                        Repeat it for more
  --display             draw the live dashboard into <out>/steps, for klip-tpe
                        view --run-dir <out> (default)
  --no-display          no live dashboard
  --display-every N     trials between two panels (default 1, a panel skipped
                        while the last is drawn, and 10 with --render)
  --reference RHO PA    a reference position, in arcsec and degrees, drawn on
                        the panels as a green circle
  --render DIR          draw the dashboard's panels afterwards from the
                        finished extraction in DIR, without a fit

generic cubes (--instrument generic / klip-tpe generic):
  --cube CUBE [CUBE ...]
                        registered cube(s), (n, ny, nx) FITS; one per
                        partition
  --angles ANGLES [ANGLES ...]
                        derotation angles FITS (one per cube; CCW to North-up)
  --psf PSF [PSF ...]   generic: off-axis PSF template FITS (one, or one per
                        cube); nomic: airy (default) | frame | gaussian
  --ref-cube REF_CUBE [REF_CUBE ...]
                        PSF-reference cube(s) for RDI/ARDI (one per cube)
  --names NAMES [NAMES ...]
                        partition names (default: cube file stems)
  --star-flux STAR_FLUX [STAR_FLUX ...]
                        star flux per cube, in the science frames' own units
                        and in the template's normalization aperture; omit it
                        and the contrast axis is in template units
  --pxscale PXSCALE     arcsec / px. generic: the cubes' scale. near: the
                        plate scale the pixel constants follow (lambda/D, the
                        FWHM). A new run takes 0.0445, the scale of the 2026
                        astrometry. A run keeps the scale it was made with
                        (run_setup.json), and one made before 2026-11-01,
                        which did not record it, 0.0456
  --lam LAM             wavelength (m)
  --diam DIAM           aperture diameter (m) for lambda/D
  --angle-sign ANGLE_SIGN
                        -1 flips the derotation-angle sign
  --crop-half CROP_HALF
                        crop to 2h+1 px around --center (generic default: full
                        frame; nomic default: 75)
  --center CENTER CENTER
                        star pixel (x y); default: array center
  --wv-index WV_INDEX   channel of a 4-d IFS cube
  --no-tags             no data-derived frame-quality tags (no frame
                        selection)
  --forbidden-pa PA HALFWIDTH
                        near / generic / ales: no injection within HALFWIDTH
                        deg of position angle PA (a known companion's azimuth,
                        a disk, a line through the star); may repeat
  --mask-line PA HALFWIDTH
                        near / generic / ales: leave the pixels within
                        HALFWIDTH px of the line through the star at position
                        angle PA (both sides) out of the noise apertures; may
                        repeat. Pair it with --forbidden-pa on the same PA and
                        PA+180, so injections stay off it too

LBTI/ALES (--instrument ales):
  --ales-dataset NAME   a public ALES data set in the release layout,
                        downloaded once into $KLIP_TPE_DATA
                        (klip_tpe.datasets: lbti_ales_mwc758), one partition
                        per night and wavelength group, in place of --root
  --ales-nights NIGHT [NIGHT ...]
                        with --ales-dataset: the nights to load, as dates
                        (20191114) or labels (n1), all by default
  --ales-target NAME    prefix of the product files under --root
                        (NAME_cube_cen_clean.fits ...; default TARGET)
  --ales-ref NAME       reference star whose products sit beside the target's
                        (e.g. REF): its group means become each group's RDI
                        library (default: none, RDI off)
  --ales-reflib         search the reference star as a library: nkeep_psfref,
                        the reference means most correlated with each target
                        frame, searched from 0 (plain ADI, to the bit) to the
                        whole pool, on top of the ADI references (needs
                        --ales-ref)
  --ales-ref-bin N      the reference star's frames in consecutive means of N
                        before anything else (default 5; 1 = every frame)
  --ales-reflib-science {all,searched}
                        the science pool of the searched library: every frame
                        the ADI rule admits (default) or a searched count too,
                        nkeep_altroll, whose 0 is pure RDI
  --ales-sdi            ADI, SDI and RDI in one KLIP step: the other groups'
                        frames, rescaled to each group's wavelength, join its
                        library as a pool; nkeep_sdi (the rows most correlated
                        with each target frame among those the displacement
                        rule admits) is searched from 0 (no SDI) to --ales-
                        sdi-cap. A reference star given (--ales-ref) is the
                        library's third pool, searched. nkeep_sdi =
                        nkeep_psfref = 0 is plain ADI, to the bit
  --ales-sdi-cap N      most-correlated SDI rows a target frame may take, the
                        top of nkeep_sdi (default 100; the per-target cost
                        grows with the square of the basis)
  --ales-sdi-lenders {all,selected}
                        which groups lend SDI rows: every group, excluded ones
                        too (default), or only the groups the configuration
                        includes
  --ales-groups N       wavelength groups over the usable channels, equally
                        spaced in ln(lambda) (default 20; 15 = one R = 40
                        resolution element each)
  --ales-channels C0 C1
                        first and last usable channel, inclusive (default 6
                        88)
  --ales-only gNN [gNN ...]
                        load these groups only (checks and short runs)
  --ales-max-excluded N
                        the group flags may switch off at most N groups; a
                        proposal past that has groups switched back on,
                        nearest --ales-prefer-um first (default 10; -1 = no
                        bound)
  --ales-prefer-um UM   wavelength the group bound restores groups towards
                        (default 3.7)
  --ales-representative gNN
                        the group whose FWHM and matched filter stand for the
                        combined image (default: the group at the mean
                        wavelength)
  --ales-angle-offset DEG
                        added to LBT_PARA once: the derotation is CCW by
                        LBT_PARA + this (default 180)
  --ales-tag-r-in PX    inner radius of the frame-quality tags' annulus
                        (default 2 spaxels: the star's core and halo; 6, the
                        generic default, is background-dominated here)
  --ales-cache DIR      directory for the group cubes as .npy, written once
                        and read back after (a group mean reads the whole
                        cube, which may sit on a slow volume)
  --ales-selection {binary,two_slot}
                        group flags: one 0/1 dimension per group (default) or
                        --max-drop drop slots

pyNOMIC (--instrument nomic):
  --obj OBJ [OBJ ...]   pyNOMIC object name(s) (the <obj>_NOMIC_*.npz prefix)
  --frames FRAMES       frame directory under the working dir (masked |
                        aligned)
  --binned              use pyNOMIC's <obj>_NOMIC_binned_evaluated.npz frames
  --pre-bin PRE_BIN     mean-bin every N frames at load time (memory)
  --parang-sign PARANG_SIGN
                        -1 flips the parallactic-angle sign
  --truenorth TRUENORTH
  --fwhm-px FWHM_PX     override the FWHM (default: Airy fit / 1.028 l/D)
  --name NAME           partition-name prefix (default: --obj)
  --r-ee R_EE           core radius (px) for the frame PSF normalization (1.5
                        l/D)
  --groups GROUPS [GROUPS ...]
                        image groups as partitions: 'auto' (pyNOMIC's star-
                        position split), JD split times, or @file with one
                        integer label per frame; default: no grouping
                        (partitions = chop states)
  --group-min-frames GROUP_MIN_FRAMES
                        groups with fewer frames are left out
  --group-smooth GROUP_SMOOTH
                        smoothing kernel (frames) of the auto split
```

## `klip-tpe plots`

```
usage: klip-tpe plots [-h] --run-dir RUN_DIR

options:
  -h, --help         show this help message and exit
  --run-dir RUN_DIR
```

## `klip-tpe render`

```
usage: klip-tpe render [-h] [--instrument {near,nomic,generic,ales}]
                       [--root ROOT [ROOT ...]] [--cube CUBE [CUBE ...]]
                       [--angles ANGLES [ANGLES ...]] [--psf PSF [PSF ...]]
                       [--ref-cube REF_CUBE [REF_CUBE ...]]
                       [--names NAMES [NAMES ...]]
                       [--star-flux STAR_FLUX [STAR_FLUX ...]]
                       [--pxscale PXSCALE] [--lam LAM] [--diam DIAM]
                       [--angle-sign ANGLE_SIGN] [--crop-half CROP_HALF]
                       [--center CENTER CENTER] [--wv-index WV_INDEX]
                       [--no-tags] [--forbidden-pa PA HALFWIDTH]
                       [--mask-line PA HALFWIDTH] [--ales-dataset NAME]
                       [--ales-nights NIGHT [NIGHT ...]] [--ales-target NAME]
                       [--ales-ref NAME] [--ales-reflib] [--ales-ref-bin N]
                       [--ales-reflib-science {all,searched}] [--ales-sdi]
                       [--ales-sdi-cap N] [--ales-sdi-lenders {all,selected}]
                       [--ales-groups N] [--ales-channels C0 C1]
                       [--ales-only gNN [gNN ...]] [--ales-max-excluded N]
                       [--ales-prefer-um UM] [--ales-representative gNN]
                       [--ales-angle-offset DEG] [--ales-tag-r-in PX]
                       [--ales-cache DIR] [--ales-selection {binary,two_slot}]
                       [--nights NIGHTS [NIGHTS ...]]
                       [--backend {klip,pyklip,vip}]
                       [--rotate {auto,scipy,opencv}] [--obj OBJ [OBJ ...]]
                       [--frames FRAMES] [--binned] [--pre-bin PRE_BIN]
                       [--parang-sign PARANG_SIGN] [--truenorth TRUENORTH]
                       [--fwhm-px FWHM_PX] [--name NAME] [--r-ee R_EE]
                       [--groups GROUPS [GROUPS ...]]
                       [--group-min-frames GROUP_MIN_FRAMES]
                       [--group-smooth GROUP_SMOOTH] [--max-frames MAX_FRAMES]
                       [--workers WORKERS] [--pool {auto,processes,threads}]
                       [--threads-per-job THREADS_PER_JOB]
                       [--job-thread-scale JOB_THREAD_SCALE]
                       [--gpu-share GPU_SHARE]
                       [--gpu-place {side,whole,split}]
                       [--gpu-queue GPU_QUEUE]
                       [--gpu-adapt-every GPU_ADAPT_EVERY]
                       [--gpu-workers GPU_WORKERS] [--gpu-device GPU_DEVICE]
                       [--weighting {equal,sqrt_texp}]
                       [--partition-combine {coverage,inverse_variance,scalar}]
                       [--fast] [--klip-gram {target,zone}] [--no-library]
                       [--no-clean-subtract] [--ladder-pair]
                       [--n-min-ref N_MIN_REF] [--ref-frac REF_FRAC]
                       [--bin-min N] [--bin-max N] [--known RHO PA]
                       [--psflib DIR] [--north {files,constant}]
                       [--cube-name NAME]
                       [--drop-frames NIGHT:INDEX[,INDEX...]]
                       [--subtract-sources FILE] [--subtract-line FILE]
                       [--inject-sources FILE] [--metric {mawet,fmmf}]
                       [--declip-isolated | --no-declip-isolated]
                       --run-dir RUN_DIR [--every EVERY] [--pdf-every N]
                       [--annulus ANNULUS [ANNULUS ...]] [--dpi DPI]
                       [--out OUT] [--no-movie]
                       [--stitch-scale {radial,tile,one}] [--with-data]

options:
  -h, --help            show this help message and exit
  --instrument {near,nomic,generic,ales}
                        near: NEAR campaign tree under --root; nomic: pyNOMIC
                        working directory under --root; generic: any
                        registered cube (--cube/--angles/--psf ...); ales: an
                        LBTI/ALES reduction's products under --root,
                        wavelength groups as partitions
  --root ROOT [ROOT ...]
                        NEAR: data root. nomic: pyNOMIC working directory (one
                        per --obj, or one for all). generic: optional base
                        directory for the run directory. ales: the reduction's
                        products directory, read only (the run goes to --run-
                        dir), or --ales-dataset
  --nights NIGHTS [NIGHTS ...]
  --backend {klip,pyklip,vip}
                        PSF-subtraction engine: built-in annular KLIP
                        (default), pyKLIP or VIP (must be installed)
  --rotate {auto,scipy,opencv}
                        the library a new run rotates its frames with: auto
                        (default, or KLIP_TPE_ROTATE): OpenCV 5 when
                        installed, about 5x faster, else scipy. A resumed run
                        keeps the one it recorded
  --max-frames MAX_FRAMES
                        use only the first N frames per night (tests)
  --workers WORKERS     worker budget, the threads the jobs running together
                        may use: 'auto' (default) = one per physical core,
                        less --threads-per-job for each card's lane under
                        --gpu-place side, 'all' = every logical CPU (hardware
                        threads included; 'auto' before 2026-10-27), an
                        integer pins it, -k = one per physical core less k
  --pool {auto,processes,threads}
                        how the budget is spent: forked worker processes
                        (default; the IDL bridges) or threads
  --threads-per-job THREADS_PER_JOB
                        threads per partition job on average (default 2, 4
                        before 2026-10-27). The pool gets workers / threads-
                        per-job processes, never fewer than min(workers, 2 x
                        partitions). A job expected to take long gets up to
                        --job-thread-scale times as many and a light one 1
  --job-thread-scale JOB_THREAD_SCALE
                        most threads a job expected to take long gets, as a
                        multiple of --threads-per-job (default 4). The jobs
                        running together can then hold well over --workers
                        threads. On a machine other users share, 2 or 1 holds
                        the load nearer --workers. The images do not depend on
                        it
  --gpu-share GPU_SHARE
                        whether each card (an NVIDIA GPU, through
                        klip_tpe.gpu_reducer) takes part, under --gpu-place
                        side, where any number above 0 turns it on. Under
                        whole, the percentage of the search's trials each card
                        reduces, the rest on the CPU workers, or of their
                        injected draws under split. 'auto' (the default for a
                        new run, where Linux shows a card and the module is
                        there, else 0): start at 50 of the trials (12 of the
                        draws under split) and re-balance every --gpu-adapt-
                        every trials from the work the cards and the CPU
                        workers do a second at full load, the jobs weighed by
                        their estimated cost, so that they keep pace (under
                        split: from the jobs, so that they finish the trials'
                        jobs together). A number, or one per card (12,8),
                        stays as set. A run keeps its share, and each trial's,
                        across resumes (card.json, the checkpoint)
  --gpu-place {side,whole,split}
                        where the search's trials go with a card. 'side' (the
                        default for a new run): each card a lane of its own
                        beside the CPU workers', keeping --gpu-queue trials
                        queued and asking for its next as it scores one, from
                        every trial scored so far, so the CPU workers' trials
                        go out and come in as they would with no card, and a
                        run with a card is never slower than the CPU alone.
                        Outside the search the card takes a job waiting for
                        the CPU workers whenever it has a worker free, the
                        validation's and the final grid's among them, and the
                        CPU workers back up what it still holds once they run
                        out of work (since 2026-12-08, card_jobs.jsonl).
                        'whole' (the default from 2026-11-29 to 2026-12-06):
                        each trial, clean reduction and all, to one card or to
                        the CPU workers, by the share and the hash of the
                        trial's tag. 'split': each trial sends a card its
                        share of its injected draws, lowest hash of the
                        evaluation, the draw and the night first, and its
                        clean reduction stays on the CPU, as runs started
                        before 2026-11-29 do. A run keeps its placement across
                        resumes (card.json, the checkpoint), and a change
                        starts the automatic share again
  --gpu-queue GPU_QUEUE
                        trials each card's lane keeps queued under --gpu-place
                        side. 'auto' (the default for a new run): start at 2,
                        one on the card and one waiting, and every 25 trials
                        queue one more when the card sat idle with nothing of
                        its own to do 10 % of the time or more, up to 8, and
                        one fewer when it was idle 2 % or less with a trial
                        and a half's jobs to spare. A number stays as set (2
                        before 2026-12-08). A run keeps its setting
                        (card.json)
  --gpu-adapt-every GPU_ADAPT_EVERY
                        trials between two re-balances of --gpu-share auto
                        under --gpu-place whole or split (default 25)
  --gpu-workers GPU_WORKERS
                        worker processes on each card (default 1, 3 before
                        2026-11-29, and a run keeps its number). Without MPS
                        the card runs their kernels in turns, so a second
                        worker only overlaps a job's host steps, which can pay
                        at large bins. At bin 1 one worker was fastest, and
                        each worker holds 1/N of the card's memory
  --gpu-device GPU_DEVICE
                        the card the card workers use, as CUDA_VISIBLE_DEVICES
                        takes it: an index in CUDA's order or a UUID (nvidia-
                        smi -L). Several, as 0,1, or 'all' use every card
                        named, each with its own workers and share. Default:
                        what the run has been using (card.json), else
                        CUDA_VISIBLE_DEVICES, which is then recorded, so a
                        resume keeps the card
  --weighting {equal,sqrt_texp}
  --partition-combine {coverage,inverse_variance,scalar}
                        how the partitions' images are combined
                        (RunConfig.partition_combine). 'coverage' (the default
                        for new runs) weights each partition at each pixel by
                        the fraction of its residual frames with data there,
                        so a partition's coverage edge draws no line and
                        frames without NaN combine as before, but where a turn
                        brings in a frame's corner. 'inverse_variance' weights
                        it by its frames there over its noise per frame, which
                        also weights partitions without NaN and can favor an
                        over-subtracted one. 'scalar' takes one weight per
                        partition, as runs made before 2026-11-28 do.
                        --weighting multiplies in. A resumed run keeps its
                        own, and rereduce, elect and rescore take it for their
                        reductions
  --fast                single-basis KLIP (angsep/anglemax not searched)
  --klip-gram {target,zone}
                        how the per-target KLIP forms each target's reference
                        covariance. 'target' (default) works from its
                        references' pixels and forms all modes. 'zone' reads
                        it off one Gram matrix per zone and projects the
                        target without forming the modes, the same KLIP to
                        float64 rounding but not to the bit, and about twice
                        as fast per target at small bins. A run keeps the mode
                        it was started or last resumed with (its
                        klip_gram.json) unless this is given
  --no-library
  --no-clean-subtract
  --ladder-pair         two-source annulus: use the pre-2026-09-05 two-rung
                        radial ladder instead of both sources at the annulus'
                        area-weighted mid radius (only to reproduce older IDL
                        runs)
  --n-min-ref N_MIN_REF
  --ref-frac REF_FRAC
  --bin-min N           generic / ales: floor of the temporal bin, as a
                        projection (MinBinGuard): a draw below it is evaluated
                        at N frames per bin. Cost, not correctness: on a long
                        sequence bin 1 costs tens of times more than bin 5
                        (default 1 = no floor)
  --bin-max N           generic / ales: top of the searched temporal-bin
                        range, frames per bin (default: ales 30, generic
                        nframes / 8). A winner sitting on it
                        (distance_to_bounds bin = 0) wants it higher
  --known RHO PA
  --psflib DIR          near: the PSF library's directory (default
                        ROOT/psflib), e.g. psflib_v2. Recorded in
                        run_setup.json and kept on resume, extend and rereduce
                        when not typed
  --north {files,constant}
                        near: each frame's true north at derotation and in the
                        injection azimuth. files (a new run's default): each
                        night's AB_truenorth_clean.txt, one number per frame,
                        where there is one, else 36.5 deg. constant: 36.5 deg
                        for every frame. Recorded in run_setup.json with each
                        file's SHA-1. resume, extend and rereduce keep the
                        run's own and refuse a recorded file that is gone or
                        has changed. A run made before 2026-11-01 used 36.5
  --cube-name NAME      near: the cube read in each night's directory (default
                        AB_cube_skysub_cen_clean.fits, or AB_cube_crop150.fits
                        where only that is there), e.g. a reduction's
                        AB_cube_skysub_cen_clean_abline.fits. Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --drop-frames NIGHT:INDEX[,INDEX...]
                        near: frames left out of a night at load, before the
                        frame tags, the frame cut, binning and the injections
                        see them: the night (n4 or 4), a colon and the frames'
                        indices in the night's cube, counted from 0, e.g.
                        n4:551. It may repeat, and 'none' drops nothing (on
                        rereduce, in place of the run's list). Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --subtract-sources FILE
                        point sources taken out of every frame once, at load:
                        one per line, rho (arcsec), PA (deg) and contrast,
                        each injected with the negative of its contrast by the
                        injection code, so placement, true north, center, flux
                        unit and throughput are a draw's. Every reduction sees
                        the edited frames, the KLIP-FM model cube does not.
                        Recorded in the run's checkpoint, and kept on resume
                        and extend when not typed
  --subtract-line FILE  a line through the star taken out of every frame once,
                        at load, from a node file: 'pa', 'step' (px) and
                        optional 'rho_max' lines, then |s| (arcsec) with the
                        ridge's peak contrast on each half-line. The chain is
                        a source every step px from the first node to rho_max
                        (default the crop edge), each at a(s) step / L, with L
                        the injection PSF's line integral; as --subtract-
                        sources otherwise (klip-tpe fit-chain --line-nodes
                        writes such a file)
  --inject-sources FILE
                        point sources added to every frame once, at load,
                        after any subtraction: one per line, rho (arcsec), PA
                        (deg) and contrast, by the code a draw's injection
                        uses, e.g. planets put on a line to see what its
                        subtraction does to them. Every reduction sees them,
                        the KLIP-FM model cube does not. Recorded in the run's
                        checkpoint, and kept on resume and extend when not
                        typed
  --metric {mawet,fmmf}
                        detection metric: 'mawet' (default) filters with the
                        injection PSF; 'fmmf' forward-models that PSF through
                        each configuration's own subtraction and filters with
                        the result (klip_tpe.fmmf)
  --declip-isolated     the despike before the matched filter spares a pixel
                        whose neighbors stand out with it, such as an
                        undersampled core, and still replaces a hot pixel (the
                        default for a new run). A command on a run takes the
                        run's own rule, and resume, extend and reproduce
                        refuse another
  --no-declip-isolated  despike as the IDL predecessor does, as runs made
                        before 2026-11-29 did (the default of compare, replay
                        and --from-idl-setup)
  --run-dir RUN_DIR
  --every EVERY         every Nth evaluation of each annulus (its last is
                        always drawn)
  --pdf-every N         also every Nth evaluation's panel, and each annulus'
                        last, as <out>/annulusNN/eval_NNNN_panel.pdf: the step
                        PDFs a run's --pdf-every asks for, which the live
                        display skips while a panel is being drawn (default 0:
                        none)
  --annulus ANNULUS [ANNULUS ...]
                        only these annuli (1-based)
  --dpi DPI             text scale of the panel; 100 = the live panel's
  --out OUT             output directory (default <run-dir>/steps_rebuilt; the
                        live steps/ and opt_steps.gif are left as they are)
  --no-movie            skip <out>/opt_steps.gif
  --stitch-scale {radial,tile,one}
                        how the stitched image cells are scaled (as for the
                        run commands)
  --with-data           load the run's frames, from the data arguments as
                        rereduce takes them (the ones left out filled from the
                        run's record), to draw each frame's injected-PSF
                        model, as the live frames did. Without it the frames
                        draw the one the run saved at each annulus' end (runs
                        since 2026-11-10)

generic cubes (--instrument generic / klip-tpe generic):
  --cube CUBE [CUBE ...]
                        registered cube(s), (n, ny, nx) FITS; one per
                        partition
  --angles ANGLES [ANGLES ...]
                        derotation angles FITS (one per cube; CCW to North-up)
  --psf PSF [PSF ...]   generic: off-axis PSF template FITS (one, or one per
                        cube); nomic: airy (default) | frame | gaussian
  --ref-cube REF_CUBE [REF_CUBE ...]
                        PSF-reference cube(s) for RDI/ARDI (one per cube)
  --names NAMES [NAMES ...]
                        partition names (default: cube file stems)
  --star-flux STAR_FLUX [STAR_FLUX ...]
                        star flux per cube, in the science frames' own units
                        and in the template's normalization aperture; omit it
                        and the contrast axis is in template units
  --pxscale PXSCALE     arcsec / px. generic: the cubes' scale. near: the
                        plate scale the pixel constants follow (lambda/D, the
                        FWHM). A new run takes 0.0445, the scale of the 2026
                        astrometry. A run keeps the scale it was made with
                        (run_setup.json), and one made before 2026-11-01,
                        which did not record it, 0.0456
  --lam LAM             wavelength (m)
  --diam DIAM           aperture diameter (m) for lambda/D
  --angle-sign ANGLE_SIGN
                        -1 flips the derotation-angle sign
  --crop-half CROP_HALF
                        crop to 2h+1 px around --center (generic default: full
                        frame; nomic default: 75)
  --center CENTER CENTER
                        star pixel (x y); default: array center
  --wv-index WV_INDEX   channel of a 4-d IFS cube
  --no-tags             no data-derived frame-quality tags (no frame
                        selection)
  --forbidden-pa PA HALFWIDTH
                        near / generic / ales: no injection within HALFWIDTH
                        deg of position angle PA (a known companion's azimuth,
                        a disk, a line through the star); may repeat
  --mask-line PA HALFWIDTH
                        near / generic / ales: leave the pixels within
                        HALFWIDTH px of the line through the star at position
                        angle PA (both sides) out of the noise apertures; may
                        repeat. Pair it with --forbidden-pa on the same PA and
                        PA+180, so injections stay off it too

LBTI/ALES (--instrument ales):
  --ales-dataset NAME   a public ALES data set in the release layout,
                        downloaded once into $KLIP_TPE_DATA
                        (klip_tpe.datasets: lbti_ales_mwc758), one partition
                        per night and wavelength group, in place of --root
  --ales-nights NIGHT [NIGHT ...]
                        with --ales-dataset: the nights to load, as dates
                        (20191114) or labels (n1), all by default
  --ales-target NAME    prefix of the product files under --root
                        (NAME_cube_cen_clean.fits ...; default TARGET)
  --ales-ref NAME       reference star whose products sit beside the target's
                        (e.g. REF): its group means become each group's RDI
                        library (default: none, RDI off)
  --ales-reflib         search the reference star as a library: nkeep_psfref,
                        the reference means most correlated with each target
                        frame, searched from 0 (plain ADI, to the bit) to the
                        whole pool, on top of the ADI references (needs
                        --ales-ref)
  --ales-ref-bin N      the reference star's frames in consecutive means of N
                        before anything else (default 5; 1 = every frame)
  --ales-reflib-science {all,searched}
                        the science pool of the searched library: every frame
                        the ADI rule admits (default) or a searched count too,
                        nkeep_altroll, whose 0 is pure RDI
  --ales-sdi            ADI, SDI and RDI in one KLIP step: the other groups'
                        frames, rescaled to each group's wavelength, join its
                        library as a pool; nkeep_sdi (the rows most correlated
                        with each target frame among those the displacement
                        rule admits) is searched from 0 (no SDI) to --ales-
                        sdi-cap. A reference star given (--ales-ref) is the
                        library's third pool, searched. nkeep_sdi =
                        nkeep_psfref = 0 is plain ADI, to the bit
  --ales-sdi-cap N      most-correlated SDI rows a target frame may take, the
                        top of nkeep_sdi (default 100; the per-target cost
                        grows with the square of the basis)
  --ales-sdi-lenders {all,selected}
                        which groups lend SDI rows: every group, excluded ones
                        too (default), or only the groups the configuration
                        includes
  --ales-groups N       wavelength groups over the usable channels, equally
                        spaced in ln(lambda) (default 20; 15 = one R = 40
                        resolution element each)
  --ales-channels C0 C1
                        first and last usable channel, inclusive (default 6
                        88)
  --ales-only gNN [gNN ...]
                        load these groups only (checks and short runs)
  --ales-max-excluded N
                        the group flags may switch off at most N groups; a
                        proposal past that has groups switched back on,
                        nearest --ales-prefer-um first (default 10; -1 = no
                        bound)
  --ales-prefer-um UM   wavelength the group bound restores groups towards
                        (default 3.7)
  --ales-representative gNN
                        the group whose FWHM and matched filter stand for the
                        combined image (default: the group at the mean
                        wavelength)
  --ales-angle-offset DEG
                        added to LBT_PARA once: the derotation is CCW by
                        LBT_PARA + this (default 180)
  --ales-tag-r-in PX    inner radius of the frame-quality tags' annulus
                        (default 2 spaxels: the star's core and halo; 6, the
                        generic default, is background-dominated here)
  --ales-cache DIR      directory for the group cubes as .npy, written once
                        and read back after (a group mean reads the whole
                        cube, which may sit on a slow volume)
  --ales-selection {binary,two_slot}
                        group flags: one 0/1 dimension per group (default) or
                        --max-drop drop slots

pyNOMIC (--instrument nomic):
  --obj OBJ [OBJ ...]   pyNOMIC object name(s) (the <obj>_NOMIC_*.npz prefix)
  --frames FRAMES       frame directory under the working dir (masked |
                        aligned)
  --binned              use pyNOMIC's <obj>_NOMIC_binned_evaluated.npz frames
  --pre-bin PRE_BIN     mean-bin every N frames at load time (memory)
  --parang-sign PARANG_SIGN
                        -1 flips the parallactic-angle sign
  --truenorth TRUENORTH
  --fwhm-px FWHM_PX     override the FWHM (default: Airy fit / 1.028 l/D)
  --name NAME           partition-name prefix (default: --obj)
  --r-ee R_EE           core radius (px) for the frame PSF normalization (1.5
                        l/D)
  --groups GROUPS [GROUPS ...]
                        image groups as partitions: 'auto' (pyNOMIC's star-
                        position split), JD split times, or @file with one
                        integer label per frame; default: no grouping
                        (partitions = chop states)
  --group-min-frames GROUP_MIN_FRAMES
                        groups with fewer frames are left out
  --group-smooth GROUP_SMOOTH
                        smoothing kernel (frames) of the auto split
```

## `klip-tpe replay`

```
usage: klip-tpe replay [-h] [--instrument {near,nomic,generic,ales}]
                       [--root ROOT [ROOT ...]] [--cube CUBE [CUBE ...]]
                       [--angles ANGLES [ANGLES ...]] [--psf PSF [PSF ...]]
                       [--ref-cube REF_CUBE [REF_CUBE ...]]
                       [--names NAMES [NAMES ...]]
                       [--star-flux STAR_FLUX [STAR_FLUX ...]]
                       [--pxscale PXSCALE] [--lam LAM] [--diam DIAM]
                       [--angle-sign ANGLE_SIGN] [--crop-half CROP_HALF]
                       [--center CENTER CENTER] [--wv-index WV_INDEX]
                       [--no-tags] [--forbidden-pa PA HALFWIDTH]
                       [--mask-line PA HALFWIDTH] [--ales-dataset NAME]
                       [--ales-nights NIGHT [NIGHT ...]] [--ales-target NAME]
                       [--ales-ref NAME] [--ales-reflib] [--ales-ref-bin N]
                       [--ales-reflib-science {all,searched}] [--ales-sdi]
                       [--ales-sdi-cap N] [--ales-sdi-lenders {all,selected}]
                       [--ales-groups N] [--ales-channels C0 C1]
                       [--ales-only gNN [gNN ...]] [--ales-max-excluded N]
                       [--ales-prefer-um UM] [--ales-representative gNN]
                       [--ales-angle-offset DEG] [--ales-tag-r-in PX]
                       [--ales-cache DIR] [--ales-selection {binary,two_slot}]
                       [--nights NIGHTS [NIGHTS ...]]
                       [--backend {klip,pyklip,vip}]
                       [--rotate {auto,scipy,opencv}] [--obj OBJ [OBJ ...]]
                       [--frames FRAMES] [--binned] [--pre-bin PRE_BIN]
                       [--parang-sign PARANG_SIGN] [--truenorth TRUENORTH]
                       [--fwhm-px FWHM_PX] [--name NAME] [--r-ee R_EE]
                       [--groups GROUPS [GROUPS ...]]
                       [--group-min-frames GROUP_MIN_FRAMES]
                       [--group-smooth GROUP_SMOOTH] [--max-frames MAX_FRAMES]
                       [--workers WORKERS] [--pool {auto,processes,threads}]
                       [--threads-per-job THREADS_PER_JOB]
                       [--job-thread-scale JOB_THREAD_SCALE]
                       [--gpu-share GPU_SHARE]
                       [--gpu-place {side,whole,split}]
                       [--gpu-queue GPU_QUEUE]
                       [--gpu-adapt-every GPU_ADAPT_EVERY]
                       [--gpu-workers GPU_WORKERS] [--gpu-device GPU_DEVICE]
                       [--weighting {equal,sqrt_texp}]
                       [--partition-combine {coverage,inverse_variance,scalar}]
                       [--fast] [--klip-gram {target,zone}] [--no-library]
                       [--no-clean-subtract] [--ladder-pair]
                       [--n-min-ref N_MIN_REF] [--ref-frac REF_FRAC]
                       [--bin-min N] [--bin-max N] [--known RHO PA]
                       [--psflib DIR] [--north {files,constant}]
                       [--cube-name NAME]
                       [--drop-frames NIGHT:INDEX[,INDEX...]]
                       [--subtract-sources FILE] [--subtract-line FILE]
                       [--inject-sources FILE] [--metric {mawet,fmmf}]
                       [--declip-isolated | --no-declip-isolated]
                       --idl-log IDL_LOG [--run-dir RUN_DIR] [--n N]
                       [--repeat REPEAT] [--contrast CONTRAST]
                       [--ann-edges ANN_EDGES [ANN_EDGES ...]] [--k-max K_MAX]
                       [--anglemax-hi ANGLEMAX_HI] [--seed SEED]

options:
  -h, --help            show this help message and exit
  --instrument {near,nomic,generic,ales}
                        near: NEAR campaign tree under --root; nomic: pyNOMIC
                        working directory under --root; generic: any
                        registered cube (--cube/--angles/--psf ...); ales: an
                        LBTI/ALES reduction's products under --root,
                        wavelength groups as partitions
  --root ROOT [ROOT ...]
                        NEAR: data root. nomic: pyNOMIC working directory (one
                        per --obj, or one for all). generic: optional base
                        directory for the run directory. ales: the reduction's
                        products directory, read only (the run goes to --run-
                        dir), or --ales-dataset
  --nights NIGHTS [NIGHTS ...]
  --backend {klip,pyklip,vip}
                        PSF-subtraction engine: built-in annular KLIP
                        (default), pyKLIP or VIP (must be installed)
  --rotate {auto,scipy,opencv}
                        the library a new run rotates its frames with: auto
                        (default, or KLIP_TPE_ROTATE): OpenCV 5 when
                        installed, about 5x faster, else scipy. A resumed run
                        keeps the one it recorded
  --max-frames MAX_FRAMES
                        use only the first N frames per night (tests)
  --workers WORKERS     worker budget, the threads the jobs running together
                        may use: 'auto' (default) = one per physical core,
                        less --threads-per-job for each card's lane under
                        --gpu-place side, 'all' = every logical CPU (hardware
                        threads included; 'auto' before 2026-10-27), an
                        integer pins it, -k = one per physical core less k
  --pool {auto,processes,threads}
                        how the budget is spent: forked worker processes
                        (default; the IDL bridges) or threads
  --threads-per-job THREADS_PER_JOB
                        threads per partition job on average (default 2, 4
                        before 2026-10-27). The pool gets workers / threads-
                        per-job processes, never fewer than min(workers, 2 x
                        partitions). A job expected to take long gets up to
                        --job-thread-scale times as many and a light one 1
  --job-thread-scale JOB_THREAD_SCALE
                        most threads a job expected to take long gets, as a
                        multiple of --threads-per-job (default 4). The jobs
                        running together can then hold well over --workers
                        threads. On a machine other users share, 2 or 1 holds
                        the load nearer --workers. The images do not depend on
                        it
  --gpu-share GPU_SHARE
                        whether each card (an NVIDIA GPU, through
                        klip_tpe.gpu_reducer) takes part, under --gpu-place
                        side, where any number above 0 turns it on. Under
                        whole, the percentage of the search's trials each card
                        reduces, the rest on the CPU workers, or of their
                        injected draws under split. 'auto' (the default for a
                        new run, where Linux shows a card and the module is
                        there, else 0): start at 50 of the trials (12 of the
                        draws under split) and re-balance every --gpu-adapt-
                        every trials from the work the cards and the CPU
                        workers do a second at full load, the jobs weighed by
                        their estimated cost, so that they keep pace (under
                        split: from the jobs, so that they finish the trials'
                        jobs together). A number, or one per card (12,8),
                        stays as set. A run keeps its share, and each trial's,
                        across resumes (card.json, the checkpoint)
  --gpu-place {side,whole,split}
                        where the search's trials go with a card. 'side' (the
                        default for a new run): each card a lane of its own
                        beside the CPU workers', keeping --gpu-queue trials
                        queued and asking for its next as it scores one, from
                        every trial scored so far, so the CPU workers' trials
                        go out and come in as they would with no card, and a
                        run with a card is never slower than the CPU alone.
                        Outside the search the card takes a job waiting for
                        the CPU workers whenever it has a worker free, the
                        validation's and the final grid's among them, and the
                        CPU workers back up what it still holds once they run
                        out of work (since 2026-12-08, card_jobs.jsonl).
                        'whole' (the default from 2026-11-29 to 2026-12-06):
                        each trial, clean reduction and all, to one card or to
                        the CPU workers, by the share and the hash of the
                        trial's tag. 'split': each trial sends a card its
                        share of its injected draws, lowest hash of the
                        evaluation, the draw and the night first, and its
                        clean reduction stays on the CPU, as runs started
                        before 2026-11-29 do. A run keeps its placement across
                        resumes (card.json, the checkpoint), and a change
                        starts the automatic share again
  --gpu-queue GPU_QUEUE
                        trials each card's lane keeps queued under --gpu-place
                        side. 'auto' (the default for a new run): start at 2,
                        one on the card and one waiting, and every 25 trials
                        queue one more when the card sat idle with nothing of
                        its own to do 10 % of the time or more, up to 8, and
                        one fewer when it was idle 2 % or less with a trial
                        and a half's jobs to spare. A number stays as set (2
                        before 2026-12-08). A run keeps its setting
                        (card.json)
  --gpu-adapt-every GPU_ADAPT_EVERY
                        trials between two re-balances of --gpu-share auto
                        under --gpu-place whole or split (default 25)
  --gpu-workers GPU_WORKERS
                        worker processes on each card (default 1, 3 before
                        2026-11-29, and a run keeps its number). Without MPS
                        the card runs their kernels in turns, so a second
                        worker only overlaps a job's host steps, which can pay
                        at large bins. At bin 1 one worker was fastest, and
                        each worker holds 1/N of the card's memory
  --gpu-device GPU_DEVICE
                        the card the card workers use, as CUDA_VISIBLE_DEVICES
                        takes it: an index in CUDA's order or a UUID (nvidia-
                        smi -L). Several, as 0,1, or 'all' use every card
                        named, each with its own workers and share. Default:
                        what the run has been using (card.json), else
                        CUDA_VISIBLE_DEVICES, which is then recorded, so a
                        resume keeps the card
  --weighting {equal,sqrt_texp}
  --partition-combine {coverage,inverse_variance,scalar}
                        how the partitions' images are combined
                        (RunConfig.partition_combine). 'coverage' (the default
                        for new runs) weights each partition at each pixel by
                        the fraction of its residual frames with data there,
                        so a partition's coverage edge draws no line and
                        frames without NaN combine as before, but where a turn
                        brings in a frame's corner. 'inverse_variance' weights
                        it by its frames there over its noise per frame, which
                        also weights partitions without NaN and can favor an
                        over-subtracted one. 'scalar' takes one weight per
                        partition, as runs made before 2026-11-28 do.
                        --weighting multiplies in. A resumed run keeps its
                        own, and rereduce, elect and rescore take it for their
                        reductions
  --fast                single-basis KLIP (angsep/anglemax not searched)
  --klip-gram {target,zone}
                        how the per-target KLIP forms each target's reference
                        covariance. 'target' (default) works from its
                        references' pixels and forms all modes. 'zone' reads
                        it off one Gram matrix per zone and projects the
                        target without forming the modes, the same KLIP to
                        float64 rounding but not to the bit, and about twice
                        as fast per target at small bins. A run keeps the mode
                        it was started or last resumed with (its
                        klip_gram.json) unless this is given
  --no-library
  --no-clean-subtract
  --ladder-pair         two-source annulus: use the pre-2026-09-05 two-rung
                        radial ladder instead of both sources at the annulus'
                        area-weighted mid radius (only to reproduce older IDL
                        runs)
  --n-min-ref N_MIN_REF
  --ref-frac REF_FRAC
  --bin-min N           generic / ales: floor of the temporal bin, as a
                        projection (MinBinGuard): a draw below it is evaluated
                        at N frames per bin. Cost, not correctness: on a long
                        sequence bin 1 costs tens of times more than bin 5
                        (default 1 = no floor)
  --bin-max N           generic / ales: top of the searched temporal-bin
                        range, frames per bin (default: ales 30, generic
                        nframes / 8). A winner sitting on it
                        (distance_to_bounds bin = 0) wants it higher
  --known RHO PA
  --psflib DIR          near: the PSF library's directory (default
                        ROOT/psflib), e.g. psflib_v2. Recorded in
                        run_setup.json and kept on resume, extend and rereduce
                        when not typed
  --north {files,constant}
                        near: each frame's true north at derotation and in the
                        injection azimuth. files (a new run's default): each
                        night's AB_truenorth_clean.txt, one number per frame,
                        where there is one, else 36.5 deg. constant: 36.5 deg
                        for every frame. Recorded in run_setup.json with each
                        file's SHA-1. resume, extend and rereduce keep the
                        run's own and refuse a recorded file that is gone or
                        has changed. A run made before 2026-11-01 used 36.5
  --cube-name NAME      near: the cube read in each night's directory (default
                        AB_cube_skysub_cen_clean.fits, or AB_cube_crop150.fits
                        where only that is there), e.g. a reduction's
                        AB_cube_skysub_cen_clean_abline.fits. Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --drop-frames NIGHT:INDEX[,INDEX...]
                        near: frames left out of a night at load, before the
                        frame tags, the frame cut, binning and the injections
                        see them: the night (n4 or 4), a colon and the frames'
                        indices in the night's cube, counted from 0, e.g.
                        n4:551. It may repeat, and 'none' drops nothing (on
                        rereduce, in place of the run's list). Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --subtract-sources FILE
                        point sources taken out of every frame once, at load:
                        one per line, rho (arcsec), PA (deg) and contrast,
                        each injected with the negative of its contrast by the
                        injection code, so placement, true north, center, flux
                        unit and throughput are a draw's. Every reduction sees
                        the edited frames, the KLIP-FM model cube does not.
                        Recorded in the run's checkpoint, and kept on resume
                        and extend when not typed
  --subtract-line FILE  a line through the star taken out of every frame once,
                        at load, from a node file: 'pa', 'step' (px) and
                        optional 'rho_max' lines, then |s| (arcsec) with the
                        ridge's peak contrast on each half-line. The chain is
                        a source every step px from the first node to rho_max
                        (default the crop edge), each at a(s) step / L, with L
                        the injection PSF's line integral; as --subtract-
                        sources otherwise (klip-tpe fit-chain --line-nodes
                        writes such a file)
  --inject-sources FILE
                        point sources added to every frame once, at load,
                        after any subtraction: one per line, rho (arcsec), PA
                        (deg) and contrast, by the code a draw's injection
                        uses, e.g. planets put on a line to see what its
                        subtraction does to them. Every reduction sees them,
                        the KLIP-FM model cube does not. Recorded in the run's
                        checkpoint, and kept on resume and extend when not
                        typed
  --metric {mawet,fmmf}
                        detection metric: 'mawet' (default) filters with the
                        injection PSF; 'fmmf' forward-models that PSF through
                        each configuration's own subtraction and filters with
                        the result (klip_tpe.fmmf)
  --declip-isolated     the despike before the matched filter spares a pixel
                        whose neighbors stand out with it, such as an
                        undersampled core, and still replaces a hot pixel (the
                        default for a new run). A command on a run takes the
                        run's own rule, and resume, extend and reproduce
                        refuse another
  --no-declip-isolated  despike as the IDL predecessor does, as runs made
                        before 2026-11-29 did (the default of compare, replay
                        and --from-idl-setup)
  --idl-log IDL_LOG
  --run-dir RUN_DIR
  --n N
  --repeat REPEAT
  --contrast CONTRAST
  --ann-edges ANN_EDGES [ANN_EDGES ...]
  --k-max K_MAX
  --anglemax-hi ANGLEMAX_HI
  --seed SEED

generic cubes (--instrument generic / klip-tpe generic):
  --cube CUBE [CUBE ...]
                        registered cube(s), (n, ny, nx) FITS; one per
                        partition
  --angles ANGLES [ANGLES ...]
                        derotation angles FITS (one per cube; CCW to North-up)
  --psf PSF [PSF ...]   generic: off-axis PSF template FITS (one, or one per
                        cube); nomic: airy (default) | frame | gaussian
  --ref-cube REF_CUBE [REF_CUBE ...]
                        PSF-reference cube(s) for RDI/ARDI (one per cube)
  --names NAMES [NAMES ...]
                        partition names (default: cube file stems)
  --star-flux STAR_FLUX [STAR_FLUX ...]
                        star flux per cube, in the science frames' own units
                        and in the template's normalization aperture; omit it
                        and the contrast axis is in template units
  --pxscale PXSCALE     arcsec / px. generic: the cubes' scale. near: the
                        plate scale the pixel constants follow (lambda/D, the
                        FWHM). A new run takes 0.0445, the scale of the 2026
                        astrometry. A run keeps the scale it was made with
                        (run_setup.json), and one made before 2026-11-01,
                        which did not record it, 0.0456
  --lam LAM             wavelength (m)
  --diam DIAM           aperture diameter (m) for lambda/D
  --angle-sign ANGLE_SIGN
                        -1 flips the derotation-angle sign
  --crop-half CROP_HALF
                        crop to 2h+1 px around --center (generic default: full
                        frame; nomic default: 75)
  --center CENTER CENTER
                        star pixel (x y); default: array center
  --wv-index WV_INDEX   channel of a 4-d IFS cube
  --no-tags             no data-derived frame-quality tags (no frame
                        selection)
  --forbidden-pa PA HALFWIDTH
                        near / generic / ales: no injection within HALFWIDTH
                        deg of position angle PA (a known companion's azimuth,
                        a disk, a line through the star); may repeat
  --mask-line PA HALFWIDTH
                        near / generic / ales: leave the pixels within
                        HALFWIDTH px of the line through the star at position
                        angle PA (both sides) out of the noise apertures; may
                        repeat. Pair it with --forbidden-pa on the same PA and
                        PA+180, so injections stay off it too

LBTI/ALES (--instrument ales):
  --ales-dataset NAME   a public ALES data set in the release layout,
                        downloaded once into $KLIP_TPE_DATA
                        (klip_tpe.datasets: lbti_ales_mwc758), one partition
                        per night and wavelength group, in place of --root
  --ales-nights NIGHT [NIGHT ...]
                        with --ales-dataset: the nights to load, as dates
                        (20191114) or labels (n1), all by default
  --ales-target NAME    prefix of the product files under --root
                        (NAME_cube_cen_clean.fits ...; default TARGET)
  --ales-ref NAME       reference star whose products sit beside the target's
                        (e.g. REF): its group means become each group's RDI
                        library (default: none, RDI off)
  --ales-reflib         search the reference star as a library: nkeep_psfref,
                        the reference means most correlated with each target
                        frame, searched from 0 (plain ADI, to the bit) to the
                        whole pool, on top of the ADI references (needs
                        --ales-ref)
  --ales-ref-bin N      the reference star's frames in consecutive means of N
                        before anything else (default 5; 1 = every frame)
  --ales-reflib-science {all,searched}
                        the science pool of the searched library: every frame
                        the ADI rule admits (default) or a searched count too,
                        nkeep_altroll, whose 0 is pure RDI
  --ales-sdi            ADI, SDI and RDI in one KLIP step: the other groups'
                        frames, rescaled to each group's wavelength, join its
                        library as a pool; nkeep_sdi (the rows most correlated
                        with each target frame among those the displacement
                        rule admits) is searched from 0 (no SDI) to --ales-
                        sdi-cap. A reference star given (--ales-ref) is the
                        library's third pool, searched. nkeep_sdi =
                        nkeep_psfref = 0 is plain ADI, to the bit
  --ales-sdi-cap N      most-correlated SDI rows a target frame may take, the
                        top of nkeep_sdi (default 100; the per-target cost
                        grows with the square of the basis)
  --ales-sdi-lenders {all,selected}
                        which groups lend SDI rows: every group, excluded ones
                        too (default), or only the groups the configuration
                        includes
  --ales-groups N       wavelength groups over the usable channels, equally
                        spaced in ln(lambda) (default 20; 15 = one R = 40
                        resolution element each)
  --ales-channels C0 C1
                        first and last usable channel, inclusive (default 6
                        88)
  --ales-only gNN [gNN ...]
                        load these groups only (checks and short runs)
  --ales-max-excluded N
                        the group flags may switch off at most N groups; a
                        proposal past that has groups switched back on,
                        nearest --ales-prefer-um first (default 10; -1 = no
                        bound)
  --ales-prefer-um UM   wavelength the group bound restores groups towards
                        (default 3.7)
  --ales-representative gNN
                        the group whose FWHM and matched filter stand for the
                        combined image (default: the group at the mean
                        wavelength)
  --ales-angle-offset DEG
                        added to LBT_PARA once: the derotation is CCW by
                        LBT_PARA + this (default 180)
  --ales-tag-r-in PX    inner radius of the frame-quality tags' annulus
                        (default 2 spaxels: the star's core and halo; 6, the
                        generic default, is background-dominated here)
  --ales-cache DIR      directory for the group cubes as .npy, written once
                        and read back after (a group mean reads the whole
                        cube, which may sit on a slow volume)
  --ales-selection {binary,two_slot}
                        group flags: one 0/1 dimension per group (default) or
                        --max-drop drop slots

pyNOMIC (--instrument nomic):
  --obj OBJ [OBJ ...]   pyNOMIC object name(s) (the <obj>_NOMIC_*.npz prefix)
  --frames FRAMES       frame directory under the working dir (masked |
                        aligned)
  --binned              use pyNOMIC's <obj>_NOMIC_binned_evaluated.npz frames
  --pre-bin PRE_BIN     mean-bin every N frames at load time (memory)
  --parang-sign PARANG_SIGN
                        -1 flips the parallactic-angle sign
  --truenorth TRUENORTH
  --fwhm-px FWHM_PX     override the FWHM (default: Airy fit / 1.028 l/D)
  --name NAME           partition-name prefix (default: --obj)
  --r-ee R_EE           core radius (px) for the frame PSF normalization (1.5
                        l/D)
  --groups GROUPS [GROUPS ...]
                        image groups as partitions: 'auto' (pyNOMIC's star-
                        position split), JD split times, or @file with one
                        integer label per frame; default: no grouping
                        (partitions = chop states)
  --group-min-frames GROUP_MIN_FRAMES
                        groups with fewer frames are left out
  --group-smooth GROUP_SMOOTH
                        smoothing kernel (frames) of the auto split
```

## `klip-tpe compare`

```
usage: klip-tpe compare [-h] [--instrument {near,nomic,generic,ales}]
                        [--root ROOT [ROOT ...]] [--cube CUBE [CUBE ...]]
                        [--angles ANGLES [ANGLES ...]] [--psf PSF [PSF ...]]
                        [--ref-cube REF_CUBE [REF_CUBE ...]]
                        [--names NAMES [NAMES ...]]
                        [--star-flux STAR_FLUX [STAR_FLUX ...]]
                        [--pxscale PXSCALE] [--lam LAM] [--diam DIAM]
                        [--angle-sign ANGLE_SIGN] [--crop-half CROP_HALF]
                        [--center CENTER CENTER] [--wv-index WV_INDEX]
                        [--no-tags] [--forbidden-pa PA HALFWIDTH]
                        [--mask-line PA HALFWIDTH] [--ales-dataset NAME]
                        [--ales-nights NIGHT [NIGHT ...]] [--ales-target NAME]
                        [--ales-ref NAME] [--ales-reflib] [--ales-ref-bin N]
                        [--ales-reflib-science {all,searched}] [--ales-sdi]
                        [--ales-sdi-cap N] [--ales-sdi-lenders {all,selected}]
                        [--ales-groups N] [--ales-channels C0 C1]
                        [--ales-only gNN [gNN ...]] [--ales-max-excluded N]
                        [--ales-prefer-um UM] [--ales-representative gNN]
                        [--ales-angle-offset DEG] [--ales-tag-r-in PX]
                        [--ales-cache DIR]
                        [--ales-selection {binary,two_slot}]
                        [--nights NIGHTS [NIGHTS ...]]
                        [--backend {klip,pyklip,vip}]
                        [--rotate {auto,scipy,opencv}] [--obj OBJ [OBJ ...]]
                        [--frames FRAMES] [--binned] [--pre-bin PRE_BIN]
                        [--parang-sign PARANG_SIGN] [--truenorth TRUENORTH]
                        [--fwhm-px FWHM_PX] [--name NAME] [--r-ee R_EE]
                        [--groups GROUPS [GROUPS ...]]
                        [--group-min-frames GROUP_MIN_FRAMES]
                        [--group-smooth GROUP_SMOOTH]
                        [--max-frames MAX_FRAMES] [--workers WORKERS]
                        [--pool {auto,processes,threads}]
                        [--threads-per-job THREADS_PER_JOB]
                        [--job-thread-scale JOB_THREAD_SCALE]
                        [--gpu-share GPU_SHARE]
                        [--gpu-place {side,whole,split}]
                        [--gpu-queue GPU_QUEUE]
                        [--gpu-adapt-every GPU_ADAPT_EVERY]
                        [--gpu-workers GPU_WORKERS] [--gpu-device GPU_DEVICE]
                        [--weighting {equal,sqrt_texp}]
                        [--partition-combine {coverage,inverse_variance,scalar}]
                        [--fast] [--klip-gram {target,zone}] [--no-library]
                        [--no-clean-subtract] [--ladder-pair]
                        [--n-min-ref N_MIN_REF] [--ref-frac REF_FRAC]
                        [--bin-min N] [--bin-max N] [--known RHO PA]
                        [--psflib DIR] [--north {files,constant}]
                        [--cube-name NAME]
                        [--drop-frames NIGHT:INDEX[,INDEX...]]
                        [--subtract-sources FILE] [--subtract-line FILE]
                        [--inject-sources FILE] [--metric {mawet,fmmf}]
                        [--declip-isolated | --no-declip-isolated]
                        --idl-run IDL_RUN --out OUT [--annulus ANNULUS]
                        [--ann-edges ANN_EDGES [ANN_EDGES ...]]
                        [--contrast CONTRAST] [--contrast-from-idl]
                        [--max-new MAX_NEW] [--stride STRIDE]
                        [--stride-offset STRIDE_OFFSET] [--repeat REPEAT]
                        [--seed SEED] [--k-max K_MAX] [--global-block]
                        [--no-framesel] [--no-selection] [--opt-width]
                        [--width-range WIDTH_RANGE WIDTH_RANGE]
                        [--k-mode K_MODE]

options:
  -h, --help            show this help message and exit
  --instrument {near,nomic,generic,ales}
                        near: NEAR campaign tree under --root; nomic: pyNOMIC
                        working directory under --root; generic: any
                        registered cube (--cube/--angles/--psf ...); ales: an
                        LBTI/ALES reduction's products under --root,
                        wavelength groups as partitions
  --root ROOT [ROOT ...]
                        NEAR: data root. nomic: pyNOMIC working directory (one
                        per --obj, or one for all). generic: optional base
                        directory for the run directory. ales: the reduction's
                        products directory, read only (the run goes to --run-
                        dir), or --ales-dataset
  --nights NIGHTS [NIGHTS ...]
  --backend {klip,pyklip,vip}
                        PSF-subtraction engine: built-in annular KLIP
                        (default), pyKLIP or VIP (must be installed)
  --rotate {auto,scipy,opencv}
                        the library a new run rotates its frames with: auto
                        (default, or KLIP_TPE_ROTATE): OpenCV 5 when
                        installed, about 5x faster, else scipy. A resumed run
                        keeps the one it recorded
  --max-frames MAX_FRAMES
                        use only the first N frames per night (tests)
  --workers WORKERS     worker budget, the threads the jobs running together
                        may use: 'auto' (default) = one per physical core,
                        less --threads-per-job for each card's lane under
                        --gpu-place side, 'all' = every logical CPU (hardware
                        threads included; 'auto' before 2026-10-27), an
                        integer pins it, -k = one per physical core less k
  --pool {auto,processes,threads}
                        how the budget is spent: forked worker processes
                        (default; the IDL bridges) or threads
  --threads-per-job THREADS_PER_JOB
                        threads per partition job on average (default 2, 4
                        before 2026-10-27). The pool gets workers / threads-
                        per-job processes, never fewer than min(workers, 2 x
                        partitions). A job expected to take long gets up to
                        --job-thread-scale times as many and a light one 1
  --job-thread-scale JOB_THREAD_SCALE
                        most threads a job expected to take long gets, as a
                        multiple of --threads-per-job (default 4). The jobs
                        running together can then hold well over --workers
                        threads. On a machine other users share, 2 or 1 holds
                        the load nearer --workers. The images do not depend on
                        it
  --gpu-share GPU_SHARE
                        whether each card (an NVIDIA GPU, through
                        klip_tpe.gpu_reducer) takes part, under --gpu-place
                        side, where any number above 0 turns it on. Under
                        whole, the percentage of the search's trials each card
                        reduces, the rest on the CPU workers, or of their
                        injected draws under split. 'auto' (the default for a
                        new run, where Linux shows a card and the module is
                        there, else 0): start at 50 of the trials (12 of the
                        draws under split) and re-balance every --gpu-adapt-
                        every trials from the work the cards and the CPU
                        workers do a second at full load, the jobs weighed by
                        their estimated cost, so that they keep pace (under
                        split: from the jobs, so that they finish the trials'
                        jobs together). A number, or one per card (12,8),
                        stays as set. A run keeps its share, and each trial's,
                        across resumes (card.json, the checkpoint)
  --gpu-place {side,whole,split}
                        where the search's trials go with a card. 'side' (the
                        default for a new run): each card a lane of its own
                        beside the CPU workers', keeping --gpu-queue trials
                        queued and asking for its next as it scores one, from
                        every trial scored so far, so the CPU workers' trials
                        go out and come in as they would with no card, and a
                        run with a card is never slower than the CPU alone.
                        Outside the search the card takes a job waiting for
                        the CPU workers whenever it has a worker free, the
                        validation's and the final grid's among them, and the
                        CPU workers back up what it still holds once they run
                        out of work (since 2026-12-08, card_jobs.jsonl).
                        'whole' (the default from 2026-11-29 to 2026-12-06):
                        each trial, clean reduction and all, to one card or to
                        the CPU workers, by the share and the hash of the
                        trial's tag. 'split': each trial sends a card its
                        share of its injected draws, lowest hash of the
                        evaluation, the draw and the night first, and its
                        clean reduction stays on the CPU, as runs started
                        before 2026-11-29 do. A run keeps its placement across
                        resumes (card.json, the checkpoint), and a change
                        starts the automatic share again
  --gpu-queue GPU_QUEUE
                        trials each card's lane keeps queued under --gpu-place
                        side. 'auto' (the default for a new run): start at 2,
                        one on the card and one waiting, and every 25 trials
                        queue one more when the card sat idle with nothing of
                        its own to do 10 % of the time or more, up to 8, and
                        one fewer when it was idle 2 % or less with a trial
                        and a half's jobs to spare. A number stays as set (2
                        before 2026-12-08). A run keeps its setting
                        (card.json)
  --gpu-adapt-every GPU_ADAPT_EVERY
                        trials between two re-balances of --gpu-share auto
                        under --gpu-place whole or split (default 25)
  --gpu-workers GPU_WORKERS
                        worker processes on each card (default 1, 3 before
                        2026-11-29, and a run keeps its number). Without MPS
                        the card runs their kernels in turns, so a second
                        worker only overlaps a job's host steps, which can pay
                        at large bins. At bin 1 one worker was fastest, and
                        each worker holds 1/N of the card's memory
  --gpu-device GPU_DEVICE
                        the card the card workers use, as CUDA_VISIBLE_DEVICES
                        takes it: an index in CUDA's order or a UUID (nvidia-
                        smi -L). Several, as 0,1, or 'all' use every card
                        named, each with its own workers and share. Default:
                        what the run has been using (card.json), else
                        CUDA_VISIBLE_DEVICES, which is then recorded, so a
                        resume keeps the card
  --weighting {equal,sqrt_texp}
  --partition-combine {coverage,inverse_variance,scalar}
                        how the partitions' images are combined
                        (RunConfig.partition_combine). 'coverage' (the default
                        for new runs) weights each partition at each pixel by
                        the fraction of its residual frames with data there,
                        so a partition's coverage edge draws no line and
                        frames without NaN combine as before, but where a turn
                        brings in a frame's corner. 'inverse_variance' weights
                        it by its frames there over its noise per frame, which
                        also weights partitions without NaN and can favor an
                        over-subtracted one. 'scalar' takes one weight per
                        partition, as runs made before 2026-11-28 do.
                        --weighting multiplies in. A resumed run keeps its
                        own, and rereduce, elect and rescore take it for their
                        reductions
  --fast                single-basis KLIP (angsep/anglemax not searched)
  --klip-gram {target,zone}
                        how the per-target KLIP forms each target's reference
                        covariance. 'target' (default) works from its
                        references' pixels and forms all modes. 'zone' reads
                        it off one Gram matrix per zone and projects the
                        target without forming the modes, the same KLIP to
                        float64 rounding but not to the bit, and about twice
                        as fast per target at small bins. A run keeps the mode
                        it was started or last resumed with (its
                        klip_gram.json) unless this is given
  --no-library
  --no-clean-subtract
  --ladder-pair         two-source annulus: use the pre-2026-09-05 two-rung
                        radial ladder instead of both sources at the annulus'
                        area-weighted mid radius (only to reproduce older IDL
                        runs)
  --n-min-ref N_MIN_REF
  --ref-frac REF_FRAC
  --bin-min N           generic / ales: floor of the temporal bin, as a
                        projection (MinBinGuard): a draw below it is evaluated
                        at N frames per bin. Cost, not correctness: on a long
                        sequence bin 1 costs tens of times more than bin 5
                        (default 1 = no floor)
  --bin-max N           generic / ales: top of the searched temporal-bin
                        range, frames per bin (default: ales 30, generic
                        nframes / 8). A winner sitting on it
                        (distance_to_bounds bin = 0) wants it higher
  --known RHO PA
  --psflib DIR          near: the PSF library's directory (default
                        ROOT/psflib), e.g. psflib_v2. Recorded in
                        run_setup.json and kept on resume, extend and rereduce
                        when not typed
  --north {files,constant}
                        near: each frame's true north at derotation and in the
                        injection azimuth. files (a new run's default): each
                        night's AB_truenorth_clean.txt, one number per frame,
                        where there is one, else 36.5 deg. constant: 36.5 deg
                        for every frame. Recorded in run_setup.json with each
                        file's SHA-1. resume, extend and rereduce keep the
                        run's own and refuse a recorded file that is gone or
                        has changed. A run made before 2026-11-01 used 36.5
  --cube-name NAME      near: the cube read in each night's directory (default
                        AB_cube_skysub_cen_clean.fits, or AB_cube_crop150.fits
                        where only that is there), e.g. a reduction's
                        AB_cube_skysub_cen_clean_abline.fits. Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --drop-frames NIGHT:INDEX[,INDEX...]
                        near: frames left out of a night at load, before the
                        frame tags, the frame cut, binning and the injections
                        see them: the night (n4 or 4), a colon and the frames'
                        indices in the night's cube, counted from 0, e.g.
                        n4:551. It may repeat, and 'none' drops nothing (on
                        rereduce, in place of the run's list). Recorded in the
                        run's checkpoint, and kept on resume and extend when
                        not typed
  --subtract-sources FILE
                        point sources taken out of every frame once, at load:
                        one per line, rho (arcsec), PA (deg) and contrast,
                        each injected with the negative of its contrast by the
                        injection code, so placement, true north, center, flux
                        unit and throughput are a draw's. Every reduction sees
                        the edited frames, the KLIP-FM model cube does not.
                        Recorded in the run's checkpoint, and kept on resume
                        and extend when not typed
  --subtract-line FILE  a line through the star taken out of every frame once,
                        at load, from a node file: 'pa', 'step' (px) and
                        optional 'rho_max' lines, then |s| (arcsec) with the
                        ridge's peak contrast on each half-line. The chain is
                        a source every step px from the first node to rho_max
                        (default the crop edge), each at a(s) step / L, with L
                        the injection PSF's line integral; as --subtract-
                        sources otherwise (klip-tpe fit-chain --line-nodes
                        writes such a file)
  --inject-sources FILE
                        point sources added to every frame once, at load,
                        after any subtraction: one per line, rho (arcsec), PA
                        (deg) and contrast, by the code a draw's injection
                        uses, e.g. planets put on a line to see what its
                        subtraction does to them. Every reduction sees them,
                        the KLIP-FM model cube does not. Recorded in the run's
                        checkpoint, and kept on resume and extend when not
                        typed
  --metric {mawet,fmmf}
                        detection metric: 'mawet' (default) filters with the
                        injection PSF; 'fmmf' forward-models that PSF through
                        each configuration's own subtraction and filters with
                        the result (klip_tpe.fmmf)
  --declip-isolated     the despike before the matched filter spares a pixel
                        whose neighbors stand out with it, such as an
                        undersampled core, and still replaces a hot pixel (the
                        default for a new run). A command on a run takes the
                        run's own rule, and resume, extend and reproduce
                        refuse another
  --no-declip-isolated  despike as the IDL predecessor does, as runs made
                        before 2026-11-29 did (the default of compare, replay
                        and --from-idl-setup)
  --idl-run IDL_RUN     IDL run directory (optimize_tpe_results.txt +
                        run_setup.txt)
  --out OUT             output directory (incremental: re-run to pick up new
                        IDL evals)
  --annulus ANNULUS
  --ann-edges ANN_EDGES [ANN_EDGES ...]
  --contrast CONTRAST
  --contrast-from-idl
  --max-new MAX_NEW     replay at most N new IDL evaluations this call
  --stride STRIDE       replay every N-th IDL iteration only
  --stride-offset STRIDE_OFFSET
  --repeat REPEAT       Python re-scores per configuration (fresh azimuths)
  --seed SEED
  --k-max K_MAX
  --global-block
  --no-framesel
  --no-selection
  --opt-width
  --width-range WIDTH_RANGE WIDTH_RANGE
  --k-mode K_MODE

generic cubes (--instrument generic / klip-tpe generic):
  --cube CUBE [CUBE ...]
                        registered cube(s), (n, ny, nx) FITS; one per
                        partition
  --angles ANGLES [ANGLES ...]
                        derotation angles FITS (one per cube; CCW to North-up)
  --psf PSF [PSF ...]   generic: off-axis PSF template FITS (one, or one per
                        cube); nomic: airy (default) | frame | gaussian
  --ref-cube REF_CUBE [REF_CUBE ...]
                        PSF-reference cube(s) for RDI/ARDI (one per cube)
  --names NAMES [NAMES ...]
                        partition names (default: cube file stems)
  --star-flux STAR_FLUX [STAR_FLUX ...]
                        star flux per cube, in the science frames' own units
                        and in the template's normalization aperture; omit it
                        and the contrast axis is in template units
  --pxscale PXSCALE     arcsec / px. generic: the cubes' scale. near: the
                        plate scale the pixel constants follow (lambda/D, the
                        FWHM). A new run takes 0.0445, the scale of the 2026
                        astrometry. A run keeps the scale it was made with
                        (run_setup.json), and one made before 2026-11-01,
                        which did not record it, 0.0456
  --lam LAM             wavelength (m)
  --diam DIAM           aperture diameter (m) for lambda/D
  --angle-sign ANGLE_SIGN
                        -1 flips the derotation-angle sign
  --crop-half CROP_HALF
                        crop to 2h+1 px around --center (generic default: full
                        frame; nomic default: 75)
  --center CENTER CENTER
                        star pixel (x y); default: array center
  --wv-index WV_INDEX   channel of a 4-d IFS cube
  --no-tags             no data-derived frame-quality tags (no frame
                        selection)
  --forbidden-pa PA HALFWIDTH
                        near / generic / ales: no injection within HALFWIDTH
                        deg of position angle PA (a known companion's azimuth,
                        a disk, a line through the star); may repeat
  --mask-line PA HALFWIDTH
                        near / generic / ales: leave the pixels within
                        HALFWIDTH px of the line through the star at position
                        angle PA (both sides) out of the noise apertures; may
                        repeat. Pair it with --forbidden-pa on the same PA and
                        PA+180, so injections stay off it too

LBTI/ALES (--instrument ales):
  --ales-dataset NAME   a public ALES data set in the release layout,
                        downloaded once into $KLIP_TPE_DATA
                        (klip_tpe.datasets: lbti_ales_mwc758), one partition
                        per night and wavelength group, in place of --root
  --ales-nights NIGHT [NIGHT ...]
                        with --ales-dataset: the nights to load, as dates
                        (20191114) or labels (n1), all by default
  --ales-target NAME    prefix of the product files under --root
                        (NAME_cube_cen_clean.fits ...; default TARGET)
  --ales-ref NAME       reference star whose products sit beside the target's
                        (e.g. REF): its group means become each group's RDI
                        library (default: none, RDI off)
  --ales-reflib         search the reference star as a library: nkeep_psfref,
                        the reference means most correlated with each target
                        frame, searched from 0 (plain ADI, to the bit) to the
                        whole pool, on top of the ADI references (needs
                        --ales-ref)
  --ales-ref-bin N      the reference star's frames in consecutive means of N
                        before anything else (default 5; 1 = every frame)
  --ales-reflib-science {all,searched}
                        the science pool of the searched library: every frame
                        the ADI rule admits (default) or a searched count too,
                        nkeep_altroll, whose 0 is pure RDI
  --ales-sdi            ADI, SDI and RDI in one KLIP step: the other groups'
                        frames, rescaled to each group's wavelength, join its
                        library as a pool; nkeep_sdi (the rows most correlated
                        with each target frame among those the displacement
                        rule admits) is searched from 0 (no SDI) to --ales-
                        sdi-cap. A reference star given (--ales-ref) is the
                        library's third pool, searched. nkeep_sdi =
                        nkeep_psfref = 0 is plain ADI, to the bit
  --ales-sdi-cap N      most-correlated SDI rows a target frame may take, the
                        top of nkeep_sdi (default 100; the per-target cost
                        grows with the square of the basis)
  --ales-sdi-lenders {all,selected}
                        which groups lend SDI rows: every group, excluded ones
                        too (default), or only the groups the configuration
                        includes
  --ales-groups N       wavelength groups over the usable channels, equally
                        spaced in ln(lambda) (default 20; 15 = one R = 40
                        resolution element each)
  --ales-channels C0 C1
                        first and last usable channel, inclusive (default 6
                        88)
  --ales-only gNN [gNN ...]
                        load these groups only (checks and short runs)
  --ales-max-excluded N
                        the group flags may switch off at most N groups; a
                        proposal past that has groups switched back on,
                        nearest --ales-prefer-um first (default 10; -1 = no
                        bound)
  --ales-prefer-um UM   wavelength the group bound restores groups towards
                        (default 3.7)
  --ales-representative gNN
                        the group whose FWHM and matched filter stand for the
                        combined image (default: the group at the mean
                        wavelength)
  --ales-angle-offset DEG
                        added to LBT_PARA once: the derotation is CCW by
                        LBT_PARA + this (default 180)
  --ales-tag-r-in PX    inner radius of the frame-quality tags' annulus
                        (default 2 spaxels: the star's core and halo; 6, the
                        generic default, is background-dominated here)
  --ales-cache DIR      directory for the group cubes as .npy, written once
                        and read back after (a group mean reads the whole
                        cube, which may sit on a slow volume)
  --ales-selection {binary,two_slot}
                        group flags: one 0/1 dimension per group (default) or
                        --max-drop drop slots

pyNOMIC (--instrument nomic):
  --obj OBJ [OBJ ...]   pyNOMIC object name(s) (the <obj>_NOMIC_*.npz prefix)
  --frames FRAMES       frame directory under the working dir (masked |
                        aligned)
  --binned              use pyNOMIC's <obj>_NOMIC_binned_evaluated.npz frames
  --pre-bin PRE_BIN     mean-bin every N frames at load time (memory)
  --parang-sign PARANG_SIGN
                        -1 flips the parallactic-angle sign
  --truenorth TRUENORTH
  --fwhm-px FWHM_PX     override the FWHM (default: Airy fit / 1.028 l/D)
  --name NAME           partition-name prefix (default: --obj)
  --r-ee R_EE           core radius (px) for the frame PSF normalization (1.5
                        l/D)
  --groups GROUPS [GROUPS ...]
                        image groups as partitions: 'auto' (pyNOMIC's star-
                        position split), JD split times, or @file with one
                        integer label per frame; default: no grouping
                        (partitions = chop states)
  --group-min-frames GROUP_MIN_FRAMES
                        groups with fewer frames are left out
  --group-smooth GROUP_SMOOTH
                        smoothing kernel (frames) of the auto split
```

## `klip-tpe testbed`

```
usage: klip-tpe testbed [-h] [--nblock NBLOCK] [--bdim BDIM] [--n-iter N_ITER]
                        [--n-init N_INIT] [--nseed NSEED] [--noise NOISE]
                        [--ridge RIDGE] [--pbest PBEST] [--transposed]
                        [--out OUT]

options:
  -h, --help       show this help message and exit
  --nblock NBLOCK
  --bdim BDIM
  --n-iter N_ITER
  --n-init N_INIT
  --nseed NSEED
  --noise NOISE
  --ridge RIDGE
  --pbest PBEST
  --transposed
  --out OUT
```
