# Running the NEAR production optimization

This is the IDL `optimize_near_2_tpe` production protocol (the NEAR/VISIR campaign: 6
nights, 3 annuli, 500 warm-up + 10 000 / 2500 / 2500 evaluations) driven from a terminal or
a Jupyter notebook.  Products land in `$ROOT/comb/opt/run_YYYYMMDD_HHMMSS/` — the same
layout as the IDL runs.  The NEAR data themselves are not public; the same commands apply
to any other data through `--instrument nomic | generic` (see `docs/PYNOMIC.md` and the
tutorials).

## Install (once)

```
cd klip-tpe
python3 -m pip install -e ".[plots]"
python3 -m pip install jupyter
klip-tpe --help
```

(`[plots]` pulls in numpy, scipy, astropy, threadpoolctl, matplotlib, pillow, imageio; jupyter is
only needed for the notebook.  zsh treats a trailing `# comment` as arguments, so keep the
lines bare.)  Python ≥ 3.9.  `ffmpeg` (e.g. `brew install ffmpeg`) is optional and only adds the `.mp4`
next to the `.gif` progress movie.  `python3 -m pip install -e ".[plots,fast]"` adds OpenCV, which
rotates the frames faster (see [Frame rotation](#frame-rotation-scipy-or-opencv)).

## Terminal

```
ROOT=/path/to/NEAR_py scripts/run_near2_production.sh
```

Variants: `WORKERS=8 scripts/run_near2_production.sh` pins the thread budget (`WORKERS=-2` leaves
two cores free); `SHOW=1 scripts/run_near2_production.sh` also opens the live panel window;
`ALIENS=1 scripts/run_near2_production.sh` adds IDL's launch movie to the calibration phase (`--aliens`); `scripts/run_near2_production.sh resume` continues the newest run under `$ROOT/comb/opt` after an interruption (`resume <run dir>` or `resume run_YYYYMMDD_HHMMSS` picks a specific one).

The script is the following command (edit freely):

```
klip-tpe near --root $ROOT --nights 1 2 3 4 5 6 \
    --ann-edges 0 20 40 60 --n-iter 10000 2500 2500 --n-init 500 500 500 \
    --use-contrast 6e-5 0 0 --cmax-cal 6e-5 --blocks univariate --n-top 3 --n-valid 8 --k-max 100 \
    --verify --param-verify --candidates --stitch-every 10 --pdf-every 10 --workers auto
```

`--run-dir` defaults to `<root>/comb/opt/run_YYYYMMDD_HHMMSS`; `--seed N` fixes the random
stream (IDL used 1789071027 — the streams are not interchangeable, only the protocol is).
Everything the IDL run writes has a counterpart (`docs/DISPLAY.md`).

Before its first evaluation a new run moves each searched reduction dimension alone and
reduces annulus 1's clean image, about one reduction per dimension
(`klip_tpe.liveness.check_live_dimensions`).  A frame-selection threshold is moved to the cut
points of the frames' own tags, because it acts only between the smallest and largest tag.
A dimension that changes nothing is reported as a warning, naming it.  This is the class of
problem `docs/IDL_FINDINGS.md` §1 describes, which the search itself cannot see.
`--strict-liveness` stops the run there instead.  A dimension the guards never let move
alone is logged and the run goes on.  `--no-liveness-check` skips the check, and a resume
is not re-checked.

A new run also records each proposal at one point of the configurations that reduce identically
(`RunConfig.fold_equivalent`, `Runner._fold`), so the search no longer spends evaluations telling
them apart.  FLIP's rerun of tutorial 03's searches (a user's note of 2026-11-28) found the PSF-filter
search's 16 winners to be 9 distinct images, for two reasons.

* The high-pass box is raised by one when even, and a width of 1 or less filters nothing
  (`klip.highpass`), so widths 0 and 1 go to 0 and each even width to the odd one above it
  (`feasibility.fold_highpass`).
* KLIP clips `k_klip` to a target's references, so a `k_klip` past the most references any target can
  have goes to that number, on a grid to the first grid value at or above it
  (`feasibility.fold_k_klip`, the reducers' `reference_pool`).  pyKLIP counts the frames at another
  angle than the target's in ADI, two in tutorial 03, the reference star's frames in RDI, and both in
  ADI+RDI.  This package's engine counts every bin, the reference cube's frames under RDI and both under
  ARDI, an upper bound.  A searched library keeps its own guard.

The reductions don't change, only the points the TPE learns from.  A run saved before, a run with
`--from-idl-setup` and the paper's stages (`paper_runs/run_demos.py`, `FOLD_EQUIVALENT`) search every
value as before.

## Jupyter

`notebooks/near2_production_run.ipynb`: the same protocol built from the Python API
(`near.make_reducer / make_space / make_guard / default_config`, `RunConfig`, `Runner`,
`LiveDisplay`), started in a background thread so the notebook stays live, with a `watch()`
cell that shows the newest step panel and the log tail, and a resume cell.

## Cores

`--workers auto` (the default, `max_workers="auto"` in the API) gives the run one thread per
physical core the process can use.  On patrick (96 cores, 192 logical CPUs) a farm benchmark of
NEAR2's nights reduced them 1.25x faster with 48 jobs of 2 threads at a budget of 96 than with
48 jobs of 4 at 192, so the second hardware thread of a core (SMT) adds nothing on this code.  `--workers all`
uses every logical CPU, as `auto` did before 2026-10-27.  `--workers 8` pins the budget and
`--workers -2` leaves two cores free.  With a card on the side (`--gpu-place side`, the default with a
card, below) `auto` leaves `--threads-per-job` threads for each card's lane.  The budget is spent like
IDL's bridges.  After the nights are loaded the reducer forks
`workers / threads-per-job` worker processes, and never fewer than `min(workers, 2 × nights)`.
They share the loaded cubes copy-on-write, and only requests and the small result images
cross between processes.  A partition job runs its injection, its per-target KLIP work, its
high-pass, binning, derotation and combination on its own threads, and injects only the frames
its frame selection keeps.  Everything before KLIP goes one bin group at a time: a group's kept
frames are copied out of the night, given their sources, high-passed and averaged while they
are in the processor's cache, so a job reads its kept frames from memory once and writes only
the binned cube.  `--threads-per-job` (2 by default, 4 before
2026-10-27) sets the average.  A job expected to take long, a big night at a small bin, gets
more threads, up to four times as many, and a light one gets one.  The long jobs run longest,
so the jobs running at a moment hold more threads than the budget, a load average of 133 on
patrick's budget of 96.  Its 192 logical CPUs absorb that, and it is the fastest layout
measured there.  Holding the jobs to the budget (`PartitionedReducer.cap_threads`) ran 1.65x slower,
since the heavy nights then ran on one thread each.  On a machine other users share, the extra
load slows their jobs, and `--job-thread-scale 2` or `1` holds it nearer the budget, a job getting
at most twice or once the average where it got up to four times (a user's note of 2026-12-16).
A free worker takes the waiting job
expected to take longest.  The images do not depend on the thread count or the order.  BLAS
is pinned to one thread per worker thread.  `--pool threads` keeps everything in one process.
It is slower, since Python's GIL limits the thread version to roughly one to two cores' worth
of work.

The runner keeps as many reductions in flight as the pool can serve, and takes their results
in order:

* A trial reduces its clean image and all `--n-remeasure` injected images in one round.  Each
  draw is scored as soon as its image and the clean image are back.
* Validation reduces a candidate's clean image and its trials several at a time, enough to
  fill the pool, and reports the trials in order.  The candidates' clean images come first, a
  batch at a time, so a copy of an earlier candidate is skipped before its trials go out.  The
  final round's trials (`--n-final`) and the elected winner's fresh draws go out together after
  the first round.  A run with the final-image grid on (below) leaves the final round to that
  stage.
* Every noise ring of the search, calibration and validation skips the apertures within 1.5
  FWHM of an injected source or known companion (`--sidelobes off`, the default again since
  2026-11-01), as every run before 2026-10-31 and the IDL did.  `--sidelobes farthest` or
  `clean` also leaves out the ADI sidelobes, the arc the field rotation sweeps beside each
  source and companion, +/- the data's PA coverage and never under 2 FWHM of arc.  Where fewer
  than 4 apertures are left beside them, the 4 or more farthest from the source stand in
  (`farthest`) or the clean reduction's ring through the source (`clean`).  The source count
  then goes down until every source keeps 4 apertures outside all the arcs and none sits in
  another's arc.  On NEAR, with 154 deg of rotation, that left 1 to 3 apertures inside 0.93"
  and one source a draw, and on MWC 758 it tripled a draw's scatter, so the rule is an option
  and not the default.  A run resumes with the rings it was saved with.
* The verify and the candidate search follow the same switch.  Under the rule they take the
  same arcs: Path A and the subsets, the STIM annulus and the solved contrasts of
  `verify_report.txt`, `stitched_verify_report.txt` and `tile_verify_report.txt` (with
  `rereduce --verify-sources` too),
  and each candidate's S/N.  Their sources are given, not counted, so where the arcs leave
  fewer than 4 samples the source's own arc narrows to let in the farthest, then the other
  sources' arcs are let in, then the known companions'.  The report says which ring took
  which.  The S/N maps (`klip_stitched_snr.fits` and the blind candidate search) leave out the
  known companions' arcs alone.
* With the rule or without it, the S/N maps leave each known companion out of its radius'
  noise, 1.5 FWHM around it, as they leave the injected sources out of the injected maps.
  Before 2026-11-23 only the rule's arcs kept them out, so with the rule off, the default, a
  bright companion counted in its own noise and could read half its S/N in
  `klip_stitched_snr.fits` (a user's note of 2026-11-22).
* The verify, the candidate search and param_verify measure each source with the search's own
  S/N (`metrics.mawet_peak_snr`) and the rules of the run's metric, since 2026-11-01 (Kevin
  Wagner).  The rules are its matched filter, despike, peak search, keep-outs, radial band (the
  noise where the ring keeps fewer than 6 apertures, and a floor under the ring's scatter),
  small-sample correction and pixel mask.  Before, they measured as the IDL verify does
  (`near2v_snrfap`), with a Gaussian kernel, no despike or band and the keep-out around the
  located peak.  The bootstrap reads the peak of the same matched filter.  A run keeps the
  verify it was made with (`RunConfig.verify_snr`).  A run saved before 2026-11-01 resumes,
  re-reduces and verifies as before (`idl`), and so does a `--from-idl-setup` run.
  `--verify-snr search` or `idl` picks one for a new run, and for `klip-tpe rereduce`.
* A source whose position is given is read at that position (`--verify-position given`, the
  default since 2026-11-25, from the audit of that date).  That holds for a known companion, a
  `--known` position and an injection, in the verify's Path A, subsets, solved contrasts and
  bootstrap, the stitched and tile verifies, the final grid's readings and the contrast grid's
  `--cg-snr matched`.  The small-sample FAP is the probability for a fixed pixel, so it holds
  there.  `verify_report.txt` also gives the peak within FWHM/2 (`snr_peak`), for display.
  Before, every source was read at the matched filter's peak within 1.5 px, and the t-test took
  that maximum for a fixed pixel's value.  On noise correlated at the PSF the FAP was then reached
  1.6 to 4.6 times as often as it said, at FWHMs of 6.4 to 2.3 px and nominal FAPs of 0.1 to 1e-4,
  and the S/N of an empty position rose by 0.3 to 0.75 on average.
* A candidate the blind search found is read at the matched filter's peak within FWHM/2, and its
  FAP over the field comes from random-field theory (`verify.field_fap`, Worsley et al. 1996,
  Human Brain Mapping 4, 58).  The expected Euler characteristic of the S/N map above the
  candidate's level gives it, from the searched annulus' area and perimeter in units of the map's
  smoothness.  The smoothness is measured on the map from its lag-1 autocorrelation
  (`verify.field_smoothness`, Forman et al. 1995), about 1.4 FWHM for the matched filter of noise
  correlated at the PSF.  The candidate's local FAP enters as the Gaussian level of the same tail.
  Before, the correction was `1 - (1 - p)^N_resel`, with `N_resel` the resolution elements
  `pi (r_out^2 - r_in^2) / FWHM^2`, which counts independent patches of noise but not that each
  patch's highest pixel reads above its center.  On source-free fields at a FWHM of 4 px that
  field FAP was reached 2.7, 3.0 and 3.4 times as often as it said at 0.1, 0.05 and 0.01 (18,000
  fields).  The random-field FAP is reached 0.83, 0.85 and 0.67 times as often (12,000 fields), so
  it errs on the safe side.  From 0.5 to 0.01 it is reached 0.68 to 0.82 times as often at a FWHM
  of 2.3 px and 0.89 to 1.05 times at 6.4 px (8,000 fields each), as the theory does on a field
  sampled in pixels.  `candidates.txt` says which correction its FAP column carries, with
  the field's area, perimeter and smoothness.
* A run saved before 2026-11-25 resumes, re-reduces and verifies with the 1.5 px search and the
  count of resolution elements (`peak`), and so do `--verify-snr idl` and `--from-idl-setup` runs.
  `--verify-position given` or `peak` picks one for a new run, and for `rereduce`, `rescore` and
  `elect` on a finished run.
* Every ring and map leaves the run's pixel mask out (the disk, `docs/ALES.md` section 9): the
  search's and the contrast grid's, the verify's Path A, subsets, STIM annulus and solved
  contrasts, the candidate search, param_verify, the S/N maps, the noise and contrast curves
  and the stitch weights.  The run writes the mask as `pixel_mask.fits` beside
  `run_setup.json`.  Where the mask leaves a radius' 1 px band fewer than 20 pixels, the S/N
  map widens the band a pixel each side at a time until it holds 20, up to 3 FWHM each side,
  so the map has values over the mask.  The stitched S/N maps name those radii in their
  headers (`SNRWIDEN`, `SNRWIDR`, `SNRWIDHW`), and the log names them for the final stitch.
* The contrast grid measures as the IDL contrast generators do (`contrastcurve_*.pro`, the
  defaults `--cg-snr aperture` and `--cg-sidelobe off` since 2026-11-01).  A FWHM/2 aperture at
  the injected position is set against a ring of round(2 pi r / FWHM) - 1 positions, which
  skips the source and the position each side of it, and the known companions' 1.5 FWHM
  keep-outs.  `--cg-snr matched` takes the run's matched-filter S/N instead, and
  `--cg-sidelobe rotation` or `fixed` leaves out each position's sidelobe arcs too.  Under
  `--sidelobes farthest` or `clean` the grid takes that rule, with its fallback.
* Each aperture sums each pixel by its exact area inside it, as the generators' `aper, /exact`
  does (`--cg-aperture exact`, the default since 2026-11-25, from the audit of that date).
  Before, it summed the whole pixels whose centers lay inside, 3 to 6 of them at a 2.3 px FWHM
  and 10 to 14 at 4 px by sub-pixel position.  On zero-mean noise the median S/N came out the
  same (whole over exact 1.00 to 1.02), with 5 to 7 % more scatter per position at 2.3 to 4 px,
  and a constant level of 3 times the pixel rms lowered the S/N 7 % at 2.3 px.  The exact sum
  leaves the S/N unchanged by a constant level.  A run saved before 2026-11-25 keeps whole
  pixels (`ContrastGridConfig.aperture = "whole"`), and `--cg-aperture whole` picks them for a
  new run.  One difference stays, at the edges of the data.  The IDL drops a ring aperture that
  touches a NaN, and this one sums the finite pixels, while the grid's positions keep 1 FWHM
  inside each zone.
* The curve at a separation is the median contrast over its positions, and a blocked position
  counts in it (since 2026-11-25, from the audit of that date).  A position is blocked when it
  never reaches the target S/N, at the contrast cap or within the reductions allowed, so its
  contrast lies above every contrast tried.  It counts as a value above all the settled ones in
  the median and the 16th and 84th percentiles.  A statistic that falls among the blocked
  positions has no value, the median when half or more of a separation's positions are blocked
  and the 84th percentile from about one in six.  Before, the blocked positions were left out, so
  a separation with blocked positions read deeper than its positions reach.  On the paper's beta
  Pic run, at 0.299" in its Fig. 8, the 6 settled positions gave 1.03e-3, and the 10 tested
  positions give 1.38e-3 and no 84th percentile.  The settled positions alone stay in
  `curve_settled`, `p16_settled` and `p84_settled` of `contrast_grid.json` and the final grid's
  `curve.json`, and in the `median_settled` column of `contrast_grid.txt` and
  `final_grid/curve.txt`, as the IDL predecessor's contrast generators give them.  Failed
  positions, whose S/N could not be measured, stay out of both.
* `scripts/plot_noise_rings.py` draws the noise apertures of every phase as the code measures
  them, on a synthetic run with a chosen geometry (see the script's help).
* The contrast grid reduces its test positions several at a time, one injected source in
  each, a wave per iteration.  On HD 95086 (tutorial 02's annulus) its 79 test positions take
  about 150 reductions.
* param_verify, the calibration remeasurements and the k-scan pair work the same way.

Every draw's positions are drawn first, in the order a one-at-a-time loop draws them.  The
schedule changes when a reduction finishes, not what it returns, so a run writes the records a
one-at-a-time loop writes, and a resumed run continues exactly where it stopped.

A trial of N nights at `--n-remeasure 5` is 6N partition jobs.  On patrick `--workers auto` is
96, and the default 2 threads per job make 48 processes.  The startup log prints the plan:

```
parallel: 96 workers on 96 cores (192 logical CPUs): 48 worker processes x 2 thread(s) per job (1 to 8 by the job's expected cost, longest first), 6 partitions per reduction, so 8 reduction(s) at full width at once; pool = processes
```

`--batch B` keeps B trials in flight.  As soon as the oldest trial is in, the next proposal is
asked from the history so far and its reductions go out, before the finished trial's files,
display and checkpoint are written.  The trials still in flight count toward the warm-up and the
grid.  TPE proposes from a history a few trials old, so a batched search follows a different
trajectory from `--batch 1`, and with a fixed B the same seed gives the same trajectory on any
machine.  The checkpoint records the trials in flight, and a resume reduces them again before it
asks for anything new.  `--batch-mode sync` proposes each batch from one posterior and waits for
all of it before the next.  It checkpoints once a batch is in, so a run stopped part way through
a batch repeats that batch.  A run started before `--batch-mode` existed resumes with `sync`, and
the k-scan modes always use it.  `run_setup.txt` records both settings.

`--batch auto`, the default for a new run since 2026-11-29 (it was 1), starts at 16 trials in
flight and adjusts the number every 25 trials between 8 and 64 (`RunConfig.batch_auto`,
`batch_min`, `batch_max`, `batch_adapt_every`).  Over each stretch it measures how long the main
thread waited for the oldest trial, how long the CPU workers sat idle with no job waiting, and how
busy each card was (`runner.batch_step`).  When the main thread waited at least 20 % of the time
and the workers had room (idle with nothing queued at least 20 % of the time, or a card busy under
60 %), trials came back slowly while workers sat idle, and the number goes up by a quarter.  When
the main thread waited under 5 % of the time, the search went at its pace, and the number goes down
by an eighth, which keeps the pace with fresher proposals.  It goes down too when the main thread
waited while the workers were full, since more trials would only queue.  It does not go up when one
side was full and the other mostly idle: a card busy at least 90 % beside CPU workers idle with
nothing queued at least half the time, or CPU workers idle under 5 % of the time beside a card busy
under 30 %.  The card's share then has to move, and more trials would only queue on the full side,
whose oldest trial the search waits for.  On a NOMIC search of Procyon, before this rule and the
share's below, the trials in flight swung between 17 and 64 with the share.  A drop drains one trial
at a time, since a trial that went out is never dropped.  Each change goes to the log, as `[ann 2]
trials in flight 16 -> 20: over the last 25 trials the main thread waited 41 % of the time for the
oldest trial, the CPU workers sat idle with nothing queued 62 %`, and to `batch.jsonl` in the run
directory, and the checkpoint keeps the number.  A model of NOMIC's Procyon_4 search at bin 1 gave
1.4 times the pace at 24 trials in flight against 16, and 1.8 times at 32, since its 96 CPU workers
sat mostly idle, while at large bins the main thread set the pace.  On a serial reducer (one
worker) `auto` keeps one trial in flight.  Under `auto` the trajectory depends on the machine's
timing, so a seed no longer gives one run, and `klip-tpe reproduce` reproduces such a run from its
records instead (below).  A run started before keeps its number, and `klip-tpe resume --batch N` or
`--batch auto` changes it from there, in the log and in `batch.jsonl`.  `auto` starts from the run's
number, or from 16 for a run of one trial at a time, and puts the run on the pipeline.

With trials in flight, the time between two finished evaluations is the throughput, not the
time any of them takes.  The panel and each `run.log` evaluation line give a trial's own
times: `eval`, from its dispatch until it was processed (scored, files written, checkpoint,
display), and `reduce`, until the last of its reductions was back.  `results.jsonl` keeps
`reduce_s` in each record.  The panel's `1 done every ... (N in flight)` is the throughput,
and both ETAs come from it.

With several trials in flight, the main thread sets the pace once the workers keep up: it
scores every trial, asks for the next proposal and writes the files, the checkpoint and the
display.  Each annulus of such a search ends with two lines beside the cards' lines, here from a
NEAR-shaped synthetic search resumed at 9,800 trials in the sandbox, where the reductions take
no time:

```
  annulus 1: the main process was busy 100 % of the search's 19s since the resume, and a trial waited 0.25 s for it on average once it was reduced and scored
  annulus 1: the main process took 0.094 s a trial, 0.000 s scoring, 0.001 s recording, 0.067 s proposing and 0.025 s on the files, the checkpoint, the display and the log
```

The busy share is the part of the search's time the main thread was not waiting for a trial's
reductions.  Near 100 % it sets the pace, and then more trials in flight only lengthen the
trials' wait.  `annulus_done.json` and `final_results.json` keep the numbers (`main`), and
`bench_summary.txt` has a `# main annulus` line per annulus.  The live panels are drawn by a
process of their own (`docs/DISPLAY.md`), so they no longer take the main thread's time.

A third line splits the last step, and with worker processes another gives the CPU workers' time
(NEAR2 note, 2026-11-17).  Here they are from a small synthetic search in the sandbox, whose
reductions take almost no time, so moving the jobs and results outweighs reducing:

```
  annulus 1: the 2 CPU workers were busy 36 % of the search's 1s, 9 % reducing and 27 % moving jobs and results, idle 63 % with no job waiting and 0 % with jobs waiting, over 194 jobs
  annulus 1: of that, 0.000 s went to the checkpoint (2 writes of 0.00 s each, the last 0.0 MB), 0.000 s to the display, 0.000 s to the running stitch and 0.008 s to the trial's files and log line
```

Since 2026-12-02 the third line gives a new best's images and KLIP-FM preview (`_set_best_images`)
apart from the trial's files, as `... s to the running stitch, 0.012 s to a new best's images and
KLIP-FM preview and 0.008 s to the trial's files and log line`.  On a pipelined search on worker
processes the draws are scored in the reduction threads, beside the main thread, so its own scoring is
near 0 there.  The second line then ends with their share, `..., and its reduction threads 0.054 s
scoring the trial's draws` (`thread_score_s` under `main`), after a user's note of that date.  Since
2026-12-08 the third line ends with the running stitches, as `..., the running stitch made 14 times
and left as it was 986 times, the best unchanged` (`stitch` under `main`).

Since 2026-12-12 a fourth line splits the proposing step: the model's proposals, and the main
thread's own time computing (`time.thread_time`), which falls short of the step's when the
reduction threads scoring the draws hold the interpreter or every core is busy.  `annulus_done.json`
keeps both (`propose_s` under `main`).  From the small synthetic search above:

```
  annulus 1: of its 0.001 s proposing a trial, 0.000 s went to the model's proposals, and the main thread ran 0.001 s of it, waiting the rest for the interpreter its reduction threads held or for a core
```

On NOMIC's Procyon_4 runs the step took 0.21 to 0.30 s a trial in the annuli whose trials took
about a second (a user's note of 2026-12-12), while a TPE proposal from 10,000 trials of a
20-dimension space takes about 0.03 s.  Beside 4 and 16 threads doing small numpy steps, one took
0.16 and 0.46 s with the main thread computing for 0.06 and 0.07 s of it, so the time may go to
waiting for the scoring threads.  The fourth line tells which.  In those runs' three annuli with
the slow step, 14 to 24 threads were scoring at once on average, and 8 or fewer in the others.

A fifth line gives the cores the main process computed on over the search, all its threads
together (`time.process_time`), and the reduction threads' own time computing while they scored
the draws.  `--score-threads N` caps the threads that score at once (`RunConfig.score_threads`, 0
for no cap, the default).  A cap changes no score, only which thread waits, and the fifth line then
gives the draws' wait for a slot, summed over a trial's draws as their scoring is.  `klip-tpe
resume --score-threads` changes the cap, and the checkpoint keeps it.  `annulus_done.json` keeps
the numbers (`process_cores`, `thread_score_cpu_s`, `thread_score_wait_s` and `score_threads` under
`main`).  From a small synthetic search in the sandbox, 8 trials in flight, without a cap and with 2
slots.  Its reductions run on 4 threads of the main process, so its cores count them too:

```
  annulus 1: over the search the main process computed on 1.27 cores on average, and its reduction threads computed 0.034 s of their 0.327 s a trial scoring the draws, with no cap on how many score at once
  annulus 1: over the search the main process computed on 1.28 cores on average, and its reduction threads computed 0.031 s of their 0.092 s a trial scoring the draws, after waiting 0.516 s a trial for one of the 2 scoring slots
```

Threads that compute for a small part of their scoring time wait for the interpreter or a core, as
the main thread does in the fourth line.  The interpreter runs one thread's Python at a time, so a
main process near one core whose threads wait is likely held by it, and a cap then only moves the
wait from the main thread to the scoring threads.  Well below one core, a cap of a few slots should
let the main thread propose sooner.

Three steps of the main thread were cut on 2026-12-08, after a user's note on NOMIC's Procyon 8,
whose 660 px frames held the main process 0.26 to 0.88 s a trial and capped its quick annuli at about
13,000 trials an hour:

* the running stitch (`--stitch-every`, 10 trials) is made only when the running best or the
  finished annuli changed since the last one.  It is two S/N maps of the whole frame and five FITS
  files, and with the best unchanged it came out as before, all but `NEVAL` in its header.
* the display's noise map of the whole frame is made only for a panel that goes to the panel
  process.  At `--display-every 1` every trial is drawn, but a quick search skips most panels, and
  the map was made for each.
* each trial's two image crops (`annulusNN/evals/`, for `klip-tpe render`) are written by a thread of
  their own at gzip level 1, about 3 times faster than astropy's 9 and the files as large within 1 %.
  Past 8 trials waiting the main thread waits for it, and the end of each search and of the run wait
  for what is left.

On a 660 px synthetic search on two cores the three took 0.36, 0.13 and 0.24 s a trial before, and
over 60 trials whose best changed 6 times 0.23, 0.02 and 0.01 s after.  A running stitch that fails
is logged as skipped and made again at its next turn.

Since 2026-12-11 a new best's KLIP-FM preview (`--fm-preview`, on by default, A §9.3) is made by a
thread of its own during a search on parallel workers (`Runner._fm_preview_want`), and the search
goes on meanwhile.  It is one KLIP-FM reduction of the new best with its sources, and it waited
for the CPU workers behind the trials already queued, the search with it.  NOMIC's Procyon 8 run
held its search 5 to 13 min at each new best of annulus 6, its cards dry 20 to 45 % of the time (a
user's note of that date).  One preview is made at a time.  A newer best replaces the one waiting,
and a preview whose best no longer stands is dropped.  The display's KLIP-FM panel says `(being made
for the new best)` meanwhile.  The end of each search waits for the last best's preview, so the
annulus' products and its last panel have it.  Where the trials keep no clean image and nothing
validates, the preview's clean image is the annulus' `best_clean.fits`, as before.  A serial reducer
makes the preview on the main thread, as before.  `klip-tpe resume --no-fm-preview` turns it off
from there, `--fm-preview` turns it on, and the log and the checkpoint keep the change.  Each
annulus' end says what its previews cost, and `annulus_done.json` keeps the numbers (`fm_preview`),
here from a synthetic search of 24 trials whose previews take 2 s longer than a trial:

```
  annulus 1: KLIP-FM previews in the background for 6 new bests, 2 made and 1 shown, each shown 3s after its best on average and 3s at most, and the search's end waited 3s for the last
```

A preview made for a best that a newer one replaced before it was done is not shown, and one
waiting when a newer best came is never made.

The checkpoint holds the annulus' whole history, so its writes grow with it.  A routine one is
written at most every 10 s (`Runner.CHECKPOINT_EVERY_S`), and less often once a write takes more
than 2 % of that time (`CHECKPOINT_SHARE`), up to 120 s apart (`CHECKPOINT_MAX_S`).  Ctrl-C and an
error still write the one held, so only a hard kill replays the trials since the last write.

A worker takes the next waiting job as soon as its result is taken, so its time from a job's sending
to the taking of its result counts as busy, and the transfers with it.  `moving` is that time less
the reduction the worker timed.  Idle time with no job waiting is the queue running dry: the main
thread has not yet sent the next trial's jobs, usually because it is waiting for the oldest trial in
flight, whose last job runs on.  More trials in flight feed the queue.  `annulus_done.json` keeps
the numbers (`cpu`, and `rest_s` and `checkpoint` under `main`).

A TPE proposal sums its densities over a grid the samples are gathered on (`--tpe-density binned`,
the default), at the same cost whatever the history.  Summed over every sample
(`--tpe-density exact`, as runs saved before 2026-11-17 resume) it took 0.075 s at 10,000 trials
of NEAR's 56 dimensions in the sandbox, growing with the history, against 0.017 s.  The two give
the same proposal unless two candidates' scores differ by less than the grid's error, 1e-5 of a
density typically.

`KLIP_TPE_PROFILE_MAIN=300 klip-tpe resume ...` writes `main_thread_profile.txt` into the run
directory every 300 s.  It lists the share of the time each function held the main thread over
the last 300 s and since the start, and the share it spent waiting.  It needs no other package.

Six NEAR nights are ~2000 frames × 150² each, and the workers share them.  Each running job
holds its own binned cube and KL bases.  No worker holds injected frames.  A set of sources
reduced a second time on a night (param-verify's fixed set, a fixed-source search) keeps its
stamps there, about 70 MB a night for three sources on NEAR, one set at a time, so a later
selection places only the frames it adds.  On Linux the log reports, after the
search and after validation, the workers' peak resident memory and what they hold together,
which is what a given pool size needs on that machine.

### Each annulus on frames cropped to its zone (`--frame-crop`)

A reduction used to make its frames at the input's size, and only KLIP kept to the zone, so every
annulus paid for the largest frames any annulus of the run needed.  A run out to Procyon B, at 4.92"
or 275 px at NOMIC's 0.0179" a pixel, needs 660 px frames, and its innermost annulus, out to 0.70"
(39 px), spent its time and memory on them.  Since 2026-12-01 each reduction crops its frames to
what its zone needs and puts its images back in the full frame (`RunConfig.frame_crop`, a user's
note of 2026-11-30).  The crop is centered on the star by whole pixels and reaches the zone's outer
radius plus the high-pass box's half-width and 3 px for the rotation's stencil
(`frame_crop_window`).  It keeps the parity of the frame's size, so the star stays at `(n - 1) / 2`
and the zones' center at `n / 2`.  The sources are injected as in the full frames, each stamp cut
where it leaves the crop, and the images go back NaN outside the crop, as outside the zone.  One
input set at the largest size serves every annulus.

On a synthetic 660 px sequence of 120 frames with a NaN edge, at bin 2 and high-pass 25, one
reduction on 2 threads took:

| Annulus | Crop | scipy, full | scipy, cropped | OpenCV, full | OpenCV, cropped | Peak memory |
|---|---|---|---|---|---|---|
| 0.14-0.70" (8-39 px) | 112 px | 5.7 s | 0.29 s | 2.6 s | 0.25 s | 805 and 23 MB |
| 0.70-1.50" | 202 px | 6.6 s | 0.80 s | 3.0 s | 0.55 s | 805 and 75 MB |
| 1.50-2.50" | 314 px | 6.8 s | 2.1 s | 3.3 s | 1.2 s | 805 and 182 MB |
| 2.5-3.5" | 426 px | 7.3 s | 3.3 s | 3.5 s | 2.1 s | 805 and 335 MB |
| 3.5-4.5" | 536 px | 7.1 s | 4.7 s | 4.1 s | 3.4 s | 805 and 531 MB |
| 4.5-5.5" | 648 px | 9.9 s | 9.6 s | 6.2 s | 6.3 s | 830 and 800 MB |

The peak memory, full and cropped, is what one reduction allocates beyond the loaded cube
(`tracemalloc`).  Weighted by the evaluations planned for Procyon 7 and 8 (10,000, 10,000, 5,000
and three times 2,500), the cropped reductions take 3.4 times less time with scipy and 2.4 times
less with OpenCV.

Inside the zone the images, the KLIP-FM images, the frames with data at each pixel and the noise
per frame are the full frames' to float precision under the scipy rotation, the pixels that differ
at all a float32 unit apart.  The rotation adds its center to each sample position, and the box's
running sums start at another column, which round otherwise.  OpenCV's rotation departs from scipy's
in proportion to the frame's size, by 1.5e-4 of a smooth image's scatter at 660 px and 1.4e-5 at
112 px.  So under OpenCV the cropped and the full reductions of those 660 px frames differ by 2e-4
of the noise at the 99.9th percentile of the zone's pixels, and by up to a tenth of the noise at a
pixel or two on the zone's outer edge, where a frame's data reach the pixel or not.  OpenCV's full
frames differ from scipy's in the same way, and its cropped ones lie as close to scipy's or
closer.  The frames with data at each pixel are 0 outside the crop, where the image is NaN.

The full frames stay for what reads a whole frame: the destriping, a high-pass that spreads NaN
over its frame (`hp_nan_aware` off on frames with NaN), a searched library and its SDI pool, a
backend's own subtraction (pyKLIP, VIP), and the extras of the final products (the classical ADI
and the image without subtraction).  A bin whose frames hold no data in the crop sends the request
again on the full frames, where it may hold some, and the result's notes say so
(`frame_crop_note`).  `cost_estimate` counts the crop's pixels, so the card's share and the pool's
order follow it.  Each evaluation's record in `results.jsonl` keeps the crop of each partition
(`frame_crop`, its height and width) and why one kept the full frames (`frame_crop_note`), since
2026-12-01.

The score, and the S/N maps, match-filter the reduced image, which is NaN outside its zone and put
to 0 there for the filter.  Since 2026-12-01 the filter correlates only the box around the image's
data, widened by the kernel's reach (`metrics.correlate_nonzero`), and leaves the rest 0, the same
sums to the bit.  The whole frame took as long as the cropped reduction: on a 660 px image with data
out to 41 px and a 15 px FWHM, a score took 0.061 s where it took 0.206 s (a user's note of
2026-12-01).

A new run crops, on the CPU and on the card, and every request it makes carries the rule: the
search, the final grid, the verify and `rereduce`.  A run saved before 2026-12-01 has none and keeps
the full frames on resume, in `reproduce` and in the commands that read it.  `--frame-crop off`
reduces a new run on the full frames.  A script sets it on the reducer before the workers start,
`klip_tpe.reducer.set_frame_crop(reducer, True)`, or with `defaults={"frame_crop": True}` in
`generic.make_reducer`.  The library's own default is off.

### The per-target KLIP at small bins (`--klip-gram zone`)

At a small bin the KLIP step is most of a night job.  For every target the per-target path
forms the covariance of its references, `R Rᵀ`, from their pixels, decomposes it, and forms
all M modes, of which it keeps k.  `--klip-gram zone` forms one Gram matrix per zone instead,
before the targets, reads each target's covariance off it, and projects the target on its
first k modes without forming them.  On NEAR night 6 at bin 5, with annulus 5's zones and
k 45, the night's KLIP takes 3.5 s where it took 7.6 s on one thread, and 1 of 1.4 million
residual pixels differs, by one float32 unit.  It is the same KLIP to float64 rounding but
not to the bit, since the Gram's dot products are summed in another order, so `target` is the
default.  `temp_mean` keeps the per-target path in either mode.

A run keeps the mode it was started with.  `klip-tpe resume --klip-gram zone` switches a
stopped run from that point on and writes the switch, with its time, into `klip_gram.json`
in the run directory, so every later resume keeps it.  `--klip-gram target` switches it back.
The log says when a run uses `zone`.

A script sets it on the reducer before the run starts its workers, which keep the reducers they
were made with: `klip_tpe.reducer.set_klip_gram(reducer, "zone")`, or
`defaults={"klip_gram": "zone"}` in `generic.make_reducer`.  It pays wherever the search favors
small bins.  On an LMIRCam sequence of 189 frames a bin-1 configuration took 6 s where it took
28 s, to the same float32 image, and a run resumed with it reproduced its winners exactly
(a user's note of 2026-11-22).

### The eigenvalue cut of the KL modes (`--klip-eig-cut`)

KLIP divides each mode by the square root of its eigenvalue, so a mode whose eigenvalue is only
round-off would be noise blown up, and the decomposition drops it.  Since 2026-11-25 (the audit of
that date) the cut is the round-off floor of the decomposition, `m eps lam_max` for the `m x m`
covariance of the references in float64 (`klip.eig_floor`), the floor `scipy.linalg.pinvh` and
`numpy.linalg.matrix_rank` take as zero.  Every mode above it is kept, whatever the data's units.
In 520 random rank-deficient covariances of 8 to 200 frames and 100 to 60,000 pixels, the null
eigenvalue came out at a median 1 % of the floor and never above 26 % of it.

Before, every mode whose eigenvalue lay below 1e-6 was dropped, the IDL predecessor's absolute cut
(`get_klip_basis_new.pro`).  Frames of small values lost modes they asked for, silently.  The same
cube times 1 to 1e-4 gave one image, at 1e-5 and 1e-6 one mode was left whatever k asked, and at
1e-7 nothing was subtracted, where an injected source read S/N 4.25 against 19.45.  A cube in
units of the star's peak can lie there, while counts and MJy/sr lie decades above.  pyKLIP drops
the eigenvalues at or below 0, and VIP's SVD drops none.

The cut applies on the CPU, in KLIP-FM and on the card alike.  KLIP-FM also takes two eigenvalues
closer than 1e-6 of one of them as one, and the absolute cut floored that at 1e-6, so with the
round-off floor the forward model scales with the frames too.  On the paper's beta Pic run the
three winners' images and annulus 1's forward model come out the same to the bit under either cut,
and equal the run's own `best_clean.fits`.  A run saved before 2026-11-25 resumes with the absolute
cut (`RunConfig.klip_eig_cut = "absolute"`), so do `--from-idl-setup` runs, and `--klip-eig-cut
absolute` picks it for a new run.  The log says when a run keeps it.  Each reduction a run makes
carries its cut in its parameters, so worker processes forked before the run was built take it too.
A script that calls a reducer itself sets it before the workers start,
`klip_tpe.reducer.set_eig_cut(reducer, "absolute")`, or with
`defaults={"klip_eig_cut": "absolute"}` in `generic.make_reducer`.  `klip.klip_basis(..., tol=1e-6)`
and `KLIPParams(eig_tol=1e-6)` take the absolute cut directly.

### A short last bin (`--bin-tail`)

The binning (`klip.bin_groups`) closes a bin at `--bin` frames, or earlier when the next frame would
widen its span of parallactic angle past the limit the annulus' outer radius sets.  The frames left at
the end make a last bin of fewer frames.  Its mean is noisier than the others', and it enters every
target's model as a reference.  On NOMIC's Procyon_4 frames as pyNOMIC preprocesses them, annulus 2's
winner binned 388 frames by 16, 24 bins of 16 and one of 4.  The large-scale structure of its image, the
scatter of a 25 px boxcar average in units of the star's peak, came out 3.68e-6 under the noise-weighted
combination and 6.10e-6 under the mean, against 2.19e-6 and 2.72e-6 without the last 4 frames, and as
low without the first 4, which puts the last 4 in a full bin (a user's note of 2026-12-14).  VIP's
`cube_subsample` drops the frames left over.

Since 2026-12-15 a new run folds a last bin of fewer than half `--bin` frames into the bin before it,
where the two bins' frames span no more than the limit (`RunConfig.bin_tail = "fold"`).  That bin then
holds up to one and a half times `--bin` frames.  Where the two bins' frames span more, they make two
bins of even size, each within the limit, such as 10 and 10 in place of 16 and 4.  A last bin of half
`--bin` frames or more stays a bin of its own, and so does one the limit keeps apart, as across a gap in
the sequence.  The frames stay in the reduction.  On a synthetic sequence of 388 frames binned by 16,
whose large-scale background changes from frame to frame, the image with the 4 frames folded differs from
the image of the first 384 frames alone by 0.77 to 0.91 times as much as the image with them a bin of
their own under the noise-weighted combination, and by 0.74 to 0.84 times as much under the mean, over
three seeds (`tests/test_bin_tail.py`).

The search's guards and its fold of `k_klip` count the bins under the run's rule, the card bins as the
CPU does, and every request carries the rule, so worker processes forked before the run was built take
it too.  A run saved before 2026-12-15 keeps the short bin on resume, in `reproduce` and in the commands
that read it, and so do `--from-idl-setup`, `replay` and `compare`, since the IDL predecessor keeps it.
`--bin-tail keep` keeps it in a new run.  `rereduce`, `elect` and `rescore` take `--bin-tail` for their
own reductions and leave the run as it is, so an older run's winners reduce with the fold beside it:

```
klip-tpe rereduce --run-dir RUN --bin-tail fold
```

A script sets the rule on the reducer before the workers start, `klip_tpe.reducer.set_bin_tail(reducer,
"fold")`, or with `defaults={"bin_tail": "fold"}` in `generic.make_reducer`.  The library's own default
keeps the short bin, so a reducer used alone bins as before.

### The KLIP's mean subtraction (`--mean-sub`)

KLIP forms its modes from the reference frames as they are, unless it subtracts a mean first: each
frame's mean over the zone (`spatial`, `spat_mean`), the references' mean frame (`temporal`,
`temp_mean`), or both, each frame's own and then the mean frame of those.  The target is centered as
its references are, on the same pixels.  Every run before 2026-12-17 subtracted none, as the IDL
predecessor and VIP's default do, and a new run still does unless asked.

Without the temporal mean, the references reproduce a static pattern only as well as their noise
allows, and about `noise² / (N S²)` of a pattern of rms `S` stays in every residual frame, for `N`
references.  Its azimuthal part survives the derotation and adds up to rings.  On NOMIC's Procyon_4
frames as pyNOMIC preprocesses them, the temporal mean took the rms of annuli 3 and 4's rings down 7 to
13 times, and doubled the S/N of another run's winners in annulus 3 (a user's note of 2026-12-16).  On
the other frames and annuli, with winners tuned without it, the settings moved the median S/N of the
injected sources by −17 % to +11 %, a median ratio of 0.99 to 1.00 over 16 annuli for each setting, and
the spatial mean alone never helped.  A search lets each annulus choose, with its own k, bin and
filter:

```
klip-tpe near ... --mean-sub search
```

`--mean-sub search` adds `mean_sub` to each partition's block, a categorical of `none`, `spatial`,
`temporal` and `both`.  `--mean-sub temporal`, or another of the four, fixes it for the run, and the
default reduces with none.  The two orders of both give the same frames, since a target and its
references are centered on the same pixels, so one value stands for them.  The setting is in
`run_setup.json` (the space), in each evaluation's and each winner's parameters (`results.jsonl`,
`final_results.json`), in the `mean` column of `klip_stitched_params.txt`, after each partition's block
there, and in the FITS history where it is not none.  `rereduce`, `reproduce`, `elect` and `rescore`
reduce each winner under its own, and a run saved before reduces with none.  A resume keeps the run's
setting.  It is a setting of the built-in KLIP, and a run with `--backend pyklip` or `vip` refuses it.

With both means the target took the raw references' mean frame until 2026-12-17, where its references
were each centered on their own mean first.  Each residual kept minus the references' grand mean over
the zone, which no mode can take out, and with pyNOMIC's winners in annuli 1 to 3 the S/N of the
injected sources fell to between −0.2 and 0.6.  The forward model (KLIP-FM) now centers the references,
the target and the planet model in each as KLIP does, where it decomposed the raw frames under either
mean, and the card reduces under every setting as the CPU does, where it sent such trials to the CPU
workers.

A script passes `mean_sub` in a request's parameters, `defaults={"mean_sub": "temporal"}` in
`generic.make_reducer`, or `mean_sub="search"` to `klip_tpe.instruments.search_space.make_space`.
`spat_mean` and `temp_mean` still work where `mean_sub` is not given.

### The plate scale and the PSF library (`--pxscale`, `--psflib`)

The astrometry of the 2026 cubes gives NEAR 0.04450"/px near the star, where klip-tpe used
0.0456.  A new run takes 0.04450, and lambda/D (6.360 px), the FWHM (6.392 px) and the binning
rule's FWHM (6.538 px) follow from it.  `run_setup.json` records the scale with the PSF library
(the reducer's `provenance`), and `resume`, `extend`, `fit-chain` and `rereduce` read them back,
so a run is always continued and reproduced at its own scale.  A run made before 2026-11-01
recorded neither and was made at 0.0456, so it gets that.  `--pxscale` sets the scale for a new
run, or changes it for a command on an old one, which then no longer reproduces it.

`--psflib DIR` reads the PSF library from `DIR` instead of `ROOT/psflib`, for example the v2
library.  The v2 index (`n4_psf_cube_index.csv`, the format with a `v1_grid_mas` column) gives
each slice's separation, as do a header's `SEP00`.. keywords.  A library without them keeps
the 75-mas grid of v1, so v1 runs inject where they always did.  The log gives the library's
path, its stamps and their range.

### The true north per frame (`--north`)

The astrometry of the 2026 cubes also gives each frame's true north.  A night's
`AB_truenorth_clean.txt` holds it, one number per line in degrees, in the order of the cube's
frames, with `#` comments.  A new run reads the file of every night that has one, and leaves a
night without one at 36.5 deg for every frame.  The count must match the cube's, and
`--max-frames` and `--drop-frames` apply to the values as to the parallactic angles.  The
frames' own north is used at derotation, each bin with its frames' mean, and in the injection
azimuth.  The frame cut, the binning and the reference selection read the parallactic angles
alone, as before, so a run with the files selects and bins the same frames as one without.  The
card does the same.  pyKLIP's and VIP's backends derotate by one angle and refuse such frames.

`run_setup.json` records each night's north (the reducer's `provenance`): the file with its
SHA-1 and the values' range, or the constant.  `resume`, `extend`, `fit-chain` and `rereduce`
use the run's own and refuse a recorded file that has changed or gone.  A run made before
2026-11-01 recorded none and used 36.5 deg, so it gets that.  `--north constant` gives 36.5 deg
for every frame, and `--north files` reads the files as they are now.  On an old run either one
no longer reproduces it.  The log has a line per night, and the stitched headers say `TRUENORT
= 'per frame (ICRS)'` with each night's values in `TN_n1`, `TN_n2` and so on.  `replay`,
`compare` and a new `near --from-idl-setup` mirror IDL runs, so they take the IDL's 0.0456"/px
and 36.5 deg unless told otherwise.

### Overlapping annuli (`--ann-extra`)

`--ann-extra IN:OUT ...` adds annuli beside those of `--ann-edges`, and they may overlap them.
NEAR2's s6 adds three on the seams of its first edges:

```
--ann-edges 2.19 11.5 20.81 30.12 39.43 48.74 58.05 67.36 --ann-extra 6.85:16.16 16.16:25.47 25.47:34.78
```

All annuli are numbered by their center radius, so this run has ten, from `annulus01` (2.19-11.5)
to `annulus10` (58.05-67.36), and the per-annulus lists of `--n-iter`, `--n-init`,
`--n-sources` and `--use-contrast` follow that order.  The first three repeat their last entry
for the annuli past their end.  `--use-contrast` does not.  An annulus past its end is
calibrated, as one given 0 is.  Each annulus is searched, calibrated, validated, gridded and verified over its own zone,
as any annulus is.  Where two annuli overlap, the stitch takes each radius from the annulus whose
center is nearest.  The boundary between their tiles is the midpoint between the centers, and
the tiles meet there sharply.  The boundary lies inside both zones, so there is no zone edge to
blend over, and a 2 px blend would give the sources inside it partly to the neighbor's image.
Where annuli meet without overlapping, the tile edge is their shared edge (see "The seams between
annuli" below for how a run stitches it).  A run saved before 2026-11-03 keeps the pads it had between
overlapping annuli, and `--overlap-pads` gives a new run those pads.  The run's stitch and its
per-night cubes, the param maps, the seam
patching, the contrast curve (each annulus' section over its tile, with the seam trim at the tile
edges), `rereduce` and `fit-chain` all use the tiles.  The log lists the zones and tiles at the
start.  `final_results.json` records both, and `klip_stitched_params.txt` adds the tile columns.
`rereduce` refuses a run whose recorded tiles differ from those its zones give.  A zone that holds
another, or the same zone twice, is refused, and so is `--ann-extra` with `--opt-width`.  Without
`--ann-extra` the tiles are the zones and every product is as before.

### The seams between annuli (`--stitch-blend`)

Since 2026-11-28 a new run joins its annuli at each seam by the linear mosaic
(`RunConfig.stitch_blend = "mosaic"`).  Each edge two annuli share is padded by 2 px on both sides,
and each pixel of that band is the mean of the two annuli' images weighted by each annulus' response
to a point source over its noise variance at that radius, `T(r) / sigma(r)^2`.  An annulus that keeps
little of a source near its edge gets little weight there, whatever its noise, and one that keeps
nothing gets none.

**How the responses are measured.**  At the end of the run, for each seam, each of the two annuli'
final configurations is reduced clean and with one source injected every 0.5 px from 2.5 px inside the
seam to 2.5 px outside it, at 8 angles (`RunConfig.mosaic_angles`).  The angles leave out what the
sampler's rules forbid: the known companions' keep-outs, the forbidden sectors and the mask.  The
contrast is twice (`RunConfig.mosaic_contrast_factor`) the geometric mean of the two annuli' contrasts
for S/N 5, each annulus' calibrated contrast scaled by the calibration's aim over its winner's score.
That is a source of S/N about 10 at the seam, faint enough for the reduction to stay linear in it.  The
response at a radius is the median over the angles of the flux the image holds in the aperture (radius
FWHM/2), the clean image taken off, per unit contrast.  The zone's NaN counts as no flux.  The noise is
the robust scatter (1.4826 times the median absolute deviation) of the clean image in a 1 px ring, the
known companions and the mask left out.  A seam costs 2 x (1 + 11 x 8) = 178 reductions, 26 s for both
of the beta Pic run's seams on 2 cores.  The log gives each seam's line:

```
  stitch: seam at 12 px, the linear mosaic (178 reductions at contrast 8.19e-04, 8 angles, 13 s): at the
  edge annulus 1 holds 49 times annulus 2's flux of a source at 12 times its noise, weights 0.25 : 0.75
```

`final_results.json` records each seam's responses, noise, contrast and angles (`stitch_mosaic`).  A
resume, `rereduce`, `elect`, `rescore`, `chainfit` and the final grid take them as measured for the
same annulus, configuration and seam.  A configuration the final grid assigns that the run did not
measure is measured then, and `rescore` weights every stitch as the base winners' stitch, as it takes
the base run's weights.  The final grid keeps the responses it measures beside its readings
(`state/stitch_mosaic.json`), so a stage started again, such as `paper_runs/fig8_curve.py` read in
chunks on a run made before the mosaic, measures none of them twice.  A seam whose annuli have no calibrated contrast, or with fewer than 3 angles
clear, is weighed equally, and the log says so.  The running stitch, a preview, blends its bands with
equal weights.

**Why.**  Fields that combine overlapping images weight each one by its response over its noise
variance, `I = sum(A I / sigma^2) / sum(A^2 / sigma^2)`, which maximizes a point source's S/N for
independent noise.  Radio mosaics use it (CASA's `linearmosaic`, after Cornwell, Holdaway et al. 1993,
A&A 271, 697, and Sault, Staveley-Smith & Brouw 1996, A&AS 120, 375), and MRI coil arrays add the noise
covariance between coils (Roemer et al. 1990, MRM 16, 192).  The stitch normalizes by the sum of the
weights, `sum(w I) / sum(w)`, so its response stays the annuli' as elsewhere in the image, and the S/N
is the same.  A KLIP reduction's point-source throughput can differ 100 times across a seam, and only
injections measure it.  The two annuli reduce the same frames, so their noise is correlated, which the
weights leave out.

Until 2026-11-25 a run blended the band by one weight per annulus, `1/sigma^2` of its median noise
(`"weighted"`), which is the rule with the response set equal for both annuli.  The noise falls
steeply with radius, so the outer annulus won the whole band, the last 2 px inside the inner annulus'
tile included, where its configuration may keep almost none of a source.  On the paper's beta Pic run
(NACO, edges 6, 12, 24 and 40 px, FWHM 3.6 px) the weights were 0.0016, 0.53 and 1.0, and annulus 2's
winner (`angsep` 0, k 17, 4 sectors) keeps 0.1 to 0.3 % of a source's flux in the aperture within 2 px
of its inner edge, where annulus 1's image keeps 5 to 9 %.  Four of the 10 positions at 0.299" (11 px)
in the paper's Fig. 8 never reached S/N 5, and the plotted point there, 1.03e-3, is the seam's.  From
2026-11-25 to 2026-11-27 a new run took each pixel from the annulus whose tile holds it (`"own"`), as
pyKLIP and VIP assign pixels to zones.  That fixed 0.299" and lost the other side: just outside the
seam the aperture and the noise ring reach into annulus 1's image, 10 to 15 times noisier there.

Fig. 8's beta Pic points near the seams, read by the final grid under each rule (aperture S/N with
whole pixels, as the paper read them):

| sep | `"weighted"` (the paper) | `"own"` | `"mosaic"` |
|---|---|---|---|
| 0.245" | 8.24e-4 | 7.54e-4 | 8.43e-4 |
| 0.299" | 1.03e-3, 4 of 10 never reach S/N 5 | 5.39e-4 | 6.36e-4 |
| 0.359" | 2.73e-4 | no median, 4 of 8 never reach S/N 5 | 2.70e-4 |
| 0.424" | 1.33e-4 | 1.32e-4, 1 never reaches S/N 5 | 1.31e-4 |
| 0.620" | 5.10e-5 | 4.90e-5 | 4.87e-5 |
| 0.696" | 5.64e-5 | 6.36e-5 | 4.93e-5 |

The other separations agree within 3 %.  Across each seam in 0.5 px steps (10 angles, each angle's
contrast for S/N 5 interpolated on a ladder of contrasts, every rule read on the same reductions), the
mosaic came within 1.28 times the best of five rules at every radius of both seams.  At the 12 px seam
it left 1 of 150 positions short of S/N 5, against 21 for the 1/sigma^2 blend and 12 for ownership.  Equal
weights in the band, and each point read on its own annulus' image, were compared too: they left 5 and 6,
and came within 1.46 and 1.38 times the best.  The mosaic costs most at 11 px, 1 px inside the seam,
where it needs 1.18 times ownership's contrast (6.2e-4 against 5.2e-4).

**Options.**

* `--stitch-blend own` or `--stitch-blend weighted` gives a new run another rule.  `rereduce`,
  `elect` and `rescore` take the same option for a finished run, whose own is the default.
* A run saved before 2026-11-25 resumes with `"weighted"`, and one saved with `"own"` keeps it, so
  their products reproduce.
* `legacy_stitch` keeps the IDL predecessor's equal weights, with no measurement.
* The final stitch's header records the rule (`STBLEND`) and the number of seams measured (`MOSAIC`).
  The final grid's `election.txt` and `election.json` name the stitch read and keep the seams' responses
  of each background.
* `products.stitch_annuli`, an older recipe no stage uses now, blends as before.

### The stitched images reach the whole zones at the ends

Since 2026-11-08 (the MWC 758 ALES session's note of 2026-11-07, Kevin Wagner) the stitched
images reach the whole KLIP zone of the innermost and the outermost annulus.  The innermost tile
reaches in to the star and the outermost out past the frame's edge, so the stitch takes those
annuli' images wherever they are finite.  That is their whole zone, with its pads and `zone_in` /
`zone_out`, since a reducer's image is NaN outside its zone.  A one-annulus run's stitch is then
its winner's image.  The boundaries between annuli are as before.  This holds for the clean,
injected, running and per-partition stitches, their S/N maps and the tile-wise S/N maps.  The
stitched verify then measures a source near the run's innermost or outermost edge with the
zone's residuals beyond that edge, where it took zeros.

The scored annuli still set where sources are injected and measured, the contrast grid, the
candidate search and the `EDGES` header, and `final_results.json` and `rereduce` keep the scored
tiles.  A finished run gets the new stitch from `rereduce`, which on the run's own frames
reproduces its images.  For an instrument the command line does not cover, the call is
`Runner.resume(run_dir, reducer, objective, sampler, same_frames=False).rereduce(out_dir)`.
`legacy_stitch` keeps the stitch inside the scored tiles, as the IDL cropped it.

### The final stitch's injections and the per-tile measure

The final verify measures the validation sources on the injected stitch,
`klip_stitched_inj.fits`.  Each annulus' validated injected image holds that annulus' sources
alone, and with overlapping annuli a source's matched filter and its noise ring take two or
three annuli' images.  NEAR2's s7 tiles are 4.66 px wide, and its matched filter is 21 px
across.  Stitched from those images, the stitch held each source in part of its footprint
only, and the verify measured a dilution of it.  Since 2026-11-03 (NEAR2's s7 note, Kevin Wagner):

* A new run reduces each annulus' winner once more at its end, with every annulus' validation
  sources, and stitches those images.  The injected stitch is then the injected twin of the
  clean one, whichever tiles a source's footprint takes.  It costs one reduction per annulus,
  and none with one annulus.  The log says so, and `klip_stitched_inj.fits` carries
  `INJALL = 1`.  The annuli's own `best_inj.fits` stay as the validation made them.
  `--stitch-injections own` stitches each annulus' own, as a run saved before 2026-11-03 does.
* The per-tile measure (`tile_verify_report.txt`) measures each source and each candidate on the
  stitch with the tile of the annulus that holds it put in.  That annulus' own pixels are on its
  tile and the stitch's around it, and each partition goes in by its id.  It names that annulus
  on its line.
  Each source's ring leaves out the other sources the image holds.  A source the tile's annulus
  did not inject (a run with each annulus' own) is listed with no S/N.
  `stitched_verify_report.txt` ends with the two S/N side by side, the stitch's and the tile's.
  They differ only where the stitch blends or patches a tile, and are the same where it does not.
* The tile-wise S/N maps (`klip_stitched_snr_tiles.fits`, `klip_stitched_snr_tiles_inj.fits`) take,
  on each tile, the S/N map of the stitch with that tile put in, with no blend between tiles.

Until 2026-11-04 the per-tile measure and the tile-wise maps used each annulus' image alone, as
the search and the validation measure its sources.  That image is NaN outside the annulus'
zone, and the matched filter and the noise ring take zeros there, where on the stitch they take
the neighbors' residuals (NEAR2 note, 2026-11-04).  Where the next annulus in has residuals
several times the zone's, the zeros leave noise out of the ring and the radial band.  Inside
about 1.3" of NEAR2's s5 and s7 the image alone read 1.3 to 6 times the stitch's S/N, most
near a zone's inner edge, and about the same beyond.  The search, the validation and the
contrast grid still measure each annulus on its image alone, since its neighbors' winners do
not exist yet.  Their S/N and contrast curves are then optimistic where the residuals rise
steeply toward the star.  There the stitched verify, which measures every validation source on
the stitch, and its detection-limit tables are the numbers to quote.

### The score floor (`--score-floor`)

A trial's score is the mean of its `--n-remeasure` draws.  In a new run a mean below 0 is
recorded as 0, since a negative S/N is not physical and tells the search nothing.  The log line
gives the mean, as in `score=0.0 (floored from -0.416, mean of 3, sd 1.20)`.  `results.jsonl`
keeps it in `meta['score_unfloored']`, and the live panel shows it beside the score.  The draws
keep their own scores, in `meta['draw_scores']`, on the log's draw lines and in the panel's bars.
The calibration and its revisit after `recal_check` trials read the means, and the validation's
medians are not floored.  TPE ranks the trials, so the floor changes a proposal only when more
than `1 - gamma` of them (three quarters by default) score below 0.  In a typical run the top
quarter scores well above 0 and the search goes as it would have.  Where trials are ranked (TPE's
good set, the best so far, the validation candidates), ties at 0 go by evaluation order.
`--score-floor off` keeps the means, as runs did before 2026-11-01 and as `--from-idl-setup` runs
do, since the IDL does not floor its scores.  A run saved before 2026-11-01 resumes without a
floor.

### Where an injected source lands (`--inject-interp`)

Each injected stamp is moved to its sub-pixel position by an interpolation.  The default, `linear`, is
the IDL predecessor's bilinear `fshift`.  It keeps the stamp's centroid and total but spreads it by
`f (1 - f)` px^2 per axis at a fractional offset `f`, 1/6 on average, so an injected source has less
peak than a real one of the same contrast: about 9 % at a FWHM of 2.5 px, 5 % at 4 px and 1 % at 9 px.
A run's contrast curves therefore err that much on the conservative side.  `--inject-interp cubic`
places each stamp by a cubic spline with its prefilter, which keeps a sampled Gaussian's peak to 1 %
at 2.4 px FWHM, at about four times the cost per stamp, and `quintic` to 0.1 % at eight times.  The
choice is `RunConfig.inject_interp`, carried in every reduction's parameters, and a resume keeps the
run's own.  From the command line it is also every KLIP reducer's default, so `--subtract-sources` and
`--inject-sources`, which edit the frames once before any reduction, take it too.  A script that builds
its own reducer sets the default itself (`defaults={"inject_interp": "cubic"}`), which every reduction
then takes unless `RunConfig.inject_interp` says otherwise.  `klip-tpe extract` places its negatives
and fakes by the cubic spline unless told otherwise (`docs/EXTRACT.md`), since there the spread biases
a real companion's contrast directly.

### A source's core and its own noise (`declip_isolated`, `noise_image`)

The metric (`MawetPeakSNR`) despikes each image before the matched filter, as the IDL predecessor
does: every pixel more than 6 robust sigma from its 3x3 median takes that median.  The rule was made
for NEAR, at 6.2 px per FWHM, where a point source's core lies within 7 % of its peak from its median.
At 2.3 px per FWHM it lies 41 % above it, and in speckle-limited residuals, whose pixel-to-pixel
scatter is far below the noise that sets the S/N, the rule takes every source's core.  In NIRCam's
HIP 65426 searches the injected sources kept 0.47 to 0.94 of their S/N.  On a spiky, high-pass-filtered
residual the rule can raise a source's S/N instead, since there it takes noise too (FLIP note,
2026-11-21).  The ALES adapter turns the despike off for the same reason.

* `MawetPeakSNR(declip_isolated=True)` keeps the despike's aim.  A pixel past the threshold is
  replaced only when at most one of its 8 neighbors also stands out, on the same side, by half the
  threshold.  A core sampled at 2.3 px or more per FWHM, a source's or a speckle's, has all 8, a hot
  pixel none and a hit on two pixels one.  The verify, the candidate search, the contrast grid and the
  final-image grid take it from the run's metric.  `declip_nsig=None` keeps every pixel.
* `MawetPeakSNR(noise_image="clean")` reads the injected image's noise on the clean reduction of the
  same configuration, at the same places.  A PSF whose matched-filtered wings reach past the 1.5 FWHM
  keep-outs puts each source into its own ring and radial band in proportion to its brightness, so
  its S/N grows ever more slowly.  NIRCam's off-axis PSF behind MASK335R, filtered by its own
  profile, keeps 35 % of its peak at 1.5 FWHM and 6 % at 4 FWHM.  In a synthetic test at 0.82" a
  source 48 times the speckles' sigma reads S/N 11 with its own noise, 20 with keep-outs of
  3.5 FWHM, and 27 with the clean image's, which grows in proportion to the source.  The runner then
  reduces the clean image for every score, the search's clean term still reads the clean image's own
  noise, and where no clean image comes the noise is the image's own.  The verify, the contrast grid and the
  final-image grid read each image's own noise.  A wider keep-out (`excl_fwhm`) lets less of the
  wings in, at the cost of ring samples, and the sidelobe rule (`--sidelobes`) leaves out the arc
  where ADI or a second roll puts a source's negative copies.

`declip_isolated` is on in new runs since 2026-11-29.  The instruments' builders (`generic`, `near`,
`nomic` and `ales.default_config`) and the run commands take it, and `--no-declip-isolated` turns it
off.  FLIP's rerun of tutorial 03's searches (a user's note of 2026-11-28) found it within 2.0 in S/N
of no despike on all 27 distinct winner images scored, where the IDL rule read HIP 65426 b 1.12 to
1.89 times lower.  A run keeps the rule it was made with.  `run_setup.json` records
`declip_isolated` only when it is on, and a resumed or reproduced run takes the rule its record
gives, whatever its objective was built with (`Runner._despike_sync`).  `resume`, `extend`,
`reproduce` and a run command on a check-pointed directory refuse another, and the commands that
only read a run take its rule unless one is typed.  `compare`, `replay` and `--from-idl-setup`
despike as the IDL predecessor does, and so does a `MawetPeakSNR` built directly, so a record
without the key means that rule.  The paper's stages pin the IDL rule
(`paper_runs/run_demos.py`, `DECLIP_ISOLATED`), so they score as their numbers did.

`noise_image` stays `"own"` by default, the IDL predecessor's, and a run records it only when set.

### The card (`--gpu-share`, `--gpu-place`, `--gpu-queue`, `--gpu-adapt-every`, `--gpu-workers`, `--gpu-device`)

The search's trials can be reduced on an NVIDIA card, or on several, beside the CPU workers.  The
card's reducer is `klip_tpe.gpu_reducer`, the chain in `klip_tpe.klip_gpu` on CuPy, so the run's
environment needs CuPy for CUDA 12: `pip install -e ".[gpu]"` in the checkout, or
`pip install "cupy-cuda12x[ctk]"`.

`--gpu-place side`, the default for a new run since 2026-12-06, gives each card a lane of its own
beside the CPU workers' (`Runner._search_lanes`).  The CPU workers' lane is the pipelined search as it
runs with no card: `--batch` trials in flight, or the number `--batch auto` moves, the next asked as
its oldest is scored, from the run's generator.  Each card's lane keeps `--gpu-queue` trials queued on
its card, 2 by default, one reducing and one waiting so the card does not idle while the host prepares
the next, and asks for the next whenever it has fewer, from a generator of its own.  Every proposal is
asked from every trial scored so far on either lane, the pending ones counting toward the warm-up and
the grid as before.  Each trial enters the history as it is scored, and its record says its lane
(`meta.trial_card`, the card counted from 0, -1 for the CPU workers) and the history's length it was
asked at (`meta.asked_at`).  There is no share, so whoever is free takes the next trial, and `--gpu-share`
only turns a card on, with any number above 0 or with `auto` where Linux shows a card and CuPy is
installed, or off, with 0.  So the CPU workers' trials go out and come in when they would with no card,
however fast or slow the card, and a run with a card is never slower than the CPU alone (a user's note
of 2026-12-06).  Under a share the search waited for its oldest trial, a card's among them, while the
CPU workers idled behind it, and the share was only as good as its estimates of the two sides' speeds.
On NOMIC's joint Procyon 7 + 8 run the card made the search slower than the CPU alone would have been
for about 30 hours.  `tests/test_card_side.py` checks the rule on a stand-in card of fixed durations, a
trial taking T on the CPU workers and from 0.1 T to 10 T on the card.

The budget counts every lane's trials in flight.  Once all of it has been asked for, the search ends
as the CPU workers' lane scores its last trial.  A card's trials already in by then are taken, and those
still running are dropped, with a line in the log, so an annulus' history can end up to `--gpu-queue`
trials a card short of its budget.  The main thread takes whichever lane's oldest trial is ready first,
the CPU workers' first.  `--workers auto` leaves `--threads-per-job` threads, one CPU worker, for each
card's lane, whose host steps and scoring run beside the CPU workers (47 workers of 48 on patrick with
one card), and a number keeps its value.  Under `--batch auto` the number of the CPU workers' trials in
flight moves on their own trials, and the cards' busy time is left out.  Every 25 trials a line gives
each lane's trials, their number an hour and how busy its workers were, such as `lanes over the last 25
trials (14m): the CPU workers 19 (81 an hour, busy 97 %), the card 6 (26 an hour, busy 99 %)`, and
`card_lanes.jsonl` in the run directory keeps them.  After each annulus' search the log says how many
trials each lane scored and how many were dropped, and `annulus_done.json` (`card.lanes`) and
`bench_summary.txt` keep the numbers.  A re-calibration drops every lane's trials in flight.  The
checkpoint keeps every lane's trials in flight, each with its lane, and each card lane's generator, and
a resume sends each trial on its lane again, or on the CPU workers' lane when its card is gone, before
it asks for anything new.  The trajectory depends on the timing, as under `--batch auto`, so the seed
alone no longer gives the run.  `klip-tpe reproduce` replays it from its records, taking the trials in
the history's order, each on the card or the CPU workers as its record says.  A run keeps its placement
and its `--gpu-queue` across resumes (`card.json`), and a resume with `--gpu-place side` puts a run of
whole or split trials on the lanes, its trials in flight going out again on the CPU workers' lane.  A run
in `batch_mode "sync"`, as asked or as saved before `batch_mode` existed, evaluates its batches whole,
and on the lanes its CPU workers' lane runs as the pipeline does instead, which the log says.  Each
annulus' seed runs on the CPU workers, and so does a reseed.

A card's lane asks for its next trial as the main thread takes one of its trials, so a card that reduces
its queue before the main thread has scored and taken the oldest sits idle.  On Procyon 8's outer
annuli, with 2 queued, the card was 55 to 74 % busy while the CPU workers were full, its trials reduced
in 1.3 to 3.4 s but scored in 3.7 to 5.1 s (a user's note of 2026-12-08).  Under `--gpu-queue auto`, the
default for a new run since then, each card's queue starts at 2 and moves every 25 trials, after the
search's first stretch, which holds its start.  It goes up by one when the card sat idle with nothing of
its own to do 10 % of the time or more, up to 8, and down by one when it was idle 2 % or less with at
least a trial and a half's jobs waiting on average (`runner.card_queue_step`).  Each change has a line, such as
`the card's queue 2 -> 3: over the last 25 trials it sat idle with nothing of its own to do 32 % of the
time`, each stretch's entry in `card_lanes.jsonl` gives each card's `queue`, `idle_dry` and `waiting`,
and the checkpoint keeps the queues.  A number stays as set, and a run saved with one, 2 before
2026-12-08, keeps it until a resume names `--gpu-queue auto`.

Outside the search, a card on the side takes a job waiting for the CPU workers whenever it has a worker
free: the calibration's, the validation's, the final grid's, the products' and the hooks'.  Once
nothing waits, a CPU worker that comes free takes a backup copy of the oldest job a card still holds,
and whichever copy comes back first settles it, so a slow card never makes a stage end later than the
CPU workers alone (`ProcessPool._dispatch_free`).  On the joint Procyon 7 + 8 run the final grid took
446 min with the card idle (a user's note of 2026-12-08).  The reductions kept in flight count the
cards' workers among the slots, a KLIP-FM pass, a k-scan or the reference images stay on the CPU, and
each job's result says where it ran (`meta.job`, with `backup` for a backup copy's).  After each
annulus' search and after the final grid a line says how many jobs the card reduced, such as `annulus 1
after its search: the card reduced 166 of the jobs while it had a worker free, the CPU workers 192`,
and `annulus_done.json` keeps the annulus' numbers (`card_after_search`).  Which jobs a card took
depends on timing, so the run lists where each job outside the search ran in `card_jobs.jsonl`, under its
reduction's tag and a key of its request, and `klip-tpe reproduce` sends each job a card reduced to that
card again, so a reproduction on the same card matches to the bit.  Since 2026-12-11, once the file is
there, the run lists every reduction outside the search in it, with a free card or not, so a resume
with `--gpu none` lists the CPU workers for each reduction it makes again, and the reproduction reads
the last line of each.  A job whose backup copy failed while a card held it is backed up again once
that card goes down and another card takes it.

`--gpu-place whole`, the default from 2026-11-29 to 2026-12-06, which the runs started then keep, sends
each trial wholly to a card or to the CPU workers, its clean reduction and every draw's injected one,
and `--gpu-share 50` sends 50 % of the trials to the card.  A trial's place comes from the hash
of its tag (`parallel.card_trial_pick`), so where a trial runs does not depend on timing, and a
run and its resumes reproduce to the bit.  Each record says where its trial went
(`meta.trial_card`, the card counted from 0, -1 for the CPU workers).  Each trial's score waits
for its clean reduction.  At NOMIC's bin 1 a CPU job took 10 to 18 times a card job (Procyon_4,
patrick), so under the split placement below the card got through its share of a trial and
waited.  A model of that pipeline gave whole trials 1.2 to 1.45 times the pace, and each trial's
clean and injected images now come from one device.

`--gpu-place split`, the placement of the runs started before 2026-11-29, which keep it, sends
the card a share of the search's injected draws instead, and keeps the clean reductions on the
CPU workers.  Each trial sends the card the share of its jobs (its draws times its nights) with
the lowest hash of their tags, and the tag names the evaluation, the draw and the night.  The
count is the share of the trial's jobs rounded down, plus one more when the remainder is above a
number drawn from the trial's tags, so the card's long-run share is the share asked and no trial
sends it more than the share rounded up (`parallel.card_assign`).  Until 2026-11-15 each job went
to the card when its own hash fell below the share, so the number of a trial's jobs on the card
varied from trial to trial, and a trial that sent the card more jobs than it had workers waited
on its second round.  A run started before then keeps that rule (`"rule": "job"` in
`card.json`) until a resume names `--gpu-share`.  Under whole and split the calibration, the validation,
the verify and the products stay on the CPU.  The card's images differ from the CPU's by about 1e-5
of the image noise, so a run with a card gives other scores than the same run without one, by far
less than the draw scatter.  A run keeps its placement across resumes, in `card.json` (`place`)
and in its checkpoint (`card_place`), and a resume with `--gpu-place` changes it, which starts
the automatic share again.

Under whole and split, `--gpu-share auto`, the default, starts each card at 50 % of the trials (12 % of
the injected draws under split) where Linux shows a card and CuPy is installed (else no card worker
starts, as on a Mac) and re-balances it every 25 trials (`--gpu-adapt-every`).  Each re-balance
measures, over the trials since the last, the rate of the CPU workers and of each card: its workers
times the work it did over its seconds in jobs, the work it would do a second with every worker
busy.  The workers time their own jobs, so no queue enters the rates.  Of all the work, a card
should do its rate over the sum of the rates.  Under whole trials the work is the jobs' estimated
cost, the single-thread seconds the reducer expects each to take (`cost_estimate`, from which the
pool already gives a job its threads), when at least nine in ten of the jobs measured on each side
have one, and else their number.  A trial's jobs go to one place, so that is the card's share of the
trials (`parallel.card_balance_whole`), divided by the part of its trials' work it did itself, the
rest turned away or too large for its memory and done by the CPU workers.  The card and the CPU
workers then keep pace, and the search, which takes its oldest trial first, waits for neither.  The
CPU workers' rate counts only from a stretch that kept them busy at least 80 % of their
worker-seconds (`CARD_FULL_LOAD`), and a stretch that left them idler takes their rate from the last
one that did.  That rate goes on into the next annulus when it is in cost, which scales with the job,
and starts over there when it is in jobs, whose size changes from one annulus to the next.  A card
busy at least 90 % of a stretch while the CPU workers had room, under 80 %, steps its share at least
5 points toward them (`CARD_SATURATED`, `CARD_SHARE_STEP`), whatever its balance says, until they are
busy enough for their rate to be measured again.  On NOMIC's Procyon 7 a card 97 to 101 % busy beside
CPU workers 16 to 44 % busy had kept 64 to 73 % of the trials on a rate of theirs carried from coarse
bins, and the search waited on the card (a user's note of 2026-12-02).  Each line of
`card_shares.jsonl` gives the stretch's span (`span_s`) and each side's busy fraction (`busy`, and
`load` for the CPU workers under whole trials).  Their jobs run up to 3 times as fast on workers mostly idle, each alone on the cores,
so a stretch in which the card held the search up read the CPU workers at 3 times their rate at full
load, and on NOMIC's search of Procyon the balanced share twice read 22 % that way (a user's note of
2026-11-30).  The card's rate barely moved with its own load there, and counts from every stretch.
Under split the work is the jobs' number, and the share is the card's part of the jobs over the jobs
it could have taken, the clean ones going to the CPU workers (`parallel.card_balance`), and the card
and the CPU workers finish the trials' jobs together.  Either way the share moves toward that point
by the square root of the ratio each time, the ratio held within a factor of 2, and stays where it
is within 5 % of it.  Such a change goes to the log as `card: share of the trials 50 % -> 41.6 %
over the last 25 trials, at full load the card did 0.53 times the CPU workers' work, by the jobs'
estimated cost` (`jobs a minute at full load card 45, CPU workers 30` where the jobs are counted,
and `card: share 12 % -> 17 % ...` under split), and to `card_shares.jsonl` in the run directory.
Its lines under whole trials keep the `units`, each side's jobs, busy seconds, cost, `rate` and
trials with their mean time from dispatch, and each card's `passed` and `balanced` share.  A trial's
cost changes more than tenfold with its bin, so rates in jobs followed the mix of bins each side got
in a stretch, and on NOMIC's next search of Procyon the balanced share went 27, 39, 40, 14 and 47 %
in five stretches (a user's note of 2026-11-30).  A model of that search (48 CPU workers, one card,
46 % of the trials at bin 1) gives a standard deviation of 7 to 10 points between stretches by jobs
and 1 to 2 by estimated cost, and the same trials an hour within 2 %.  Until 2026-11-29 the share of
whole trials balanced the trials' times.  Under load they are mostly queueing, measured from trials
dispatched up to tens of minutes before, and on a NOMIC search of Procyon the share swung between
its floor and its cap (50, 30, 95, 6, 95 and 67 % in 3.1 h) while the side at the cap built a
backlog the search waited behind (a user's note of 2026-11-29).  A model of that pipeline (one card,
24 CPU workers) settles near the capacities' point with the rates, and runs about 1.3 times as many
trials.  Under either placement the share never drops below 2 %, so the card's speed stays measured,
all the cards together take at most 95 %, and a stretch with too few trials or jobs measured runs on
until it has them.  Each trial goes out with the shares of the moment and keeps them, in its record
(`meta.card_shares`) and among the checkpoint's trials in flight, and the checkpoint keeps the share
at that time, so a resume reduces every trial with the shares it went out with.  A resume that
changes the placement sends the checkpoint's trials in flight with the share of the moment instead,
since theirs were of the other kind, of the trials or of their injected draws, and says so in the
log.  Read as the new kind, a resume from split to whole sent 5 of its first 30 trials to the card,
at the 24 % of the draws they had gone out with, and the card then idled for 23 minutes (a user's
note of 2026-11-30).  The pool's lines on the cards, as each starts and comes up, give the share the
run left, which its trials go out with.  They gave the share as set until 2026-11-30.  A run made
again from scratch measures other times and so sends the card other trials, which changes its scores
by about 1e-5 of the noise.  A number, or one per card (`12,8`), stays as set and reproduces from
scratch.  A run keeps `auto` or its numbers across resumes in `card.json`, as it keeps
`--klip-gram`, and a resume that names another share writes it there with the time.  The
checkpoint keeps the share in use and whether it is automatic (`card_shares`, `card_shares_auto`),
so a resume that turns `auto` on in a run at a number goes on from that number, within the
automatic share's bounds (2 % a card at least, 95 % for the cards together at most).  The log says
which, `card: share auto of the trials, ..., at 20 %, from the share as set the run has been at,
re-balanced every 25 trials` or `at 64.1 %, the automatic share where the run left it`.  Until
2026-12-06 the checkpoint kept the automatic share of the run's last re-balance through a number, and
`auto` went back to it, 64.1 % on a NOMIC run kept at 20 % (a user's note of 2026-12-05).  For such
a checkpoint the number comes from `card.json`.  Until
2026-11-16 `auto` was a fixed share, 12 from 2026-11-15 and 30 before, and the runs started then
keep their number.  On NEAR2 (patrick, OpenCV rotation, 3 card workers, run `run_20261114_232646`) a
fixed 12 of the draws never ran slower than 30 and halved the search's time at small bins, and the
card's draws agreed with the CPU's (+0.3 +/- 0.2 %).

`--gpu-workers` (1 by default, 3 before 2026-11-29) is how many worker processes share each card,
and a run keeps its number (`card.json`).  Each makes a CUDA context of its own, and without NVIDIA's
MPS the card runs the contexts' kernels in turns, so a second worker only overlaps a job's host steps.
NOMIC's bench on patrick's RTX PRO 6000 (2026-11-28) reduced a bin-1 job of 388 frames of 660 px at
0.122 jobs a second with one worker and 6 % less with 2 or 4, and 6 workers ran out of memory.  Each
worker holds its own copy of the cubes and 1/N of the card's memory (below).  An earlier measure on
patrick, at bin 30, gave 1.4x the throughput of one worker with 2 and 1.75x with 4, and at bins 5 to 9
more workers neither gained nor lost.

`--gpu-device` names the card the card workers use, as `CUDA_VISIBLE_DEVICES` takes it: an
index in CUDA's order or a UUID from `nvidia-smi -L`.  It is set in the card workers alone.
Without it, a run takes the card it has been using (`card.json`), else the card
`CUDA_VISIBLE_DEVICES` names, which is then recorded, so a run started with
`CUDA_VISIBLE_DEVICES=1` resumes on the same card without it, and over another value of it.
CUDA counts its cards fastest first unless `CUDA_DEVICE_ORDER=PCI_BUS_ID`, which `nvidia-smi`
follows, so a UUID is the surer name.  The first time a card comes up, its name goes into
`card.json` (`gpu_name`).  At a resume on a card with another name the log says so, and the run
goes on with it.  A resume with `--gpu-device` records the new card instead.  Two cards of one
model have the same name, which this cannot tell apart.

Several cards are used only when asked: `--gpu-device 0,1` names them, and `--gpu-device all`
takes every card Linux shows.  Each card gets its own workers (`--gpu-workers` each), its own
queue and, under side, its own lane, or under whole and split its own share, which `auto` re-balances
card by card from each one's own times or rate.
Under whole trials each card takes the trials whose place falls in its stretch, the first card's
from 0 up to its share and the next card's after it.  Under split a trial's jobs go in the order of
their hash, the first card taking its share of them and the next card the next.  Either way which
card reduces a job does not depend on timing.  That matters, since two models of card need not
agree to the bit.  A card that cannot start or fails is left out on
its own, its jobs going to the CPU workers.  `card.json` records every card and each one's name.

The log says when each card is up, with its name and driver, and when it is left out.  If a card
cannot start, a worker dies, or 3 jobs fail on it, its jobs go back to the CPU workers and the
run goes on without it.  Each worker, card or CPU, sends its results through a pipe of its own
(`ProcessPool._spawn`), so a worker the kernel's OOM killer or a CUDA crash ends in the middle of a
result ends only its own pipe.  A card worker's then takes its card out at once, and a CPU worker's
fails the evaluation with the message to resume.  Under the one result queue the workers shared
before 2026-11-29, the run could wait on the broken message for good.  `final_results.json` and `bench_summary.txt` give the cards' jobs and
the fraction of the time their workers were busy, from which to set the next run's share.  Each
record in `results.jsonl` lists the nights the cards reduced (`meta.card`, and `meta.draw_card`
draw by draw, with `meta.card_index` and `meta.draw_card_index` on several cards).  On worker
processes it also gives the trial's reduction jobs by where they ran (`meta.job`, under `cpu`,
`card` and `card1` for a second card): their number, their seconds as the pool counts them toward
the busy fractions, their estimated cost where the reducer gives one, and on the CPU workers the
seconds the workers timed reducing (`work_s`).  Its clean reduction's jobs go apart, into
`meta.job_clean`.  A card's cost model can be fitted from them trial by trial (a user's note of
2026-12-05).  After each
annulus' search the log says how many of its jobs were marked for the cards, how many the cards
reduced, how many their reducer turned away and why, such as `extras` or `KLIP-FM`
(`GPUKLIPReducer.refusal`), how busy each card's workers were over that search (the time since
the resume, for a search that was resumed), and where the automatic share ended.  Each annulus'
numbers go into its `annulus_done.json`, `final_results.json` (`card.annuli`) and a `# card
annulus N:` line of `bench_summary.txt`.  `final_results.json` keeps the totals (`marked`,
`refused`), each card's (`cards`) and the CPU workers' (`cpu`).

The card workers share the card's memory.  Each holds its CuPy pool to 90 % of the card over
the number of workers (`GPUKLIPReducer.limit_memory`), so one worker's arrays and cache cannot
take what the others need, and the card line in the log gives the limit.  After every job a
worker gives the pool's cached blocks back, so each job starts from the same memory.  A job that
needs more than its worker's share goes to the CPU workers, and the log names it.  It does not
count toward the 3 failures that leave the card out, so the card stays in the run, and since
the limit is fixed, the same jobs go to the CPU when the run is made again.  The per-annulus
line counts them, and `final_results.json` keeps the total (`memory`).

The card's images agree with the CPU's to about 1e-5 of the image noise, not to the bit, and the
same job on the card twice gives the same bits.  `tests/test_gpu_reducer.py` compares the two on
synthetic nights, on NumPy everywhere and on the card where there is one.
`scripts/check_gpu_reducer.py --run <run directory>` does it on a finished NEAR2 run's frames
and recorded configurations, with the run's plate scale, library and north, and is worth
running on the card after an update.

## Edited frames (`--cube-name`, `--drop-frames`, `--subtract-sources`, `--inject-sources`)

These options change the frames a run reduces, and the run keeps them.

* `--cube-name NAME` reads another cube in each night's directory, such as a reduction's
  line-subtracted `AB_cube_skysub_cen_clean_abline.fits`.
* `--drop-frames NIGHT:INDEX[,INDEX...]` leaves frames out of a NEAR night at load, by their
  index in the night's cube counted from 0.  The option may repeat.  `--drop-frames n4:551`
  drops n4's last frame, whose parallactic angle is recorded as 12.07 deg where its neighbors
  are at 24.1 deg.  The frames go before anything else sees them, so the frame tags, the frame
  cut, the binning, the injections and KLIP-FM all work on the frames kept, and `texp` scales
  with them.  The files in the night's directory are not changed.  An index past the cube is
  refused, and so are a night the run does not load and a list that leaves no frame.  An index
  past `--max-frames` drops nothing, and the log says so.  The frame cut does not do this job.
  A configuration can set its correlation threshold below the frame's, and the cut stands
  down when it would leave fewer than bin x k frames.
* `--subtract-sources FILE` takes point sources out of every frame once, at load.  The file
  has one source per line: rho (arcsec), PA (deg) and contrast, with `#` comments.  Columns
  after the third are ignored.  The contrasts are the sources' own, as they are in the data,
  so a planet's or a line's are positive and the list goes in as it is.  Each source goes in
  with the negative of its contrast, through the code that injects a draw's sources, so its
  placement, true north, center, flux unit and throughput are a draw's.  A file whose
  contrasts are all negative is refused, since a list of the negatives to inject, written to
  take a line out by injection (`c = -a step / L`), would double the line.
* `--subtract-line FILE` does the same for a line through the star given by its nodes (below).
* `--inject-sources FILE` adds point sources to every frame once, at load, after any
  subtraction: planets put on a line, say, to see what its subtraction does to them.  The file
  is as for `--subtract-sources`, with the contrasts the sources will have in the data.

Every reduction then sees the edited frames: the clean pass, each draw, the reference ranking,
validation and param-verify.  The KLIP-FM model cube does not, since it is built from zeros.
A source of contrast 0 is skipped, so a list of zeros changes nothing, to the bit.  On NEAR
night 6, a 42-source chain subtracted at load gives the frames that an outside subtraction of
the same list with the same injection code gives, to the bit.  Sources added at load give the
frames of an outside injection, to the bit, in the tests.

The log gives the fraction of the sources' flux that left the frames, measured on 32 frames
per night against the sources injected into zeros.  float32 rounding keeps the part of a source
that sits below half a unit in the last place of the pixels it lands on, and a warning says so
when that is more than 0.1 % of the list's flux.  On NEAR nights 4 and 6 a 216-source line of
contrasts 1e-8 to 3e-7 left the frames to 1.3e-4 or better.

The frames go into the run's configuration (`RunConfig.data_edits`, in `run_setup.json` and
the checkpoint).  `klip-tpe resume` and `extend` read them from the checkpoint when the
options are not typed, and refuse a typed value that differs, since a resume cannot change the
frames its evaluations were made on.  A script that resumes a run with a reducer whose frames
differ gets the same refusal from the `Runner`.  From Python the options are
`near.make_reducer(..., cube_name=..., drop_frames={"n4": [551]}, subtract_sources=...,
inject_sources=...)`, or
`reducer.subtract_sources(...)` and `reducer.inject_sources(...)` on any KLIP reducer before
its worker processes start.  `klip-tpe rereduce` (below) reduces a finished run's winners on
other frames without a new search.

`RunConfig.subtract_known` is a different tool.  It adds the negatives to the injections of
every reduction, for a companion whose contrast was fitted, and the reference ranking does not
see them.

## A line through the star (`--forbidden-pa`, `--mask-line`, `klip-tpe fit-chain`)

For a feature fixed on the sky along one direction on both sides of the star, such as the NEAR
line through alpha Cen A along the A-B direction (PA 13 and 193 deg):

* `--forbidden-pa PA HALFWIDTH` keeps the injections out of a wedge, on `near` as on `generic`
  and `ales`.  Give it for PA and for PA + 180.
* The sampler places a draw's sources evenly in angle and draws only the first angle, so some
  rules leave it no draw.  3 or 6 sources cannot all miss sectors of 15 deg half-width or more
  that lie 90 deg apart, while 2 or 4 can, and with MIRI's throughput maps and two rolls 10 deg
  apart the sectors at 0.5" are +/- 16.5 to 25.5 deg.  When every try breaks a rule, the sources
  are placed again one at a time at the same separations, each clear of the rules and as far in
  angle from the others as fits (since 2026-11-25, from the audit of that date,
  `RunConfig.sampler_fallback`).  Before, the last draw was injected as it was, inside the sectors,
  and nothing said so.  A draw that fits is drawn as before.  The first draw of each kind warns,
  and the log counts both at each annulus' end (`annulus N: injections, ... placed one source at a
  time ... and ... injected breaking them`).  A run saved before 2026-11-25 keeps the old draws,
  and so do `--from-idl-setup` runs.
* `--mask-line PA HALFWIDTH` leaves the pixels within HALFWIDTH px of the line out of the noise
  apertures, on both sides of the star (`metrics.line_mask`).  As for any noise mask, choose it
  from what is known before the image is looked at.
* `klip-tpe fit-chain --run-dir RUN --chain FILE` fits the node values of a chain of point
  sources to a finished run's final image.

The chain file has one source per line, `rho pa contrast node`.  A node's lines are its basis,
each source at its contrast per unit node value, so a source shared by two nodes is on two
lines.  Without labels the chain is one node and the fit scales it.  For each node, its sources
go through every annulus' winner as the KLIP-FM model, and the FM images are stitched with the
final stitch's weights and tiles.  The fit takes the pixels within `--halfwidth` px of the line
(default 12) inside the run's annuli, or inside `--rho-range RMIN RMAX` (arcsec) within them,
weighted by 1/sigma(r)² from the image outside the strip.  `--mask RHO PA RADIUS` circles, the
run's known sources and, with `--mask-candidates A`, its candidates of that tier are left out.
A node that puts no signal in the fit region, one beyond the run's annuli say, is refused
rather than fitted to 0 ± 0.  The errors are scaled by the square root of the pixels per beam.
It writes, in `<run>_chainfit/` beside the run:

* `chainfit.json`: the node values, their errors and covariance, chi², the masks and the
  annuli,
* `chain_fitted.txt`: the fitted chain, ready for `--subtract-sources`,
* `chainfit_model.fits`, `chainfit_residual.fits`, `chainfit_basis.fits` (one stitched FM
  image per node) and `chainfit_region.fits`.

It rebuilds the run's reducer, so it takes the run's data options as `resume` does.  It only
reads the run directory, so a finished run stays as it is, and `--out` puts its output
elsewhere.  On a run made with the line subtracted, it fits what is left of the line.

A line can also be given by its nodes, in a file `--subtract-line` and `fit-chain --line-nodes`
read:

```
pa 13            # PA of the first half-line (deg), the second is pa + 180
step 0.5         # px between the chain's sources (default 0.5)
rho_max 3.4      # arcsec, the last value is held out to here (default: the crop's edge)
# |s| (arcsec)   a, first half-line   a, second half-line
1.0  1.0e-6  0.5e-6
1.5  2.0e-6  1.0e-6
2.0  1.5e-6  1.0e-6
3.0  3.0e-6  2.5e-6
```

`a` is the ridge's peak contrast: across the line, the ridge peaks where a point source of
contrast `a` would.  It is piecewise linear between the nodes and held at the last one.
The chain has a source every `step` px from the first node to `rho_max`, each at
`a(s) step / L`, where `L` is the injection PSF's line integral through its center along the
radial direction, over its central value (`chainfit.psf_line_integral`).  On NEAR, `L` is 7.6 px
for the n4 library PSF out to 1.05", and beyond it 7.1 and 7.2 px for the B-star templates of
nights 4 and 6.  The chain takes `L` from the first night's models.
`fit-chain --line-nodes FILE` makes one basis per node and half-line from the same file (its
values are not needed) and writes the fitted values as `line_fitted.txt`, ready for
`--subtract-line`.  `--per-night` then fits one amplitude per night to the fitted chain, its
shape held fixed (`per_night.json`), which says whether the line follows something that
changes from night to night.

## Frames that hold NaN beyond their edge (`--min-coverage`)

Frames whose detector ends inside the field hold NaN where they have no data, as NOMIC's do
beyond 3".  On the sky the edge turns with the frames, so a pixel of the outer circles is covered
by some frames and not by others.  Since 2026-11-21 (the NOMIC note of that day) NaN means no data
from the frames to the image:

- **The high-pass** leaves NaN out of its box when the frames hold any.  `hp_nan_aware` comes on by
  itself unless the reducer's defaults name it.  The IDL predecessor's boxcar carried each NaN along
  its row and column, and with an edge on the left or the bottom every frame came out NaN and was
  dropped as empty.
- **KLIP** fits each target, zone by zone, on the pixels where it and every one of its references
  hold data, and leaves the zone's other pixels NaN for it (since 2026-11-28, "The masked KLIP fit"
  below).  A run made before takes NaN as 0 in the projection, and a target's NaN pixels come out NaN
  again (`KLIPParams.keep_nan`, the reducer's `keep_target_nan`, on the GPU path too).  Before
  2026-11-21 they came out as minus the PSF model and were combined as data.
- **The bins** are NaN only where one of their own frames is.  Since 2026-11-28 the card bins as the
  CPU does (`klip_gpu.bin_cube`).  Before, it averaged with a matrix whose zeros times NaN are NaN, so
  a pixel NaN in any frame was NaN in every bin.  On frames whose edge moves, as NOMIC's does by up to
  10 px, a run that reduced its clean draws on the CPU and its injected draws on the card compared two
  different reductions near the edge: on a synthetic cube with a moving edge and bins of 2 the two
  images differed by up to 5 times the noise there, and now agree to 4e-5 of it.
- **The combination** takes each sky pixel from the frames that hold data there.  The noise-weighted
  combination, the mean and the median all leave NaN out, and a pixel no frame covers is NaN.
- **The coverage map.**  The run writes `coverage.fits`, the fraction of the frames that hold data at
  each pixel of the final image (`klip.coverage_map`, from at most 180 frames of each partition
  spread over the sequence).  The log gives the radius within which every frame holds data and how
  far some position angles reach.
- **Injections and noise.**  The pixels where fewer than `--min-coverage` of the frames (default 0.5,
  `RunConfig.min_coverage`) hold data join the metric's pixel mask and the sampler's forbidden mask.
  No source is injected there, and no noise sample is taken there.  The noise rings count those
  positions apart (the metric's `coverage_mask`): the small-sample penalty counts only the apertures
  on data, and a ring left with fewer than `min_ring` samples for want of data gives no S/N rather
  than the radial band's.
- **The final grid and the curve** leave out the position angles where the sampler places no source,
  and `contrast_curve.txt` lists, per separation, the position angles settled, tested and laid out.
  The IDL predecessor's curve of Procyon_4 had 12 of 20 at 4.0".

A run that began before these masks resumes without them and leaves its directory as it was.
Frames without NaN change nothing.  The frame tags `generic.quality_tags` computes take the finite
pixels alone.

The IDL predecessor (`reduce_nomic.pro`) set NaN to 0 first and took a pixel that came out of KLIP
exactly 0 as having no data.  Zeros then entered the high-pass near the edge, a pixel off the
detector in the target but on it in some references kept minus the model, and the contrast curve's
noise apertures that were partly off the data stayed in with their zeros.  Here none of that
happens.

### The partitions combined pixel by pixel (`--partition-combine`)

Since 2026-11-28 (a user's note of 2026-11-27) a new run combines its partitions' images with a
weight per partition and pixel (`RunConfig.partition_combine = "coverage"`).  Partition p weighs
`n_p(x) / N_p` at pixel x, the fraction of its residual frames that hold data there, times its own
weight (`--weighting`, equal by default).  With one weight per partition, as before, a partition's
image entered at full weight where only a few of its frames reach, its coverage edge, and on NOMIC's
Procyon_3 and 4 every partition's edge drew a bright or dark line across the combined image.

- **What counts.**  A residual frame has data at a pixel when its residuals, turned north up as the
  derotation turns them, cover the pixel's whole bilinear stencil (`klip.residual_counts`, a turned
  mask of at least 1 - 1e-3).  The frame's own NaN count, and so do the pixels a turn brings in from
  outside the frame and what the masked KLIP fit leaves out.  The edge of the reduction zone does not
  count, and a target KLIP drops is not among the frames.
- **Frames without NaN combine as before**, to the bit, wherever every turn keeps the pixel inside
  the frame.  Where a zone reaches past the frame's inscribed circle, the corners a turn brings in
  count as frames without data, as NaN do.
- **`--partition-combine inverse_variance`** weighs partition p by `n_p(x) / s_p^2`, its frames with
  data over its noise per frame, 1.4826 times the median absolute deviation of its derotated
  residual frames where all of them hold data (`klip.residual_noise`).  It also weights partitions
  without NaN, by their frames and noise.  On the note's Procyon run, with its other changes, both
  rules brought the median 5 sigma contrast to 0.63 of the run's, and inverse variance was the deeper
  in every coverage group (0.83 against 0.87 where at least 0.75 of the frames hold data, 0.47
  against 0.54 from 0.4 to 0.75, 0.65 against 0.68 below 0.4).  The IDL predecessor rejected it
  for its nights (`near2m_pnweights`): an over-subtracted night is quiet and keeps little of a
  source, so 1/sigma^2 lets the weakest night dominate, which a search over each night's k reaches
  often.  So it is not the default.  Each pass, clean or injected, weighs by its own noise, so the
  combination does not depend on which pass finishes first.  The note's prototype took the clean
  pass' noise for the injected one and found the S/N within 0.1 % either way.
- **`--partition-combine scalar`** keeps one weight per partition, as runs made before
  2026-11-28 combine them.  A run keeps the combination it began with on a resume, and
  `--from-idl-setup` takes `scalar`, as the IDL predecessor did.
- **The rest of the run follows.**  The KLIP-FM images take the science frames' weights, the
  per-partition k of `--k-mode scan` combines the partitions with their weights at each k, and the
  verify's subsets of nights and night-STIM map take each night's map
  (`EvalImages.weight_maps`).  The reference images without KLIP (`nosub`, `cadi`) keep one weight
  per partition.  A backend that does not count its frames, such as pyKLIP's or VIP's, combines with
  one weight each, and the log says so once.

### The masked KLIP fit (`--klip-nan-fit`)

Since 2026-11-28 (a user's note of 2026-11-27) a new run fits each target, zone by zone, on P, the
pixels where the target and every one of its references hold data (`RunConfig.klip_nan_fit =
"masked"`, `KLIPParams.nan_fit`).  The basis comes from the references on P, the target is projected on
P, and the residuals are written on P.  The rest of the zone is NaN for that target, and a zone with
fewer than 50 pixels in P (`KLIPParams.nan_min_px`) stays NaN.  Frames without NaN get the same fit as
before, to the bit.

- **Why.**  Zero-filled, as runs made before do (`--klip-nan-fit zero`), a reference's NaN edge enters
  the basis as a step to 0, and a target pixel outside some references' data gets a model biased toward
  0.  On NOMIC's Procyon_3 and 4 (the note's annulus 2, 195-251 px, NaN past the detector in 42 % of
  each frame, edges that move up to 10 px from frame to frame) the image's noise ran 19 % above the
  frame-count model below a coverage of 0.25, and false features reached S/N 4.8 to 5.0 at coverages of
  0.10 to 0.17.  With the masked fit the noise followed the model to 3 % at every coverage and the false
  features went.
- **Every path.**  The per-target path fits a target whose zone holds NaN, in it or in a reference, on
  its own P.  The zone Gram (`--klip-gram zone`) hands such a target to the per-target path, and the
  others keep the Gram.  On the shared basis (`--fast`, or angsep 0 with every frame in reach) the
  references are every basis frame, so each target is fit where it and all of them hold data, the
  targets with the same P on one basis.  For ADI that is the pixels every frame holds, so a zone the
  edge crosses keeps less of itself than on the per-target path.  A searched reference library takes
  its selected frames as the references, `k_scan` fits every number of modes on the same P, and
  KLIP-FM models the planet on the same P.  The card (`klip_gpu.masked_residuals`) forms each such
  target's Gram matrix over P alone, so a run that reduces its clean draws on the CPU and its injected
  draws on the card fits both the same way.  On the synthetic tests the two agree to 5e-5 of the noise.
- **The log.**  Each reduction's notes count the (target, zone) pairs fit on part of the zone
  (`masked_fits`), those left NaN for too few pixels (`masked_short`) and the target pixels with data
  the rule left out because a reference lacks data there (`masked_px`).  A run on frames that hold NaN
  that keeps the zero fill says so once.
- **Coverage.**  A target loses the pixels its references lack, so fewer residual frames reach the
  coverage edge than frames hold data there.  The partitions' weights and the expected noise count the
  residual frames (`klip.residual_counts`), so they follow.  `coverage.fits` still counts the frames.
- `--klip-nan-fit zero` keeps the zero fill, as runs made before 2026-11-28 and `--from-idl-setup` runs
  do, and a resume keeps the run's rule.

### The noise-weighted combination's variance (`--nw-var`)

The noise-weighted combination (`klip.nw_ang_comb`) turns each derotated frame back to the pupil,
takes each pixel's variance over the frames, and weights each frame's pixel by the inverse of it.  It
turned the frames back with NaN as 0 and took the variance over every frame, so where a fraction f of
the frames hold data the variance came out about f times too small and those frames' edge pixels were
weighted up.  Since 2026-11-28 (a user's note of 2026-11-27) a new run on frames that hold NaN takes it
over the frames that hold data there (`RunConfig.nw_var = "data"`).

- A frame holds data at a pupil pixel when its residuals, turned north up and back, cover the pixel's
  whole bilinear stencil (a turned mask of at least 1 - 1e-3).  The variance is
  `sum (A - m)^2 / (count - 1)` over those frames, with `m` their mean.
- The residuals' NaN inside the reduction zone count, as they do for the partitions' weights
  (`klip.residual_masks`), and the zone's own edge does not.  So a zone whose residual frames hold no
  NaN combines as before, to the bit, whatever NaN the frames hold elsewhere.  Where such a zone
  reaches past the frame's inscribed circle, the corners a turn brings in lack data, as NaN do, and the
  rule takes them out.  Until a user's note of 2026-11-28 the rule took the frames' finite pixels,
  which end at the zone's edge too, so one NaN anywhere in the frames changed the image within a few
  pixels of each zone's edges, by up to 1.2 times the image's scatter on RX J0534.
- At the detector's edges the masks are stricter than those finite pixels were.  The derotation fills
  a pixel the NaN reach in part with zeros, so the finite pixels reached about a pixel past the data,
  and those values entered the variance.  On a synthetic cube with moving edges the change moved 3.5 %
  of the pixels away from the zones' edges by more than 0.3 of the image's scatter, at most by about 1.
  Half of those lie below coverage 0.4 and a quarter above 0.6, since each frame's weight at a pixel
  comes from the variance at its own pupil position, which can lie near a detector edge.  Over 12 such
  cubes the image's scatter over its expected noise changed by less than 0.4 % below coverage 0.3 and
  fell by 0.4 to 1.1 % above it.
- A pixel with fewer than 3 such frames takes the median variance of the others.  Before, a pixel
  outside every frame's data had 0, floored at 1e-6 of the median, and the turned variance near the
  data's edge interpolated toward that floor.  Along the zone's own edge it still does.
- The floor, which comes from the variance over every frame, the frames turned back and forth, and the
  weights are as before, and so is every pixel where all the frames hold data.  The KLIP-FM frames take
  the science frames' variance, as before, and the card takes the same rule.  Frames without NaN
  combine as before, to the bit.
- On the note's Procyon annulus it took the median 5 sigma contrast from 0.68 to 0.61 of the run's, on
  top of the partitions' per-pixel weights.
- `--nw-var all` keeps the variance over every frame, as runs made before 2026-11-28 and
  `--from-idl-setup` runs do, and a resume keeps the run's rule.

### The S/N maps' noise map (`--snr-noise`, `--snr-min-coverage`)

The S/N maps (`products.snr_map`) take one noise per radius, the larger of the standard deviation and
the MAD sigma of the matched-filtered image in a 1 px band.  With frames that cover a radius in part,
that noise came from the well-covered pixels, the coverage mask leaving the others out, and was
applied to every pixel of the radius.  On the note's Procyon annulus 1,149 pixels of the clean map read
above 5.  Since 2026-11-28 (a user's note of 2026-11-27) a new run divides each image by its expected
noise over its median before the matched filter (`RunConfig.snr_noise`).

- **The expected noise** comes from the residual frames' counts (`reducer.expected_noise`): `s / sqrt(n(x))`
  for one image of `n(x)` frames of noise `s` per frame, and `sqrt(sum w_p^2 s_p^2 / n_p) / sum w_p` for
  partitions combined with weights `w_p`.  It takes the frames as independent, so it gives the noise's
  shape across the image rather than its level, which the radius' band still sets.  On a synthetic cube
  with a moving NaN edge the image's scatter rose 2.4 times from full coverage to below 0.4, and the
  image over its expected noise stayed within 15 % of flat.
- **The floor.**  Where fewer than 0.05 of the residual frames hold data (`--snr-min-coverage`,
  `RunConfig.snr_min_coverage`) the noise map is NaN and the S/N maps leave the pixel blank.  With the
  masked fit, the note found the only pixels above 5 at coverage 0.00 on the zone's outer edge.
- **Where it goes.**  Each annulus' winner writes its clean image's map (`annulusNN/best_noise.fits`,
  `final_grid/annulusNN_best_noise.fits` for a winner the final grid changed), and the stitches stitch
  their annuli' maps as they stitch the images, `sqrt(sum w_k^2 sigma_k^2) / sum w_k` in a band two
  annuli share (`stitch.stitch_noise`, `klip_stitched_noise.fits`, `klip_stitched_running_noise.fits`).
  The stitched S/N maps, clean and injected, the tile-wise maps (each tile's annulus' own map put in) and
  the live display's S/N cells take them, and the headers say so (`SNRNOISE`, `SNRMINCV`).  The search's
  score, the verify and the contrast curves measure their noise in rings as before.
- `--snr-noise off` keeps one noise per radius alone, as runs made before 2026-11-28 and
  `--from-idl-setup` runs do, and a resume keeps the run's choice.

### A finished run under the new rules

A run made before 2026-11-28 keeps one weight per partition, the zero-filled fit, the variance over
every frame and one noise per radius, on a resume and on a reread.  `rereduce`, `elect` and `rescore`
take `--partition-combine`, `--klip-nan-fit`, `--nw-var`, `--snr-noise` and `--snr-min-coverage` for their
own reductions and products, as they take `--stitch-blend`, and leave the run as it is:

```
klip-tpe rereduce --run-dir RUN --partition-combine coverage --klip-nan-fit masked --nw-var data --snr-noise on
```

## A finished run's winners on other frames (`klip-tpe rereduce`)

`klip-tpe rereduce --run-dir RUN` reduces each annulus' winning configuration again and
writes the final products beside the run, in `<run>_rereduce/` (or `--out`).  The frames are
what the command line types (`--cube-name`, `--drop-frames`, `--subtract-sources`,
`--subtract-line`, `--inject-sources`), and for each option it leaves out, what the run was
made on.  A typed subtraction replaces the run's as a whole, and so does a typed
`--drop-frames` list.  `--drop-frames none` reduces every frame of a run that dropped some.
So a line subtracted, planets added, or a bad frame left out cost one reduction per annulus
and kind instead of a new search.

* Each winner is reduced clean, and with the injections of the final verify's calibration
  block: by default the winners' validation injections, as in the run.  For a run made since
  2026-11-03 that is all of them in every annulus' injected reduction, and for a run saved
  before, each annulus' own (the final stitch's injections, above).  `--stitch-injections all`
  or `own` overrides the run's.  `--verify-sources FILE` (rho, PA and contrast per line) puts
  those in instead, all of them into every annulus' injected reduction, each listed under the
  annulus whose tile holds it.
* The tiles are stitched with the run's weights (`final_results.json`), its pads and its seam
  patching.  On the run's own frames the products are the run's, to the bit.
  `--overlap-pads` and `--no-overlap-pads` override the run's pads between overlapping annuli,
  and the stitch is then not the run's.
* It writes `klip_stitched.fits`, `klip_stitched_snr.fits`, the injected and per-night
  stitches, the tile-wise S/N maps, `klip_stitched_params.txt`, `stitched_verify_report.txt`
  and `tile_verify_report.txt` (not with `--no-verify`) and `rereduce.json`, the record of the
  frames, the weights, the injections and the pads.
* The run directory is only read.  An output that already holds a re-reduction is refused
  unless `--overwrite` is given.
* On the run's own frames it verifies a finished run again with the current verify.  Since
  2026-10-20 each injection's noise ring leaves out the other injections, and the report says
  so above its calibration block.  Since 2026-10-24 Path A (the combined S/N and FAP of the
  candidates and the injections, and the limit tables) is measured on the stitched images,
  `klip_stitched.fits` and `klip_stitched_inj.fits`, rather than on the mean of the per-night
  stitches, and the report adds TABLE 3, each injection's contrasts solved on its own image.
  The candidate list measures its S/N there too.  Since 2026-11-01 every S/N of the verify is
  the search's under the run's rules, the pixel mask included (the noise rings, above), for a
  run made since then.  A run saved before keeps its own verify, and `--verify-snr search`
  gives it the new one.
* `--known RHO PA` puts a position into the verify as a candidate, a planet added with
  `--inject-sources` say, and keeps it out of the noise apertures.
* `rereduce.json` lists the data it read (`inputs`): each file of `--cube`, `--angles`, `--psf`
  and `--ref-cube` with its SHA-1, each `--root`, whether this command typed it, and whether the
  run's own command line (the run registry) names it.  Files typed that the run's command line
  does not name, or all those typed where the registry holds none, name the frames in the log,
  the verify report's header and `frames`, which said "the default frames" of other files until
  2026-12-15 (a user's note of 2026-12-14).

From Python, `Runner.resume(run_dir, reducer, objective, sampler, same_frames=False)` with the
edited reducer, then `runner.rereduce(out_dir, verify_sources=..., stitch_injections=...,
overlap_pads=...)`.

## Interruptions

The run checkpoints after every evaluation, every validation trial, every post-annulus hook
and every param_verify reduction; `klip-tpe resume --root ... --nights 1 2 3 4 5 6` (`--run-dir` defaults to `last`, the newest run under
`<root>/comb/opt`; give a directory to pick another) or the script's `resume` continues exactly where it stopped.  `klip-tpe extend --n-iter ...`
reopens a finished annulus with a larger budget (IDL `extend_ann`).

A Ctrl-C ends the run after the reductions in flight.  klip-tpe's own workers, the panel process and
pyKLIP's pool workers ignore it, so none of them dies with a task half done, and the run's main thread
takes it alone.

The checkpoint also survives a crash of the machine.  Each write is fsynced before its
rename, and the directory after it, and the save before the newest stays beside it as
`checkpoint.prev.json`.  `results.jsonl` and `results.txt` reach the disk before the
checkpoint that counts their lines, and so do the products of a finished annulus or hook
before the checkpoint that records them.  After a crash, `resume` takes `checkpoint.json`, or
`checkpoint.prev.json` when the crash left `checkpoint.json` empty or missing.  It cuts any
half line off the end of `results.jsonl` and `results.txt`, and the run ends where it would
have ended without the crash.  A resume reads every `checkpoint*.json` in the directory and
takes the one furthest along, so a backup copy such as `checkpoint.bak.json` is used when it
is the newest.

A trial's record goes into `results.jsonl` as the trial enters the history, and the checkpoint
after a new best's images and the trial's image files, so a run stopped in between leaves a record
the checkpoint does not count.  A hard kill leaves those of the seconds since the last routine
write too.  The resume runs those trials again.  Since 2026-12-11 it first moves those lines to
`results_superseded.jsonl`, and `results.txt`'s to `results_superseded.txt`, with a line in the
log, so `results.jsonl` holds each trial once (a user's note of that date, whose `results.jsonl`
held one evaluation twice).  Under `--batch auto` or the cards' lanes the trial a resume runs at an
index can differ from the one set aside, and the resume's is the one in the run's history.  The cut
falls after the checkpoint's last evaluation, found in the file, since a resume before then left a
repeat that makes the file longer than the checkpoint's count.  Lines after it that are not records
of the checkpoint's annulus or a later one stay where they are, and so does everything when the
file does not hold that evaluation.  In a file from before then, the readers keep the first
record of a repeated index, and count the repeats that hold another trial than that record, by
its point, last draw and contrast.  An index 0 logged twice, the same trial, by a run stopped
between its first record and the checkpoint after it, is one of those repeats, not a
re-calibration's restart.  `python scripts/dedup_results.py RUN_DIR` reports them without changing
anything, and `--in-place` drops the repeats once the run has finished.

## Reproducing a run from its records (`klip-tpe reproduce`)

Under `--batch auto` the trials in flight move with the machine's timing, and so do TPE's proposals,
so a run's seed alone no longer gives the run.  The same holds under the automatic card share, which
moves with the times it measures.  `klip-tpe reproduce` reproduces such a run from its records
instead, into a directory of its own, `<run-dir>_reproduced` unless `--out` names another:

```
klip-tpe reproduce --run-dir /data/comb/opt/run_20261129_101500
```

The data arguments come from the run's record, as for `resume`, and its cards from `card.json`,
which the reproduction only reads.  Each annulus' calibration comes from
`annulusNN/calibration.json`, each search trial's configuration, draws and cards' shares from
`results.jsonl`, and the re-calibrations from where the run's histories restart, so the run's trials
are reduced again as they were made.  Each trial goes where its record says it went: a whole trial to
the card it records (`trial_card`, -1 for the CPU workers), and a trial without one with its injected
draws shared out.  A run whose placement a resume changed is so reproduced trial by trial.  Until
2026-11-30 every trial took the run's last placement (a note from the GitHub agent of that date).  The generator's state at the end of each annulus' search comes
from `rng_states.jsonl`, which runs write since 2026-11-29, or from the first validation candidate's
`annulusNN/val_cand01.pkl` in a run made before.  The validation, the election and every stage after
them then draw what the run drew.  The reproduction keeps the run's last number of trials in flight,
fixed (`--batch` sets another), which changes no result.

Each reproduced score is checked against its record, and each annulus' winner against its
`winner.json`.  The log ends with two lines an annulus, such as `reproduce: annulus 1: 3000 trials,
3000 scores as recorded (3000 to the bit, largest difference 0)` and the winner's, then `reproduce:
the run reproduced as recorded`, and `reproduce_report.json` keeps the comparison.  On the machine
and the cards the run was made on, with the same code, the scores agree to the bit.  On another
machine, or without the card, they differ by about 1e-5 of the noise, as a run with a card does from
one without, and a near tie among the validation's candidates could then elect another winner, which
the report says.  An interrupted run is reproduced as far as its records go, its last annulus'
search without its validation.  A run extended with `klip-tpe extend`, or one that injects a fixed
set of sources, cannot be reproduced yet.  A reproduction that is stopped starts again in a new
directory, and `resume` refuses its directory, whose checkpoint names the run it reproduces
(`reproduce_of`).  The name `replay` was taken: `klip-tpe replay` re-scores an IDL run's
configurations.
From Python the reproduction is `Runner.reproduce(run_dir, out_dir, reducer, objective,
sampler).run()`.

## While it runs

* `steps/stepNNNN.png` — the live panel (also `--show` for a window); `annulusNN/eval_NNNN_panel.pdf` every 10 evals.
  A PDF due while a panel is still being drawn goes with the next panel drawn, so the run never waits for one,
  and `klip-tpe render --run-dir RUN --pdf-every 10` draws them all afterwards.  The PDF every 200 evaluations
  (`--pdf-force-every`) and each annulus' last are drawn even then, so a run faster than its PDFs still has those.
* `results.txt` mirrors IDL's `optimize_tpe_results.txt`; `annulusNN/evalNNNN_setup.txt` per evaluation.
* `klip_stitched_running*.fits` every 10 evaluations.
* `klip-tpe compare --idl-run <IDL run dir> --out cmp ...` replays a running IDL run through Python (for cross-validation against the IDL original).
* A draw without a score says why on its line, as in `draw 3/5 score=failed (clean S/N NaN (inside the inner guard))`,
  and `results.jsonl` keeps the reason (`meta['why']`, a trial's draws in `meta['draw_why']`), as do
  `calibration.json` (`why`) and `validation.json` (`trial_why`).  A failed draw does not count toward its
  trial's mean.  The log warns once per annulus when a tenth or more of at least 20 draws have failed, and
  the end of each search gives the count with the commonest reasons.

## Afterwards

`klip-tpe plots --run-dir <dir>` regenerates every figure and book; `klip-tpe render --run-dir
<dir> [--every 10]` draws the step panels again from the saved per-eval crops -- every one,
including those the live display skipped -- into `<dir>/steps_rebuilt/` with its own movie,
leaving the live `steps/` alone (`display.render_steps` from Python).

## Re-scoring a run on other frames

Every trial is the mean of `n_remeasure` fresh injection draws, and the run keeps all of them:
`results.jsonl` records each draw's sources and raw score (`meta['draw_sources']`,
`meta['draw_raw_scores']`), and each annulus' `validation.json` keeps its trials' sources
(`trial_sources`).  The positions cannot be re-drawn from the seed on another processing of the
same data -- the sampler's forbidden sectors come from the frames' rolls and dead zones -- so
re-score from the record instead:

```python
runner.replay_draws(recorded)        # recorded: [[(rho, theta), ...], ...], one list per draw
rec, inj, clean = runner.evaluate(x, "replay")
```

or, for a library ablation, `scripts/library_ablation.py ... --draws-from other/library_ablation.json`.
`run_setup.json` says which frames a run used (`reducer.partitions.<id>.frames`: files,
pipeline version, pixel scale, repaired hot pixels).

## Candidates scored on the stitch (`klip-tpe rescore`)

A search scores each annulus on its own image, while the paper measures the stitch, where an
annulus' sources also take its neighbors' residuals.  On NEAR2's runs the two disagreed inside
about 1.3", and runs of the same setup differed by up to 2.5 times there on the stitch (NEAR2's
notes of 2026-11-06 to 11-09).  `klip-tpe rescore` scores candidates for annuli of a finished
run, the base run, on its stitch, with the other annuli at its winners.  The candidates are the
winners and the validation's entrants of the base run and of other runs of the same frames,
annuli and search space (`--entrants-from`), and with `--top N` the best N of each history.  It
is the first piece of `refine`, whose scoring it is.

* Each annulus gets `--draws` common draws (default 50).  A draw puts the run's number of
  sources in the annulus' tile and in the tiles on either side, placed by the run's sampler, the
  tiles' sources at least the sampler's 2 FWHM apart.  The tile with the most sources goes first,
  and a draw that finds no place starts again.
* Narrow tiles can leave no room: on NEAR2's s7, a pair 180° apart in a tile 4.7 px wide has to
  clear the inner tiles' sources by 2 FWHM, 12.8 px.  An annulus whose draws find no place falls
  back to 1.5 FWHM, then to one source in each neighbor's tile, its own tile keeping the run's
  number.  `--sources-per-tile N` (at most N in each tile) and `--clear-fwhm F` set the rule
  instead.  The log and `rescore.txt` say which rule each annulus' draws used.  The scoring
  leaves every source's neighbors out of its ring under any rule.
* An annulus whose draws find no place under any rule stops with the reason, and the re-score
  goes on with the next.
* Each tile's sources are at the contrast that gives the base winners a median S/N of 5 to 8 on
  the stitch (`--target`).  The contrast is found on 8 draws of that tile alone (`--n-cal`), from
  the run's contrast, in up to 4 steps.
* The annuli whose zones a tile's sources reach are reduced with them, the base winners for the
  neighbors and the candidate for the annulus scored.  Each tile's sources go in on their own
  (`--tiles apart`, below), or with `--tiles together` all of a draw's sources at once, as the
  final stitch reduces every annulus with every source.  The other annuli take the base
  winners' clean images, which the sources do not reach.
* The injected stitch is built as the final stitch builds it, with the run's tiles, pads, weights
  and flattening.  Each source is measured as the stitched verify measures it.  The seam patches
  go into the clean stitch only, which the sources are not measured on.
* `rescore.txt` lists each annulus' candidates by their median S/N over the draws, with its
  16-84 %.  Beside it are the paired difference from the base winner (the mean and its standard
  error) and the share of draws where the candidate reads higher, both for all the draw's sources
  and for the annulus' own tile.  `rescore.json` holds the draws and every source's S/N.
* The runs are only read.  The re-score writes to `--out` (default `<run>_rescore`), and started
  again on that directory it resumes.  `--plan` counts the candidates and the reductions and
  makes none.  `--card` lets the injected reductions go to the card workers.

```
klip-tpe rescore --run-dir runA --entrants-from runB runC runD --annuli 1-7 --no-overlap-pads --plan
```

A run stitched with `--no-overlap-pads`, as a `rereduce` made it, takes the same flag here, so
the candidates are scored on the stitch its campaigns used.

### Tiles apart or together

Each tile's contrast is set with its sources alone, and the inner tiles' sources are brighter.
On NEAR2's s7, tile 2's sources were 7 and 28 times as bright as tiles 3 and 4's.  With all of
a draw's sources in each reduction, s7's winner read 3.47 and 1.77 in tiles 3 and 4 of annulus
3's draws, against the calibration's 5 to 8.  The bright sources' residuals, and the KL modes
they take, reach the faint ones.

* `--tiles apart`, the default for a new directory, reduces each tile's sources on their own.
  The annuli they reach are reduced with them alone, they are stitched on their own, and they
  are measured there, as their contrast was set.  The candidate is reduced once for each tile
  whose sources reach its zone, about 3 times as often as together for an annulus between two
  others.  A tile whose sources do not reach the candidate's zone reads the same for every
  candidate and is measured once.
* `--tiles together` puts all of a draw's sources in each reduction, as the re-score did
  before.  A directory started before 2026-11-11 keeps it.
* `rescore.json` gives each candidate's statistics for each tile (`tiles`), and `rescore.txt`
  the base winner's median S/N in each tile.

### A composite base

`--base-winners FILE` takes other configurations as the base winners of the annuli it lists.
They serve in the stitch, the neighbors' reductions, the calibration and the paired
differences, and the base run's own winner of those annuli enters as a candidate.  One line per
annulus:

```
# annulus  run                  eval (from 0, as rescore.json counts)
1          run_20261107_074404  4999
3          run_20261106_114808  9414
```

* The run is a directory, the base run, a run of `--entrants-from`, or a run beside the base
  run.  The evaluation counts from 0, as `rescore.json` does.  `rescore.txt` and
  `results.txt` count from 1.
* Each line's run is checked against the base run's annuli, search space and frames.  The log
  names what the line found: the validation's entrant, the winner, or a configuration of the
  history.
* `--candidates FILE` takes the same lines.  Only those candidates enter, with each annulus'
  base winner, and an annulus without a line scores its base winner alone.
* `rereduce --base-winners FILE` reduces the composite with the run's verify injections,
  weights, tiles and pads, into `<run>_composite` (or `--out`).  Its stitch, S/N map and
  verify then pair with the run's.  A line's pick takes the place of the base run's final-grid
  winner too.  Until 2026-12-15 an annulus whose winner the base run's final grid had changed
  kept that record, so the seam patch reduced the final grid's winner and
  `klip_stitched_params.txt` and the headers gave its score (a user's note of 2026-12-14).
* A re-score directory keeps its base winners, tiles mode and draws, and since 2026-12-15 the
  binning's rule for a short last bin (`--bin-tail`).  Started again with others, it refuses and
  asks for another `--out`.

### Draws from another re-score

`--draws-from DIR` takes DIR's draws, the rule they were placed by and DIR's contrasts, without
a calibration, and the first `--draws` of each annulus (default all).  DIR has to be a re-score
of the same base run, and the tiles mode defaults to DIR's.  Each annulus' base winner is then
compared with DIR's on the same draws: the paired differences of their per-draw medians for all
of a draw's sources and for each tile, in `rescore.json` (`against`) and in `rescore.txt`.

On the same base and tiles mode the comparison is 0.  With a composite base it shows whether
the chosen winners' gains hold together.  With `--tiles apart` on a directory scored together,
it shows how much the tiles took from each other:

```
klip-tpe rescore --run-dir runA --draws-from runA_rescore --tiles apart --candidates picks.txt --out runA_apart
klip-tpe rescore --run-dir runA --draws-from runA_apart --base-winners picks.txt --candidates picks.txt \
    --out runA_composite_rescore
klip-tpe rereduce --run-dir runA --base-winners picks.txt --no-overlap-pads
```

## The final-image grid (`--final-grid`, `klip-tpe elect`)

A search scores each annulus on its own image, and the validation elects each winner there.  The
paper measures the stitch.  The final-image grid, a stage after the searches that is on by
default, elects each annulus' winner again on single injections measured on the stitch, and reads
the run's contrast curve there (NEAR2's note of 2026-11-16).

* **The grid** is the same for every run of a setup.  Each tile has an odd number of separations,
  at least 3, at the middles of equal radial bands no wider than `--fg-step` FWHM (default 1), so
  one lies near each edge and one at the middle.  Each separation has `--fg-pa` position angles
  (default 12), turned from one separation to the next by the golden fraction of the step.  No
  point lies in a known companion's keep-out or where the run's sampler places no source, such as
  a forbidden sector or its mask.
* **Each point holds one source.**  Every annulus whose part of the stitch lies within 1 FWHM of
  the point is reduced with it, and the others take their clean images.  The matched filter
  weighs 1/16 of its peak at that distance, so an annulus farther away cannot move the reading.
  The stitch is built as the final stitch builds it, and the source is measured as the stitched
  verify measures it (Path A).
* **Each tile's contrast** is set once, so that the validation's winners read a median S/N of 5
  to 8 on 12 of its points.  It starts from the run's contrast scaled by its winner's S/N.
* **The election.**  For annulus k each finalist, a configuration its validation scored, goes
  into slot k with the other annuli at their current winners.  It is read on the points within
  `--fg-cover` FWHM (default 0.5) of annulus k's part of the stitch, tile k's points and the
  nearest of its neighbors'.  The other annuli's reductions are made once and shared by the
  finalists.  A finalist replaces the winner when its mean paired gain over the winner exceeds
  `--fg-z` (default 2) times its standard error.  The first sweep goes inner to outer and the
  second back, and the election stops sooner once a sweep changes nothing (`--fg-sweeps`).
* **The held-out check.**  Each changed annulus' new and old winners are read again on the
  curve's grid at the same contrasts, the other annuli at their elected winners.  The election
  picks the largest of several noisy means, so its own gain runs high, and the gain on points it
  did not read is the honest one.
* **The curve.**  The elected winners are read on the curve's grid, the election's turned by half
  a position angle step, each point's contrast stepped to S/N 5 as the contrast grid steps it.
  It is read with the contrast grid's S/N, the IDL predecessor's aperture photometry by default,
  and `--fg-curve path_a` reads it with the stitched verify's.  The curve has several separations
  per annulus and becomes the main section of the run's `contrast_curve.txt`, in place of the
  per-annulus grids.
* **The seam line.**  Each annulus gets the curve near each tile edge over its middle, in the
  log, in `final_grid/curve.txt` and in `contrast_curve.txt`.  A ratio above 1 at a seam is a
  curve shallower at the edge than at the middle.  Inside 0.8" that ratio holds the curve's own
  slope, so the seam steps read every point over a polynomial of degree 3 in log separation and
  log contrast fitted to the whole curve (`final_grid.seam_steps`).  Each annulus gets its inner,
  middle and outer points over the fit, and the step from its outer edge into the next annulus'
  inner edge.  A smooth curve reads 1 everywhere, and a tile 30 % worse than its inner neighbor
  reads a step of 1.25 on a synthetic power law, since the fit takes a little of the jump in.
* **The products take the elected winners.**  An annulus whose winner changed gets that winner's
  images in `final_grid/annulusNN_best_*.fits`, its parameters in `klip_stitched_params.txt` and
  its record in `final_results.json` (`final_grid`, with the configuration).  Its annulus
  directory keeps the validation's winner and its products, and its `winner.json` gets the stage's
  record too, `changed` or not, so it no longer says `final_grid: null` after the stage ran.  A later
  resume, `rereduce`, `fit-chain`, the re-score and other runs' finalists take the elected winner.
  From a script, `AnnulusResult.final_config`, `final_label`, `final_score` and `final_image_path`
  give the elected winner's configuration, a line naming it, its validated score and its image, as
  tutorial 03 prints them.
* **It replaces the validation's final round.**  A run with the stage on leaves `--n-final` to
  it, and the log says so.
* **Its reports** are `final_grid/election.txt` (each sweep's finalists with their mean S/N and
  paired gain, and the winners), `election.json`, `curve.txt` and `curve.json`.  Its readings go to
  `final_grid/state/readings.jsonl`, so a run resumed during the stage, or finished again after an
  `extend`, reads them back instead of reducing again.
* **Its progress** goes to `final_grid/progress.json` after each step, each tile's calibration, each
  annulus' election, each held-out check and each wave of the curve, and to the live display, which
  draws `steps/final_grid.png` from it (`docs/DISPLAY.md`).  `heartbeat.json` names the step as
  `final grid: sweep 1 of 2, annulus 5: 267 of 516 reductions (10 min)`, and `klip-tpe view` shows it.
* `--final-grid off` skips it.  A run saved before it existed resumes without it, and so do
  `--opt-width` and k-scan runs.

The election costs each annulus' finalists times its points, plus the shared reductions.  For
s7's tiles, 4.7 px wide against a FWHM of 6.4 px, an annulus between two others reads 84 points
without pads between overlapping annuli and 108 with them, so 25 finalists cost about 2,300 to
3,100 reductions an annulus a sweep.  A wave of the curve costs 1,200 to 1,400, and the curve
takes 4 to 8 waves.  An annulus whose neighbors did not change is elected again from the readings
already made.  The log gives the counts before the stage starts.

### On finished runs (`klip-tpe elect`)

`klip-tpe elect` runs the stage on a finished run.  `--entrants-from` adds the finalists of
other runs of the same frames, annuli and search space, their winners and their validations'
entrants, each configuration once.  It writes to `--out` (default `<run>_elect`), and started
again on that directory it resumes.  After the election it reduces the elected winners with the
run's verify injections, weights and tiles, as `rereduce` reduces a composite, and writes the
stitch, its S/N maps, the stitched verify and a `contrast_curve.txt` with the stage's curve to
`--out`.  The runs are only read.

```
klip-tpe elect --run-dir s7 --entrants-from s7b s7c s7d s7e s7f --no-overlap-pads \
    --stitch-injections all --z 3 --plan
klip-tpe elect --run-dir s7 --entrants-from s7b s7c s7d s7e s7f --no-overlap-pads \
    --stitch-injections all --z 3
```

* **The stitch read.**  `--overlap-pads` and `--no-overlap-pads` set the pads between overlapping
  annuli for the election, the curve and the products, as `rereduce` takes them, and the run's
  own pads are the default.  A run saved with pads and whose campaigns stitch without them, such
  as s7, takes `--no-overlap-pads`, or the election chooses winners for a stitch the paper does not
  use.  On s7 the pads leave tiles 2 to 6 only 0.66 px of their 4.66 px unblended.  The plan, the
  log and `election.txt` name the pads read.  `--stitch-injections` sets which validation sources
  the products' injected reductions hold.  The election and the curve put each point's source in
  every annulus that reads it, whatever it says.
* **`winners.txt`** lists every annulus' winner, one line each, the annulus, the run's directory
  and the evaluation, as `--base-winners` reads them.  Campaigns re-reduce the elected winners from
  the base run with it, and their own verify sources:

  ```
  klip-tpe rereduce --run-dir s7 --base-winners s7_elect/winners.txt --no-overlap-pads \
      --stitch-injections all --verify-sources FILE --out s7_elect_campaign
  ```

  The elect directory holds no run, so `rereduce --run-dir s7_elect` cannot resume it.  Every
  annulus is listed, so the composite does not depend on the winners the base run itself took.
* `--finalists N` keeps each run's winner and its N - 1 best by validated score, per annulus.  Six
  runs of 25 entrants each give an annulus about 150 finalists, six times the cost of one run.  The
  validated score is a poor guide to the stitch inside 1".  In NEAR2's six-run re-score of s7 the
  best candidates of annulus 1 ranked 17th and 24th of 25 in their runs' validations, so a cut by
  it can drop the winner.  Where the time allows, all finalists and a stricter `--z` are the safer
  choice.
* `--no-products` stops after the election and the curve.  `--card` lets the injected reductions
  go to the card workers.

## Frame rotation: scipy or OpenCV

Every reduction rotates its frames, bilinearly as the IDL predecessor does with `rot(/interp)`:
the derotation and three rotations per frame in the noise-weighted combination.  OpenCV's
`warpAffine` does it about 5 times faster than scipy's `map_coordinates` on a 150 x 150 frame.
On a synthetic sequence of 800 such frames a reduction took 17 % less time at bin 5 and 31 %
less at bin 20, and about 2 % less unbinned, where KLIP itself takes the time.

On the NEAR2 data (2026-11-10, commit 09586ae, OpenCV 5.0.0 against scipy 1.18.1, one command
and seed), 290 paired startup evaluations had identical parameters, and their scores differed by
6.5e-6 at the median.  The nine that differed by more than 1e-3 were all in one annulus, where a
calibration trial read S/N 8.84 against 8.87 and moved the calibrated contrast 0.29 %.
Identical configurations reduced in 0.75 to 0.78 of scipy's time, and a full run of 100,079
evaluations with OpenCV reached 5-sigma contrasts within the seed scatter of the scipy run's.

* `--rotate auto` (the default, or `KLIP_TPE_ROTATE=auto`) rotates with OpenCV when it is
  installed and samples where scipy does, else with scipy.  OpenCV 5 agrees with scipy to
  float32 rounding.  OpenCV 4 rounds the sample positions to 1/32 px (0.5 % of a peak), fails
  the check made at the first rotation, and leaves scipy in charge.
* `--rotate scipy` and `--rotate opencv` choose.  OpenCV asked for and not usable falls back to
  scipy with a warning.
* `pip install opencv-python-headless` (or the `[fast]` extra) installs OpenCV 5.
* A new run records its library (`RunConfig.rotation`, `rotation` in `run_setup.json` with the
  version), and a resume, `extend`, `rereduce`, `rescore` and `render` keep the run's.  A run
  recorded before 2026-11-10 rotated with scipy and keeps it.
* klip-tpe sets OpenCV to one thread, since it runs the frames on threads of its own.  The test
  suite rotates with scipy, and `tests/test_rotation_backend.py` checks that the two agree.

## Knowing what is running, and getting a run back

A run is a long-lived process that outlives the terminal it was started from, and a
campaign accumulates several. Three commands cover the whole lifecycle.

```bash
klip-tpe runs                      # what exists, what is actually running
klip-tpe runs --stop-stale         # clean up strays
klip-tpe resume                    # restart the newest stopped run, no arguments
```

`klip-tpe runs` lists every run it knows about with its real state — taken from the
operating system and the run's own files, never from the bookkeeping, so a stale record
can never claim a run is alive:

```
run                  state       evals  last write  procs  annulus
------------------------------------------------------------------
run_20260912_160024  running      6761         12s      8  1
run_20260912_104108  orphaned     1204        19.4h     10  1
```

* **running** — processes, and writing.
* **stalled** — processes, but nothing written for a while. Worth a look.
* **orphaned** — processes, but writing stopped long ago. These are workers left behind by
  a parent that died; `--stop-stale` removes them.
* **stopped** / **finished** — no processes; `finished` means the run completed.

`--root <data root>` also picks up runs started before this version, or by someone else.

A resume without `--root` takes the data root, and the other options the reducer needs that its
command line does not type, from the newest record of the run that carries a root.  A run started
through a wrapper records the wrapper's command line, such as `linked.py --link bin filter -- near
...`, and the resume finds the subcommand past the wrapper's options (`cli._record_command`).  Until
2026-11-30 it took the first word after the program for the subcommand, so such a record never
parsed, nothing came from it, and argparse printed its usage on stderr two more times with every
resume (a user's note of 2026-11-30).  A record that still does not parse is passed over quietly.

A process counts as part of a run when it runs klip-tpe and one of its arguments resolves to
the run's directory, a relative one against the process's working directory, or when the
registry recorded its pid for the run and its command line still ends as recorded (a run a
script started, or a bare `klip-tpe resume`).  The processes a run forks count with it.  Since
2026-11-25 nothing else does (a note from the NOMIC archive session of that date).  Before, any
command line that held the run directory, or only its name, and `klip_tpe` counted, so a
`tee -a .../klip_tpe/run_a.log` in the resume's own pipeline blocked the resume, an analysis
script given the run counted as running it, and a run of the same name in another folder claimed
the other's processes.

`klip-tpe runs --stop PATH` stops that run alone.  A bare name stops the one run of that name,
and where runs in several folders share it, they are listed for a path and none is stopped.

One writer per run is enforced by a lock.  A run takes an exclusive `flock` on `run.lock` in
its directory before it writes and holds it to its end, and a second process that would write
the same run, a resume included, is refused.  `klip-tpe extend` holds it the same way, and puts the
run on the record and keeps its heartbeat stamped as a run does, which it did not before
2026-12-01 (a user's note of 2026-12-01).  The kernel drops the lock when the process ends,
so a crash leaves none behind.  `flock` is reliable on a local disk, so check it before relying
on it over NFS.  `klip-tpe resume` refuses a run whose lock another process holds, or whose
processes the scan finds running.  The commands that read a run and look it up the same way
(`rereduce`, `rescore`, `elect`, `extract`, `render`, `fit-chain`) make the same check and write
nothing in its directory: they open `run.lock` read-only and try a shared lock, which fails while
a writer holds it.  A run that finds the lock taken tries again for half a second, so such a check
never refuses it.

### Resume needs nothing

Every run records its own command line when it starts, so:

```bash
klip-tpe resume
```

finds the newest stopped run and restores the data root, the night list and the rest from
that record. Anything you pass explicitly wins over the record, so
`klip-tpe resume --workers 4` changes the worker count and nothing else. It refuses to
resume a run that is still going, rather than putting two writers on one directory.

Runs checkpoint after **every** evaluation, so an interrupted run loses at most one.  With
`--batch-mode sync` they checkpoint after every batch, and an interrupted run repeats that
batch.

### The live window

`--show` opens a window in the optimizer's own process. The panels are drawn by a process of
their own and the window only blits a finished panel, but the blit still belongs to the main
thread, so
a very long evaluation can leave it unrepainted (on macOS the system marks the process
unresponsive after about two seconds and stops compositing it — the run is unaffected, the
picture is just stale).

For a window that cannot be starved, run the viewer as its own process:

```bash
klip-tpe view                                  # newest run
klip-tpe view --run-dir <dir> --once           # status only, no window
```

It watches the panels the run writes to `steps/` and shows whichever is newest. While an annulus
calibrates its injection contrast, before the search draws anything, the newest panel is the latest
calibration trial's clean and injected pair. After the search it shows the final grid's panel as
the stage goes, and once `final_results.json` is written the finished run's, the final S/N map and
the final contrast curve.  A run without the display, or one from before 2026-12-14, has none of
the two, and the viewer draws them from the run's files (`final_grid/progress.json`, the products).
It can be attached to and detached from a run that is already going, and it is read-only.

Under the panel, and in `--once`, a line says what the run is doing, from `heartbeat.json`: the
part of the run and its step, the evaluation count, the rate during the search, and the ages of
the heartbeat and of the newest panel.  `--once` adds the final grid's progress:

```
  run_name   |   final grid (55m so far): sweep 1 of 2, annulus 5: 267 of 516 reductions (10 min)   |   eval 32609 (annulus 6), the last 1.2h ago   |   heartbeat 3s old   |   panel 2m old
  final grid: 6 of 6 tiles calibrated  |  sweep 1 of 2: 4 of 6 annuli elected, no winner changed so far  |  the curve not begun
```

The heartbeat is stamped every few seconds by a thread of the run, so a fresh one proves the run
alive through hours that write no evaluation and no panel, as the final grid's do.  The line says
the run may have stopped only when the heartbeat is more than 30 s old and the run did not finish.
Before 2026-12-14 it said so of any run whose `results.jsonl` was 5 min old, and a run in its final
grid read as stopped (a user's note of that date).  A run without a heartbeat keeps that rule.
