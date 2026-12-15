# The live display and the products

Everything klip-tpe shows while it runs and writes when it is done, cell by cell and
file by file.  The panel and the product set are those of the IDL optimizer
(`near2m_show`), so IDL users find the same layout.

## The live panel

![panel](img/step_display.png)

Black window, 1850 × 990 px (`window_scale` shrinks it, and `show="inline"` puts it in a
Jupyter output cell).  The window keeps that size for the whole run.  On a screen too small
for it, the window opens at the largest size that fits, and the log says so.  The size is
fixed before the window first appears, so Tk, Qt and GTK windows cannot be resized, and the
window manager does not maximize them.  The panel is drawn pixel for pixel on the screen's
own pixels, at the window's size, so the text stays sharp on a 2× or fractionally scaled
screen and the images keep their shape.  On a GNOME Wayland desktop (Ubuntu, remote-login
sessions included) a Qt or GTK window draws its own frame, and GNOME maximizes such a
window on a double-click of that frame whatever its size limits.  There the window opens
through XWayland, where GNOME's window manager holds its size.  Qt needs `libxcb-cursor0`
for that (`sudo apt install libxcb-cursor0`), and the log says when it is missing.  With
fractional scaling on, the window stays native, because GNOME would enlarge an XWayland
window and blur it.  A double-click can then still maximize the window, and it returns to
its size within half a second.  Tk draws only through X11, so there a Tk window is soft, and
the log says to install PyQt6 for a native one.  `KLIP_TPE_WAYLAND=native` keeps the window native, and
`KLIP_TPE_WAYLAND=x11` sends it through XWayland in every case.  With the macOS backend the
resize control goes when PyObjC is installed (`pip install pyobjc-framework-Cocoa`).  The
run log starts with the klip-tpe version, its git commit and the folder it runs from (the
line `klip-tpe --version` prints).  The live window's line names the backend, the windowing
system and the size (`live window: QtAgg on x11, 1850 x 990 px, fixed size`).  The inline
panel has a fixed size as well, whatever the width of the notebook.  `klip-tpe view` behaves
the same way.  Every evaluation renders one frame (`steps/stepNNNN.png`), on a worker thread
so the evaluation loop never waits for it.

**Top row — images** (KLIP image, σ-stretch, image color map)

| cell | content |
|---|---|
| Ann *i*/*n* Eval *e*/*N* | this evaluation's reduction *with* the injected companions (the "test") |
| Test (No Inj) | the same configuration on the clean cube |
| Best (Eval *b*) | the incumbent's injected reduction.  On an annulus' last frame, the winner's validation trial, its fresh injections circled, titled `Best (Eval b, Validation Trial)` |
| Stitched Best (No Inj) / (With Inj) | the running stitch over annuli done so far + the incumbent, scaled so its noise falls continuously away from the star.  On the run's last frame, the final stitch, `Final Stitch (No Inj)` / `(With Inj)` |

Each cell is stretched from −1 to 5 σ of its own image, the robust σ (1.4826 × the median
absolute deviation).  A stitch puts together annuli whose noise differs severalfold, each from its
own winner, so one σ for the whole stitch shows each annulus' own level.  On NEAR2 (2026-11-15) the
inner tiles were 2.5 times noisier than the outer, and a speckle there read 4.6 σ on the stretch
and 1.7 on the S/N map.  The stitched cells are therefore scaled, three ways
(`--stitch-scale`, `LiveDisplay(stitch_scale=)`, `render_steps(stitch_scale=)`, or
`KLIP_TPE_STITCH_SCALE` in the environment):

* `radial`, the default since 2026-11-23: the stitch times a gain that puts its noise on one power
  law in radius.  The stitch's robust scatter is measured in 2 px rings, the known companions left
  out within 1.5 FWHM, and smoothed by a running median of 5 rings within each annulus, never across
  an edge.  One power law is fitted to all the rings, and each pixel's gain is the power law over the
  smoothed scatter at its radius, within its own annulus.  The displayed noise then falls
  continuously away from the star.  On the five-annulus stitch of a user's note of 2026-11-22, the
  noise just outside each inner edge over just inside it came out at 0.93 to 0.98, where the power
  law gives 0.90 to 0.96.
  The gain changes the relative brightness across radii, so the color bar reads
  `sigma, the Stitch Radially Scaled`.
* `tile`: each annulus' tile over its own σ, the default from 2026-11-15.  The noise then falls
  within each tile and jumps back up at the next edge, a sawtooth (up by 15 to 40 % at three of that
  stitch's four inner edges).  The color bar reads `Each Annulus' sigma`.
* `one`: one stretch for the whole stitch, which shows the real jumps between annuli.

The S/N cells below are the unscaled stitch's in every case.  The tiles' edges come from the
stitch's `EDGES` header.

A known companion is circled on the images, and its S/N is printed on the two clean ones.  It
is measured as the search measures, with the run's matched filter, despike, radial band and
pixel mask.  For a run directory these come from its setup, and the Gaussian of the metric's
FWHM stands in for a measured kernel.

**Second row — S/N maps** of the same five images, their noise without the run's pixel mask
(the disk).  Where the mask leaves a radius fewer than 20 noise pixels, the radius takes its
noise from a band widened past the mask, and the cell names those radii in its lower right
corner.  Circles mark the injected positions
with `raw/corr` S/N: *raw* is the S/N in the injected image, *corr* the clean-subtracted
score (`s_inj − max(s_clean, 0)`) the optimizer maximizes.  The panel title carries the
evaluation's score, `orig / corr`.  A draw scores the median of its sources' values (the mean
of two), and the title names that statistic when a draw has more than one source (`Best Median
S/N`).  Under `--n-remeasure` an evaluation scores the mean of its draws, and the images and
their labels are the last draw's.  The title then says so on two lines (`Test S/N, Mean of 3
Draws` above `orig 6.33 / corr 3.62`), and the cell's top left names the draw shown with its
own score in the labels' `raw/corr` form (`shown: draw 3 of 3, 2.8/1.5`).

**Third row**

| cell | content |
|---|---|
| TPE Convergence | score per evaluation: warm-up / explore gray, TPE blue, local white; SMA20 (green) and SMA50 (yellow) moving averages, dashed = the random-phase SMA20 baseline, the incumbent circled, the vertical dotted line = end of warm-up. The axis starts at 0, or at the lowest score when one is below 0, and a draw bar that reaches below it is cut there and ends in a small triangle |
| S/N Dist | histogram of scores (rotated, shares the y axis) |
| KLIP-FM Model (Best) | the forward-modelled response of the incumbent to its injected companions, and on the finished annulus's frame of the winner to the injections in its best cells (built-in engine only; symlog) |
| Injected PSF (Best) | the injected PSF model of the same injections, derotated to North-up at the data's roll angles, 90 of them at most, on the part of the frame the stamps reach (`injection.injected_model`) |

**Fourth row**

| cell | content |
|---|---|
| Night Inclusion (Color=SNR) | one column per evaluation, one row per partition; a filled cell = partition included, color = that evaluation's score; the axis grows with the evaluations done (single-partition runs show **Parameter Importance**, \|corr\| of each parameter with the score, instead) |
| SNR=5 Contrast (Inj-Calibrated) | the 5σ contrast curve of the incumbent (white), of this evaluation (gray dashed) and the KLIP-FM cross-check (green dashed); validated winners of earlier annuli stay on the plot |

**Right column**

| block | content |
|---|---|
| BEST / TEST | the incumbent's and this evaluation's parameter vectors: separation / PA / contrast of the injections, then each searched parameter, one value when it is global and a value per partition when it has a slot per partition (`[k1 k2 …]`, and past 8 partitions each value once with its count, `14 x11, - x9`), to two significant digits and the correlation cut to 4 decimals (`corr 0.9933`, since the search's cuts lie within 0.990-0.997), the k each partition used (`k used`), and `parts`, the partitions kept without the prefix they share, runs merged, with how many of how many (`g00 g02 g10 g12-g19 (11/20)`). Each line is fitted to its column as measured and cut with `...` when it does not fit. When two columns do not hold the lines, each takes a line of its own |
| S/N Landscape | the corner plot of everything sampled so far (color = score, gray = warm-up, best boxed, current circled); the marginals share the row's axis. With a slot per partition for some reduction parameter it shows one partition at a time, cycling. With global reduction parameters it pools the one landscape (a partition's selection flag alone does not count) |
| Elapsed / ETA(ann) / ETA(full) / Est. total / done / avg / last / 1 done every | wall time so far; time left for this annulus and for the run (remaining evaluations at the current completion rate + measured calibration and validation time per annulus + a reserve for pending re-calibrations); elapsed + remaining; the projected wall-clock finish; a trial's own time over the last 50 trials (`avg`) and for the newest (`last`), `eval` from its dispatch until it was processed and `reduce` until its last reduction was back; the interval between two finished evaluations and the trials in flight (`--batch`), which is the throughput and sets both ETAs |
| Night Effect | per partition: median score with it included (white) vs excluded (gray) |
| S/N vs # Nights | score against the number of partitions kept |
| legend | warm-up / TPE / best / valid / final markers |

The elapsed / ETA text, the two partition panels and the legend are laid out from the corner's
diagonal cells as drawn, each by its whole box (title, ticks and labels included), and shrink to
fit, for 2 to 20 and more partitions and 2 to 9 corner parameters.  The partition panels thin
their tick labels to their widths.  Only the first image cell of each row carries the y axis.

Since 2026-12-15 the titles, axis titles, color bar labels, legend titles and headings of the live
window, the step books and the final grid's and finished run's panels are in title case (a user's
note of 2026-12-14).  Each main word starts with a capital, and a, an, the, and, or, of, at, in, on,
per, to, vs, by, for, with and from stay lowercase unless they come first or right after a colon.
Units (arcsec, px), symbols (S/N, SNR, PSF, KLIP-FM, TPE, eta^2), code names (k_klip, a parameter's
name) and read-outs (`orig 6.33 / corr 3.62`, `n=40`, `TAP = 50%`) stay as they are, and so do
legend entries and the notes inside a panel.  A label held in a variable, such as the partitions'
name, has only its first letter raised (`display._title_word`).  `docs/img/step_display.png` shows
the titles as they were until it is drawn again.

The green header line announces phase changes: `NEW BEST`, `VALIDATION cand c/n trial t/n
median so far …`, `annulus done — VALIDATED winner`, and on the run's last frame `run complete
-- final stitch`.  That frame is the last annulus-done frame with the final stitch
(`klip_stitched.fits`, `klip_stitched_inj.fits`) in its stitched cells.  The running stitch the
annulus-done frame shows is an equal-weight stitch without the seam patches, and on NEAR2 it
differed from the final stitch by up to 0.5 σ beyond 1.44".  During validation the Test cells show
the validation trials.  A trial gets a panel when no panel is being drawn and goes without one
at once otherwise, so validation never waits for the display.  Before the search,
the calibration trials are shown
(`steps/calib_annNN_trialNNNN.png`), preceded by the launch movie when `aliens=True`.

## Products of a run directory

```
run_dir/
  run_setup.json / run_setup.txt      configuration, space, instrument
  pixel_mask.fits                     the metric's pixel mask (the disk), which every ring and map leaves out
  coverage.fits                       for frames that hold NaN: the fraction of the frames with data at each pixel
  results.txt / results.jsonl         one row per evaluation (annulus, index, phase, x, k used, score, raw, wall)
  checkpoint.json                     written after every evaluation -> klip-tpe resume
  checkpoint.prev.json                the save before it (a crash of the machine leaves one of the two)
  card.json, card_shares.jsonl        the cards' settings and placement, and each change of the automatic share
  batch.jsonl                         each change of the trials in flight (--batch auto, resume --batch)
  rng_states.jsonl                    the generator's state as each annulus' search ended, for klip-tpe reproduce
  reproduce_report.json               (klip-tpe reproduce) each score and winner against the reproduced run's
  main_thread_profile.txt             with KLIP_TPE_PROFILE_MAIN=S: where the main thread's time goes
  run.log                             (launcher) the console log
  steps/                              stepNNNN.png live frames, calib_annNN_trialNNNN.png, intro.png
  opt_steps.gif / opt_steps.mp4       the progress movie of the whole run (thinned to <= 400 frames)
  intro_frames/, intro.gif            the launch movie (aliens=True)
  annulusNN/
    calibration.json, calibration_panel.png     contrast calibration ladder
    evals/evalNNNN_{inj,clean}.fits.gz          per-evaluation image crops (render_steps rebuilds frames post hoc)
    eval_NNNN_panel.pdf                         the panel as PDF every pdf_every evaluations (or the next panel drawn),
                                                every pdf_force_every and the last whatever is being drawn
    progress.gif / progress.mp4                 this annulus' movie, rebuilt every movie_every evaluations
    val_candNN_trials.pkl                       validation checkpoints
    validation_panel.png                        the validation stage: candidates x trials
    winner.json                                 the AnnulusResult (winner, validation table, curves, partitions)
    best_inj.fits, best_clean.fits              the winner's images (with / without injections)
    best_*_partitions.fits                      the same per partition
    best_fm.fits                                the KLIP-FM cross-check's model of its test spiral
    best_fm_inj.fits                            the KLIP-FM model of the winner's injections (those of best_inj.fits)
    contrast_curve.txt                          5-sigma contrast vs separation (+ KLIP-FM section)
    corner.pdf, landscapes.pdf                  sampled parameter space (scatter corner; TPE good/bad densities)
    parhist.pdf, edf.png, kbook.pdf             parameter histories, score EDF per phase, k requested vs used
    partition_map.png                           inclusion matrix, night effect, score vs number of nights
    importance.pdf, paracoord.pdf, rank.pdf, slice.pdf   which parameters matter (eta^2, parallel coordinates, rank plane, slices)
    products.pdf                                winner images, S/N maps, stitches (p.1), per-partition winners (p.2-3)
    verify_limits.pdf, verify_subsets_inj.pdf, verify_report.txt, verify_curve.txt   the verification stack (--verify)
    param_verify/                               injection-recovery over the top configurations (--param-verify)
    step_display_white.png                      the final panel on white (for papers)
  klip_stitched.fits, klip_stitched_inj.fits     sensitivity-weighted stitch over annuli (clean / injected)
  klip_stitched_snr.fits, _snr_inj.fits          S/N maps of the stitches (SNRWIDR: the radii whose noise band was widened past the mask)
  klip_stitched_nights.fits.gz                   per-partition stitches
  klip_stitched_running*.fits                    the running stitch while later annuli are still searched
  klip_stitched_params.txt                       the winner parameters per annulus
  contrast_curve.txt                             run-level curve (all annuli)
  final_results.json                             everything above in one JSON
  cand/                                          blind candidate search (--candidates)
  bench_summary.txt                              one row for benchmark tables
```

The ten books of an annulus (`corner.pdf` to `slice.pdf`, `edf.png` and
`partition_map.png`) are drawn by a separate Python process while the next annulus runs.
It draws them from a snapshot of the annulus' records with the same functions, so the files
are the same as when the run drew them itself, and it runs at a lower priority than the
workers.  The books of an annulus appear a few minutes after it ends, and the run waits for
the last of them at its end.  A Ctrl-C of the run does not stop that process, which finishes
the books and exits.  `KLIP_TPE_BOOKS=inline` draws them on the run's main thread instead.

The step panels, their PDFs (`--pdf-every`), the validation trials' panels and the progress
movies are drawn by another process too, started with the first panel and closed at the run's
end (`klip_tpe/panels.py`).  The run sends it each evaluation's record once, and for a panel the
evaluation's images, the best images when they change and the panel's numbers.  The process
builds the annulus' data, the contrast preview and the stitched cells itself, so the run's
main thread only queues a message.  Drawn on a thread of the run's own process, a panel held the
interpreter for its 2-4 s, and a search with trials in flight ran at a fraction of its pace.
NEAR2 measured the main thread's steps 2 to 4 times slower in s7e (2026-11-16), and a NEAR-shaped
synthetic search took 373 ms a trial with the panels on the render thread, 94-111 ms with them
in their own process and 83-87 ms without them.  A panel asked for while the process draws another is skipped
at once, but for an annulus' last evaluation and a forced PDF's.  A PDF due then goes with the next panel
drawn, named for that panel's evaluation, and the log says so once and gives each annulus' count at its end.
The run used to draw every PDF due.  On NOMIC's Procyon runs one took about 13 s and came due every
5 s, so they queued up for the whole annulus, and the run waited at each annulus' end for up to 2 h.
The PDF every `--pdf-force-every` evaluations, 200 by default, is drawn even while another panel is,
as an annulus' last is, so a run faster than its PDFs still has those.  It waits for the panel being
drawn, and the next one is forced only once it is drawn, so forced PDFs never queue up.  `--pdf-every 0`
writes none, forced ones included.
The process runs at a lower priority than the workers and finishes what it was sent when the run is stopped.
`KLIP_TPE_PANELS=thread` draws the panels on the run's render thread as before, and so does a run
whose panel process cannot start or stops, with a line in the log.  The annulus-done frames and
the calibration panels are drawn by the run itself, once an annulus.

## The final grid and the finished run

After the search the window shows two more panels of the same size (`klip_tpe/final_display.py`).
Before 2026-12-14 it kept the last annulus' panel through the final grid, 6.5 h of a 27.8 h NOMIC
run, and the run looked finished (a user's note of that date).

**The final grid**, `steps/final_grid.png`, is drawn again after each step of the stage, from its
state in `final_grid/progress.json`:

| place | content |
|---|---|
| header | the step just done, such as `the election: sweep 1 of 2, annulus 5: run validation eval 1328 stays`, the time and reductions so far, and the plan's reductions a sweep and a wave |
| table, top left | one line per annulus: its tile, the contrast the election reads at (`?` where the calibration did not reach S/N 5-8), its finalists, each sweep's outcome (the winner stays with the best challenger's mean paired gain, or the finalist that replaced it), the held-out check and the winner.  A changed winner is amber |
| lower left | the finalists of the annulus last elected, each one's mean paired gain in S/N over the winner going in with its standard error, the ones past `--fg-z` standard errors green and the elected one ringed.  Before the first election, each tile's calibration, its median S/N against the contrasts tried |
| right | the contrast curve as its waves land: each point of the curve's grid at the contrast it settled at (blue), at the last one tried while it iterates (open gray) or blocked (vermillion triangle), the median of each separation's settled points, and once the curve is read its median over position angle with the 16-84 % band.  The tiles' edges are dotted and each tile's election contrast amber |

The curve is the final grid's, with one injected source per reduction and each point's contrast
stepped to S/N 5 (a user's rule of 2026-10-30).  The panel process draws the panel, or the render thread under
`KLIP_TPE_PANELS=thread`.  One is drawn at a time, a newer state replaces one waiting, and the
stage's last state is always drawn.

**The finished run**, `steps/final_results.png`, is drawn once `final_results.json` is written, after
the run's last frame: the final S/N map (`klip_stitched_snr.fits`, stretched -3 to 8) with the tiles'
edges and its highest and lowest pixels within them circled, the final contrast curve (the final
grid's, its settled and blocked points behind the median and band, or each annulus' own for a run
without the stage), and one line per annulus on its winner and whether the final grid changed it.
The header gives the run's time in all, `final_results.json`'s `elapsed_s` since 2026-12-14.

`klip-tpe view` shows both as the newest panels, and draws them itself from the run's files where
the run wrote none, as for a run with `--no-display`, or one from before 2026-12-14, whose finished
panel it draws from the products (`docs/RUNNING.md`).

Each annulus is reduced over its zone padded by 2 px where it meets another annulus, and
its stitch tile overlaps the neighbor by 2 px there.  The inner edge of the innermost
annulus and the outer edge of the outermost are neither padded nor overlapped, so the
reduction and the stitch end where the searched range ends.  `--edge-padding all` pads
those two edges as well, as the IDL does.  A run started before this option existed
resumes with every edge padded.

`klip-tpe plots --run-dir <dir>` regenerates the diagnostic PNGs (`plots/`);
`klip_tpe.display.plot_annulus_books(run_dir, ia)` the books; `klip-tpe render --run-dir <dir>`
(`render_steps`) draws every evaluation's step panel again from the saved crops, including the
ones the live display skipped, into `steps_rebuilt/` with its own movie.  With `--pdf-every N` it
writes the step PDFs too, every Nth evaluation's and each annulus' last, into
`steps_rebuilt/annulusNN/`.  One off the `--every` grid is drawn as a PDF alone.

An annulus' last redrawn frame is its annulus-done frame as the live display drew it.  The best
cells and the BEST block show the validated winner, its committed image circled at its own
sources.  The stitched cells show the running stitch of the finished annuli, the KLIP-FM and
injected-PSF squares the winner's injections, and "Elapsed" the run's time at the annulus' end.
At each annulus' end a run keeps that stitch (`annulusNN/klip_stitched_running*.fits`), the
injected-PSF model (`best_inj_model.fits`) and the time (`annulus_done.json`).  A finished run's
redrawn frames end, as the live ones do, on the final stitch's frame, its "Elapsed" from
`heartbeat.json`.  A run made
before 2026-11-10 gets the stitch from its own running stitch for the last annulus and makes it
again from the winners' products for the others.  The time is estimated from `heartbeat.json`.
The injected-PSF model needs the run's frames, which `--with-data` loads as `rereduce` does, and
then every frame shows its best eval's model, as the live frames did.  `--with-data` takes the
instrument and the plate scale from `run_setup.json` and the data arguments from the run's
record.  A run started from a script recorded none, and `--with-data` refuses it.  Draw it from
Python with the reducer the script built: `render_steps(run_dir, reducer=red, out_dir=...)`, or
`Runner.resume(run_dir, red, objective, sampler, same_frames=False).render()`, which writes to
`steps_rebuilt/`.

## Reading the numbers

* **search score** (`results.txt`, the convergence trace) — the clean-subtracted median
  S/N of the injections of that evaluation.  Optimistically biased: the optimizer picks
  the lucky draws.
* **validated score** (`winner.json: winner_score`, the star in `validation_panel.png`) — the
  winner's median over `n_rescore` (by default `n_valid`) injection sets drawn after the
  election.  This is the number to report.  The election takes the largest of the candidates'
  medians, each on its own `n_valid` draws, so the elected median is high on those draws, by
  0.22 S/N on average over the annuli of NEAR2's run_20261027_222223 and up to 0.94 in an
  earlier seed.  It stays in `winner.json` as `election_score`.  A lone candidate's median was
  not selected on and stands as it is.  `--n-rescore 0` reports the election's median instead,
  as the IDL does.
* **candidates** — validation re-scores the top `n_top` distinct reductions.  A configuration
  whose clean reduction equals an earlier candidate's, bit for bit, differs only in parameters
  the reduction never reads (a deselected night's, an even high-pass width, frame cuts with no
  frame between them), and is skipped for the next in the search's order.  `winner.json` lists
  the skipped ones as `validation_duplicates`.  `--validation-dedup vector` compares the
  parameter vectors only, as the IDL does.
* **final round** (`--n-final K`, off by default, the diamonds in `validation_panel.png`) —
  the K candidates with the largest validated medians on `--n-final-draws` common draws, the
  same injections for each, and the largest median there elected.  Each first-round median is
  on draws of its own and scatters by a few tenths of S/N, about as far as the top candidates
  lie apart.  On common draws a hard draw is hard for every candidate, so the differences
  scatter far less.  `winner.json: final_round` and `validation_final.json` keep the round.
  The winner's validated score is still its median on fresh draws.  A run with the final-image
  grid on (`--final-grid`, the default) leaves the round to that stage, which elects on the
  stitch (`docs/RUNNING.md`), so its panels show no diamonds.
* **contrast curve** — the injection grid (`--contrast-grid`, on by default): after
  validation, one injected source per reduction at the winner's configuration, at 12 position
  angles (`--cg-pa`) on separations a FWHM apart (`--cg-step`), each iterated on its contrast
  until its S/N is within 10 % (`--cg-precision`) of 5 (`--cg-target`).  It is the protocol of
  the IDL contrast generators, and so is the S/N by default: a FWHM/2 aperture at the injected
  position against a ring of apertures a FWHM apart, which skips the source, the aperture each
  side of it and the known companions' keep-outs (`--cg-snr aperture`, `--cg-sidelobe off`).
  `--cg-snr matched` takes the run's matched-filter Mawet S/N, and `--cg-sidelobe rotation`
  also leaves out the arc the field rotation sweeps beside the source and the companions (up to
  `anglemax`, never under 2 FWHM of arc).  No test position goes on a companion's keep-out.
  Under arcs, where fewer than 4 apertures are left beside them, the 4 or more farthest from the
  source stand in under `--sidelobes farthest`, or the clean reduction's ring through the source
  under `--sidelobes clean`, and the log counts the positions measured so and the ones that
  failed, with the reason.  The contrast panel draws each separation's median over position angle
  as a point with its 16-84 % as a bar, and one line joins the points of every annulus.
  `contrast_grid.json` keeps every position's trials, `contrast_grid.txt` the curve.  The
  KLIP-FM section is an independent forward-model estimate on the built-in engine.  Without
  the grid (`--contrast-grid off`, or a run saved before it) the curve is the fit to the
  validation injections' recovered throughput.
* A `validated = False` winner means no candidate reproduced its search score on fresh
  injections; the run still writes the incumbent's products, flagged as such.
