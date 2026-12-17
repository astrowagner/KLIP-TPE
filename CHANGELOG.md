# Changelog

## Unreleased — 2026-12-17 (the KLIP's mean setting searched, the target centered as its references under both means, the forward model and the card under every mean, a cap on a job's threads, an elect's own rules told apart, the suite's own run registry)

- **The KLIP's mean subtraction is a setting a run searches or fixes** (`mean_sub`, `--mean-sub`,
  `klip.MEAN_SUBS`): `none`, `spatial` (each frame's mean over the zone), `temporal` (the references' mean
  frame) or `both`.  On NOMIC's Procyon_4 frames as pyNOMIC preprocesses them, the temporal mean took the rms
  of annuli 3 and 4's rings down 7 to 13 times (a user's note of 2026-12-16).  `--mean-sub search` adds a
  categorical `mean_sub` to each partition's block, a setting's name fixes it, and the default reduces with
  none, as every run before.  The two orders of both give the same frames, so one value stands for them (a
  user's note of 2026-12-17).  The setting is in `run_setup.json`, in the evaluations' and the winners'
  parameters, in a `mean` column of `klip_stitched_params.txt` and after each partition's block there, and in
  the FITS history, so `rereduce`, `reproduce`, `elect` and `rescore` reduce each winner under its own.
  `spat_mean` and `temp_mean` still work where a request names no `mean_sub`, and a run saved before reduces
  with none.  A run with `--backend pyklip` or `vip` refuses it.
- **Under both means the target is centered as its references are** (`klip._center_target`).  The
  references were centered on each frame's own mean and then on the mean frame of those, the target on its
  own mean and then on the raw references' mean frame.  Each residual kept minus the references' grand mean
  over the zone, which no mode can take out, and with pyNOMIC's winners in annuli 1 to 3 the S/N of the
  injected sources fell to between −0.2 and 0.6 (a user's note of 2026-12-16).  The four paths of
  `klip_annular` now subtract `R.mean(axis=0) - R.mean()` after the target's own mean.  Either mean alone is
  unchanged.
- **KLIP-FM follows the mean setting** (`klip_fm_zone(..., spat_mean=, temp_mean=)`).  Under either mean it
  decomposed the raw frames, and so modeled KLIP without the means, 2 to 100 % off the response to a faint
  injection on a synthetic sequence.  It now centers the references, the target and the planet model in each
  as KLIP does, and matches that response to within 0.8 % on every path.  With no mean it is unchanged to the
  bit.
- **The card reduces under every mean setting** (`klip_gpu.center_problems`, `center_rows`,
  `center_weights`), where `gpu_reducer.refusal` sent every trial with a mean to the CPU workers.  The Gram
  formulation centers the references' Gram matrix, the target's products with them and the final weights,
  and the spatial mean centers each frame first.  On two synthetic nights the card's images match the CPU's
  to 3e-5 of the annulus noise under each setting, compact or not, batched or sector by sector, and with no
  mode, and to 2e-6 of the image's scatter on frames whose edge moves, under either NaN rule.
- **A cap on a job's threads** (`--job-thread-scale`, `PartitionedReducer.job_thread_scale`).  A job expected
  to take long got up to four times `--threads-per-job` threads, so the jobs running together held well over
  `--workers`, which slowed other users' jobs on a shared machine (a user's note of 2026-12-16).
  `--job-thread-scale 2` or `1` caps a job at twice or once the average.  The default stays 4, and the images
  do not depend on it.
- **An `elect` or `rescore` under another reduction rule no longer takes up readings made under the run's own**
  (`Runner.rules_given`, `refine.RESCORE_RULES`).  The final grid's fingerprint takes the rules a command gives
  other than the run's own (`--klip-nan-fit`, `--nw-var`, `--partition-combine`, `--snr-noise`,
  `--snr-min-coverage` and `--bin-tail`), so its directory starts afresh for them, while the run's own stage
  keeps its fingerprint.  A re-score directory records the first five and refuses to go on under others, as it
  does for `--bin-tail` (a review of 2026-12-15).
- **The test suite keeps its runs out of the machine's run registry** (`tests/conftest.py`).  A test that set
  no `KLIP_TPE_DATA` registered its runs in `~/.klip_tpe/runs.jsonl`, which `klip-tpe runs` and `klip-tpe
  resume` read, and a review of 2026-12-15 counted 2,948 entries there.  They now register in a directory of
  the session's own.
- Tests: `tests/test_mean_sub.py`, the mean settings among `tests/test_gpu_reducer.py`'s cases,
  `tests/test_job_threads.py`, `tests/test_registry.py`, `tests/test_final_grid.py`,
  `tests/test_rescore_composite.py`.  Docs: RUNNING.md, CLI.md.

## Unreleased — 2026-12-15 (a short last bin folded, a composite's pick in place of the final grid's winner, the files rereduce reads, the live display's titles in title case)

- **A new run folds a short last bin into the bin before it** (`RunConfig.bin_tail = "fold"`,
  `klip.bin_groups(..., tail="fold")`, `--bin-tail`).  The binning left the frames at the end a bin of their
  own, 4 frames beside 24 bins of 16 on NOMIC's Procyon_4 frames, and that noisier frame, a reference of every
  target, nearly doubled the large-scale structure of annulus 2's image (a user's note of 2026-12-14).  A last
  bin of fewer than half `--bin` frames now joins the bin before it, where the two bins' frames span no more
  than the binning's angle limit, and else the two bins' frames make two bins of even size where each keeps
  within it.  The search's guards and its fold of `k_klip` count the bins under the rule, the card bins as the
  CPU does, and every request carries it.  A run saved before keeps the short bin on resume and in
  `reproduce`, and so do `--from-idl-setup`, `replay` and `compare`.  `rereduce`, `elect` and `rescore` take
  `--bin-tail`, and `rereduce.json` records the rule.  The final grid's kept readings are told apart by the
  rule (`FinalGrid.fingerprint`), so an `elect --bin-tail fold` into a directory of readings made under the
  short bin starts afresh, and a re-score directory refuses another rule than it started with.  The reducer's
  own default keeps the short bin (`klip_tpe.reducer.set_bin_tail`), and the synthetic reducer leaves the rule
  out of its seed, so synthetic runs draw as before.
- **`rereduce --base-winners` puts each pick in place of the base run's final-grid winner.**  The composite
  replaced the annulus' winner and kept the base run's final-grid record, so where the final grid had changed
  the winner, the seam patch reduced the final grid's winner, and `klip_stitched_params.txt`, the headers and
  the mosaic's members took its score (a user's note of 2026-12-14).
- **`rereduce` names the files it reads** (`klip_tpe.cli._data_inputs`).  On a `--cube`, `--angles` or `--psf`
  other than the run's, its log, the verify report's header and `rereduce.json`'s `frames` said "the default
  frames" (a user's note of 2026-12-14).  `rereduce.json` now lists each file read with its SHA-1 (`inputs`),
  and the frames are named by the files typed that the run's own command line does not name.  A run started by
  `klip_tpe.cli.main(argv)` from a script records that command line in the run registry, rather than the
  script's.
- **The live display's titles are in title case** (a user's note of 2026-12-14).  The titles, axis titles, color
  bar labels, legend titles and headings of the live window, the classic layout, the step books and the final
  grid's and finished run's panels capitalize each main word, such as `Search Score vs Evaluation`,
  `Separation (arcsec)` and `Injected PSF (Best)`.  Units, symbols (S/N, SNR, PSF, KLIP-FM, TPE), code names
  (k_klip) and read-outs (`orig 6.33 / corr 3.62`) stay as they are, and so do legend entries, the notes inside
  the panels and the stage labels the heartbeat and `klip-tpe view` match.  A label held in a variable, such as
  the partitions' name, has only its first letter raised (`display._title_word`).  The plots outside the live
  display, `plots.py`'s among them, keep their titles, so `plots.SEARCH_LABEL` is unchanged and the display
  takes `display.SEARCH_TITLE`.
- Tests: `tests/test_bin_tail.py`, `tests/test_rescore_composite.py`, `tests/test_rereduce.py`, and the
  final display's run-level tests again with the panel process (slow, a note from the GitHub agent,
  2026-12-14).  The display's tests read the new titles.  Docs: RUNNING.md, DISPLAY.md, CLI.md.

## Unreleased — 2026-12-14 (the final grid in the live display, the run's stage in `klip-tpe view`)

- **The live display draws the final grid as it runs** (`klip_tpe/final_display.py`,
  `LiveDisplay.on_final_grid`).  After the search the window kept the last annulus' panel through the final
  grid, 6.5 h of a 27.8 h NOMIC run, and the run looked finished (a user's note of 2026-12-14).  Now
  `steps/final_grid.png` is drawn again after each step of the stage.  One line per annulus gives its tile,
  the contrast the election reads at, each sweep's outcome, the held-out check and the winner, a changed
  winner in amber.  Below are the finalists of the annulus last elected, with their paired gains over the
  winner going in.  On the right is the contrast curve as its waves land, one injected source per
  reduction, each point stepped to S/N 5.  The panel process draws it.
- **The final grid reports each step** (`FinalGrid.report`, `snapshot`): each tile's calibration, each
  annulus' election, each held-out check, each wave of the curve and the end go to the callbacks'
  `on_final_grid` and to `final_grid/progress.json`.  The heartbeat names the election's step as `sweep 1 of
  2, annulus 5`.
- **The finished run gets a panel of its own**, `steps/final_results.png`, once `final_results.json` is
  written: the final S/N map with its highest and lowest pixels, the final contrast curve and each
  annulus' winner.  `final_results.json` keeps the run's time in all, resumes included (`elapsed_s`).
- **`heartbeat.json` names the part of the run** (`phase`: starting, search, final grid, final stitch and
  verify, finished) and when it began (`phase_t0`), and the final products name their steps (`final
  products: the final stitch` and so on).  `heartbeat.stage_line` gives them as one line.
- **`klip-tpe view` says what the run is doing and keeps a run in its final grid alive.**  Its line and
  `--once` name the stage, such as `final grid (55m so far): sweep 1 of 2, annulus 5: 267 of 516
  reductions (10 min)`, with the heartbeat's age, and `--once` adds the final grid's progress.  It said
  "NO RECENT WRITES -- the run may have stopped" of a run 84 min into its final grid, whose results and
  panels were that old.  A fresh heartbeat now keeps a run alive, and only a stale one says it may have
  stopped.  The window shows the final grid's panel and then the finished run's, drawn from the run's
  files where the run wrote none, as a run without the display or from before this change.  The viewer
  stays a separate, read-only process.
- Docstrings brought up to the rule: `Runner._load_history_jsonl`, and `scripts/dedup_results.py`'s
  functions (a note from the GitHub agent, 2026-12-12).  The first record of an index stays the rule, since
  on five resumed NOMIC runs, 130,255 records, the three repeats were each the same trial (a user's note of
  2026-12-14).
- Docs: DISPLAY.md, RUNNING.md, CLI.md.  Tests: `tests/test_final_display.py`, `tests/test_docstrings.py`.

## Unreleased — 2026-12-12 (the proposing step measured, a cap on the threads scoring, an index 0 logged twice)

- **A fourth main-process line splits the proposing step** (`Runner._main_note`): the model's proposals, and the
  main thread's own time computing (`time.thread_time`), in `annulus_done.json` as `propose_s`.  On NOMIC's Procyon_4
  runs the step took 0.21 to 0.30 s a trial where the trials took about a second (a user's note of 2026-12-12), while
  a TPE proposal from 10,000 trials of a 20-dimension space takes about 0.03 s here.  Beside 4 and 16 threads doing
  small numpy steps one took 0.16 and 0.46 s, so the time may go to waiting for the reduction threads that score the
  draws.  The line will tell.
- **A cap on the reduction threads that score draws at once, off unless asked** (`--score-threads N`,
  `RunConfig.score_threads`, `Runner._score_slots`).  In the Procyon_4 runs' three annuli with the slow step, 14 to 24
  threads were scoring at once on average, and 8 or fewer in the others, where the step took 0.017 to 0.157 s (a
  user's note of 2026-12-12).  A cap changes no score, only which thread waits.  `klip-tpe resume --score-threads`
  changes it, and the checkpoint keeps it.
- **A fifth main-process line gives the cores the main process computed on, and the reduction threads' own time
  computing while they scored the draws**, with under a cap their wait for a slot (`process_cores`,
  `thread_score_cpu_s`, `thread_score_wait_s` and `score_threads` under `main` in `annulus_done.json`).  The
  interpreter runs one thread's Python at a time, so near one core a cap only moves the wait.
- The background previews' times in `annulus_done.json` (`fm_preview`) are kept to the millisecond, where they were
  rounded to 0.1 s.  A preview made in under 0.05 s read as 0, which failed the gated test on CI's Python 3.12 (a
  note from the GitHub agent, 2026-12-12).  The test now checks the times against the stand-in's own.
- **An index 0 logged twice, the same trial, is a repeat, not a new history** (`reproduce.starts_history`).  A run
  stopped between its first record and the checkpoint after it, then resumed before 2026-12-11, logged its first
  trial twice.  The history's loader, `bench.read_records`, `klip-tpe reproduce` and `scripts/dedup_results.py` read
  that as a re-calibration's restart, and the counts left it out (a note from the GitHub agent, 2026-12-12).  A
  restart at another contrast still starts a history.
- `scripts/dedup_results.py` keeps its own copies of `same_trial` and `starts_history`, so it runs without the
  package, and `tests/test_results_dedup.py` checks that they give the package's answers.
- The background previews' line says the search's end "waited under a second" where it said "had none to wait for",
  which a short wait made wrong (a note from the GitHub agent, 2026-12-11).
- Docs: RUNNING.md, CLI.md.  Tests: `tests/test_main_process.py`, `tests/test_score_early.py`,
  `tests/test_fm_preview_background.py`, `tests/test_results_dedup.py`, `tests/test_reproduce.py`.

## Unreleased — 2026-12-11 (a new best's KLIP-FM preview in the background, the records a resume makes again)

- **A new best's KLIP-FM preview is made by a thread of its own during a search on parallel workers**
  (`Runner._fm_preview_want`, `_fm_preview_poll`, `_fm_preview_finish`), and the search goes on meanwhile.  The
  preview, on by default (`--fm-preview`, A §9.3), is one KLIP-FM reduction of the new best, whose jobs waited for the
  CPU workers behind every trial already queued, and the search waited with them.  NOMIC's Procyon 8 run held its
  search 5 to 13 min at each new best of annulus 6, its cards dry 20 to 45 % of the time (a user's note of
  2026-12-11).  One preview is made at a time.  A newer best replaces the one waiting, and a preview whose best no
  longer stands is dropped.  The end of each search waits for the last best's, so the annulus' products and its last
  panel have it.  Where the trials keep no clean image and nothing validates, the preview's clean image is still the
  annulus' `best_clean.fits` (a note from the GitHub agent of that date).  The display's KLIP-FM panel says `(being
  made for the new best)` meanwhile.  A serial reducer makes the preview on the main thread, as before.  Each
  annulus' end logs the previews made and shown, the time from a new best to its preview and the end's wait for the
  last (`Runner._fm_preview_note`, `fm_preview` in `annulus_done.json`), which the next NOMIC runs, each with half the
  CPU workers, will measure (a user's note of that date).
- **`klip-tpe resume --no-fm-preview` turns the preview off from there, and `--fm-preview` on**
  (`Runner.set_fm_preview`).  The log says so, and the checkpoint keeps it.  A run's setting came from its
  checkpoint alone.
- **A resume sets aside the records written after the checkpoint it starts from** (`Runner._set_aside_records`).
  A trial's record goes into `results.jsonl` as it enters the history, and the checkpoint after its bookkeeping, so
  a run stopped in between, or killed between two routine writes, left records the checkpoint did not count.  The
  resume ran those trials again and wrote their records a second time: NOMIC's Procyon 8 run held one evaluation
  twice.  Now those lines go to `results_superseded.jsonl` and `results_superseded.txt`, with a line in the log, and
  `results.jsonl` holds the resume's record of each trial.  Under `--batch auto` or the cards' lanes the trial a
  resume runs at an index can differ from the one set aside, and the resume's is the one in the run's history.  The
  cut falls after the checkpoint's last evaluation, found in the file, since a resume before this left a repeat that
  makes the file longer than the checkpoint's count.  A command that reads a run without running it moves nothing.
- **After a review of the card outside the search** (a note from the GitHub agent, 2026-12-09):
  - once `card_jobs.jsonl` is there, a run lists every reduction outside the search in it, with a free card or not
    (`Runner._card_jobs_listed`).  A resume with `--gpu none` lists the CPU for what it reduces again, so a
    reproduction no longer sends those jobs to the card a line from before named.
  - a running stitch that fails is made again at its next turn.  It counted as made, so the next turn kept it while
    the best stood.
  - a `card_free` job whose backup copy failed while a card held it is backed up again once that card goes down and
    another card takes it, and one the card then fails leaves nothing behind in the pool's bookkeeping
    (`ProcessPool._card_down`, `_card_result`).
- **The readers of `results.jsonl` count the repeats of an index that hold another trial**, by its point, last draw
  and contrast (`reproduce.same_trial`, `count_repeats`): the history's loader in its line, `klip-tpe reproduce` in
  its notes and `scripts/dedup_results.py` in its report (`differ`).  Each still keeps the first record of an index.
  A second writer's repeat is the same trial, but a resume before this one, under `--batch auto` or the cards'
  lanes, could log another trial at an index, and the later record is the one in the run's history.  The counts on
  the runs resumed so far will say whether the rule should change (a note from the GitHub agent, 2026-12-11).
- The comment on the preview at `_set_best_images` called it opt-in.  It is on by default.
- Docs: RUNNING.md, CLI.md.  Tests: `tests/test_fm_preview_background.py`, `tests/test_resume_set_aside.py`,
  `tests/test_main_process.py`, and `tests/test_card_worker.py` with the four paths of a backed-up job, after the
  review's own check of three of them, and a job whose card goes down after its backup failed.
  `tests/test_concurrency.py`'s batch stopped part way now finds its first record set aside, and the resumed file the
  same as the run that never stopped.  The background preview's test no longer races the search against a preview
  of a fixed 0.5 s, which CI's Python 3.10 runner lost: each stand-in preview waits for two more trials, or the
  search's end (a note from the GitHub agent, 2026-12-11).  `tests/test_results_dedup.py` and `tests/test_reproduce.py`
  count a repeat that holds another trial.

## Unreleased — 2026-12-08 (the main thread's bookkeeping, the card's queue and the card outside the search)

- **The running stitch is made only when the running best or the finished annuli changed since the last one**
  (`Runner._running_stitch_due`).  At `--stitch-every 10` it was two S/N maps of the whole frame and five FITS files
  every 10 trials on the main thread, the same images while the best stood.  The main process' third line counts the
  stitches made and left as they were (`stitch` under `main`).  NOMIC's Procyon 8 search, on 660 px frames, held its
  main process 0.26 to 0.88 s a trial and capped its quick annuli at about 13,000 trials an hour (a user's note of
  2026-12-08).
- **The display makes its noise map of the whole frame only for a panel that goes to the panel process**, not for
  each trial drawn at `--display-every 1`, most of whose panels a quick search skips.
- **Each trial's two image crops for `klip-tpe render` are written by a thread of their own at gzip level 1**
  (`Runner._save_eval_images`), not on the main thread at astropy's 9.  The end of each search and of the run wait for
  what is left.  On a 660 px synthetic search the three steps took 0.36, 0.13 and 0.24 s a trial on the main thread.
- **`--gpu-queue auto`, the default for a new run, moves each card's queue between 2 and 8** (`card_queue_step`).
  With 2 queued the card ran dry on short trials, 55 to 74 % busy in Procyon 8's outer annuli while the CPU workers
  were full, as it reduced its trials faster than they were scored and taken.  Every 25 trials the queue goes up by
  one when the card sat idle with nothing of its own to do 10 % of the time or more, and down by one when it was idle
  2 % or less with a trial and a half's jobs to spare.  The pool counts each card's idle time with nothing queued and its jobs'
  waits (`idle_dry_s`, `queued_job_s`), `card_lanes.jsonl` gives each card's queue, and the checkpoint keeps the
  queues (`lane_queue`).  A number stays as set, and a run saved with 2 keeps it.
- **Outside the search, a card on the side takes a job waiting for the CPU workers whenever it has a worker free**
  (`ReductionRequest.card_free`, `ProcessPool._dispatch_free`): the calibration's, the validation's, the final grid's,
  the products' and the hooks'.  Once nothing waits, a CPU worker that comes free takes a backup copy of the oldest
  job a card still holds, and the copy that comes back first settles it, so a slow card never makes a stage end later
  than the CPU workers alone.  On the joint Procyon 7 + 8 run the final grid took 446 min with the card idle.  The
  seed and a reseed stay on the CPU workers.  A line after each annulus' search and after the final grid says how
  many jobs the card reduced (`card_after_search` in `annulus_done.json`), each job's result says where it ran, with
  `backup` for a backup copy's, and `card_jobs.jsonl` lists where each job outside the search ran, under its
  reduction's tag and a key of its request, so `klip-tpe reproduce` sends each job a card reduced to that card
  again.
- Docs: RUNNING.md, CLI.md.  Tests: `tests/test_main_process.py`, `tests/test_display_lag.py`,
  `tests/test_card_side.py` and `tests/test_card_worker.py`, with a stand-in card whose images differ from the CPU's
  and whose reproduction matches only with the jobs sent where the run's went.

## Unreleased — 2026-12-07 (after the review of the cards' lanes)

- **Under the automatic share, a checkpoint taken before a resumed process' first trial keeps the share its trials
  go out at** (`Runner._card_shares_saved`), a share as set within the automatic share's bounds.  It kept the
  checkpoint's share as it stood, harmless but for a share below 2 % (a note from the GitHub agent, 2026-12-06).
- **A run in `batch_mode "sync"` put on the lanes says that its CPU workers' lane runs as the pipeline does.**
- Docs: RUNNING.md says that each annulus' seed runs on the CPU workers under side, as the calibration, the
  validation and the stages after them do under every placement.  The docstrings of `Runner._draw_sources`,
  `Runner._card_trial_where` and `cli._resolve_workers`.  Tests: `tests/test_card_side.py`, which checks that the
  card reduces the card lane's search trials alone, and `tests/test_card_whole.py`.

## Unreleased — 2026-12-06 (the cards on lanes of their own)

- **A new run gives each card a lane of its own beside the CPU workers'** (`--gpu-place side`, the default with a
  card, `Runner._search_lanes`), so a run with a card is never slower than the CPU alone (a user's note of
  2026-12-06).  Under a share of whole trials the search waited for its oldest trial, a card's among them, while
  the CPU workers idled behind it, and the share was only as good as its estimates of the two sides' speeds.  On
  NOMIC's joint Procyon 7 + 8 run the card made the search slower than the CPU alone would have been for about 30
  hours.  The CPU workers' lane is the pipelined search as with no card, `--batch` trials in flight or the number
  `--batch auto` moves, from the run's generator.  Each card's lane keeps `--gpu-queue` trials queued (2 by
  default, `parallel.CARD_QUEUE`), asking for the next from every trial scored so far, with a generator of its own.
  Each record gives its lane (`meta.trial_card`) and the history's length it was asked at (`meta.asked_at`).
- **No share under side.**  `--gpu-share` only turns a card on or off, and nothing re-balances.  The budget counts
  every lane's trials in flight, and once it is all asked for the search ends as the CPU workers' lane scores its
  last trial, dropping a card's trials still running, so an annulus' history can end a few trials short.  A line
  every 25 trials gives each lane's trials, their number an hour and its busy fraction (`card_lanes.jsonl`), and
  each annulus' line and `annulus_done.json` give each lane's trials and those dropped.
- **`--workers auto` leaves `--threads-per-job` threads for each card's lane** under side (`cli._resolve_workers`),
  47 workers of 48 with one card on patrick.
- **The checkpoint keeps every lane's trials in flight and each card lane's generator** (`lane_rngs`), and a resume
  sends each trial on its lane again, or on the CPU workers' when its card is gone.  `klip-tpe reproduce` replays a
  run on the lanes from its records in the history's order.  `--gpu-place whole` and `split` stay, and a run keeps
  its placement across resumes.  Under `--batch auto` the cards' busy time no longer enters the number of trials in
  flight on the side.
- Docs: RUNNING.md, CLI.md.  Tests: `tests/test_card_side.py`, with the user's rule on a stand-in card of fixed
  durations (a trial taking T on the CPU workers and 0.1 T to 10 T on the card), and `tests/test_card_whole.py`.

## Unreleased — 2026-12-06 (each record gives its trial's jobs where they ran)

- **Each record in `results.jsonl` gives its trial's reduction jobs by where they ran** (`meta.job`, under `cpu`,
  `card` and `card1` and so on, and `meta.job_clean` for its clean reduction's), on worker processes: their
  number, their seconds as the pool counts them toward the busy fractions, their estimated cost where the reducer
  gives one, and the seconds the CPU workers timed reducing (`work_s`).  A card's speed against the cost estimate
  changes with the bin, its rate ranging 40 to 163 within one annulus of NOMIC's Procyon 7, and a cost model of the
  card's own needs each trial's seconds on each side, which the records did not give (a user's note of
  2026-12-05).  The pool notes each job in its result (`parallel._note_job`), and the runner sums them
  (`runner._job_seconds`), every draw's and the shared clean reduction's once.
- Docs: RUNNING.md.  Tests: `tests/test_trial_jobs.py`, `tests/test_card_worker.py`, and `tests/test_concurrency.py`,
  whose runs on one process and on many compare their records without the jobs' timings.

## Unreleased — 2026-12-06 (the automatic share goes on from a share as set)

- **A resume that turns `--gpu-share auto` on in a run at a number goes on from that number**
  (`Runner._card_shares_resumed`, `_card_shares_saved`).  A resume at a number left the automatic share of the
  run's last re-balance in the checkpoint, which went on saving it, so `auto` went back to it: 64.1 % on NOMIC's
  joint Procyon run, kept at 20 % after its card held the search up (a user's note of 2026-12-05).  The checkpoint
  now keeps the share in use and whether it is automatic (`card_shares`, `card_shares_auto`), and the automatic
  share goes on from a number within its bounds, 2 % a card at least and 95 % for the cards together at most.  A
  checkpoint saved before then holds no kind, so a command line that turns `auto` on passes the number in
  `card.json` to the reducer (`card_shares_fixed_before`).  The log line says what the share it starts from was,
  `at 20 %, from the share as set the run has been at` or `at 64.1 %, the automatic share where the run left it`.
- Docs: RUNNING.md.  Tests: `tests/test_card_whole.py`.

## Unreleased — 2026-12-02 (the docstrings name the state each function changes)

- **Each function in the modules brought up to the documentation rule names the state it changes**, in a Returns or
  Yields entry, as the rule has asked since 2026-11-30 (a user's answer of 2026-12-01 to the GitHub agent's
  question, to sweep every such module now).  184 docstrings in 33 modules got entries, and no code changed.  The
  entries cover the instance's attributes (caches, counters, the pool's bookkeeping, the heartbeat's stage, the
  displays' state), module-level variables (`klip._ROT`, `parallel._pools`, `metrics._prepared_cache`) and
  parameters changed in place (the parsed command line in `cli`, a reducer's settings, a dict of notes).  The 17
  functions that wrote a file without naming it got a file entry, among them `chainfit.fit_chain`'s products,
  `card.json`, the ALES group cache, MIRI's throughput map and `bench_summary.txt`.
- **`tests/test_docstrings.py` checks the state changed** (`_changed_state`).  An attribute of the instance, a
  module-level variable or a parameter that a function's own body assigns, deletes, or changes through a call such
  as `append`, `update`, `pop`, `put` or `set` needs an entry naming it.  A parameter the body rebinds,
  `**kwargs`, and `__init__`, `__post_init__`, `__new__`, `__setstate__` and `__del__` are left out, and so is what
  a function changes through the functions it calls.
- Tests: `tests/test_docstrings.py`.

## Unreleased — 2026-12-02 (a busy card gives trials to idle CPU workers, and the main process' lines)

- **A card that holds the search up gives trials to the CPU workers** (`Runner._card_adapt_whole`,
  `CARD_SATURATED`, `parallel.CARD_SHARE_STEP`, `card_balance_whole(step_down=)`).  A card busy at least 90 % of a
  stretch in which the CPU workers had room, under `CARD_FULL_LOAD`, steps its share of whole trials at least 5
  points toward them, whatever its balance says, until they are busy enough for their rate to be measured
  again.  On NOMIC's Procyon 7 the CPU workers' rate was carried from a stretch on coarse bins while the search
  moved to bin 1, where a card trial took 20 to 37 s of the card and a CPU trial 249 to 938 worker-seconds.  The
  card was 97 to 101 % busy and the CPU workers 16 to 44 %, so their rate was never measured again, and the card
  kept 64 to 73 % of the trials while 12 of the 16 trials in flight queued on it (a user's note of
  2026-12-02).  The log line says when a share steps.
- **Each line of `card_shares.jsonl` gives the stretch's span and each side's busy fraction** (`span_s`, and
  `busy` for each card and the CPU workers under split, beside their `load` under whole trials), so a reader needs
  no `results.jsonl` to time a line (a user's note of 2026-12-02).
- **The main process' lines give the scoring in the reduction threads and a new best's images apart**
  (`Runner._main_note`, `Runner._thread_scored`).  On a pipelined search on worker processes the draws are scored
  in the threads that ran their reductions, so the main thread's scoring read 0.003 s a trial on NOMIC's 660 px
  frames whatever the score cost.  The second line now ends with the threads' scoring a trial
  (`thread_score_s`).  The third gives a new best's images and KLIP-FM preview (`_set_best_images`) apart from the
  trial's files.  They were counted together, 0.976 s a trial on NOMIC's fourth annulus against 0.04 to 0.14 s on
  the others (a user's note of 2026-12-02).
- Docs: RUNNING.md.  Tests: `tests/test_card_whole.py`, `tests/test_main_process.py`.

## Unreleased — 2026-12-01 (the matched filter correlates the zone, not the frame)

- **The matched filter correlates only the part of an image that holds data** (`metrics.correlate_nonzero`).  The
  score's maps and the S/N maps (`products.snr_map`) correlated the whole image, NaN put to 0, while a reduced
  image holds data only in its zone.  Once each reduction worked on frames cropped to its zone, the score's
  correlation of a 660 px frame took as long as the reduction, 0.21 s a score against 0.014 s on the zone's 112 px
  (a user's note of 2026-12-01).  It now correlates the box around the image's nonzero pixels, widened by the
  kernel's reach, and leaves the rest 0, every value the same sum as before, to the bit.  A score of a 660 px image
  with data out to 41 px and a 15 px FWHM took 0.061 s where it took 0.206 s.
- Docs: RUNNING.md.  Tests: `tests/test_correlate_nonzero.py`.

## Unreleased — 2026-12-01 (extend writes as a run does, the records keep the crop, the display's model)

- **`klip-tpe extend` writes its run as `run()` does** (`Runner.extend`, `Runner._live`,
  `Runner._acquire_lock`).  It takes the run's lock before it reads the checkpoint, puts the run on the record and
  keeps its heartbeat stamped.  It went without all three, so a second resume or extend of the same run was not
  refused, the run registry had no line for it, and `heartbeat.json` changed only as a stage began, stale through
  a long final grid (a user's note of 2026-12-01).
- **Each evaluation's record keeps the frame crop** (`runner._crop_notes`): `meta['frame_crop']`, each partition's
  crop, and `meta['frame_crop_note']`, why one kept the full frames, from the injected and the clean images and
  every draw.  A run's records showed neither (a user's note of 2026-12-01).
- **The live display's injected-PSF model works on the part of the frame its stamps reach, at 90 roll angles at
  most** (`injection.injected_model`, `MODEL_ANGLES`).  The display builds it on the main thread at each new best,
  and it turned a whole frame at each distinct angle: 2.4 s with OpenCV and 4.5 s with scipy on 194 angles of a
  660 px frame, and gigabytes at a thousand angles.  A NOMIC search's main process spent 35 s a trial on the
  display, and once 5 min without a trial (a user's note of 2026-12-01).  It now takes 0.03 and 0.06 s.  Up to 90
  angles the model is the same to float64 rounding, and 194 angles grouped into 90 moved it by up to 7e-4 of its
  peak.  On a synthetic 660 px search the display's time on the main thread fell from 0.38 to 0.03 s a trial.
- **The stall line says where the main thread is** (`heartbeat.main_thread_at`, `Heartbeat._check_stall`).  While
  it waits for the workers (`parallel.pump_wait`), the line names the sleeping children as before.  Busy elsewhere,
  it names the place, and says the children have had nothing to do.  It blamed the workers for the display's 5
  minutes above.  `heartbeat.json`'s `stall` keeps the place as `main`.
- **The CPU workers' rate at full load starts over at each annulus when it is in jobs** (`Runner._mark_card`), and
  goes on in cost, which scales with the job (the GitHub agent's question, answered 2026-12-01).
- Docs: RUNNING.md, BACKENDS.md, DISPLAY.md.  Tests: `tests/test_extend_writer.py`, `tests/test_frame_crop.py`,
  `tests/test_heartbeat.py`, `tests/test_card_whole.py`.

## Unreleased — 2026-12-01 (each annulus on frames cropped to its zone)

- **Each reduction works on frames cropped to what its zone needs, and puts its images back in the full frame**
  (`RunConfig.frame_crop`, `reducer.frame_crop_window`, `KLIPReducer._frame_crop`, `--frame-crop`).  The crop is
  centered on the star by whole pixels, keeps the parity of the frame's size, and reaches the zone's outer radius
  plus the high-pass box's half-width and 3 px for the rotation.  The sources are injected as in the full frames,
  each stamp cut at the crop, and the image, the KLIP-FM image and the frames with data go back into the full
  frame, NaN and 0 outside the crop.  Every annulus paid for the largest frames of its run before, as a run out to
  Procyon B, 275 px from the star, needs 660 px frames (a user's note of 2026-11-30).  On such frames, synthetic,
  120 of them at bin 2 with high-pass 25 on 2 threads, one reduction of the annulus out to 0.70" took 0.29 s where
  it took 5.7 s, and allocated 23 MB where it allocated 805.  Weighted by the evaluations planned for Procyon 7 and
  8, the reductions take 3.4 times less time with scipy and 2.4 times less with OpenCV.
- Inside the zone the images, the frames with data and the noise per frame are the full frames' to float precision
  under the scipy rotation.  OpenCV's rotation departs from scipy's in proportion to the frame's size, and the
  cropped images lie as close to scipy's as the full frames' do, or closer.
- The full frames stay for the destriping, a high-pass that spreads NaN, a searched library and its SDI pool, a
  backend's own subtraction and the extras, and for a request with a bin that holds no data in the crop
  (`frame_crop_note`).  The card crops its frames too, and places its injections as in the full frames
  (`klip_gpu.inject(origin=)`).  `cost_estimate` counts the crop's pixels.
- A new run crops, and every request carries the rule (`Runner._reduce`, and `set_frame_crop` in
  `Runner._install_nan_fit`), the final grid's, the verify's and `rereduce`'s too.  A run saved before 2026-12-01
  keeps the full frames on resume, in `reproduce` and in the commands that read it.  The synthetic reducer's seed
  leaves the rule out (`synthetic._UNSEEDED`), so its runs draw what they drew.
- **A reduction whose residual frames are all NaN gives an all-NaN image** (`klip.residual_masks`), where a
  reshape raised.  It turned up in a test of a bin without data.
- Docs: RUNNING.md, CLI.md.  Tests: `tests/test_frame_crop.py`, `tests/test_partition_pixel_weights.py`.

## Unreleased — 2026-11-30 (the CPU workers' rate at full load, and a reproduction trial by trial)

- **The share of whole trials takes the CPU workers' rate only from a stretch that kept them busy**
  (`Runner._card_adapt_whole`, `CARD_FULL_LOAD`, `card_balance_whole(cpu_rate=)`).  A stretch in which they spent
  under 80 % of their worker-seconds with a job, from the idle time the pool counts (`idle_dry_s`), takes their
  rate from the last stretch that kept them busy.  Their jobs run up to 3 times as fast on workers mostly idle,
  each alone on the cores, so a stretch in which the card held the search up read the CPU workers at about 3
  times their rate at full load.  On NOMIC's search of Procyon at `2594b9e` the balanced share twice read 22 %
  that way, against 36 to 50 % in the stretches that kept the workers busy, and over eight stretches it had a
  standard deviation of 11 points (a user's note of 2026-11-30).  Until a stretch has kept them busy, the
  stretch's own rate counts.  The log line says when the rate is carried, and `card_shares.jsonl` keeps the
  workers' `load`, the stretch's own rate (`measured`) and whether the rate was `carried`.  The card's rate
  barely moved with its own load there, and still counts from every stretch.
- **A reproduction sends each trial where its record says it went** (`RecordedRun.placement_for_tag`,
  `Runner._card_trial_where`).  A whole trial goes to the card it records (`trial_card`, -1 for the CPU
  workers), and a trial without one has its injected draws shared out.  Every trial took the run's last
  placement before, so a run whose placement a resume changed, as NOMIC's search of Procyon went whole, then
  split, then whole, was reproduced with some of its trials on other devices (a note from the GitHub agent of
  2026-11-30).
- Docs: RUNNING.md.  Tests: `tests/test_card_whole.py`, `tests/test_reproduce.py`.

## Unreleased — 2026-11-30 (the cards' lines give a resumed run's share, and outputs include files and state)

- **The pool's lines on the cards give the automatic share a resumed run left** (`PartitionedReducer.card_shares_run`,
  `Runner._card_shares_kept`, `Runner._card_place_sync`).  The trials go out at that share, while the lines, as
  each card starts and comes up, gave the share as set: `50 % of the search's trials` on a NOMIC run left at
  34.2 % (a user's note of 2026-11-30).  A share that starts again, at another placement or number of cards, is
  the one as set.
- **The documentation rule counts the files a function writes, and the state it changes, among its outputs**,
  each with an entry in a Returns or Yields section even where the function returns nothing (confirmed
  2026-11-30).  `tests/test_docstrings.py` asks such a section of every function in its modules whose own body
  writes a file (`_writes_file`: an `open` that writes or appends, `json.dump`, `np.save`, `savefig`,
  `writeto`, `os.replace`, the `durable` writers and the like).  The 20 it found got one, among them
  `durable.write` and `durable.append_line`, `heartbeat.Heartbeat.write`, `cli._card_for_run` and
  `cli._klip_gram_for_run`, and the `rescore`, `elect`, `extract` and `testbed` commands.  No check sees the
  state changed.  The functions of the card share, the pool, the resume and the restore list theirs
  (`Runner._card_adapt`, `_card_adapt_whole`, `_card_place_sync`, `_append`, `_restore_best_images`,
  `ProcessPool._dispatch`, `_take`, `_to_card`, `_card_result`, `_fail_all`, `PartitionedReducer._plan`,
  `cli._register`, `cli._fill_from_registry`).  The modules not yet brought up to the rule take it as they are.
- Docs: RUNNING.md.  Tests: `tests/test_card_whole.py`, `tests/test_docstrings.py`.

## Unreleased — 2026-11-30 (the share of whole trials weighs the jobs by their cost)

- **`--gpu-share auto` under whole trials measures each side's work in the jobs' estimated cost**
  (`Runner._card_adapt_whole`, `parallel.card_balance_whole`, `CARD_COST_COVER`).  Each job carries the
  single-thread seconds the reducer expects of it (`ReductionRequest.cost`, from `cost_estimate`, which already
  set its threads), and the pool sums it over the jobs each side reduced, with their seconds
  (`ProcessPool.card_summary`: `cost`, `cost_busy_s` and `cost_jobs`, and each card's `marked_cost` and
  `lost_cost`).  A side's rate is its workers times that cost over those seconds.  Where fewer than nine in ten
  of a side's jobs have an estimate, the jobs are counted as before.  The part of a card's trials it did itself
  (`passed`) is by cost too.
- A trial's cost changes more than tenfold with its bin, and a 25-trial stretch gives the card 5 to 10 trials,
  so rates in jobs followed each side's mix of bins.  On a NOMIC search of Procyon at `6e7cf45` the balanced
  share went 27, 39, 40, 14 and 47 % in five stretches (a user's note of 2026-11-30).  A model of that search
  (48 CPU workers, one card worker, 46 % of the trials at bin 1, the estimate 20 % off by bin) gives a standard
  deviation of 7 to 10 points between stretches by jobs and 1 to 2 by cost, with the same trials an hour within
  2 %.  The log line gives the card's work at full load against the CPU workers': `card: share of the trials
  50 % -> 41.6 % over the last 25 trials, at full load the card did 0.53 times the CPU workers' work, by the
  jobs' estimated cost`.  `card_shares.jsonl` adds the `units`, and each side's cost and `rate`.
- **A resume that changes the placement sends the trials in flight with the share of the moment**
  (`Runner._resume_items`, `Runner._card_place_moved`).  Their own shares were of the other kind, of the injected
  draws or of the trials.  Read as the new kind, a resume from split to whole sent 5 of its first 30 trials to
  the card, at the 24 % of the draws they had gone out with, and the card then idled for 23 minutes.  Their
  records carry the shares they go out with.
- **A resume reads the records of a run started through a wrapper** (`cli._record_command`,
  `cli._fill_from_registry`).  Such a run records the wrapper's command line, as `klip_tpe_linked.py --link bin
  filter angsep anglemax -- resume ...`, and the resume took the word after the program for the subcommand.  No
  record of the run parsed, nothing was restored from one, and argparse printed its usage and `invalid choice` on
  stderr two more times with every resume.  The subcommand is now the first argument when it is one, else the
  first after a `--`, else the first anywhere, and a record that still fails to parse is passed over quietly.  A
  wrapped run's resume now restores what its command line does not type, as any run's does.
- **The resume's restore of the best images names the draw it reduced** (`Runner._restore_best_images`).  An
  evaluation of several draws keeps its last draw's sources, so the restore reduced that draw, and it compared
  the draw's score with the evaluation's mean: `re-scored 17.459 vs logged 16.916`.  The line now reads `best
  images restored from draw 3 of 3, re-scored 17.459 against that draw's logged 17.459 (the eval's logged score
  16.916, the mean of its 3 draws, stands)`.  The history's flags keep each evaluation's `draw_n` and
  `draw_last` for it.  A checkpoint made before takes the run's number of draws and leaves out the draw's score.
- Docs: RUNNING.md, CLI.md.  Tests: `tests/test_card_whole.py`, `tests/test_card_worker.py`,
  `tests/test_resume_record.py`, `tests/test_restore_best.py`.

## Unreleased — 2026-11-29 (the share of whole trials follows the capacities, not the queues)

- **`--gpu-share auto` under whole trials balances the job rates at full load** (`parallel.card_balance_whole`,
  `Runner._card_adapt_whole`), as the split placement already did.  Each pool's rate is its workers over its
  mean job time, as the workers time them, so no queue enters it.  A card's share of the trials is its rate
  over the sum of the rates, divided by the part of its trials' jobs it reduced itself (the rest turned away or too
  large for its memory, `passed` in `card_shares.jsonl`).  The share moves toward that point by the square root
  of the ratio, the ratio held within a factor of 2, so at most 1.41 times a step, as before.
- The rule before (`parallel.card_balance_trials`, now removed) balanced each side's mean trial time from dispatch.
  Under load that time is mostly queueing, measured from trials dispatched up to tens of minutes before.  On a
  NOMIC search of Procyon (a user's note of 2026-11-29) the share swung between its floor and its cap, 50, 30, 95,
  6, 95 and 67 % in 3.1 h.  At the cap the one card worker held a backlog of about 60 trials, and no CPU trial was
  taken for 40 minutes, since the search takes its oldest trial first.  A model of that pipeline (one card, 24 CPU
  workers, the card's capacity equal to theirs) reproduces the swings.  With the rates the share stays within 43 to
  54 %, and the model runs 1.26 to 1.31 times as many trials, also from the cap, with a card 2 times faster, and
  with one 3 times slower halfway through.
- **`--batch auto` no longer raises the trials in flight while one side is full and the other mostly idle**
  (`batch_step`, `BATCH_DRY_IDLE`, `BATCH_CARD_IDLE`): a card busy at least 90 % beside CPU workers idle with
  nothing queued at least half the time, or CPU workers idle under 5 % of the time beside a card busy under 30 %.
  More trials in flight would only queue on the full side, and on that search they swung between 17 and 64 with
  the share.  A card near full beside CPU workers with some room is the balance itself, and the number still
  rises there.
- `card_shares.jsonl` under whole trials keeps each side's jobs, busy seconds and workers, each card's
  `passed`, the balanced share, and each side's trials with their mean time from dispatch, as a record.
- Docs: RUNNING.md, CLI.md.  Tests: `tests/test_card_whole.py` (the share settling from the cap while the card's
  trials take 2000 s from dispatch), `tests/test_batch_auto.py`.

## Unreleased — 2026-11-29 (one card worker by default)

- **A new run starts one worker on each card** (`--gpu-workers`, `parallel.CARD_WORKERS`, `CardSpec`,
  `PartitionedReducer.card_workers`), not 3.  Each card worker makes a CUDA context of its own, and without
  NVIDIA's MPS the card runs the contexts' kernels in turns, so a second worker only overlaps a job's host
  steps.  NOMIC's bench on patrick's RTX PRO 6000 (a user's note of 2026-11-29) reduced a bin-1 job of 388
  frames of 660 px at 0.122 jobs a second with one worker and 6 % less with 2 or 4, and 6 workers ran out
  of memory, since each holds 1/N of the card's.  One worker also leaves each job 90 % of the card's
  memory, so fewer go to the CPU workers for want of it.
- A run keeps its number (`card.json`), and a record written without one keeps the 3 of before.
- Docs: RUNNING.md, CLI.md.  Tests: `tests/test_card_worker.py`.

## Unreleased — 2026-11-29 (each worker sends its results through a pipe of its own)

- **A worker that dies in the middle of a result no longer hangs the run.**  The CPU and card workers
  shared one result queue, written by a feeder thread under one lock.  A worker that died while its result
  was being written left the collector reading the rest of the message for good, since the other workers
  kept the pipe open, and could leave the lock held against every other worker.  The audit of 2026-11-25
  saw `tests/test_card_worker.py`'s `Dies` case hang 41 minutes that way, and CI's slow job twice stalled
  until its limit.  A user's note of 2026-11-28 asked for the fix.
- **Each worker now sends through a one-way pipe of its own** (`ProcessPool._spawn`), whose write end only
  it holds, made just before its fork and closed in the parent just after.  The collector waits on every
  pipe at once (`multiprocessing.connection.wait`) and takes each message whole.  A worker's death ends its
  own pipe alone: a card worker's leaves its card out at once, its jobs going to the CPU workers, and a
  CPU worker's fails the evaluation with the message to resume, as a dead CPU worker did before.  A result
  goes whole into the pipe before the worker takes its next job.
- `ProcessPool._queues` is `_job_queue`, the CPU workers' one queue of jobs.
- Docs: RUNNING.md.  Tests: `tests/test_pool_pipes.py` (a CPU worker and a card worker dying mid-message,
  results of 32 MB from several workers at once), `tests/test_pool_mode.py`.

## Unreleased — 2026-11-29 (a search no longer tells apart configurations that reduce identically)

- **A new run records each proposal at one point of the configurations that reduce identically**
  (`RunConfig.fold_equivalent`, `Runner._fold`).  A user's note of 2026-11-28 (FLIP's rerun of tutorial
  03's searches) found the PSF-filter search's 16 winners to be 9 distinct images, the search spending
  evaluations on such configurations.
  - **High-pass widths** (`feasibility.fold_highpass`): `klip.highpass` raises an even width by one and
    leaves 1 or less unfiltered, so 0 and 1 go to 0 and each even width to the odd one above it.
  - **`k_klip` past the references** (`feasibility.fold_k_klip`): KLIP clips `k_klip` to a target's
    references, so a larger one goes to the most references any target can have, on a grid to the first
    grid value at or above it.  The reducers count them (`reference_pool`).  pyKLIP's are the frames at
    another angle than the target's in ADI (two in tutorial 03, where every `k_klip` from 2 up gave one
    image), the reference star's frames in RDI and both in ADI+RDI.  This package's engine counts every
    bin, the reference cube's frames under RDI and both under ARDI, an upper bound.  A searched library
    keeps its own guard.
- The reductions don't change, only the points the TPE learns from: a folded configuration and its
  original give one image to the bit, in pyKLIP and this package's engine.
- A run saved before searches every value as it did (no `fold_equivalent` in its checkpoint), and so do
  `--from-idl-setup` (`idl_compare.matched_run_config`) and the paper's stages
  (`paper_runs/run_demos.py`, `FOLD_EQUIVALENT`).  A reducer that is not this package's folds nothing.
- Docs: RUNNING.md, TUTORIALS.md.  Tests: `tests/test_fold_equivalent.py`.

## Unreleased — 2026-11-29 (new runs despike sparing a core)

- **New runs despike sparing a core** (`declip_isolated`, `klip_tpe.metrics.declip`): the instruments'
  builders (`generic`, `near`, `nomic` and `ales.default_config`) and the run commands take it by
  default, and `--no-declip-isolated` (`default_config(declip_isolated=False)`) despikes as the IDL
  predecessor does.  A user's note of 2026-11-28 (FLIP's rerun of tutorial 03's searches) found the
  rule within 2.0 in S/N of no despike on all 27 distinct winner images scored, where the IDL rule read
  HIP 65426 b 1.12 to 1.89 times lower at NIRCam's 2.3 px per FWHM.  At NEAR's 6 px per FWHM no core
  passes the threshold, so the rule changes almost nothing there.  Without a despike
  (`declip_nsig=None`, the ALES default) the rule is recorded as off.
- **A run keeps the rule it was made with.**  `run_setup.json` records `declip_isolated` only when it is
  on, and a resumed or reproduced run takes the rule its record gives, whatever its objective was built
  with (`Runner._despike_sync`).  `resume`, `extend`, `reproduce` and a run command on a check-pointed
  directory refuse another (`cli._despike_for_run`), and the commands that only read a run take its
  rule unless one is typed.
- `compare`, `replay` and `--from-idl-setup` keep the IDL predecessor's despike, and so does a
  `MawetPeakSNR` or `FMMFSNR` built directly, so a record without the key means that rule.  The paper's
  stages pin it (`paper_runs/run_demos.py`, `DECLIP_ISOLATED`), and so do the scripts that rebuild them.
- Docs: RUNNING.md, TUTORIALS.md (the stored outputs predate the change), CLI.md.  Tests:
  `tests/test_despike_default.py`.

## Unreleased — 2026-11-29 (a step PDF every 200 evaluations whatever the run's pace)

- **The step PDF every `--pdf-force-every` evaluations, 200 by default, is drawn even while another panel
  is being drawn** (`LiveDisplay(pdf_force_every=)`, `LiveDisplay._forced_pending`), as each annulus' last
  evaluation's always was.  A PDF due while a panel is being drawn goes with the next panel drawn, at
  whatever evaluation that is, so where a run's PDFs fell, and how many there were, followed its pace.  A
  forced PDF waits for the panel being drawn, and the next one is forced only once it is drawn, so forced
  PDFs never queue up.  `--pdf-every 0` still writes none.  A user's note of 2026-11-29 asked for a PDF
  every 200 evaluations, so that a run faster than its PDFs still has some.
- `klip-tpe resume` and `klip-tpe reproduce` take `--pdf-force-every` too.  `PanelProcess.pending` says
  whether one message awaits its report, and `LiveDisplay._submit_render` returns the job's future.
- Docs: DISPLAY.md, RUNNING.md, README.md, CLI.md.  Tests: `tests/test_step_pdfs.py`.

## Unreleased — 2026-11-29 (the slow CI job prints where a stalled test waits)

- CI's slow job runs pytest with `-o faulthandler_timeout=600`, so a test that runs past 10 minutes prints
  every thread's traceback in the job's log.  The job stalled until its 90-minute limit on 2026-11-27 and
  2026-11-28, as it had four times before, and each time the log said nothing of where.  A test that is
  only slow prints the tracebacks once and goes on.  No package changes.

## Unreleased — 2026-11-29 (a run reproduced from its records)

- **`klip-tpe reproduce --run-dir RUN`** (`Runner.reproduce`, `klip_tpe.reproduce.RecordedRun`) reproduces a
  run from its records into a directory of its own, `RUN_reproduced` by default.  Each annulus' calibration comes from
  its `calibration.json`, each search trial's configuration, draws and cards' shares from `results.jsonl`,
  the re-calibrations from where its histories restart, and the generator's state at the end of each
  annulus' search from `rng_states.jsonl`, or from the first validation candidate's `val_cand01.pkl` in a
  run made before.  The validation, the election and every stage after them then draw what the run drew.
  Each score is checked against its record and each winner against `winner.json`, in the log and in
  `reproduce_report.json`.  An interrupted run is reproduced as far as its records go.  The name `replay`
  was taken by the command that re-scores an IDL run's configurations.  A user's note of
  2026-11-28 asked for a way to reproduce a run whose trials in flight moved with the timing from its log
  files rather than from its seed.
- **Runs record the generator's state at the end of each annulus' search** in `rng_states.jsonl`
  (`Runner._record_rng`).
- A reproduction's checkpoint names the run it reproduces (`reproduce_of`), and `resume` refuses its
  directory, which would go on as a search of its own.  A reproduction that stopped is made again in a
  new directory.
- Docs: RUNNING.md ("Reproducing a run from its records", "Cores"), README.md, CLI.md.  Tests:
  `tests/test_reproduce.py`.

## Unreleased — 2026-11-29 (the trials in flight adjust themselves, and a resume can set them)

- **`--batch auto`, the default for a new run (it was 1), starts at 16 trials in flight and adjusts the
  number every 25 trials between 8 and 64** (`RunConfig.batch_auto`, `batch_min`, `batch_max`,
  `batch_adapt_every`, `runner.batch_step`, `Runner._batch_adapt`).  When the main thread waited for the
  oldest trial at least 20 % of a stretch and the workers had room, the number goes up by a quarter.  When
  it waited under 5 %, or the workers were full, it goes down by an eighth, a trial at a time.  Each change
  goes to the log and to `batch.jsonl`, and the checkpoint keeps the number.  A model of NOMIC's Procyon_4
  search at bin 1 gave 1.4 times the pace at 24 trials in flight against 16, and 1.8 times at 32, since
  its CPU workers sat mostly idle.  A user's note of 2026-11-28 asked why the card sat idle in the searches.
  On a serial reducer `auto` keeps one trial in flight.  Under `auto` the trajectory depends on the
  machine's timing.
- **`klip-tpe resume --batch N|auto`** (`Runner.set_batch`) changes a run's trials in flight from there on,
  in the log and in `batch.jsonl`.  A run started before keeps its number until then.
- A pipelined search now refills to the number asked after each trial, which is the old behavior for a
  fixed number.
- Docs: RUNNING.md ("Cores"), CLI.md.  Tests: `tests/test_batch_auto.py`.

## Unreleased — 2026-11-29 (whole trials on the card)

- **A new run sends each trial wholly to a card or to the CPU workers, its clean reduction and every
  draw's injected one** (`--gpu-place whole`, `PartitionedReducer.card_place`, `parallel.card_trial_pick`).
  The trial's place comes from the hash of its tag, so a run and its resumes send each trial to the same
  device, and each record says where it went (`meta.trial_card`, -1 for the CPU workers).  Until now each
  trial sent the card a share of its injected draws, and its clean reduction stayed on the CPU, where its
  score waited for it.  At NOMIC's bin 1 a CPU job took 10 to 18 times a card job, so the card got through
  its share of a trial and waited.  A model of that pipeline gave whole trials 1.2 to 1.45 times the pace.
  A user's note of 2026-11-28 asked why the card sat idle in the searches.
- **`--gpu-share auto` under whole trials starts at 50 % of the trials and re-balances every 25 trials so
  that each card's trials take as long as the CPU workers'** (`parallel.card_balance_trials`), since a
  pipelined search takes its oldest trial first and goes at the pace of the slower ones.  Each change goes
  to the log and to `card_shares.jsonl` (`"place": "whole"`).  A fixed `--gpu-share N` sends N % of the
  trials.
- **A run saved before keeps the split placement**: `card.json` without `place`, a checkpoint without
  `card_place`.  `klip-tpe resume --gpu-place whole` moves it, which starts the automatic share again, and
  `--gpu-place split` keeps a new run on the old placement.
- The cards' lines in the log say which placement the shares follow.
- Docs: RUNNING.md ("The card"), CLI.md.  Tests: `tests/test_card_whole.py`, `tests/test_card_worker.py`.

## Unreleased — 2026-11-29 (the step PDFs no longer hold the run up)

- **A step PDF due while a panel is still being drawn goes with the next panel drawn, named for that
  panel's evaluation, so the run never waits for one** (`LiveDisplay._skip_pdf`).  The annulus' last
  evaluation still gets its PDF.  The run used to draw every PDF due.  On NOMIC's Procyon runs one took
  about 13 s to draw and came due every 5 s, so they queued up for the whole annulus, and each annulus'
  end waited for the queue: 15 min before the run gave up on the panel process, then up to 2 h on the
  render thread, with the workers and the card idle.  A user's note of 2026-11-28 asked why the card
  sat idle in the searches.  The log says so once, and at each annulus' end how many PDFs were drawn
  for the number due.
- **`klip-tpe render --pdf-every N`** (`render_steps(pdf_every=)`) draws the step PDFs afterwards,
  every Nth evaluation's and each annulus' last, into `<out>/annulusNN/`.  One off the `--every` grid is
  drawn as a PDF alone, so the PNGs and the movie stay those of `--every`.
- Docs: DISPLAY.md, RUNNING.md, CLI.md.  Tests: `tests/test_step_pdfs.py`, `tests/test_display.py`.

## Unreleased — 2026-11-28 (the final grid keeps the seams' responses beside its readings)

- **Under the linear mosaic a final grid keeps the seams' responses it measures in its state directory
  (`state/stitch_mosaic.json`), and a stage started again takes them as measured**
  (`Runner.keep_mosaic`).  A user's note of 2026-11-28 found that `paper_runs/fig8_curve.py
  --stitch-blend mosaic`, read in chunks of under three minutes on the paper's runs, measured their
  seams again at every start, for 20 to 76 s a seam, almost half of each chunk on run C.  Those runs
  were made before the mosaic, so `final_results.json` records no responses, and the stage writes
  nothing to a run.  The run's own record still comes first.
- `runner.py`'s docstrings gave 1.19 times the best rule's contrast, the prototype's figure, where the
  package came within 1.28 times it, as this file and RUNNING.md say.
- `fig8_curve.py`'s docstring adds what exact apertures did to the paper's curves under the mosaic, after
  the same note: 3 to 4 % in the median, and up to 37 % at one separation, whose contrast is the median
  over 8 to 12 angles.
- Docs: RUNNING.md ("The seams between annuli"), `paper_runs/fig8_curve.py`.  Tests:
  `tests/test_stitch_mosaic.py`.

## Unreleased — 2026-11-28 (the paper's two check scripts in `paper_runs/`)

- **`paper_runs/check_companion_refit.py`** fits a paper companion again by negative injection, with the
  bilinear or a spline placement, and **`paper_runs/check_despike_nircam.py`** reads injected sources'
  S/N with and without the metric's despike on a paper run.  The paper quotes both scripts' numbers (the
  spline refits beside the bilinear fits, and what the despike does at NIRCam's sampling), and they sat
  untracked in `paper_runs/`.  They are the paper audit's scripts of 2026-11-24, unchanged apart from a
  Returns section in each `main`'s docstring, and take `--code`, `--runs` and `--scratch`, so they run
  from anywhere.  No package code changes.

## Unreleased — 2026-11-28 (the liveness test's process tables clear of pytest's own pid)

- `tests/test_liveness_scan.py`'s two tests whose process tables count on small pids give the scanner a
  pid above Linux's largest.  `registry.processes_for` leaves its own pid out, and in a container
  pytest's pid can be one of a table's, such as 27 (a user's note of 2026-11-28).  No code changes.

## Unreleased — 2026-11-28 (the variance rule leaves out the reduction zone's own edge)

- **The noise-weighted combination's variance over the frames with data (`nw_var = "data"`) no longer
  takes the reduction zone's own edge for a lack of data.**  A user's note of 2026-11-28 found that it
  took each frame's finite pixels, which end at the zone's edge too, and that one NaN anywhere in the
  frames turned the rule on.  On RX J0534 one NaN pixel at a radius of 137 px changed the image of a zone
  of 16.6 to 58.3 px within about 5 px of its edges, by up to 1.2 times the image's scatter.  The
  reducers now pass the masks the partitions' counts come from (`klip.residual_masks`,
  `klip_gpu.residual_masks`, `nw_ang_comb(data=)`), where the residuals' NaN inside the zone count and
  the zone's edge does not.  A zone whose residual frames hold no NaN combines as before, to the bit, on
  the CPU and the card, unless it reaches past the frame's inscribed circle, where the corners a turn
  brings in lack data as NaN do.
- **At the detector's edges these masks are stricter than the rule's first version**, which took each
  derotated frame's finite pixels.  The derotation fills a pixel the NaN reach in part with zeros, so
  those pixels reached about a pixel past the data, and their values entered the variance.  On a
  synthetic cube with moving edges, away from the zones' edges, this moved 41 % of the pixels, 3.5 % by
  more than 0.3 of the image's scatter and none by more than about 1.  Half of the latter lie below
  coverage 0.4 and a quarter above 0.6, since each frame's weight at a pixel comes from the variance at
  its own pupil position, which can lie near a detector edge.  Over 12 such cubes the image's scatter
  over its expected noise changed by less than 0.4 % below coverage 0.3 and fell by 0.4 to 1.1 % above
  it.
- The variance's floor comes from the variance over every frame, as it did before the rule, so pixels
  where every frame holds data keep their weights to the bit.
- `nw_var = "data"` keeps its name, so a run saved under the rule of earlier on 2026-11-28 resumes under
  this one.
- Docs: RUNNING.md ("The noise-weighted combination's variance").  Tests: `tests/test_nw_variance.py`.

## Unreleased — 2026-11-28 (the masked fit's card test on CuPy where there is a card)

- `tests/test_masked_klip_fit.py` compares the card's masked fit with the CPU's on CuPy as well as on
  NumPy where it finds a CUDA card, as `tests/test_gpu_reducer.py`'s card tests do.  No code changes.

## Unreleased — 2026-11-28 (rereduce, elect and rescore take the NaN rules)

- **`rereduce`, `elect` and `rescore` take `--partition-combine`, `--klip-nan-fit`, `--nw-var`,
  `--snr-noise` and `--snr-min-coverage`** for their own reductions and products (`cli._nan_rules_for_run`),
  as they take `--stitch-blend`, so a run made before 2026-11-28, which keeps the old rules on a reread,
  can be reread under the new ones.  Without them the run's own apply.  After a user's note of 2026-11-27,
  which asks for the NOMIC run's winners to be reduced again.
- Docs: RUNNING.md ("A finished run under the new rules"), CLI.md.  Tests:
  `tests/test_nan_rules_rereduce.py`.

## Unreleased — 2026-11-28 (a test of the sampler on a coverage mask wider than its sources' spacing)

- A user's note of 2026-11-27 found two of six sources of a NOMIC run at coverages of 0.41 and 0.12,
  below the run's floor of 0.5, under code from before the sampler's fallback of 2026-11-25
  (`RunConfig.sampler_fallback`).  The fallback covers it, and
  `tests/test_sampler_rule_breaks.py` now checks it on a `forbidden_mask` over a sector of 80 to 280
  degrees, as `min_coverage` makes one, where six evenly spaced sources cannot all miss it.  No code
  changes.

## Unreleased — 2026-11-28 (the S/N maps' noise map, from the residual frames' counts)

After a user's note of 2026-11-27, on the edge-of-frame artifacts of NOMIC's Procyon_3 and 4.

- **A new run's S/N maps divide each image by its expected noise over its median before the matched
  filter** (`RunConfig.snr_noise`, `products.snr_map(noise=)`).  The S/N maps took one noise per radius
  from the pixels the coverage mask left and applied it to every pixel, so where few frames hold data the
  maps read false features: 1,149 pixels above 5 in the note's annulus.  The expected noise comes from the
  residual frames' counts and each partition's noise per frame, as the partitions are weighted
  (`reducer.expected_noise`), and the pixels where fewer than 0.05 of the residual frames hold data are
  blank (`RunConfig.snr_min_coverage`).
- The annuli's winners write their noise maps (`best_noise.fits`, and in `final_grid/` for a winner the
  final grid changed), and the final and running stitches stitch them as they stitch the images
  (`stitch.stitch_noise`, `klip_stitched_noise.fits`, `klip_stitched_running_noise.fits`), so the
  stitched S/N maps, the tile-wise maps, `rereduce`'s and the live display's S/N cells take them.  The
  headers carry `SNRNOISE` and `SNRMINCV`.  The search's score, the verify and the curves keep their
  rings.
- A run saved before 2026-11-28, and `--from-idl-setup` runs, keep one noise per radius.
  `--snr-noise` and `--snr-min-coverage` on the run commands.
- Docs: RUNNING.md ("The S/N maps' noise map"), CLI.md.  Tests: `tests/test_noise_map_snr.py`.

## Unreleased — 2026-11-28 (the noise-weighted combination's variance over the frames with data)

After a user's note of 2026-11-27, on the edge-of-frame artifacts of NOMIC's Procyon_3 and 4.

- **On frames that hold NaN, a new run's noise-weighted combination takes each pixel's variance over
  the frames that hold data there** (`RunConfig.nw_var = "data"`, `klip.nw_ang_comb(nan_var=)`, the
  request's `nw_var`).  It took it over every frame with NaN as 0, so where a fraction f of the frames
  hold data the variance came out about f times too small and those frames' edge pixels were weighted
  up.  A frame holds data at a pupil pixel when its finite pixels, turned back with it, cover the
  pixel's whole stencil, and a pixel with fewer than 3 such frames takes the median variance of the
  others.  The floor, the turns and the weights are as before, and so is every pixel where all the
  frames hold data.  On the note's Procyon annulus the median 5 sigma contrast went from 0.68 to 0.61
  of the run's, on top of the per-pixel partition weights.
- The KLIP-FM frames take the science frames' variance, and the card takes the same rule
  (`klip_gpu.nw_ang_comb(nan_var=)`).  Frames without NaN combine as before, to the bit.  `"all"` keeps
  the variance over every frame, as runs saved before 2026-11-28 and `--from-idl-setup` runs do, and a
  resume keeps the run's rule (`reducer.set_nw_var`).  `--nw-var` on the run commands.
- Docs: RUNNING.md ("The noise-weighted combination's variance"), CLI.md.  Tests:
  `tests/test_nw_variance.py`.

## Unreleased — 2026-11-28 (the masked KLIP fit)

After a user's note of 2026-11-27, on the edge-of-frame artifacts of NOMIC's Procyon_3 and 4.

- **A new run fits each target, zone by zone, on the pixels where it and every one of its references
  hold data** (`RunConfig.klip_nan_fit = "masked"`, `KLIPParams.nan_fit`, the request's `klip_nan_fit`).
  The rest of the zone is NaN for that target, and a zone with fewer than 50 such pixels
  (`KLIPParams.nan_min_px`) stays NaN.  Zero-filled, a reference's NaN edge entered the basis as a step
  to 0 and a target pixel outside some references' data got a model biased toward 0.  On the note's
  Procyon annulus the noise ran 19 % above the frame-count model below a coverage of 0.25 and false
  features reached S/N 5.  Frames without NaN get the same fit, to the bit.
- Every path follows: the per-target path, the zone Gram (a target whose zone holds NaN goes to the
  per-target path), the shared basis (each target where it and every basis frame hold data, the targets
  with the same pixels on one basis), a searched reference library, `k_scan` and KLIP-FM.  The card
  forms each such target's Gram matrix over its pixels alone (`klip_gpu.masked_residuals`), so the CPU's
  clean draws and the card's injected draws take the same fit.  The notes count the targets fit on part
  of a zone (`masked_fits`), those left NaN (`masked_short`) and the pixels left out (`masked_px`).
- `"zero"` keeps the zero fill, as runs saved before 2026-11-28 and `--from-idl-setup` runs do, and a
  resume keeps the run's rule (`reducer.set_nan_fit`, `Runner._install_nan_fit`).  A run on frames with
  NaN that keeps it says so in its log.  `--klip-nan-fit` on the run commands.  The synthetic reducers
  leave the new request key out of their seeds.
- Docs: RUNNING.md ("The masked KLIP fit"), CLI.md.  Tests: `tests/test_masked_klip_fit.py`, and
  `tests/test_coverage.py` pins the zero fill where it tests it.

## Unreleased — 2026-11-28 (the card's bins of frames that hold NaN, as the CPU's)

Found while testing the masked KLIP fit of a user's note of 2026-11-27.

- **The card's bins are NaN only where one of their own frames is** (`klip_gpu.bin_cube`, used by
  `GPUKLIPReducer`).  The card averaged each bin with a matrix whose zeros times NaN are NaN, so a pixel
  NaN in any frame was NaN in every bin, while the CPU's bins (`klip.bin_by_groups`) lose only what one
  of their own frames lacks.  On frames whose edge moves from frame to frame, as NOMIC's does, a run
  that reduced its clean draws on the CPU and its injected draws on the card compared two different
  reductions near the edge.  On a synthetic cube with a moving edge and bins of 2 the two images
  differed by up to 5 times the noise, and now agree to 4e-5 of it.  Frames without NaN, and bins of
  1, are as before.
- Docs: RUNNING.md ("Frames that hold NaN beyond their edge").  Tests: `tests/test_card_bins_nan.py`.

## Unreleased — 2026-11-28 (the partitions combined pixel by pixel by their frames with data)

After a user's note of 2026-11-27, on the edge-of-frame artifacts of NOMIC's Procyon_3 and 4.

- **A new run weights each partition at each pixel by the fraction of its residual frames that hold
  data there** (`RunConfig.partition_combine = "coverage"`, `PartitionedReducer.combine`,
  `reducer.pixel_weights`), times its own weight (`--weighting`).  With one weight per partition a
  partition's image entered at full weight where only a few of its frames reach, and in frames that
  hold NaN each partition's coverage edge drew a bright or dark line.  Frames without NaN combine as
  before, to the bit, wherever every turn keeps the pixel inside the frame.
- A residual frame has data at a pixel when its residuals, turned north up, cover the pixel's whole
  bilinear stencil (`klip.residual_counts`, `klip.turn_mask`, `klip.MASK_ON`).  Its own NaN count, and
  so do the corners a turn brings in from outside the frame.  The reduction zone's edge does not.  The
  CPU and GPU reducers return the counts, the number of frames and the noise per frame with each
  image (`ReductionResult.counts`, `n_frames`, `frame_noise`, the noise from `klip.residual_noise`), and
  `EvalImages` keeps them with the weights used (`weight_maps`, `combine`).
- `"inverse_variance"` weighs a partition by its frames with data over its noise per frame squared.
  It is not the default: the IDL predecessor rejected inverse-variance night weights because an
  over-subtracted night is quiet and keeps little of a source.  `"scalar"` keeps one weight per
  partition, as runs saved before 2026-11-28 and `--from-idl-setup` runs do.  A resume keeps the run's
  combination, and its `partition_weighting` too, which a resume used to take from the command line.
- The KLIP-FM images, the per-partition k of `--k-mode scan` and the verify's subsets of nights and
  night-STIM map take the same weights (`combine_stack`, `verify.combine_nights` and
  `verify.night_stim` take a map per image).  A backend that does not count its frames combines with
  one weight each, and the log says so.  `--partition-combine` on the run commands.
- Docs: RUNNING.md ("The partitions combined pixel by pixel"), CLI.md.  Tests:
  `tests/test_partition_pixel_weights.py`.

## Unreleased — 2026-11-28 (the seams weighted by each annulus' response over its noise, the linear mosaic)

Kevin's choice of 2026-11-28, after the seam rules were compared on the paper's beta Pic run.

- **A new run joins its annuli at each seam by the linear mosaic** (`RunConfig.stitch_blend = "mosaic"`,
  `Runner._mosaic_seams`, `stitch.seam_weight_maps`).  Each edge two annuli share is padded by 2 px on
  both sides, and each pixel of the band is weighted by each annulus' response to a point source over
  its noise variance there, `T(r)/sigma(r)^2`, the weights of a radio linear mosaic (Cornwell, Holdaway et
  al. 1993, Sault, Staveley-Smith & Brouw 1996).  The 1/sigma^2 blend of runs made before 2026-11-25 is
  this rule with the responses set equal, and it gave the band to an annulus that keeps almost nothing
  of a source there.  Ownership, the default from 2026-11-25, lost the other side of the seam.
- At the end of a run each seam's two final configurations are reduced clean and with a source every
  0.5 px across the band (2.5 px each side of the seam), at 8 angles clear of the sampler's rules
  (`RunConfig.mosaic_angles`) and at twice the geometric mean of the two annuli' contrasts for S/N 5
  (`RunConfig.mosaic_contrast_factor`).  The response is the median flux in the aperture per unit
  contrast, the noise the clean image's robust scatter in a 1 px ring.  178 reductions a seam.
  `final_results.json` records them (`stitch_mosaic`), and a resume, `rereduce`, `elect`, `rescore`,
  `chainfit` and the final grid take them as measured for the same annulus, configuration and seam.
  The final grid measures a configuration it assigns that the run did not.  The header gives `MOSAIC`,
  the number of seams measured, and the log a line per seam.
- On the beta Pic run, Fig. 8's points near the seams read 8.43e-4, 6.36e-4, 2.70e-4, 1.31e-4, 4.87e-5
  and 4.93e-5 at 0.245, 0.299, 0.359, 0.424, 0.620 and 0.696", with no position left below S/N 5.  The
  1/sigma^2 blend left 4 of 10 at 0.299" and ownership 4 of 8 at 0.359".  Across both seams in 0.5 px
  steps the mosaic came within 1.28 times the best of the five rules compared (the blend, ownership,
  equal weights, each point on its own annulus' image, the mosaic) at every radius, and left 1 of 150
  positions short of S/N 5 at the 12 px seam, against 21 for the blend and 12 for ownership.  It costs
  most 1 px inside that seam, 1.18 times ownership's contrast.
- `stitch.stitch_tiles` and `stitch.stitch_stacks` take a weight map per image as well as a number.  The
  running stitch blends its bands with equal weights, and its per-partition cube too except under
  `"weighted"`.  `legacy_stitch` keeps equal weights with no measurement.  A run saved before
  2026-11-25 resumes with `"weighted"` and one saved with `"own"` keeps it.  `--stitch-blend mosaic` on
  the run commands, `rereduce`, `elect`, `rescore` and `paper_runs/fig8_curve.py`.
- Docs: RUNNING.md ("The seams between annuli"), CLI.md.  Tests: `tests/test_stitch_mosaic.py`.

## Unreleased — 2026-11-27 (the README's panel from five annuli of 3 FWHM)

- **The README's panel is RX J0534's run with annuli of 3 FWHM and an annulus on each boundary**
  (Kevin Wagner, 2026-11-23 and 27).  `docs/img/step_display.png` is now the last panel of
  `scripts/readme_panel.py --ann-fwhm 1.5 --extra-annuli 2 --seam-annuli`, run on `76c1c64` from
  2026-11-23 to 27: three touching annuli of 3 FWHM from 0.25" to 1.11" and one on each of their
  two boundaries, 3,000 evaluations each, with the final-image grid's winners in the stitch.  The
  stitched images hold no KLIP zone edge and show no ring at the tile edges.  On the stitch the
  companion reads S/N 7.55 (FAP 1.0E-07, a detection at the operating FAP; 9.02 in the
  three-annulus run) and the ten injected sources 7.4 to 17.2.  It replaces the second annulus'
  frame of 2026-11-21, whose touching annuli showed a dark ring just outside the 0.58" boundary.
- **`scripts/readme_panel.py --ann-fwhm N`** passes the half-width of the companion's annulus in
  FWHM to `run_rxj0534.py` (default 2), with a default run directory of its own,
  `~/klip_tpe_runs/rxj0534/readme_<2N>fwhm`, so no run of another layout is resumed.
- **`scripts/run_rxj0534.py` and `scripts/run_rxj0534.sh` read the data from
  `/Volumes/RAID64TB/LMIRCam` by default**, where it now lives; `LMIRCAM_ROOT` still overrides it.

## Unreleased — 2026-11-25 (the processes of a run counted by their arguments, and one writer per run)

After a note from the NOMIC archive session of 2026-11-25.

- **A process counts as part of a run only when it runs klip-tpe and names the run**
  (`registry.processes_for`, `registry._entry_point`, `registry._names_run`).  A process counted when
  its command line held the run directory or only its name, held `klip-tpe` or `klip_tpe`, and its
  program was not on a list of shells and tools.  So a `tee -a .../klip_tpe/run_a.log` in a resume's
  own pipeline blocked the resume ("still running (1 process(es), last wrote 117s ago)") while `runs
  --stop` found nothing, an analysis script given the run counted, and a run of the same name in
  another folder claimed the other's processes.  Now its program has to be `klip-tpe`, or an
  interpreter running the `klip-tpe` script or `-m klip_tpe`, and one argument has to resolve to the
  run directory, a relative one against the process's working directory (`/proc/<pid>/cwd`, or
  psutil elsewhere).  A pid the registry recorded for the run counts while its command line ends as
  recorded, which covers a run a script started and a bare `klip-tpe resume`, and the processes a
  counted one forks count with it.
- **`klip-tpe runs --stop PATH` stops that run alone** (`registry.runs_named`).  Every argument was
  cut to its name, so a full path stopped every run of that name.  A bare name now stops the one run
  of that name, and where several folders hold one, it lists them for a path and stops none.
- **One writer per run** (`registry.RunLock`, `registry.lock_holder`, `Runner.run`).  A run takes an
  exclusive `flock` on `run.lock` in its directory before it writes and holds it to its end, so a second
  writer, a resume included, is refused.  The kernel drops the lock when the process ends, so a crash
  leaves none.  `klip-tpe resume` refuses a run whose lock another process holds, and a run whose
  processes the scan finds.  The check (`lock_holder`) opens `run.lock` read-only and tries a shared
  lock, so the commands that read a run and make the same check (`rereduce`, `rescore`, `elect`,
  `extract`, `render`, `fit-chain`) write nothing in its directory, and a run that finds the lock taken
  tries again for half a second (`RunLock.acquire(wait=)`), so a check in flight never refuses it.
  `flock` is reliable on local disks, so check it before relying on it over NFS.
- Docs: RUNNING.md ("Knowing what is running, and getting a run back").  Tests:
  `tests/test_liveness_scan.py`, with the note's cases.

## Unreleased — 2026-11-25 (the audit's smaller points)

From the audit of 2026-11-25.

- **The frame selection's description** (`docs/CUSTOM_PIPELINE.md`, section 4).  It said the three
  cuts were normalized so that 1 is the median.  `klip.frame_selection_mask` cuts `noises` and
  `coronoise` at a multiple of their mean over the frames, and `corr_thresh` is an absolute
  correlation.  The section now says so, with the floor on the frames kept.
- **`backends.pyklip.dataset_from_pyklip(fill_nan=)`**.  The loader set a science frame's NaN pixels
  to 0, so KLIP counted them as data at 0.  `fill_nan=False` keeps them NaN for the reducer, which
  leaves them out of the high-pass and keeps them NaN in the residuals.  The default stays True, so
  the JWST loaders and their runs read their frames as before.
- **`t_fap`'s docstring** says its `n - 2` degrees of freedom are the IDL predecessor's, one fewer
  than `n` noise samples give, with the calibration measured at a fixed pixel.
- **Dead code**.  `Runner._search_annulus` lost its unused `start_index` (it always continued from
  the history's length) and an unused local, and `stpsf_psf.unocculted_ee` an unused read of the
  cache's plate scale.
- Unchanged by decision: the KLIP zones and `metrics.radprof` stay centered on `(nx/2, ny/2)`, 0.71 px
  from the star, as in the IDL predecessor and as their docstrings say.  Moving them would change
  every run's reductions and objective.
- Tests: `tests/test_backends.py` for `fill_nan`.

## Unreleased — 2026-11-25 (the injected stamps normalized in the aperture the star's flux is measured in)

From the audit of 2026-11-25.

- **`TemplatePSF` and `LibraryPSF` normalize their stamps in the exact aperture**
  (`injection.TemplatePSF.set_ee_aperture`, `LibraryPSF.set_ee_aperture`, `RunConfig.ee_aperture`,
  `--ee-aperture`).  They summed the whole pixels inside `ee_radius_px`, while
  `generic.star_flux_from_aperture_photometry` and `stpsf_psf.unocculted_ee` measure the star's flux
  in the exact aperture, so an injected source carried exact over whole of the flux its contrast
  asked for.  For a Gaussian template that is 0.90 to 1.03 for radii from FWHM/2 to one FWHM (0.80 at
  FWHM/2 on a 2.3 px FWHM) and within 0.2 % from 1.5 FWHM, and the cached JWST grids give 0.9885 to
  1.0021.  A model normalized over its whole stamp, as the generic path and the paper's NACO and
  SPHERE runs, is unchanged, as are `AiryPSF` and `FramePSF`.
- NEAR's flux unit, the B template's flux inside 1 lambda/D, is measured the same way as its stamps
  (`near.template_flux_unit(exact=)`, both kept for each normalization).
- `stpsf_psf.unocculted_ee` centers its aperture on the PSF (`center="psf"`).  STPSF's NIRCam MASKRND
  PSF sits 0.76 px from the image's middle, which changed the encircled energy by 3 % at 3 px and by
  0.2 % at the 7.5 and 16.5 px of the cached grids.  `stpsf_psf.star_flux_pair` gives the star flux
  for each normalization, and the paper's NIRCam runs (`paper_runs/run_demos.py`) take it.
  `miri.star_flux_from_flux_density` takes `ee_center` too.  `stpsf_psf._ap_sum`, the throughput of
  a newly computed grid, sums exactly as well, while a cached grid keeps its throughput.
- `"exact"` is the default for new runs and for the models.  `"whole"` keeps the old stamps to the
  bit, and a run saved before 2026-11-25 resumes with it, as do `--from-idl-setup` runs.  Each request
  carries the run's aperture (`KLIPReducer.use_ee_aperture`), so worker processes forked before the
  run was built take it, and a resumed run edits its frames with it.  The synthetic reducer leaves it
  out of the seed of its noise, as it does the eigenvalue cut.  A MIRI run built by
  `scripts/run_miri.py` takes one star flux, now measured about the PSF, within 0.1 % of before at
  radii from 4.5 px.
- Docs: FLUX_CALIBRATION.md ("The aperture is summed as the star's flux is"), CLI.md.  Tests:
  `tests/test_ee_aperture.py`, and `tests/test_injection.py` for the exact normalization.

## Unreleased — 2026-11-25 (the contrast grid's apertures summed exactly)

From the audit of 2026-11-25.

- **The aperture S/N sums each pixel by its exact area inside an aperture**
  (`metrics._aperture_sum(exact=)`, `metrics.aperture_mawet_snr(exact=)`, `ContrastGridConfig.aperture`,
  `--cg-aperture`).  It summed the whole pixels whose centers lay within FWHM/2, where the IDL
  predecessor's contrast generators use `aper, /exact`.  The count moved with the sub-pixel position,
  3 to 6 pixels at a 2.3 px FWHM and 10 to 14 at 4 px.  On zero-mean noise the median S/N was the
  same (whole over exact 1.00 to 1.02), with 5 to 7 % more scatter per position at 2.3 to 4 px, and a
  constant level of 3 times the pixel rms lowered it 7 % at 2.3 px.  The exact sum leaves it unchanged
  by a constant level, and the matched-filter S/N was already invariant.
- `"exact"` is the default for new runs and for `aperture_mawet_snr`.  `"whole"` keeps the old sums,
  and a run saved before 2026-11-25 resumes with it, so its contrast grid and final-grid curve
  reproduce.  The final grid's kept readings of such a run keep their fingerprint.
  `paper_runs/fig8_curve.py --cg-aperture whole` reads Fig. 8 as the paper did.
  `metrics.injection_difference_snr`, the IDL predecessor's `near2_snr_inj`, keeps whole pixels.
- Docs: RUNNING.md (the bullet on the grid's apertures), CLI.md.  Tests: `tests/test_exact_aperture.py`.

## Unreleased — 2026-11-25 (a draw of injections that breaks the sampler's rules, placed one source at a time)

From the audit of 2026-11-25.

- **A draw that breaks a rule at every try is placed again one source at a time**
  (`positions.PositionSampler.sample`, `PositionSampler.fallback`, `RunConfig.sampler_fallback`).  The
  sampler places a draw's sources evenly in angle and draws only the first angle.  After 30 tries
  that broke a rule (a known source's keep-out, a forbidden sector, another source's sidelobe, the
  mask) it handed back the last draw as it was, and nothing counted or logged it.  Evenly spaced
  sources cannot all miss sectors that lie a multiple of their spacing apart.  With sectors every
  90 deg of +/- 15 deg or more every draw of 3 or 6 sources broke a rule, and no draw of 2 or 4 did.
  With MIRI's throughput maps and two rolls 10 deg apart the sectors at 0.5" are +/- 16.5 to 25.5
  deg, so every draw of 3 or 6.  `scripts/run_miri.py` computes its sectors at the first annulus' mid
  radius, where they are +/- 10 deg, and stayed at 0.2 % or less.
- Such a draw now keeps its separations, and each source takes, of 72 angles drawn, the one clear of
  the rules and of the sources placed before it that lies farthest in angle from them.  A draw that
  fits is drawn as before, with the generator in the same state after it.  The draws placed this way
  and those that still break a rule are counted (`n_fallbacks`, `n_rule_breaks`), the first of each
  kind warns, and the log counts both at each annulus' end (`Runner._sampler_note`).
- A run saved before 2026-11-25 resumes with the fallback off, and so do `--from-idl-setup` runs, so
  their draws reproduce.
- Docs: RUNNING.md (the bullet on the sampler under `--forbidden-pa`).  Tests:
  `tests/test_sampler_rule_breaks.py`.

## Unreleased — 2026-11-25 (the KL modes' eigenvalue cut at the round-off floor)

From the audit of 2026-11-25.

- **A KL mode is dropped only when its eigenvalue is round-off** (`klip.eig_floor`,
  `KLIPParams.eig_tol`, `RunConfig.klip_eig_cut`, `--klip-eig-cut`, `reducer.set_eig_cut`).  Every mode
  whose eigenvalue lay below 1e-6 was dropped, the IDL predecessor's absolute cut in
  `get_klip_basis_new.pro`, in `klip._basis_scale`, KLIP-FM's `_FM_TOL` and the card's `EIG_TOL`.
  Frames of small values lost modes they asked for, and nothing said so.  The same cube times 1 to
  1e-4 gave one image, at 1e-5 and 1e-6 one mode was left whatever k asked, and at 1e-7 nothing was
  subtracted, where an injected source read S/N 4.25 against 19.45.  A cube in units of the star's
  peak can lie there.
- The cut is now `m eps lam_max` for the `m x m` covariance in float64, the floor
  `scipy.linalg.pinvh` and `numpy.linalg.matrix_rank` take as zero.  In 520 random rank-deficient
  covariances the null eigenvalue came out at a median 1 % of it and never above 26 %.  pyKLIP drops
  eigenvalues at or below 0, and VIP's SVD drops none.  KLIP-FM's test for two eigenvalues too close
  to divide by their difference is now 1e-6 of the eigenvalue, where the absolute cut floored it at
  1e-6, so the forward model of a cube times `s` is the forward model times `s`.  The CPU path, the
  zone Gram, KLIP-FM and the card (`klip_gpu.kept_modes`, per eigenproblem) take the same cut.
- On the paper's beta Pic run the three winners' clean images and annulus 1's forward model come
  out the same to the bit under either cut, and equal the run's `best_clean.fits` with scipy's
  rotation.  Still, `"absolute"` keeps the old cut, and a run saved before 2026-11-25 resumes with
  it, as do `--from-idl-setup` runs.  The log says when a run keeps it.  `klip.klip_basis` and
  `klip.klip_fm_zone` take `tol=None` (the floor) by default, and `tol=1e-6`
  (`klip.EIG_TOL_IDL`) gives the old cut.
- Each request carries the run's cut (`klip_eig_cut`), so worker processes forked before the run was
  built take it.  The synthetic reducer, which seeds its noise from a request's parameters, leaves it
  out of the seed (`synthetic._UNSEEDED`), so a synthetic run draws what it drew before.
- Docs: RUNNING.md ("The eigenvalue cut of the KL modes"), CLI.md.  Tests: `tests/test_eig_cut.py`.

## Unreleased — 2026-11-25 (the contrast grid's median counts the blocked positions)

From the audit of 2026-11-25.

- **A blocked position counts in the curve** (`contrast_grid.summarize`, which the per-annulus grid
  and the final grid's curve take).  A position that never reaches the target S/N, at the contrast
  cap or within the reductions allowed, lies above every contrast tried, yet it was left out of the
  median and the percentiles.  It now counts as a value above all the settled ones.  A statistic
  that falls among the blocked positions has no value, the median when half or more of a
  separation's positions are blocked and the 84th percentile from about one in six.  On the paper's
  beta Pic run the 6 settled positions at 0.299" gave 1.03e-3, and the 10 tested give 1.38e-3 and no
  84th percentile.  The four blocked there came from the seam (the stitch fix of this date), and the
  paper's other two runs have no blocked position (166 of 166 and 213 of 213 settled).
- The settled positions alone stay as `curve_settled`, `p16_settled` and `p84_settled`, as the IDL
  predecessor's contrast generators give them.  `contrast_grid.txt` and `final_grid/curve.txt` gain
  the columns `n_blocked` and `median_settled` at the end of each line, and
  `paper_runs/fig8_curve.py` keeps the settled statistics in its summary.  The curve is a product
  and steers no search, so a resumed run takes the new median in what it writes from then on.
- Docs: RUNNING.md (the bullet on the curve at a separation).  Tests: `tests/test_contrast_grid.py`.

## Unreleased — 2026-11-25 (angles that cross a branch cut, on one branch)

From the audit of 2026-11-25.

- **A dataset puts angles that cross a branch cut on one branch** (`klip.unwrap_angles`,
  `Dataset.__post_init__`).  Parallactic and roll angles are stored in (-180, 180] or [0, 360), and
  no loader unwrapped them.  `klip.reference_mask`, `_bin_groups`, the guards' reference fractions
  and every PA span take differences of the angles as stored.  A 60 deg sequence stored as 150 to
  180 and -180 to -150 read a span of 358.5 deg, and a frame's neighbor 1 deg away across the cut
  counted as a reference 359 deg away.  With `anglemax` 60 the median frame kept 8 references where
  the continuous sequence keeps 31, 12 of the 60 frames were dropped, and a synthetic cube's image
  differed from the continuous sequence's by 3.3 times its rms.
- The angles are cut at the largest gap round the circle, and each moves by a whole number of
  turns, which changes no derotation.  A sequence that spans less than 180 deg as stored comes back
  untouched, and the first frame keeps its angle.  `meta["angles_unwrapped"]` counts the frames
  moved, and the run's log names each dataset whose angles moved (`Runner._note_unwrapped_angles`).
- Exposed: targets that transit south of the zenith at the VLT or north of it at the LBT, with raw
  parallactic angles, and JWST rolls on both sides of 0/360.  None of the runs the audit could read
  crossed a cut, with spans of 33.8 to 126.9 deg.  A run made on frames that did would reduce
  differently on resume, its references now the ones the sequence has.
- Docs: CUSTOM_PIPELINE.md (section 1).  Tests: `tests/test_angle_wrap.py`.

## Unreleased — 2026-11-25 (a source read where it is given, and the blind search's FAP over the field)

From the audit of 2026-11-25.

- **A source whose position is given is read at that position** (`RunConfig.verify_position`,
  `--verify-position`, `verify.search_px`).  The verify read every source at the matched filter's
  peak within 1.5 px and converted that S/N with the small-sample t-test, which gives the FAP of a
  fixed pixel.  The highest of the 9 pixels within 1.5 px reads higher.  On Gaussian noise
  correlated at the PSF, at source-free positions, the S/N rose by 0.75, 0.46 and 0.29 on average
  at FWHMs of 2.3, 4.0 and 6.4 px, and the FAP was reached 2.7 to 4.6, 1.9 to 3.8 and 1.6 to 2.4
  times as often as it said at nominal FAPs of 0.1 to 1e-4 (130,500 positions).  Read at the given
  pixel the t-test is calibrated, 1.0 to 1.2 times down to 1.35e-3 and on the safe side at 1e-4.  A known companion, a `--known` position and an
  injection are now read at their positions in the verify's Path A, subsets, solved contrasts and
  bootstrap, in the stitched and tile verifies, in the final grid's readings, and in the contrast
  grid under `--cg-snr matched`.  `verify_report.txt` gives the peak within FWHM/2 beside it
  (`snr_peak`), for display and not for the FAP.
- **A candidate the blind search found takes its FAP over the field from random-field theory**
  (`verify.field_fap`, `verify.field_smoothness`, `verify.field_geometry`).  It is read at the matched
  filter's peak within FWHM/2.  The FAP over the field is `1 - exp(-E)`, with `E` the expected Euler
  characteristic of the S/N map above the candidate's level (Worsley et al. 1996, Human Brain
  Mapping 4, 58).  `E` comes from the searched annulus' area and perimeter in units of the map's
  smoothness, which is measured on the map from its lag-1 autocorrelation (Forman et al. 1995,
  Magn. Reson. Med. 33, 636).  The candidate's local FAP enters as the Gaussian level of the same tail.
  The old correction `1 - (1 - p)^N_resel` counts independent patches of noise but not that each
  patch's highest pixel reads above its center.  On 18,000 source-free fields at a FWHM of 4 px it
  was reached 2.7, 3.0 and 3.4 times as often as it said at 0.1, 0.05 and 0.01.  The random-field
  FAP is reached 0.83, 0.85 and 0.67 times as often (12,000 fields), so it errs on the safe side.
  From 0.5 to 0.01 it is reached 0.68 to 0.82 times as often at a FWHM of 2.3 px and 0.89 to 1.05
  times at 6.4 px (8,000 fields each).  The theory errs that way on a field sampled in pixels, and
  on a Gaussian field of known scatter at 4 px it is reached 0.82 to 0.93 times as often (3,000
  fields).  A Gaussian tail in place of the
  t-test's on the same peaks would be reached 2.4 to 6 times as often at 0.1 to 0.01, since the
  ring's scatter is uncertain at small radii.  `candidates.txt`
  says which correction its FAP column carries, with the field's area, perimeter and smoothness.
- `"given"` is the default for new runs.  `"peak"` keeps the 1.5 px search and the count of
  resolution elements.  A run saved before 2026-11-25 resumes with it, and so do `--verify-snr idl`
  and `--from-idl-setup` runs, so their products reproduce.  `rereduce`, `rescore` and `elect` take
  `--verify-position` for a finished run.  The final grid's kept readings of a run that keeps
  `"peak"` keep their fingerprint.
- The search's objective keeps its metric's peak search.  It ranks configurations by the S/N of
  injected sources and reports no FAP.
- The verify functions' search radius `srad` defaults to where their `rules` say, the position or,
  under the rules of a run made before 2026-11-25, the peak within 1.5 px.
- Docs: RUNNING.md (the bullets on where a source is read), CLI.md.  Tests:
  `tests/test_verify_position.py`.  `tests/test_docstrings.py` now checks `candidates.py`, whose
  docstrings come up to the rule.

## Unreleased — 2026-11-25 (each pixel of the stitch from its own annulus)

From the audit of 2026-11-25.

- **The stitch takes each pixel from the annulus whose tile holds it** (`RunConfig.stitch_blend`,
  `--stitch-blend`, `Runner._tile_pads`, `stitch.tile_masks`).  A run padded each edge two annuli share
  by 2 px on both sides and blended the band, by `1/sigma^2` of each annulus' median noise in the final
  products.  The noise falls steeply with radius, so the outer annulus won the whole band, the last
  2 px inside the inner annulus' tile included, where it reads its own padding.  Its configuration was
  never searched or validated there and may keep almost none of a source.  On the paper's beta Pic run
  (NACO, edges 6, 12, 24, 40 px) the weights were 0.0016, 0.53 and 1.0.  Annulus 2's winner keeps 0.1 %
  of a source 1 px inside the 12 px seam, and the stitch kept a median 8 % of what annulus 1's image
  holds.  A source of contrast 9.7e-4 at the grid's 10 angles read a median S/N of 3.4 at 11 px, 3.9 at
  12 px and 6.3 at 13 px, against 8.9, 8.8 and 8.2 with each pixel from its own annulus.  Four positions
  at 0.299" in the paper's Fig. 8 never reached S/N 5 for this reason.
- `"own"` is the default for new runs.  A pixel exactly on an edge two tiles share without a pad goes
  to the outer tile, in the stitches, the per-partition stacks and the param maps.  `"weighted"` keeps the
  blend, and a run saved before 2026-11-25 resumes with it, so its products reproduce.  `rereduce`,
  `elect` and `rescore` take `--stitch-blend` for a finished run, `paper_runs/fig8_curve.py` takes it to
  read Fig. 8 again, and `idl_compare` keeps the blend of the IDL predecessor.  The final stitch's header
  records the rule (`STBLEND`), and the final grid's record names it, its report saying "no pads
  between overlapping annuli, each pixel from its tile's annulus (stitch blend own)".
- Why ownership: fields that combine overlapping images weight each by its response over its noise
  variance (Sault, Staveley-Smith & Brouw 1996 for radio mosaics, Roemer et al. 1990 for MRI coils).
  The blend was that rule with the response set equal for both annuli, while a KLIP reduction's
  throughput can differ 100 times across a seam.  Without each reduction's throughput measured where
  it is used, the rule gives an annulus no weight outside its zone.  pyKLIP and VIP also process each
  pixel in one zone.  A response-weighted blend measured on the beta Pic run reads 7.1, 14.2 and 14.4 at
  11, 12 and 13 px: better where annulus 2's winner keeps little of a source near its inner edge even
  inside its zone, worse at 11 px, where the two reductions' shared noise counts.
- Docs: RUNNING.md ("The seams between annuli"), CLI.md.  Tests: `tests/test_stitch_blend.py`, and
  `tests/test_edge_padding.py`, `tests/test_stitch_all_sources.py` and `tests/test_final_grid.py` for
  the blend's pads.

## Unreleased — 2026-11-23 (little field rotation, the companions in the S/N maps, and a stitch whose noise falls continuously)

After a user's note of 2026-11-22, from an LBTI/LMIRCam run of 189 frames over 12.7 deg.

- **The reference-count guard works when `anglemax` is pinned** (`feasibility.ReferenceCountGuard`).
  `make_space` pins `anglemax` at 360 for a PA span of 20 deg or less, and the guard then returned
  every point as it came.  `klip_annular` falls back to all other frames for a target with fewer
  than 4 references, so any `angsep` past the rotation gave the same reduction, whatever its value.
  On that run all five validated winners sat on the plateau, their `angsep` of 1.7 to 3.0 lambda/D
  unlike what was done, and the search spent much of its budget there.  The guard now takes the
  pinned value and projects `angsep` alone, to the largest that leaves `n_min_ref` references for 95 %
  of the targets.  Its docstrings come up to the rule.
- **The S/N maps leave the known companions out of the noise** (`Runner._snr_map`, and the S/N map
  `find_candidates` makes).  Only the sidelobe rule's arcs kept them out, so with the rule off, the
  default, each companion counted in its own radius' noise, and a bright one read as little as half
  its S/N in `klip_stitched_snr.fits`.  Each companion's 1.5 FWHM keep-out now leaves the noise
  whatever the rule, the metric's companions and the sampler's.
- **The stitched image cells' noise falls continuously away from the star** (`display._radial_gain`,
  `STITCH_SCALE`).  Each tile over its own sigma made the displayed noise fall within each tile and
  jump back up at the next edge, a sawtooth, and one stretch shows each annulus' own level.  The
  default is now the `radial_gain` of the note's driver: the stitch's robust scatter in 2 px rings, the
  known companions left out, a running median of 5 rings within each annulus, one power law in
  radius fitted to all of them, and a gain of the power law over the smoothed scatter, within each
  pixel's annulus.  On that run's stitch the package's gain equals the driver's, and the displayed
  noise just outside each inner edge over just inside it comes out at 0.93 to 0.98, where the power
  law gives 0.90 to 0.96, against 0.91 to 1.40 with the tiles' sigmas.  The color bar says the stitch
  is radially scaled, and the S/N cells keep the unscaled stitch.  `--stitch-scale tile` or `one` (the
  run commands, `resume` and `render`), `LiveDisplay(stitch_scale=)`, `render_steps(stitch_scale=)`
  and `KLIP_TPE_STITCH_SCALE` give the other two, and the panels process takes the run's choice.
- **The calibration's k = 1 warning names little field rotation** as a cause, beside a basis whose
  first component is not the star, with how far the frames turn a source in the injection band.
- **`generic.make_reducer(injection_model=)`** takes a model, one for every partition or one per
  partition, such as a `FramePSF`, in place of the `TemplatePSF` it builds from each template.
- Docs: CUSTOM_PIPELINE.md (the guard on a pinned `anglemax`, the injection model), DISPLAY.md (the
  three scalings), RUNNING.md (the S/N maps, `klip_gram` from a script), CLI.md.  Tests:
  `tests/test_little_rotation_and_stitch_noise.py`, `tests/test_feasibility.py` (a pinned `anglemax`,
  and `make_space` with `make_guard` on 12.7 deg), and the display, k-scan and sidelobe tests for the
  new default and helpers.
## Unreleased — 2026-11-22 (the commit hashes the docs cite)

- The commits from `a56e91c` on have new hashes.  The hashes this file, `docs/RUNNING.md`, two
  scripts and seven tests cite are the new ones.  Docs and comments only.

## Unreleased — 2026-11-22 (the k-scan tests' runner stub)

- `tests/test_kscan.py`'s runner stub binds `Runner._metric_reads_clean`, which `_scan_k` calls
  since the entry below.  Without it the scan stopped on the missing method and recorded nothing,
  so its three tests failed on the quick job (run 44996293214, `b1f50ad`).  Tests only.

## Unreleased — 2026-11-22 (a despike that spares a source's core, and the noise read on the clean reduction)

After the FLIP note of 2026-11-21, "MawetPeakSNR's de-spiking and noise floor distort the search
objective".

- **A despike that keeps a source's core** (`metrics.declip(isolated=True)`,
  `MawetPeakSNR(declip_isolated=True)`, the same in `FMMFSNR`).  The IDL predecessor's `near2m_declip`
  replaces every pixel more than 6 robust sigma from its 3x3 median.  Its aim is the lone hot or cold
  pixel the matched filter would take for a source, and it assumes a companion's 3x3 median tracks
  it.  That holds at NEAR's 6.2 px per FWHM, where a core lies within 7 % of its peak from its median,
  and fails at 2.3 px, where it lies 41 % above.  In speckle-limited residuals the threshold sits far
  below the noise that sets the S/N, so in NIRCam's HIP 65426 searches the injected sources kept 0.47
  to 0.94 of their S/N.  The new rule replaces such a pixel only when at most one of its 8 neighbors
  also stands out, by half the threshold on the same side.  A core sampled at 2.3 px or more per
  FWHM, a source's or a speckle's, has all 8, a hot pixel none and a hit on two pixels one.  On
  synthetic speckles at 2.3 px per FWHM each source keeps the S/N it has without the despike, to 1 %,
  and hot, cold and two-pixel spikes still go.  The verify, the candidate search, the contrast grid
  and the final-image grid take it from the run's metric (`RING_RULE_KEYS`).
- **The noise read on the clean reduction** (`MawetPeakSNR(noise_image="clean")`,
  `mawet_peak_snr(noise_img=)`).  Each source's peak is read on the injected image, and its ring and
  band samples at the same places on the clean reduction, so no injected source enters its own
  noise.  NIRCam's off-axis PSF behind MASK335R, filtered by its own profile, keeps 35 % of its peak
  at 1.5 FWHM and 6 % at 4 FWHM, past the keep-outs.  In a synthetic test a source at 0.82" 48 times
  the speckles' sigma reads S/N 11 with its own noise, 20 with keep-outs of 3.5 FWHM and 27 with the
  clean image's, which grows in proportion to the source.  The runner reduces the clean image for
  every score of such a metric (`Metric.wants_clean`): the search, the calibration, the k-scan and the
  validation.  The search's clean term reads the clean image's own noise and is still subtracted.
  The verify, the contrast grid and the final-image grid keep each image's own noise.
- Both are off by default, as the IDL predecessor measures, so the existing runs and the paper's
  reproduce.  A run's records name either only when it is set, so other runs' setups, and the final
  grid's state, which keeps a hash of the ring rules, stay as they were.
- Docs: RUNNING.md ("A source's core and its own noise").  Tests: `tests/test_despike_and_clean_noise.py`.

## Unreleased — 2026-11-22 (the scripts behind the paper's Fig. 8)

From the paper session's note of 2026-11-21, committed at Kevin Wagner's request.  The paper's "Data and
code availability" section promises the scripts behind every figure, and these two make Fig. 8.

- **`paper_runs/fig8_curve.py`** reads Fig. 8's contrast curves with the final-image grid on the paper
  runs A2 (beta Pic, VLT/NACO), C (HD 95086, VLT/SPHERE) and D2 (HIP 65426, JWST/NIRCam on pyKLIP, b
  subtracted).  It resumes each run with the reducer, objective, sampler and guard that `run_demos.py`
  built for it, and gives the stage each annulus' validated winner alone
  (`FinalGridConfig(mode="on", finalists=1)`), so no annulus can change winner and the paper's Table 2
  stands.  The curve takes the contrast grid's current settings: one injected source per reduction,
  aperture S/N, each point stepped to within 10 % of S/N 5.  Before the stage, each winner is reduced
  again and compared with the run's `best_clean.fits`.  The script writes nothing into the run
  directories, and `--plan` counts the points and the reductions without reducing.  The paper's curves
  were read with commit `0a4ff38`, and there every winner reproduced its saved image (A2 and D2 to the
  bit, C to 3e-8 rms), by the paper session's record.
- **`paper_runs/fig8_plot.py`** draws Fig. 8, `figs/f6_contrast.pdf`, from those curves and `collect.py`'s
  `summary.json`, in the layout of `figs.py`'s `fig_contrast`: the median contrast at S/N 5 over position
  angle at each separation, its 16th to 84th percentiles as a band, the KLIP-FM cross-check, the seeded
  default, the annulus edges and the companion.  `figs.py` still draws its own version of that file
  from the throughput fit, so `fig8_plot.py` runs after it.  `figs.py`'s list of figures and
  `rerun_paper.sh`'s closing line give the order.
- The winner check reads internals (`Runner._config_from_dict`, `Runner._start_workers`,
  `StitchScorer.reduce`), so a change to them needs it updated.  The stage itself calls only
  `Runner.resume`, `run_final_grid` and `run_weights`.

## Unreleased — 2026-11-22 (a Ctrl-C ends a run that reduces through pyKLIP, and the final grid's winner in winner.json and tutorial 03)

After the FLIP note of 2026-11-21, "the K5 rerun on `ad8205b` did not hang; a Ctrl-C still leaves the run
stuck".

- **pyKLIP's pool workers ignore a Ctrl-C** (`klip_tpe/backends/pyklip.py`).  A Ctrl-C goes to the run's
  whole process group, and the forkserver hands its workers Python's default handler, so pyKLIP's
  workers took it as `KeyboardInterrupt` and died inside the pool.  The pool never gives a dead worker's
  task to another, so `klip_parallelized` waited for it forever, and the run's main thread with it.
  `_NoMainContext.Pool` now starts each worker with `_pool_worker_init`, which sets SIGINT to `SIG_IGN`
  and then runs pyKLIP's own initializer, as klip-tpe's workers do (`parallel._worker_main`).  The
  forkserver preloads `klip_tpe.backends.pyklip`, so no worker imports it.  On a synthetic two-partition
  run with pyKLIP reductions of a few seconds, a SIGINT to the process group at evaluation 8 left the
  old pools still running 90 s later, and now ends the run within a second.
- **`winner.json` gets the final-image grid's record** (`klip_tpe/runner.py`).  Each annulus' `winner.json`
  was written when the annulus finished and kept `final_grid: null` after the stage replaced its winner.
  It is now written again once the stage has run, as the checkpoint and `final_results.json` already
  were, the validation's winner kept and the stage's record beside it.
- **The final configuration from a script** (`AnnulusResult.final_label`, `final_score`,
  `final_image_path`, beside `final_config` and `final_partitions`): a line naming the winner the run's
  products take, its validated score, and its image, `final_grid/annulusNN_best_clean.fits` where the
  stage changed the winner.
- **Tutorial 03 reports the run's winner**, the final grid's where it replaced the validation's: its
  parameters, its score and the S/N on its image, for both searches.  The notebook's two changed cells
  lost their old outputs, and the text says where its numbers come from.
- Docs: BACKENDS.md (the pools ignore a Ctrl-C), RUNNING.md (interruptions, the final grid's records and
  the script helpers).  Tests: `tests/test_pyklip_pool.py` (a SIGINT to the workers leaves the task to
  come back, and pyKLIP's initializer still runs), and the final grid's tests read `winner.json` and the
  helpers.

## Unreleased — 2026-11-22 (injected stamps placed without spreading them, extract's overrides, the values to quote on the last panel)

After a user's note of 2026-11-21, evening, "the fakes' residuals, the RDI test, the panels, and
the contrast offset".

- **A placement that does not spread the stamp** (`klip_tpe/injection.py`, `reducer.py`, `klip_gpu.py`,
  `gpu_reducer.py`).  Every injected stamp went to its sub-pixel position by the IDL predecessor's
  bilinear `fshift`, which convolves it with `[1 - f, f]` along each axis and spreads it by
  `f (1 - f)` px^2, 1/6 on average.  A fit of a real companion by negative injection therefore came out
  high, by about 1/(6 sigma^2): 6 to 9 % in the frames at a FWHM of 2.5 to 3 px, and 15 % through KLIP
  in the new test below.  `inject_interp` now chooses the placement: `linear`, the default and the IDL
  predecessor's, `cubic`, a cubic spline with its prefilter, which keeps a sampled Gaussian's contrast
  to 0.4 % at 2.4 px FWHM for four times the cost per stamp, or `quintic`, to 0.05 % for eight times
  (`interp_order`, `INJECT_INTERP`).  It is a reduction parameter and a reducer default.  The
  injections, the KLIP-FM model cube, `subtract_sources`, `inject_sources` and the GPU path take it,
  and each placement keeps its own cached frames.
- **`klip-tpe extract` places its negatives and fakes by the cubic spline** (`ExtractConfig.inject_interp`,
  `--inject-interp`, cubic by default).  A companion drawn at its own position in every frame now fits
  back within 1 % of its contrast, against 15 % high with the bilinear shift
  (`test_an_exactly_placed_companion_fits_back_at_its_contrast`).  This lowers every extraction's
  contrast at a small FWHM, and `--inject-interp linear` gives back the old numbers.  The summary's
  `injection` line says which it was.
- **A run's placement** (`RunConfig.inject_interp`, `--inject-interp` on the run commands).  None leaves
  the reducer's default.  Given, it travels in every reduction's parameters and a resume keeps it.  From
  the command line it is every KLIP reducer's default too, so `--subtract-sources` and
  `--inject-sources` take it.  Runs keep the bilinear shift by default, under which the contrast curves
  err slightly on the conservative side.
- **extract's overrides** (`extract_companion(params=)`, `--set KEY=VALUE`).  Reduction parameters that
  override the configuration's in every partition, such as `nkeep_altroll=0` for a searched library's
  RDI point, recorded in the summary's configuration line and in `configuration.overrides`.  The step
  also skips the KLIP-FM pass that a forward-modeled metric asks of the run's reductions, since it reads
  the image alone.
- **The last panel gives the values to quote** (`klip_tpe/extract_display.py`).  `extract_companion` ends
  with a `result` event, and the last panel, live or rendered, shows the values to quote in place of the
  profile minima, with a `*` on those that are the best less the fakes' significant bias.
- Docs: EXTRACT.md (where each negative lands, the overrides, the last panel), RUNNING.md (where an
  injected source lands), CLI.md, and the injection, extract and reducer docstrings.  Tests: the
  placements against an exactly drawn Gaussian, the names and orders, the cached frames kept apart, the
  GPU path against the CPU path with the cubic placement, the exactly placed companion, the overrides
  with the skipped KLIP-FM pass and the `result` event, the run's placement in every reduction, the
  `--set` parser and the last panel's text.

## Unreleased — 2026-11-21 (extract: the partitions' profiles, the fakes' bias in what to quote, the display's table)

After a user's note of 2026-11-21, "a companion's extraction, and its render".

- **Each partition's contrast profile takes the combined fit's relative width**
  (`klip_tpe/extract.py`).  The residual is a smooth, deterministic function of the contrast,
  parabolic only near its minimum.  The parabola's floor, the rms of its residuals, and the sigma
  read where the parabola has risen by it, therefore grow about as the profile's width squared.  A
  partition's profile spanned 4 times a first sigma read off its 11-point coarse scan, up to the
  scan's own width, so its sigma measured the scan's steps and came out several times its fakes'
  scatter.  The coarse scan now only brackets the minimum.  A bounded Brent search between the
  lowest point's neighbors refines it to 0.2 %, and the profile spans the combined fit's contrast
  profile's half-width over its contrast (`fit_contrast(half_frac=)`, from `fit["profile_half"]`).  The
  partitions' fakes start as far off as the partition's own fit (`recovery_contrast(c_start=)`).  On a
  model residual the old rule's sigma ran from 0.2 to 9 % with where the coarse points fell, and the
  new one gives 0.03 to 0.13 % whatever the start, with the fit on the minimum to 0.005 %.
- **The fakes' bias in what the summary quotes.**  The summary prints the best less the fakes' bias
  (`best less bias`) and each bias over its standard error.  Where that exceeds the two-sided 95 %
  point of Student's t with `n_fakes - 1` degrees of freedom, the `to quote` value is the best less the
  bias, with the bias' standard error added to its sigma in quadrature (`_debias`, `summary["quoted"]`,
  `["corrected"]`, `["bias_test"]`).  Each partition's contrast follows the same rule with its own fakes
  (`contrast_quoted`).  `extract_partitions.txt` appends the contrast less the bias and the contrast to
  quote, and `extract_spectrum.pdf` draws the contrasts to quote.
- **An offset between the injection and the derotation cannot bias the fakes.**  A fake and every
  trial's negative go into the frames through the same injection, so an offset turns them together
  and their null stays where the fake was put.  A synthetic RDI sequence with the injection turned
  0.5 degrees from the derotation brought its six fakes back +0.012 +- 0.027 degrees from where they
  were put.  EXTRACT.md now says so, and that a bias every fake shares comes from the reduction or
  the fit.
- **The display's fakes' table stays on the panel** (`klip_tpe/extract_display.py`).  In the grid's
  right-hand column the title ran past the panel's edge and the table reached it.  The table takes its
  slot's whole width, and its title and text shrink to fit whatever the font measures (`_shrink_to`).
- `parabola_sigma` no longer warns when the trials crowd the best and polyfit is poorly conditioned.
- Docs: EXTRACT.md (the wavelength groups, which sigma to quote, the fakes' bias, which configuration,
  the outputs and the cost) and the module's docstrings.  Tests: the refinement and the profile's width
  (`test_fit_contrast_refines_before_its_profile_and_takes_the_given_width`), the partitions' width from
  the combined fit, the t test (`test_debias_tests_the_fakes_bias_with_students_t`), the summary's
  quoted values (`test_the_summary_quotes_the_fit_less_a_significant_bias`) and the table
  (`test_the_fakes_table_fits_its_slot_whatever_it_holds`).

## Unreleased — 2026-11-21 (an annulus on each boundary for the README run)

- **`run_rxj0534.py --seam-annuli` and `readme_panel.py --seam-annuli`** (Kevin Wagner, 2026-11-21).
  With `--extra-annuli`, one more annulus goes on each boundary between the touching annuli,
  from the center of the one inside to the center of the one outside (`seam_annuli`, through
  `RunConfig.ann_extra`).  The stitch takes each radius from the annulus with the nearest center,
  so every tile edge lies 1 FWHM inside the zones on both sides, and the stitched images hold none
  of the KLIP zone edges, where the touching annuli's reductions ring (the dark ring just outside
  0.58" on the README's panel).  With `--extra-annuli 1` the annuli are 0.20–0.58", 0.39–0.77"
  and 0.58–0.97", numbered by center; the seam annulus' pair goes on the boundary.  The log gives
  every annulus' zone and tile, the companion's recovered S/N is reported for the annulus whose
  tile holds it, and `readme_panel.py` writes such a run to `~/klip_tpe_runs/rxj0534/readme_seam`
  by default.  Without the option nothing changes.  Tests in `test_readme_panel.py` and
  `test_run_rxj0534.py`.

## Unreleased — 2026-11-21 (the README's panel over two annuli)

- **The README's panel ends at the second of the three annuli** (Kevin Wagner, 2026-11-21).
  `docs/img/step_display.png` is now the same run's annulus-done frame of annulus 2 (0.58–0.97"),
  drawn on `84b8891` when that annulus' validated winner was chosen: its stitched images and
  contrast curve cover the companion's annulus and the next one out (0.20–0.97"), it circles the
  two winners' four injected sources, and the best S/N cell reads 14.36 from its validation trial.
  It replaces the third annulus' frame of the entry below.

## Unreleased — 2026-11-21 (the README's panel over three annuli)

- **The README's panel is RX J0534's three-annulus run** (Kevin Wagner, 2026-11-07).
  `docs/img/step_display.png` is the annulus-done frame of the last annulus of
  `scripts/readme_panel.py`'s run: the companion's annulus (0.20–0.58") and two more of its
  width outward (to 1.35"), 3,000 evaluations each, all three validated.  The run began on
  `7c87dea` and was resumed on `84b8891`, so the frame circles the stitch at the winners'
  sources and titles the best S/N cell from its validation trial.  On the stitch the companion
  reads S/N 9.02 (FAP 5.7E-09, a detection at the operating FAP) and the six injected sources
  10.0 to 14.7.  It replaces the single annulus at 5,000 evaluations of 2026-10-30.

## Unreleased — 2026-11-21 (frames that hold NaN beyond their edge, the outer regions only some frames cover)

From the NOMIC archive session's note of 2026-11-21, "outer regions not covered by every frame", on
NOMIC's Procyon_4, whose detector edge lies 2.9-3.1" from the star.

- **NaN means no data, from the frames to the image.**  A reducer whose frames hold NaN turns the
  NaN-aware high-pass on unless its defaults name it (`KLIPReducer.has_nan`).  The IDL predecessor's
  boxcar carried each NaN along its row and column, and with NOMIC's edge on the left every frame was
  dropped as empty.
- **KLIP keeps a target's NaN pixels NaN** (`KLIPParams.keep_nan`, the reducer's `keep_target_nan`,
  True by default), on the GPU path too.  The projection takes them as 0, which left minus the PSF
  model there to be combined as data.  This changes the images of any data with NaN where a target had
  none, such as ALES's registered edges, and `keep_target_nan=False` in the reducer's defaults keeps the
  old residuals.
- **The coverage map** (`klip.coverage_map`, `Reducer.coverage_map`), the fraction of the frames that
  hold data at each pixel of the final image.  A run on such frames writes it as `coverage.fits` and
  logs how far every frame, and some position angles, hold data.
- **`RunConfig.min_coverage`** (`--min-coverage`, 0.5).  The pixels where fewer of the frames hold data
  join the metric's pixel mask and the sampler's forbidden mask, so no source is injected there, no
  noise sample is taken there and the final grid leaves those position angles out.  In the rings the
  metric's `coverage_mask` counts them apart.  The small-sample penalty counts only the apertures on
  data, and a ring left with fewer than `min_ring` samples for want of data gives no S/N
  (`WHY_COVERAGE`) rather than the radial band's.  A run that began before resumes without the masks
  and leaves its directory as it was.
- **`contrast_curve.txt` lists the position angles per separation**, settled, tested and laid out
  (`contrast_grid.summarize`'s `n_all`).
- `docs/RUNNING.md`, "Frames that hold NaN beyond their edge", and the MIRI quadrant mask's docs.
  `docs/EXTRACT.md` says a dashboard panel takes about half a second.

## Unreleased — 2026-11-21 (a live dashboard for `klip-tpe extract`)

From a user's note of 2026-11-21, "a live display for `klip-tpe extract`, and the per-group
position fit".

- **A live dashboard for the extraction** (`klip_tpe/extract_display.py`, `ExtractDisplay`), after the
  IDL predecessor's `mwcm_sub_dash` and laid out as it was.  Each panel is 1600 x 760 pixels on black,
  in `steps/` of the extraction's directory.  It holds two rows of five inferno images centered on the
  star (the original, the best null, the current trial, the injected models of the best and of the
  trial, the three S/N maps and the PSF models from the run's injection model), 13 x 13 zoom stamps on
  the best, the convergence trace with its sideways histogram, the parabolas of the trials near the best
  and then of the profile scans, the corner plot colored by -log residual, and the text with the times
  and the live minimum with its 1-sigma.
- The fake sources' and the partitions' own fits get panels of their own, on their own reductions.  A
  running table of the fakes' offsets, a spectrum that fills as the partitions' contrasts come, and with
  `--group-positions` a chromatic panel of the partitions' dx and dy less the combined fit take the
  corner plot's place.
- The run's panel process draws the panels (an `extract_panel` message), so the fit never waits for one,
  and `klip-tpe view --run-dir <dir>` shows them.  A panel asked for while the last is being drawn is
  skipped, but for the last of each stage, and the panels make `extract_steps.gif` at the end.
  `--no-display` turns it off, `--display-every` thins it, and `--reference RHO PA` draws a published
  position as a green circle.
- **`klip-tpe extract --render DIR`** draws the dashboard of a finished extraction from its tables, with
  no fit (`render_saved`).  The live display saves each trial's cut-out for it
  (`extract_trial_crops.npz`).  Without them, a trial's panels show the best's injected model moved to
  the trial and scaled to its contrast, titled as an approximation.
- `fit_companion`, `recovery_check` and `extract_companion` take a `progress` callback.  It gets each
  trial with its image and the best so far, and the partitions' contrasts and fakes as they finish.
- `scripts/check_betapic_extract.py --display DIR`, and `docs/img/extract_display.png` from it.

## Unreleased — 2026-11-21 (each partition's own position in `klip-tpe extract`)

From a user's note of 2026-11-21, "a live display for `klip-tpe extract`, and the per-group
position fit".

- **Each partition's own position** (`ExtractConfig.group_positions`, `--group-positions`), beside the
  combined fit, which stays as it is.  Each partition gets a TPE search of its own position and
  contrast, `--group-iter` trials (300) in a box half as wide as the combined fit's (`--group-box`),
  with its profile scans and, with fakes, its own recovery check.
- The summary gives each partition's dx and dy from the star, rho, pa and contrast with the sigmas to
  quote (`extract_partition_positions.txt`), their weighted mean against the combined fit in pixels and
  sigma, and a chromatic test: the weighted slope of dx and dy against wavelength with its
  significance, and a constant's chi2 with its probability.  `extract_positions.pdf` draws them.

## Unreleased — 2026-11-21 (pyKLIP's pools from a forkserver on Linux too, a louder stall line)

From the FLIP validation's note of 2026-11-20, "pyKLIP's worker pool hangs on Linux when forked beside
klip-tpe's threads".

- **pyKLIP's worker pools start from a forkserver on Linux too** (`backends/pyklip.py`,
  `_pyklip_start_method`), as they did on macOS.  `klip_parallelized` builds a pool for every
  reduction, and under `fork` each worker was forked from the run's process while its other threads
  ran.  A worker forked while another thread held a lock started with that lock taken for good, and
  the pool's `join()` waited forever: tutorial 03 hung that way twice on patrick, at evaluations 295
  and 151.  The forkserver is single-threaded, so its workers start clean.  Windows keeps `spawn`,
  and `KLIP_TPE_PYKLIP_START` still overrides.
- **pyKLIP's pools never import the run's main script** (`_NoMainContext`).  A forkserver or spawn
  worker imports it first, which ran a script without a main guard, such as a tutorial run as a
  script, again inside the worker, and the pool never started.  A pool's workers now start with the
  main module out of sight, and without `maxtasksperchild`, since a replacement worker would import
  it.
- **The heartbeat's stall line names the run's sleeping children and is flushed**
  (`heartbeat.children`).  It lists the child processes that have slept since the stage began, the
  way such a hung worker shows, `heartbeat.json` keeps the warning as `stall`, and standard output
  is flushed after it.  A script that logs with `print` to a file held the line in its buffer while
  the run hung, which is likely why neither run's log had it.  The line no longer uses semicolons.
- `backends/pyklip.py` documented to the rule.

## Unreleased — 2026-11-21 (seven more modules documented)

- **Documented to the rule** (`tests/test_docstrings.py`): `animate.py`, `backends/custom.py`,
  `heartbeat.py`, `idl_replay.py`, `profiling.py`, `rescale.py` and `viewer.py`.  Only their
  docstrings and comments change, and `backends/custom.py`'s `SubtractFn` and `viewer.py`'s
  `PANEL_GLOBS` notes now read without semicolons.

## Unreleased — 2026-11-21 (the rest step split, the CPU workers' idle time, the seam steps)

From NEAR2's note of 2026-11-17 on s7e, s7f and s7g.

- **The rest step is split** (`Runner._main_note`).  A third line per annulus gives what the
  checkpoint, the display, the running stitch and the trial's files and log line took of it, with
  the checkpoint's writes, their time and the last one's size (`annulus_done.json`, `main`:
  `rest_s` and `checkpoint`).
- **The routine checkpoint is written less often as it grows** (`Runner._checkpoint_interval`).
  It holds the annulus' whole history, 11.8 MB in s7g's annulus 8, so its serialization grows with
  it.  A routine write still comes at most every 10 s, and now at least 50 times its own last
  duration apart (`CHECKPOINT_SHARE`, 2 % of the main thread's time), up to 120 s
  (`CHECKPOINT_MAX_S`).  `CHECKPOINT_EVERY_S = 0` still writes every save, and Ctrl-C or an
  error still writes the one held.
- **The CPU workers' time is split** (`ProcessPool.cpu_summary`, `Runner._cpu_note`).  Each worker
  times its reductions, and the pool counts its idle workers with no job waiting and with jobs
  waiting.  A line per annulus gives the shares reducing, moving jobs and results, idle with no job
  waiting and idle with jobs waiting (`annulus_done.json`, `cpu`).  A worker takes the next waiting
  job as soon as its result is taken, so its idle time is the queue running dry, and the transfers
  count as busy.
- **The seam steps** (`final_grid.seam_steps`).  Every point of the final grid's curve is read over
  a polynomial of degree 3 in log separation and log contrast fitted to the whole curve, so the
  curve's slope inside a tile drops out.  Each annulus gets its inner, middle and outer points over
  the fit and the step into the next annulus, in the log, `final_grid/curve.txt` and
  `contrast_curve.txt`, beside the seam line.  A smooth curve reads 1, and a tile 30 % worse than
  its inner neighbor reads a step of 1.25 on a synthetic power law.

## Unreleased — 2026-11-21 (a known companion's position and contrast: `klip-tpe extract`)

From a user's note of 2026-11-20, "a companion parameter-extraction step".

- **`klip-tpe extract`** (`klip_tpe/extract.py`, `docs/EXTRACT.md`) fits a known companion on a
  finished run.  It ports the IDL predecessor's `subtract_mwc758c_tpe.pro`, which fitted MWC 758c
  this way.  A TPE search of `(rho, pa, contrast)` in a box around the start minimizes the residual
  of the companion's negative injection in a fixed patch, over the patch without it.  The annulus'
  elected winner reduces unless `--annulus` or `--config` names another configuration, and a run
  made by a script calls `extract_companion` on its resumed runner.
  - Two 1-sigma estimates, as the IDL predecessor reported them: a full quadratic fitted to the best
    40 % of the trials, and profile scans of 21 points per parameter with a parabola each.
  - A recovery check: 5 fake sources at the fit's separation and contrast, at other angles, fitted
    the same way.  Their mean offset is the bias and their scatter the spread of a fit.
  - With several partitions, such as ALES's wavelength groups, each partition's contrast with the
    position held, and its own recovery check.  That is the spectrum.
  - The summary quotes the larger of the profile sigma and the fakes' scatter.  On beta Pic b
    (`scripts/check_betapic_extract.py`) the fakes scattered 3 to 20 times more than either
    estimator gave, and the fit lies within 1 sigma of Absil et al. (2013) in separation, angle
    and contrast.
  - It writes `extract_summary.txt` and `.json`, the trials, the profiles, the partitions, the
    fakes, a `--subtract-sources` line, the images and three figures.

## Unreleased — 2026-11-21 (the election's z at 2, US spelling, eight more modules documented)

- **The election's default z is 2** (`FinalGridConfig.z`, `--fg-z`, `klip-tpe elect --z`), from 1.
  A finalist now replaces an annulus' winner only when its mean paired gain is more than twice its
  standard error.  At 1, a finalist no better than the winner clears the bar about one time in six,
  and more often among many finalists.  In NEAR2's s7g, z = 1 changed 8 of 10 annuli, and three of
  those changes gained only 0.02 to 0.05 in S/N on the held-out points.  A run saved before keeps
  its own z when it resumes.  From NEAR2's note of 2026-11-17, at Kevin's decision.
- **US spelling** in the printed messages, the docstrings, the comments, the docs, the tests'
  messages and the tutorials: center, color, gray, normalized, program, neighbor and the like.
  Identifiers and one-word strings, such as keys and color names, are unchanged, and so is this
  file's history.  `docs/CLI.md` is generated again (`scripts/gen_cli_doc.py`).
- **Documented to the rule** (`tests/test_docstrings.py`): `bench.py`, `param_verify.py`,
  `plots.py`, `reflib.py`, `version.py`, `datasets.py`, `backends/vip.py` and `durable.py`.  Only
  their docstrings and comments change.

## Unreleased — 2026-11-17 (the main process' steps: the panels' own process, the TPE's growth, a line per annulus)

From NEAR2's note of 2026-11-16 on s7e, "the main process paces the large-bin searches, and
something slows its steps".

- **The step panels are drawn by a process of their own** (`klip_tpe/panels.py`), and so are
  their PDFs (`--pdf-every`), the validation trials' panels and the progress movies.  Drawn on a
  thread of the run's own process, a panel held the interpreter for its 2-4 s, and the movie
  rebuilt every `--pdf-every` evaluations held it too.  The main thread then ran at a fraction of
  its speed, which is what NEAR2 saw in s7e's steps.
  - The display starts `python -m klip_tpe.panels` with the first panel and sends it each
    evaluation's record once, and for a panel the evaluation's images, the best images when they
    change, the panel's numbers and the finished annuli's curves.  The process keeps the annulus'
    records, builds its data (`display.annulus_from_records` with the new `display.runner_recipe`),
    works out the contrast preview, reads the running stitch (`display.stitch_cells`) and steps the
    landscape's partition (`display.corner_pick`).  Two threads of the run write and read the
    pipes, so the main thread only queues a message.
  - A panel asked for while the process draws another is skipped at once
    (`LiveDisplay.PROCESS_GRACE`, 0), but for an annulus' last evaluation and a PDF that is due.
    The render thread's grace kept the main thread waiting up to 0.25 s for each panel it skipped.
  - The process runs at nice 10, finishes what it was sent when the run is stopped, and stops when
    the run that started it is gone.  A window's panel comes back drawn at the window's pixels, as
    the render thread draws it.  `KLIP_TPE_PANELS=thread` keeps the render thread, and so does a
    run whose panel process cannot start or stops, with a line in the log.  The calibration panels
    and the annulus-done frames are drawn by the run itself, once an annulus.
  - Measured on a NEAR-shaped synthetic search (6 nights of 150 px, 56 dimensions, reductions that
    take no time, 4 trials in flight, `--display-every 20 --pdf-every 100`) resumed at 9,800 trials
    in the sandbox, for 200 trials.  A trial took 373 ms on average with the panels on the render
    thread (195 ms median), 94-111 ms with them in their own process and 83-87 ms without them, with
    the exact TPE the run was saved with.  With the binned TPE below it took 62 ms with the panels
    in their own process and 49 ms without them.
- **A TPE proposal no longer grows with the history** (`RunConfig.tpe_density`, `--tpe-density`,
  `optimizers.parzen_density_binned`).  Its densities summed a kernel over every sample of the
  good and the bad set, 48 candidates times the history in each of 56 dimensions, the 0.0077 s per
  1,000 trials of NEAR2's fit.  `"binned"`, the default of a new run, gathers the samples on a
  grid first.  A whole-number dimension puts them on its values, which is exact but for the order
  of the sum, and any other shares each between two grid points at 16 points a bandwidth (linear
  binning), within 1e-4 of the exact density and 1e-5 typically.  On synthetic NEAR-shaped
  histories the binned proposals were the exact ones in 120 of 120 cases.  A run saved before
  today resumes with `"exact"`, its own sum, bit for bit.
  - The exact sum is faster too, and still the same to the bit (`tests/test_optimizers.py` checks it
    against the candidate-at-a-time code at histories of up to 7,000 trials with failed ones among
    them).  The good and the bad set are gathered once, a row per dimension, the kernel is computed
    in place a cache-sized block of candidates at a time, the candidates are drawn with Python
    numbers, and `TPE.propose_one` passes the valid rows as indices instead of copying them out.
  - One TPE proposal in a 56-D space, in the sandbox:

    | trials | before | exact | binned |
    |---:|---:|---:|---:|
    | 1,000 | 16 ms | 13 ms | 10 ms |
    | 5,000 | 47 ms | 38 ms | 13 ms |
    | 10,000 | 96 ms | 75 ms | 18 ms |
    | 20,000 | 167 ms | 134 ms | 23 ms |

- **The history is not copied for every trial any more.**  `History.append` stacked a new `X`, a
  copy of the whole history per trial (4.5 MB at 10,000 trials of 56 dimensions).  `X` and `y` are
  now views of arrays with room to spare, and an `X` read earlier keeps its rows.  The pipeline's
  trials in flight go behind the history's arrays (`History.with_rows`, `Runner._ask_history`)
  instead of a copy and three appends, and `TPE.ask` copies the history only for warm-up rows.  A
  pickle of a history holds its rows only.
- **A line per annulus says how busy the main process was** (`Runner._main_note`), beside the cards'
  lines, for a search with trials in flight:

  ```
    annulus 1: the main process was busy 100 % of the search's 19s since the resume, and a trial waited 0.25 s for it on average once it was reduced and scored
    annulus 1: the main process took 0.094 s a trial, 0.000 s scoring, 0.001 s recording, 0.067 s proposing and 0.025 s on the files, the checkpoint, the display and the log
  ```

  The busy share is the part of the search's time the main thread did not wait for a trial's
  reductions (`_ReductionQueue.wait_s`), and a trial's wait runs from when its reductions were back
  and scored until the main thread took it up.  `annulus_done.json` and `final_results.json` keep
  the numbers (`main`), and `bench_summary.txt` has a `# main annulus` line per annulus.  The
  example is the synthetic search above with the panels in their own process, whose main thread
  spent 0.067 s of its 0.094 s on the exact TPE (0.028 s of 0.062 s with the binned one).
- `docs/DISPLAY.md` and `docs/RUNNING.md` describe the panel process, the main process' lines and
  the TPE's density, and `docs/CLI.md` has `--tpe-density`.  The suite draws the panels on the
  render thread, where its display tests watch them (`tests/conftest.py`), and
  `tests/test_panels.py` draws them in their own process.  `klip_tpe/panels.py` follows the
  documentation rule.

## Unreleased — 2026-11-16 (the stitch `klip-tpe elect` reads, and its winners for `rereduce`)

From NEAR2's note of 2026-11-16 on `elect --plan` for s7.

- **`klip-tpe elect` takes `--overlap-pads`, `--no-overlap-pads` and `--stitch-injections`** as
  `rereduce` does (`final_grid.run_final_grid(overlap_pads=)`, `elect_products(overlap_pads=,
  stitch_injections=)`).  The pads set the stitch the election, the curve and the products read,
  and the injections the products' injected reductions.  s7 was saved with pads between its
  overlapping annuli and its campaigns stitch without them, and `elect` read the padded stitch,
  which leaves tiles 2 to 6 only 0.66 px of their 4.66 px unblended.  The plan, the log,
  `election.txt` and `election.json` (`stitch`) name the pads read.
- **`winners.txt`** in the stage's directory lists every annulus' winner as `--base-winners` reads
  it, the run as a directory, so campaigns re-reduce the elected winners from the base run with
  `rereduce --base-winners ... --verify-sources ...`.
- `docs/RUNNING.md` says so, and that a cut by validated score (`--finalists`) can drop the stitch's
  winner inside 1", as NEAR2's re-score of s7 found.

## Unreleased — 2026-11-16 (backends/spaceklip.py documented to the rule)

- **`backends/spaceklip.py` follows the documentation rule**: the spaceKLIP and JWST loaders
  (`load_spaceklip`, `read_jwst_files`, `load_calints`), the frame repairs (`blank_sky`,
  `static_hot_pixels`, `destripe_detector`, `fill_dq_neighbours`, `sigma_clip_repair`,
  `shift_keeping_gaps`), the frames' record and signature, and `make_reducer`.  The module is
  klip-tpe's own, a loader and reducer around spaceKLIP's products with none of spaceKLIP's code in
  it, so only its functions are documented.  The measurements behind the repairs moved under
  Notes, and the comments take US spelling.  Only docstrings and comments changed.

## Unreleased — 2026-11-16 (the final-image grid)

From NEAR2's note of 2026-11-16, "one final-image grid, for the election and the contrast curve".

- **The final-image grid** (`klip_tpe/final_grid.py`, `RunConfig.final_grid`, `--final-grid`, on
  by default).  After the searches each annulus' finalists, the configurations its validation
  scored, are elected again on single injections measured on the stitch as the stitched verify
  measures them, the other annuli at their current winners.  Each tile has an odd number of
  separations, at least 3, at the middles of equal bands (`--fg-step`), with `--fg-pa` position
  angles each, the same grid for every run of a setup.  Every annulus whose part of the stitch
  lies within 1 FWHM of a point is reduced with its source (`final_grid.READ_FWHM`), and the
  reductions an annulus' finalists share are made once.  Each tile's contrast is set once on the
  validation's winners.  A finalist replaces the winner when its mean paired gain over the points
  within `--fg-cover` FWHM of its annulus' part of the stitch exceeds `--fg-z` standard errors.  Two
  sweeps go inner to outer and back (`--fg-sweeps`), or fewer once a sweep changes nothing.  Each
  change is read again on the curve's grid, the held-out gain.
- **The run's curve is the stage's.**  The elected winners are read on a second grid, the
  election's turned by half a step, each point's contrast stepped to S/N 5 as the contrast grid
  steps it and read with its S/N (`--fg-curve`).  The curve takes the main section of
  `contrast_curve.txt` (`stitch.write_contrast_curve(final_curve=)`), with several separations per
  annulus and a seam line per annulus, the curve near each tile edge over its middle.
- **The final products take the elected winners.**  An annulus whose winner changed records it in
  `AnnulusResult.final_grid` (in `final_results.json` and the checkpoint), and
  `AnnulusResult.final_config` gives the configuration the final image takes.  The final stitch,
  its seam patches, `klip_stitched_params.txt`, `rereduce`, `fit-chain`, the re-score's base
  winners and `refine.run_entrants` take it, and `Runner._annulus_images` reads that winner's
  images from `final_grid/annulusNN_best_*.fits`.  The annulus directory keeps the validation's
  winner and its products.
- **The validation's final round** (`--n-final`) is left to the stage when it is on, as Kevin
  Wagner chose (2026-11-16).
- **`klip-tpe elect`** runs the stage on a finished run, with the finalists of other runs of the
  same setup (`--entrants-from`, `--finalists`), into `<run>_elect`, and writes the elected
  winners' stitch, verify and curve there (`final_grid.elect_products`).  The runs are only read,
  and a stage started again on its directory reads its readings back from
  `state/readings.jsonl` instead of reducing again.
- The stage measures a source alone with the stitched verify's Path A S/N
  (`FinalGrid.path_a`), the S/N `verify_injections` gives without that function's maps and
  tables, about 70 times faster on a 300 px image.
- Docs in `docs/RUNNING.md` and `docs/CLI.md`, and the touched runner methods' docstrings brought
  to the documentation rule.  Tests in `tests/test_final_grid.py`.

## Unreleased — 2026-11-16 (the automatic card share, and several cards)

- **`--gpu-share auto` re-balances the card's share** every `--gpu-adapt-every` trials (25 by
  default), from 12 % per card.  At each re-balance the run measures each pool's rate over the
  trials since the last, its workers over its mean job time, and moves each card's share toward
  the point where the cards and the CPU workers would finish the trials' jobs together
  (`parallel.card_balance`, `Runner._card_adapt`).  It moves by the square root of the ratio, at
  most a factor of 2, stays within 5 % of the point, keeps each card at 2 % or more and the cards
  together at 95 % or less.  Each change is logged and appended to `card_shares.jsonl`.  Each trial
  goes out with the shares of the moment (`ReductionRequest.card_shares`) and keeps them in its
  record (`meta.card_shares`) and among the checkpoint's trials in flight, and the checkpoint keeps
  the share, so a resume reduces every trial with its own shares.  A number, or one per card
  (`12,8`), stays as set.  `card.json` records `"auto"` and `adapt_every`, and a run started before
  keeps its number.  Kevin Wagner's choice (2026-11-16): `auto` adapts, and a number is fixed.
- **Several cards** (`--gpu-device 0,1`, or `all`), only when asked.  Each card gets its own
  workers, queue, share and memory limit (`CardSpec.devices`, `CardSpec.shares`,
  `PartitionedReducer.card_device` as a list).  A trial's jobs go in the order of their hash, the
  first card taking its share and the next card the next (`parallel.card_assign`, which with one
  card picks as `card_picks` did), so which card reduces a job does not depend on timing.  A card
  that fails is left out on its own.  Each annulus' line gives each card's busy fraction, records
  say which card reduced each night (`meta.card_index`, `meta.draw_card_index`), and `card.json`
  keeps each card's name.
- The pool times the CPU workers' jobs as well as the cards' (`card_summary()["cpu"]`), and counts
  the jobs a card could have taken (`eligible`).  `final_results.json` keeps each card's numbers
  (`cards`), the CPU workers' (`cpu`) and where the automatic share ended (`shares_end`).
- Docs in `docs/RUNNING.md` and `docs/CLI.md`, and the docstrings of the touched functions brought
  to the documentation rule.  Tests in `tests/test_card_worker.py` and `tests/test_card_counts.py`.

## Unreleased — 2026-11-15 (the card's share trial by trial, its card, its busy fraction and three display fixes)

From the NEAR2 session's full run with the card (patrick, `run_20261114_232646`, OpenCV
rotation, 3 card workers, 2026-11-15).

- **`--gpu-share auto` is 12** where Linux shows a card and CuPy is installed
  (`cli.AUTO_CARD_SHARE`), 30 before.  On NEAR2, 12 never ran slower than 30 and halved the
  search's time at small bins.  A run keeps the share in its `card.json`.
- **Each trial sends the card the share of its jobs with the lowest hash** (`parallel.card_picks`,
  `CardSpec.rule`, `PartitionedReducer.card_rule`).  The count is the share of the trial's jobs
  rounded down, plus one more when the remainder is above a number drawn from the trial's tags,
  so the card's long-run share is the share asked and no trial sends it more than the share
  rounded up.  Each job went by its own slot before, and a trial that sent the card more jobs
  than it had workers waited on the card's second round.  The runner gives each injected draw
  its trial's tags (`ReductionRequest.card_group`, `reduce_config(card_group=)`).  A run whose
  `card.json` predates the rule keeps the old one (`"rule": "job"`) until a resume names
  `--gpu-share`.  A script that sets `card_share` on such a run sets `card_rule = "job"` to keep its
  picks.
- **`--gpu-device`** names the card the card workers use, as `CUDA_VISIBLE_DEVICES` takes it, set
  in the card workers alone (`CardSpec.device`, `PartitionedReducer.card_device`).  The run
  records it in `card.json`.  Without the option a run takes the recorded card, else the one
  `CUDA_VISIBLE_DEVICES` names, which it records, so a resume no longer moves to the other card
  when the variable is left out.  The card's name goes into `card.json` as the card comes up
  (`gpu_name`, `CardSpec.on_ready`), and a resume on a card of another name says so.
- **The log gives the card's busy fraction per annulus.**  After each annulus' search it says how
  busy the card's workers were over that search, and `annulus_done.json`, `final_results.json`
  (`card.annuli`) and `bench_summary.txt` (`# card annulus N:`) keep it.
- **The stitched cells stretch each annulus' tile by its own sigma** (`display._per_tile_sigma`,
  from the stitch's `EDGES` header).  With one sigma for the whole stitch, NEAR2's inner tiles,
  2.5 times noisier than the outer, showed speckles at 4 to 5 sigma, one at 4.6 sigma that read
  1.7 on the S/N map.
- **The best image cell names the trial it shows.**  An annulus' last frame draws the winner's
  validation trial, with its fresh injections, as `Best (eval b, validation trial)`, in both
  layouts.
- **The run's last frame shows the final stitch** (`Final stitch (no inj)`, `(with inj)`), live
  (`LiveDisplay.on_finish`) and redrawn (`render_steps`).  The last annulus-done frame's running
  stitch, an equal-weight stitch without the seam patches, differed from the final stitch by up
  to 0.5 sigma beyond 1.44" on NEAR2.
- Docs in `docs/RUNNING.md`, `docs/DISPLAY.md` and `docs/CLI.md`, and the docstrings of the
  runner's and the display's functions touched here brought to the documentation rule.  Tests
  in `tests/test_card_worker.py`, `tests/test_display_stitch_circles.py` and
  `tests/test_render_final_frame.py`.

## Unreleased — 2026-11-13 (OpenCV rotation measured on NEAR2)

- **`docs/RUNNING.md` records OpenCV's rotation on NEAR2** (the NEAR2 processing session,
  2026-11-13): the same reductions as scipy to float32 rounding, in 0.75 to 0.78 of the time.
  New runs keep taking OpenCV 5 where it is installed (`--rotate auto`, Kevin Wagner's choice
  for NEAR), and resumed runs keep the library they recorded.  Only docs changed.

## Unreleased — 2026-11-13 (synthetic.py, companion.py and positions.py documented to the rule)

- **`synthetic.py`, `companion.py` and `positions.py` follow the documentation rule**: the
  synthetic reducer and dataset, the negative-fake-companion fit and the companion's
  forward-model S/N, and the position samplers with the source-count rules.  Their docstrings
  now name the IDL predecessor where they named the IDL.  Only docstrings and comments changed.

## Unreleased — 2026-11-13 (stpsf_psf.py and klip_gpu.py documented to the rule)

- **`stpsf_psf.py` and `klip_gpu.py` follow the documentation rule**: the STPSF off-axis grid, its
  cache, the injection library and the flux scale, and the card's backend, batched eigensolver,
  per-frame steps and Gram-matrix KLIP.  `offaxis_grid`'s docstring no longer says `cache=False`
  rewrites the cache: it recomputes without writing.  Only docstrings and comments changed.

## Unreleased — 2026-11-13 (contrast_grid.py and chainfit.py documented to the rule)

- **`contrast_grid.py` and `chainfit.py` follow the documentation rule**: the injection-recovery
  curve's settings, positions, iteration and summary, and the chain fit with its chain and node
  files, line integral, bases and per-night fit.  Their docstrings and comments now name the IDL
  predecessor where they named the IDL.  Only docstrings and comments changed.

## Unreleased — 2026-11-13 (parallel.py documented to the rule)

- **`parallel.py` follows the documentation rule**: the worker budget, the thread pools, the
  forked `ProcessPool` with its card workers, and `SharedArrays`.  `pump_wait` no longer points to
  a `WorkerPool.gather` that is gone: `ProcessPool.map` waits through `pump_wait` too.  A few
  summary lines of `refine.py`, `stitch.py` and `cli.py` are shorter.  Only docstrings and
  comments changed.

## Unreleased — 2026-11-13 (cli.py, space.py and optimizers.py documented to the rule)

- **`cli.py`, `space.py` and `optimizers.py` follow the documentation rule**: every command and
  its helpers, with the module docstring listing all fourteen commands, the search space and its
  `Param` and `Config`, and the TPE, random and grid strategies with the Parzen helpers.  Their
  docstrings and comments now name the IDL predecessor where they named the IDL.  Only docstrings
  and comments changed.

## Unreleased — 2026-11-13 (stitch.py and products.py documented to the rule)

- **`stitch.py` and `products.py` follow the documentation rule**: the stitch and its tiles, the
  FITS helpers and text products, the noise profiles, the contrast curves, the sensitivity-weighted
  stitch, the S/N map and the KLIP-FM cross-check.  Their docstrings now name the IDL predecessor
  where they named the IDL.  Only docstrings and comments changed.

## Unreleased — 2026-11-13 (refine.py documented to the rule)

- **`refine.py` follows the documentation rule**: the re-score's module docstring, with the NEAR2
  notes behind `tiles="apart"` under Notes, the entrants and picks, `StitchScorer`, the draws and
  their placement rules, `rescore_plan`, `rescore` and the reports.  Only docstrings and comments
  changed.

## Unreleased — 2026-11-13 (verify.py documented to the rule)

- **`verify.py` follows the documentation rule**: its module docstring, with the departures from
  the IDL predecessor's `near2_verify.pro` under Notes, the statistics, the S/N and FAP measures,
  the solved contrasts, Path B, the drivers (`verify_candidates`, `verify_injections`,
  `verify_tiles`) and the report writers.  The module and `bootstrap_nights` no longer say the
  bootstrap reads its peak directly, since it reads it from `snr_fap` called with `exr = srad`, as
  the predecessor does.  Only docstrings and comments changed.

## Unreleased — 2026-11-13 (fmmf.py documented to the rule)

- **`fmmf.py` follows the documentation rule**: the forward-modeled matched filter's functions,
  `FMTemplates`, the per-aperture templates, `FMMFSNR` with every field and `fmmf_map`.  Only
  docstrings and comments changed.

## Unreleased — 2026-11-13 (the MIRI and ALES adapters documented to the rule)

- **`instruments/miri.py` and `ales.py` follow the documentation rule**, which completes the
  instrument adapters.  `load_miri`'s docstring now says what its default `mask_quadrants=True`
  does under the default high-pass (NaN spread over every frame, as `apply_quadrant_mask`
  warns), where it used to say the NaN kept the dead zones out of the basis.  Only docstrings and
  comments changed.

## Unreleased — 2026-11-12 (the NEAR, NOMIC and generic adapters documented to the rule)

- **`instruments/generic.py`, `near.py`, `nomic.py` and `search_space.py` follow the
  documentation rule.**  The generic adapter's module docstring no longer says a missing PSF
  falls back to a Gaussian, since `injection_model_for` has required a template for a while.
  Only docstrings and comments changed.

## Unreleased — 2026-11-12 (reducer.py documented to the rule)

- **`reducer.py` follows the documentation rule**: its module docstring, the request, result
  and dataset records, `Reducer`, `KLIPReducer` with its request parameters listed under Notes,
  `PartitionedReducer`, and the module's functions.  Only docstrings and comments changed.

## Unreleased — 2026-11-12 (metrics.py documented to the rule)

- **`metrics.py` follows the documentation rule**: its module docstring, the S/N functions
  (`mawet_peak_snr`, `aperture_mawet_snr`, `injection_difference_snr`, `sidelobe_snr`), the
  masks, the ring recorder, the metrics and the `Objective`.  The history of each routine, the
  IDL predecessor it succeeds and the NEAR2 notes behind its rules, moved to Notes sections.
  Only docstrings and comments changed.

## Unreleased — 2026-11-12 (injection.py documented to the rule)

- **`injection.py` follows the documentation rule**: its module docstring, 21 functions, the
  six injection models and their methods, and `_Prepared`.  The docstring of
  `InjectionModel.throughput` now says what decides the per-frame path, the
  `azimuth_dependent` attribute (`takes_azimuth`), not the method's signature.  Only docstrings
  changed.

## Unreleased — 2026-11-12 (the documentation rule, and klip.py documented to it)

- **The documentation rule** is Kevin Wagner's of 2026-11-12, modeled on VIP's docstrings after
  Vivek Vijayakumar's review.  Every function, method, class and script gets a numpydoc
  docstring, clear and direct for a researcher who knows the field but not the code.  It opens
  with a one-line summary.  The field's terms stand without a definition, and every variable
  that is not a parameter is defined.  Each parameter, field and output gets an entry whose type
  line carries the type, shape and default, then one sentence with units, and a second or third
  only where a reader needs it.  The code's history, such as the IDL predecessor these routines
  succeed, goes under Notes.
- **`tests/test_docstrings.py` checks the rule** on every module brought up to it: a docstring
  for every function, method and class, a numpydoc entry for every parameter and dataclass
  field, a Returns or Yields section where there is a value, and 1 to 3 sentences per entry.
  `python tests/test_docstrings.py klip_tpe/MODULE.py` lists what a module still lacks.
- **`klip.py` follows it**, from its module docstring to its 37 functions and `KLIPParams`.
  Vivek Vijayakumar's cuts are in: `threads` and `angsep` down to one sentence, the PSF model
  and field rotation in the field's words, and no history in `zone_center`.  Only docstrings and
  comments changed.

## Unreleased — 2026-11-12 (KLIPParams explained for a novice)

- **`KLIPParams` explains every field for a newcomer** (Vivek Vijayakumar and Kevin Wagner,
  2026-11-12).  The docstring opens with what KLIP does and what target, reference and residual
  frames are, then gives each of the 18 fields an entry of 1 to 3 sentences: what it is, its
  units, its default and what that default does.  It is the trial of a rule for every function's
  docstring.  `tests/test_klip_annular_doc.py` checks that every field has such an entry.

## Unreleased — 2026-11-11 (the best S/N title of the picture it circles)

- **The best S/N cell's title gives the values circled in its picture** (RX J0534's
  three-annulus README run, 2026-11-10, Kevin Wagner).  Its finished frame read "Best mean S/N
  orig 12.12 / corr 11.41", the search trial's scores, over two sources circled 10.0 and 10.5
  from the committed trial.  When the picture is another trial than the history holds at its
  index, the title is the median (for two sources, the mean) of the circled values.  On a
  validated annulus' done frame, live or redrawn by `klip-tpe render`, it is named, as in "Best
  (validation trial) mean S/N = 10.25".  A picture of the search trial keeps its orig / corr.
  The classic layout (`render_step_classic`) is unchanged.
- Tests in `tests/test_display_stitch_circles.py`, with the same frame's stitch circles: the
  search trial's two sources beside the six the stitch holds, which the annulus-done frame no
  longer circles (2aec12f).

## Unreleased — 2026-11-11 (klip_annular's inputs and outputs, documented)

- **`klip_annular` documents its inputs and outputs** (Vivek Vijayakumar's question,
  2026-11-11).  The docstring gave the modes and the outputs, but not what `cube`, `angles` and
  `lam_over_d_px` are.  It now gives each input's shape, units and conventions, the outputs
  and every `info` key, and the chain that follows (`derotate`, then `nw_ang_comb`).
  `KLIPParams` describes its fields.  docs/BACKENDS.md has a section on calling the built-in
  KLIP from Python, and `tests/test_klip_annular_doc.py` checks the documented shapes, NaNs,
  keys and chain against the code.

## Unreleased — 2026-11-10 (the re-score's tiles apart, a composite base, draws from another re-score)

- **The re-score reduces each tile's sources on their own** (NEAR2, 2026-11-10).  Each tile's
  contrast was set with its sources alone, and then all of a draw's tiles went into every
  reduction.  On s7, tile 2's sources were 7 and 28 times as bright as tiles 3 and 4's, and
  s7's winner read 3.47 and 1.77 in tiles 3 and 4 of annulus 3's draws, against the
  calibration's 5 to 8.  With `--tiles apart`, the default for a new directory, each tile's
  sources are reduced, stitched and measured on their own, as their contrast was set.  The
  candidate is then reduced once for each tile whose sources reach its zone.  `--tiles
  together` scores as before, and a directory started before keeps it.  `rescore.json` gives
  each candidate's statistics for each tile, and `rescore.txt` the base winner's S/N per tile.
- **A composite base** (NEAR2, 2026-11-10, its first ask).  `rescore --base-winners FILE` takes
  other configurations as the base winners of the annuli listed (annulus, run, evaluation
  counted from 0 as `rescore.json` counts), and the base run's own winner of those annuli
  enters as a candidate.  `--candidates FILE` lets only the listed candidates enter.
  `rereduce --base-winners FILE` reduces the composite with the run's verify injections,
  weights, tiles and pads, into `<run>_composite`.
- **Draws from another re-score**: `rescore --draws-from DIR` takes DIR's draws, their rule and
  its contrasts without a calibration, and compares each annulus' base winner with DIR's, draw
  for draw and tile by tile.  On the same base and tiles mode the difference is 0.
- A re-score directory keeps its tiles mode, base winners and draws (`state/options.json`), and
  started again with others it refuses.
- Tests in `tests/test_rescore_composite.py`.  Docs in RUNNING.md, CLI.md regenerated.

## Unreleased — 2026-11-10 (OpenCV rotation, and render --with-data on a script's run)

- **Frames rotate with OpenCV when it is installed and precise** (Vivek Vijayakumar's question
  and Kevin Wagner, 2026-11-10).  OpenCV's `warpAffine` rotates a 150 x 150 frame about 5 times
  faster than scipy's `map_coordinates`.  A reduction of a synthetic 800-frame sequence took 17 %
  less time at bin 5 and 31 % less at bin 20.  `--rotate auto` (the default, or
  `KLIP_TPE_ROTATE`) takes OpenCV when it samples where scipy does, which OpenCV 5 does to
  float32 rounding.  OpenCV 4 rounds the sample positions to 1/32 px and fails the check, so
  scipy stays.  `--rotate scipy` and `--rotate opencv` choose, and the `[fast]` extra installs
  OpenCV 5.  A new run records its library (`RunConfig.rotation`, and `rotation` in
  `run_setup.json`), and a resume, `extend`, `rereduce`, `rescore` and `render --with-data`
  keep it.  A run recorded before rotated with scipy and keeps it.  The test suite rotates
  with scipy.
- **`render --with-data` takes the run's instrument and plate scale from `run_setup.json`** (a
  user's note of 2026-11-10).  On the user's run, started from a script, it took
  NEAR's scale and north and then asked for `--root`.  It now refuses a run whose record does
  not give the instrument, or whose data arguments were never recorded, and points to the
  Python entry.  A command on a run another instrument made no longer takes NEAR's constants.
- **A Python entry draws a script's run with its reducer**: `render_steps(run_dir, reducer=red)`,
  or `Runner.resume(run_dir, red, objective, sampler, same_frames=False).render()`.  The
  reducer's plate scale has to be the run's.
- Tests in `tests/test_rotation_backend.py` and `tests/test_render_final_frame.py`.  Docs in
  RUNNING.md and DISPLAY.md, CLI.md regenerated.

## Unreleased — 2026-11-10 (the redrawn annulus-done frame)

- **`klip-tpe render` draws an annulus' last frame as the live annulus-done frame drew it** (a
  user's note of 2026-11-10).  On the user's run the redrawn last frame of
  annulus 4 showed the search's best (eval 994) in the best cells and the BEST block, annulus 4's
  image alone in the stitched cells, no injected PSF, and annulus 4's own 2 h 19 m as "Elapsed".
  The live frame showed the validated winner (eval 854), the stitch of annuli 1 to 4, the
  injected PSF of the winner's sources and the run's 14 h 42 m.  The redrawn frame now shows
  them too, with the live frame's labels and contrast curves.  An annulus drawn alone
  (`--annulus`) keeps the earlier annuli' curves.
- **A run keeps what that frame shows at each annulus' end**: the running stitch
  (`annulusNN/klip_stitched_running*.fits`), the injected-PSF model of the sources in
  `best_inj.fits` (`best_inj_model.fits`) and the run's elapsed time (`annulus_done.json`, which
  the live frame now shows too).  For a run made before, the redrawn frame takes the run's own
  running stitch for the last annulus and makes the others' again from the winners' products
  (`Runner.annulus_end_stitch`).  It estimates the time from `heartbeat.json` and the time the
  live frame was written.  `klip-tpe render --with-data` loads the run's frames as `rereduce`
  does and draws every frame's injected PSF, which those runs did not keep.
- **The live annulus-done frame circles only the winners' sources in the stitch.**  It also
  circled the search best's, which are not in the stitch at the annulus' end.
- `display.injected_model_image` is now `injection.injected_model`, on a reducer.  The old name
  calls it.
- Tests in `tests/test_render_final_frame.py`.  Docs in DISPLAY.md, CLI.md regenerated.

## Unreleased — 2026-11-10 (the re-score's draws on narrow tiles)

- **`klip-tpe rescore` places its draws on narrow tiles** (NEAR2's note of 2026-11-10, Kevin
  Wagner).  On s7 annulus 2's draws stopped the command with "no placement in tile 3 clear of
  the other tiles' sources".  The tiles are 4.7 px wide against a FWHM of 6.4 px, and tile 3's
  pair, placed last, had to clear the inner tiles' sources by 2 FWHM.  A draw now places the
  tile with the most sources first and starts again when a tile finds no place.  An annulus whose
  draws still find none falls back to 1.5 FWHM, then to one source in each neighbor's tile, its
  own tile keeping the run's number.  `--sources-per-tile N` and `--clear-fwhm F` set the rule
  instead.  The log, `rescore.txt` and `rescore.json` give each annulus' rule, and
  `state/annKK_placement.json` keeps it.  Where the tiles hold as many sources each, the draws
  are the ones the code drew before.
- **An annulus that cannot go on stops, and the re-score goes on with the next.**  That is one
  whose draws find no place under any rule, or whose kept draws were made with another rule or
  number of draws.  `rescore.txt` and `rescore.json` give the reason.
- Tests in `tests/test_rescore.py`.  Docs in RUNNING.md, CLI.md regenerated.

## Unreleased — 2026-11-10 (a bin with data is kept, and the grid's points on the contrast panel)

- **A bin is dropped only when it carries no data** (a user's note of
  2026-11-10).  The binning dropped a bin whose pixels summed to zero, as the IDL does.  A
  high-passed bin sums to nearly zero by design, and in float32 a bin with data then sums to
  exactly zero now and then.  In one run, one draw in 3000 failed with "similarity cube
  (32, 62, 62) does not match the binned cube (31, 62, 62)".  The draw's sources had moved a
  bin's sum onto zero, and the injected cube lost a bin that the clean cube kept.  A bin is now
  dropped when none of its pixels is neither NaN nor zero (`klip.bins_with_data`), so all-NaN
  and all-zero bins go as before.  The fused path, the whole-cube path and the GPU reducer take
  the same test.  A reduction that met such a bin kept one bin fewer than it does now, and every
  other reduction is unchanged.
- **The searched library ranks on the clean frames at the reduction's own bins**, and its cache
  key holds the bins.  A reduction whose injected cube keeps other bins than its clean cube now
  runs, where it failed with the same message.  That happens with frames of zeros, which only
  the injected sources fill.  Their clean frames rank as zeros.
- **The contrast panel draws the injection grid as points** (the same session).  Each
  separation's median over position angle is a point with its 16-84 % as a bar, and one line
  joins the points of every annulus.  The annuli of that run are 4.5 to 6 px wide, so
  each annulus' grid has one separation, and the line and the band it was drawn with showed
  nothing.  The panel leaves room above the points for its labels.
- Tests in `tests/test_empty_bins.py` and `tests/test_contrast_panel_grid.py`.  Docs in
  DISPLAY.md.

## Unreleased — 2026-11-10 (the re-score: candidates scored on the stitch)

- **`klip-tpe rescore`** (`klip_tpe.refine`, NEAR2's notes of 2026-11-06 to 11-09, Kevin Wagner)
  scores candidates for annuli of a finished run on its stitch, with the other annuli at its
  winners.  The candidates are the winners and the validation's entrants of that run and of
  other runs of the same frames, annuli and search space (`--entrants-from`), with `--top N` the
  best of each history.  Each annulus gets common draws with sources in its tile and the tiles
  on either side.  Each tile's contrast gives the base winners a median S/N of 5 to 8 on the
  stitch.  Every annulus a draw reaches is reduced with its sources, the injected stitch is
  built as the final stitch builds it, and each source is measured as the stitched verify
  measures it.  On a synthetic run a draw's S/N matches `rereduce` with the same sources.
  `rescore.txt` and `rescore.json` give each candidate's median S/N, its 16-84 % and its paired
  difference from the base winner.  The runs are only read, a re-score resumes on its
  directory, and `--plan` counts the reductions.  It is the first piece of `refine`.
- Tests in `tests/test_rescore.py`.  Docs in RUNNING.md, CLI.md regenerated.

## Unreleased — 2026-11-08 (the stitched images reach the whole zones at the ends)

- **The stitched images reach the whole KLIP zone of the innermost and the outermost annulus**
  (the MWC 758 ALES session's note of 2026-11-07, Kevin Wagner).  The innermost tile reaches in
  to the star and the outermost out past the frame's edge (`stitch.open_ends`,
  `Runner._image_tiles`), so the stitch takes those annuli' images wherever they are finite,
  their whole zone with its pads and `zone_in` / `zone_out`.  A one-annulus run's stitch is its
  winner's image: one such run's stitch covered 6.5-11.0 px where its winner covers 0.7-17.1.
  The boundaries between annuli are as before.  The clean, injected, running and per-partition
  stitches, their S/N maps and the tile-wise S/N maps all follow.  The scored annuli still set
  the injections and the measures, the contrast grid, the candidate search and the `EDGES`
  header, and `final_results.json` and `rereduce` keep the scored tiles.  `rereduce` gives a
  finished run the new stitch.  `legacy_stitch` keeps the stitch inside the scored tiles.
- The synthetic reducer widens its zone by `zone_in` / `zone_out`, as the KLIP reducer does.
- Tests in `tests/test_stitch_open_ends.py`.  Docs in RUNNING.md.

## Unreleased — 2026-11-07 (the README panel over three annuli)

- **`scripts/run_rxj0534.py --extra-annuli N`** adds N annuli outside the companion's, each as
  wide and touching the one before (Kevin Wagner: the README panel on more of the field).  With
  the default annulus, 2 gives 0.20-0.58", 0.58-0.97" and 0.97-1.35".  The default crop grows to
  hold the outermost with the single-annulus run's margin (152 px for two), and a smaller
  `--crop` is refused.  `RunConfig.inject_rho` is one radius for the whole run and the runner
  refuses an annulus it does not lie in, so with `--even-pa` each annulus' band is collapsed to
  its own mid-radius instead (`inject_inset_fwhm` past its half-width), which in the first is the
  companion's separation as before.  The log gives each annulus' injection radius, and the
  companion's recovered S/N is reported for the annuli that hold it.  One annulus runs exactly
  as before.
- **`scripts/readme_panel.py`** runs the three annuli by default, 3,000 evaluations each (about
  three days on the Mac Pro), into `~/klip_tpe_runs/rxj0534/readme_3ann`; `--extra-annuli 0` is
  the companion's annulus alone.  The README image is the last annulus' finished panel, whose
  stitched images and contrast curve cover all three.
- Tests in `tests/test_run_rxj0534.py` and `tests/test_readme_panel.py`.

## Unreleased — 2026-11-04 (the per-tile measure on the stitch with the tile put in)

- **The per-tile measure and the tile-wise S/N maps put each tile into the stitch** (NEAR2's
  note of 2026-11-04, Kevin Wagner).  `tile_verify_report.txt` measures each source and
  candidate on the stitch with the tile of the annulus that holds it put in, each partition by
  its id (`stitch.put_tile_in`, `stitch.put_tile_in_stack`, `verify_tiles(stitch=)`), and
  `klip_stitched_snr_tiles[_inj].fits` take, on each tile, the S/N map of the stitch with that
  tile put in.  They used each annulus' image alone, NaN outside its zone, where the matched
  filter and the noise ring take zeros.  On the stitch they take the neighbors' residuals.
  Inside about 1.3" of NEAR2's s5 and s7 the image alone read 1.3 to 6 times the stitch's S/N,
  where the residuals of the next annulus in are several times the zone's.  The two S/N now
  differ only where the stitch blends or patches a tile.  The search, the validation and the
  contrast grid still measure each annulus on its image alone (docs/RUNNING.md).
- Tests in `tests/test_tile_in_stitch.py` and `tests/test_stitch_all_sources.py`.  Docs in
  RUNNING.md.

## Unreleased — 2026-11-04 (the FMMF correlates, the grid's keep-out named, tutorial 7's repeat run)

- **The forward-modeled matched filter correlates the image with its templates**
  (`RunConfig.fmmf_correlate`, `FMMFSNR.correlate`, the GitHub agent's finding 13, Kevin Wagner
  2026-11-03).  `ndimage.convolve` turns a template 180 deg before it filters, and a KLIP-FM
  template is lopsided, so the FMMF kept part of each source.  On the runs' own KLIP-FM templates
  it kept 0.93 of the amplitude and S/N in the median for HD 95086 (LMIRCam) and 0.82 to 0.87 for
  MWC 758 (ALES), down to 0.53 to 0.64 at a zone's inner edge.  `mawet_peak_snr(correlate=)`, the turned
  and placed filters and `fmmf_map(correlate=)` correlate in a new run, and a run saved before
  resumes convolving.  Round kernels (the Gaussian, an azimuthally averaged PSF) give the same
  map to the bit either way, so every Mawet run, the verify, the S/N maps, the KLIP-FM curve and
  the companion fit, which now correlate too, are as they were.  A custom backend's
  `matched_filter_kernel_fn` kernel is correlated too, the same map if a 180 deg turn leaves it
  as it is.  The IDL's kernels are round and it has no FMMF.
- **The contrast grid names its keep-out** (the MWC 758 ALES session, 2026-11-03).  With the
  grid's sidelobes off, the default, its rings leave out no arcs, and the angle it logged as
  "sidelobes +/- 14.4 deg at 0.60\"" is the 1.5 FWHM keep-out beside the source, as the IDL
  contrast generators skip the source and the aperture each side.  The log line and a position's
  reason for too few apertures now say so.  No measurement changes.
- Tutorial 7's search on all 20 groups is `mwc758_ales_repeat`, which repeats the run of
  2026-10-28 evaluation for evaluation on the current code and adds the search's verify, the mask
  in every ring, the filled S/N maps and the injection grid (two separations, 4.9e-5 at 0.55" and
  3.6e-5 at 0.65").  The text and its numbers stand.
- `run_mwc758_ales_clike.py --per-group`: every reduction parameter searched per wavelength group,
  bin and filter untied (the MWC 758 ALES session's change, committed as it is).
- Tests in `tests/test_fmmf_correlate.py` and `tests/test_sidelobe_rings.py`.  Docs in BACKENDS.md.

## Unreleased — 2026-11-03 (the final stitch with every annulus' sources, and the per-tile measure)

- **Each annulus' injected image in the final stitch holds every annulus' validation sources**
  (`RunConfig.stitch_injections = "all"`, NEAR2's s7 note of 2026-11-02, ask 1, Kevin Wagner).
  The final stitch had taken each annulus' validated `best_inj`, which holds that annulus'
  sources alone.  With overlapping annuli a source's matched filter and noise ring take two or
  three annuli' images (s7: 4.66 px tiles, a 21 px filter), so inside 1.75" the stitched verify
  measured a dilution of the sources, and a source of one annulus in the next annulus' tile
  not at all.  A new run now reduces each winner once more at its end with all the sources
  (one reduction per annulus, none with one annulus) and stitches those images.  The injected
  stitch carries `INJALL = 1`, and the annuli's `best_inj.fits` are left as they are.
  `rereduce` without a list does the same for a run made since then.  A run saved before, and
  a `--from-idl-setup` run, keep each annulus' own (`"own"`), and `--stitch-injections all` or
  `own` overrides a new run's or a re-reduction's.  The re-reductions skip the KLIP-FM pass
  `rereduce` had made and not used.
- **The per-tile measure** (ask 2).  `tile_verify_report.txt` measures each source and each
  candidate on the image of the annulus whose tile holds it, as the search and the validation
  measure an annulus' sources (`verify.verify_tiles`).  Each source's ring leaves out every
  other source that image holds, and a source the tile's annulus did not inject is listed with
  no S/N.  `stitched_verify_report.txt` closes with the stitch's S/N and the tile's side by
  side.  The tile-wise S/N maps, `klip_stitched_snr_tiles.fits` and
  `klip_stitched_snr_tiles_inj.fits`, put each annulus' S/N map from its own image together by
  tiles, with no blend (`stitch.stitch_by_tiles`, `stitch.tile_of`, `stitch.tile_index`).
- **No pads where annuli overlap** (`RunConfig.stitch_overlap_pads = False`, ask 3).  Such a
  tile edge lies inside both zones, and the 2 px blend gave the outer part of one annulus'
  sources to the next annulus' image.  The tiles meet sharply there, and the blend stays where
  annuli only meet.  A run saved before keeps its pads (`OVLPADS` in the final FITS says which),
  and `--overlap-pads` / `--no-overlap-pads` override a new run's or a re-reduction's.
- The small things of the note's section 4.  The live window and `klip-tpe view` take the
  panel's own size while the canvas has none (`winsize.panel_box`: a Tk window after a callback
  error left the figure's box NaN, and the conversion to integers crashed the viewer).
  `products.throughput_fit` fits order 0 when all the samples sit at one radius, where numpy
  warned of a rank-deficient fit.  The PSF library's throughput is a class
  (`near._ThroughputTable`) where it was a closure, and the books' snapshot keeps the matched
  filter as its kernels at the separations the drawings ask for, without the metric and the
  reducer behind it (`books._snapshot`).  Since the ring rules joined the snapshot on
  2026-11-01, a run whose metric takes the reducer's matched filter (the near, generic and ALES
  adapters) had drawn its books on the main thread, and it draws them in their own process
  again.
- The live panel prints the correlation cut with 4 decimals, `corr 0.9933` (the MWC 758 ALES
  session, 2026-11-03).  Two significant digits printed 0.99 for every cut the search chooses
  between.
- Tests in `tests/test_stitch_all_sources.py`.  Docs in `docs/RUNNING.md` (the final stitch's
  injections and the per-tile measure, overlapping annuli, `rereduce`) and `docs/DISPLAY.md`.

## Unreleased — 2026-11-02 (the live panel's settings block and right-hand layout)

- **A partition's selection flag no longer makes the reduction parameters per-partition** (the
  MWC 758 ALES session's note of 2026-11-02, and item 1 of its note of 2026-10-31).
  `AnnulusData.replicated` counted the `sel_n2_gXX` flags, so with global bin, filter, angsep,
  corr and k the BEST / TEST blocks printed each of them 20 times, and the corner cycled
  through the groups' subsets of one landscape.  It now counts reduction parameters only, and
  `AnnulusData.partitioned` keeps the old meaning for the k panels.  With global reduction
  parameters the corner pools the landscape, a point per evaluation, and the post-hoc corner
  and landscape books print one page where they printed one per partition.
- **The BEST / TEST blocks fit their columns.**  A global parameter prints one value.  Past 8
  partitions a vector prints each value once with its count (`k used 14 x11, - x9`).  `parts`
  drops the prefix the partitions share, merges runs and counts
  (`g00 g02 g10 g12-g19 (11/20)`).  Each line is measured against its column and cut with
  `...` after a whole word, the count kept.  When two columns do not hold the lines, each takes
  a line of its own in the room above the corner's title.
- **The upper-right region is laid out from the corner's cells.**  The elapsed / ETA text, the
  group effect and S/N vs # groups panels and the legend are placed by their whole boxes,
  right of the corner's diagonal cells as drawn, and shrink to fit.  The partition panels thin
  their tick labels to their widths.  At fixed figure fractions the S/N vs # groups axes had
  sat inside the third diagonal cell of a 5-parameter corner.
- Two more overlaps the new layout test found.  Each image cell's y ticks and "arcsec" stood
  over the cell to its left, and only the first cell of a row carries the y axis now.  The
  corner's edge tick labels ran into the next cell's, and each cell drops its top label.
- Tests in `tests/test_live_panel_layout.py`: 2 to 20 partitions, 2 to 9 corner parameters,
  with a slot per partition or without.  No two axes' drawn boxes overlap, and every text lies
  inside the figure and inside its own column.

## Unreleased — 2026-11-02 (a forward model at each noise aperture)

- **Under `--metric fmmf`, `--fmmf-fm-apertures` gives each noise aperture a forward model of
  its own** (`RunConfig.fmmf_fm_apertures`, the NEAR2 session's note of 2026-11-01, asked 2,
  off unless asked, Kevin Wagner).  Each aperture of a source's ring takes the forward model of
  a source alone on its pixel, from a forward-model pass of its own, and a sample between two
  apertures, as each bin of the radial band, their two models weighted by azimuth
  (`fmmf.FMTemplates`, `fmmf.aperture_templates`, `mawet_peak_snr(templates_at=)`).  The run
  makes the passes with KLIP-FM, or on a backend without it as the reduction with the source
  injected minus the clean one, as many at once as the reducer serves, and the injected and
  clean terms of a score share them.  It costs a pass per aperture, about 2πr/FWHM per source,
  on every image the metric scores: the search's draws, the calibration's, the validation's
  and the winner's.
- The templates are then right for any PSF.  On a core elongated along x and fixed in the image,
  with ADI lobes along the azimuth, a planet anywhere on the ring comes back whole to within
  1 %, against 0.70 to 1.14 with the turned template.  For the noise of the source's own filter,
  turning stays exact where the noise is round about the star, and each aperture's own model is
  exact where the noise changes as the PSF does.  In noise striped along x as that PSF is, the
  ring's RMS noise came out 0.98 to 0.99 of the source filter's with the apertures' own models
  and 0.65 to 0.83 turned.  In white noise, 1.00 to 1.01 turned and 0.89 to 1.16 with the
  apertures' own, whose norm changes along the ring.  A round PSF measures the same both ways.
- `fmmf_map(fm_at=)` takes a forward model of its own in each bin of azimuth.  `fmmf.fm_stamp`
  and `fmmf.template_from_stamp` are `fm_kernel`'s two halves, which it still is.
  `FMMFSNR.describe()` reports `fm_apertures`, `fm_aperture_passes` and `fm_aperture_empty`.
  Runs saved before resume without it.
- Tests in `tests/test_fmmf_apertures.py`.

## Unreleased — 2026-11-02 (the FMMF templates turned to each noise sample's azimuth)

- **Under `--metric fmmf` each noise sample is filtered with the template a source there would
  have** (the NEAR2 session's note of 2026-11-01).  An ADI forward model's self-subtraction
  lobes lie along the azimuth through the source.  `FMMFSNR` gave each source one template,
  and `mawet_peak_snr` read the ring's apertures and the band's pixels off the one map that
  template made, so an aperture 90 deg away saw the lobes along the radius.  Now each
  aperture takes the template turned by its azimuth from the source, and each band pixel the
  template turned to its bin of azimuth, half a FWHM of arc wide (`mawet_peak_snr(turn=)`,
  `metrics.turn_kernel`), normalized again as the source's was.  The source's own peak keeps
  its map.  On noise smeared 8 to 20 deg along the azimuth, the ring's scatter came within
  about a tenth of the true scatter of the source's filter, where unturned it was 1.7 to 3
  times it.  The fallback filters, round, are not turned.  `RunConfig.fmmf_turn` and
  `FMMFSNR.turn` default to True.  A run saved before resumes with the one map, and NEAR's
  runs, on `MawetPeakSNR` with a round kernel, are not touched.
- **`fmmf.fmmf_map` turns its templates the right way.**  Both of its turns went the other way
  (`scipy.ndimage.rotate` turns clockwise in the image's frame), which mirrored every template
  but at its own azimuth: a planet 30 to 60 deg from the test source kept about 0.7 of its
  amplitude, and now 0.95 everywhere.  A pixel at +180 deg of azimuth fell in no bin and stayed
  NaN, and now falls in the last.  `fmmf.turn_template` turns a template counterclockwise in
  the image's frame.
- Not done: a forward model at each aperture, which the note asks for where the PSF or the
  coronagraph is not round about the star (NIRCam's bars).  Turning is exact only where it is.
- Tests in `tests/test_fmmf_turn.py`.

## Unreleased — 2026-11-01 (a saved run keeps its verify, the S/N maps over the mask, and the convergence panels from 0)

- **A run keeps the verify it was made with** (`RunConfig.verify_snr`, `--verify-snr`, the
  NEAR2 session's question of 2026-11-01).  New runs measure as the search does (`search`).  A
  run saved before 2026-11-01, and a `--from-idl-setup` run, keeps the IDL verify's S/N, the
  candidate search and param_verify as they measured, and the pixel mask in the search's rings
  and the grid's matched filter alone (`idl`, `metrics.VERIFY_IDL`).  On a synthetic stack the
  `idl` path gives fb5fc27's verify rows, candidate list, solved contrasts and param_verify
  curve to the bit.  `klip-tpe rereduce --verify-snr search` gives an old run the new verify,
  and the display reads the setting from the run's setup.
- **The candidate search measures each night on its own image again.**  5fc6cda cached each
  night's matched-filter map under the address of a view made anew for every peak, and an
  address freed before came back, so every night took one night's S/N.  On a planted source
  the tier-A candidate fell to tier B with no night above 2.  The nights are now one list, and
  the cache holds the image it was made from.
- **The S/N maps have values where the pixel mask covers whole rings** (the MWC 758 session,
  Kevin Wagner).  Where the mask leaves a radius' 1 px band fewer than 20 pixels
  (`products.SNR_BAND_MIN`), the band widens a pixel each side at a time until it holds 20,
  up to 3 FWHM each side.  MWC 758's mask had left the maps blank from 0.24" to 0.41".  The
  stitched S/N maps name those radii in `SNRWIDEN`, `SNRWIDR` and `SNRWIDHW`, the log names
  them for the final stitch, and the panels' S/N cells in a corner.  A band the mask does not
  touch is as before.
- **The convergence panels start at 0** (Kevin Wagner).  `panel_convergence_idl`,
  `panel_trace` and `plots.plot_trace` take the bottom from the scores alone, the lowest score
  or 0, whichever is lower, and cut the draw bars there (`plots.draw_ranges(floor=)`).  A small
  triangle at the bottom marks a cut bar, and one note on the panel says what it means.
- Tests in `tests/test_verify_idl.py`, `tests/test_convergence_floor.py` and
  `tests/test_mask_everywhere.py`.

## Unreleased — 2026-11-01 (the verify and the candidate search measure as the search, and every ring and map leaves the disk out)

- **The verify, the candidate search and param_verify measure with the search's S/N**
  (`metrics.mawet_peak_snr`) under the rules of the run's metric (Kevin Wagner).
  `verify.snr_fap` keeps its keywords and returns and now calls it with the run's matched
  filter (a measured kernel too), despike, peak search, keep-outs, radial band (the noise where
  the ring keeps fewer than `min_ring` apertures, and a floor under the ring's scatter),
  small-sample correction and pixel mask.  Before, it ported the IDL's `near2v_snrfap`, with a
  Gaussian kernel, no despike or band, the keep-out around the located peak and the samples
  used in the correction.  The bootstrap reads the peak of the same matched filter, and the
  solved contrasts scale the run's two maps.  The FAP still counts the ring samples used.  An
  FMMF run's verify takes the kernel the metric falls back to, having no forward model.
  Without the run's rules the search metric's defaults apply.  Their 6 sigma despike takes
  about 3 % off a S/N 8 source at NEAR's 6.2 px FWHM in noise smoothed to the FWHM, and
  nothing once a third of the noise variance is white.  The ALES scripts despike nothing.
- **Every ring and map leaves the run's pixel mask out** (the disk, Kevin Wagner), not the
  search's alone: the contrast grid, the verify's Path A, subsets, STIM annulus and solved
  contrasts, the candidate search, param_verify, the S/N maps, the noise and contrast curves
  (the KLIP-FM curve too) and the stitch weights.  On MWC 758 the verify, the STIM map, the
  candidate search and the S/N maps used apertures on the masked disk before.  The run writes
  the mask as `pixel_mask.fits` beside `run_setup.json`, and the panels drawn from a run
  directory read it there or from an ALES script's `disk_mask.fits`.
- **param_verify's rings leave the known companions out**, as the search's do.
- The display measures the known companions' S/N and draws its verify pages with the run's
  rules, read back from the setup for a run directory, where the Gaussian of the metric's FWHM
  stands in for a measured kernel.
- New: `metrics.ring_rules`, `metrics.rule_kwargs`, `metrics.matched_filter` and
  `metrics.RING_RULE_KEYS`, `exclude_xy` and `mfmap` in `mawet_peak_snr`, `pixel_mask` in
  `aperture_mawet_snr`, `verify.stim_fap`, `products.snr_map`, `noise_profile`,
  `contrast_curve`, `fm_contrast_curve` and `stitch_annuli`, and `rules` in the verify's, the
  candidate search's and param_verify's functions.  `snr_fap` adds `nclean`, `noise` and
  `why` to its returns.  `klip_tpe.ringplot` draws the verify's rings from `mawet_peak_snr`'s
  records.
- Tests in `tests/test_mask_everywhere.py` and `tests/test_verify_stack.py`.  The verify tests
  of its other workings keep the spikes (`rules={"declip_nsig": None}`), since their noise is
  smooth with no white part, where a 6 sigma despike takes about 11 % off a 4 px source.

## Unreleased — 2026-11-01 (the noise rings of before 2026-10-31 again, the IDL generators' grid, and diagrams of every phase's rings)

- **New runs keep the sidelobes in their noise rings again** (`RunConfig.sidelobes` and
  `--sidelobes` default `off`, Kevin Wagner).  Every ring of the search, calibration,
  validation, verify and candidate search skips the apertures within 1.5 FWHM of each injected
  source and known companion, as every run before 2026-10-31 and the IDL did.  Under the rule
  NEAR's rings kept 1 to 3 apertures inside 0.93" and one source a draw, since s6's rotation
  reaches 153.6 deg and each arc covered 307 deg of the ring.  On MWC 758 one draw's scatter went
  from 0.26 to 0.75, and draw noise was 41 % of the spread between trials at 3 draws, against
  10 % with the old rings.  `farthest` and `clean` stay as options, and a run resumes with the
  rings it was saved with.
- **The contrast grid measures as the IDL contrast generators do** (`contrastcurve_*.pro`,
  Kevin Wagner).  `ContrastGridConfig.snr` and `--cg-snr` default to `aperture`, a FWHM/2
  aperture at the injected position, and `ContrastGridConfig.sidelobe` and `--cg-sidelobe` to
  the new `off`, no arcs.  `metrics.aperture_mawet_snr` now lays its ring out as the generators
  do: round(2 pi r / FWHM) - 1 positions from the source's, the source and the one each side
  skipped (the source alone below 6), and any 2 or more apertures make a ring.  The optimizer's
  `near2_snr`, which it ported before, placed floor(2 pi r / FWHM) and skipped 1.5 FWHM around
  the source, the same ring but for a position now and then.  With no arcs NEAR's grid keeps its
  positions inside 1" without a fallback.  `matched`, `rotation` and `fixed` stay as options,
  `scripts/readme_panel.py` and `scripts/run_rxj0534.py` default to `aperture` too, and a run
  saved before keeps its grid.
- **`metrics.RingRecorder` keeps every noise ring the code measures** while it is active, one
  record per source with what became of each aperture: used, or skipped for a source's or
  companion's keep-out, a sidelobe arc, the pixel mask or the edge of the data.
  `mawet_peak_snr`, `aperture_mawet_snr`, `sidelobe_snr` (the attempt it kept),
  `verify.snr_fap`, `verify.stim_fap` and `products.snr_map` record.  Recording changes no S/N,
  and nothing records by default.
- **`scripts/plot_noise_rings.py` draws one panel per phase** (`klip_tpe.ringplot`).  A
  synthetic run with NEAR s6's or MWC 758's geometry (FWHM, rotation, known companion, disk
  mask) goes through the calibration, the search, the validation with its final round and
  re-scored winner, the grid, param_verify, the verify, the candidate search and the stitched
  S/N maps.  A second run adds the search under `--sidelobes farthest` for comparison.  Each
  ring's phase comes from the call stack (`ringplot.phase_from_stack`).
- Tests in `tests/test_ring_record.py` and `tests/test_sidelobe_rings.py`.

## Unreleased — 2026-11-01 (a trial's score is floored at 0)

- **A search trial's score, the mean of its draws, is floored at 0 in new runs**
  (`RunConfig.score_floor`, `--score-floor`, Kevin Wagner: a negative S/N is not physical and
  tells the search nothing).  A mean below the floor goes into the history, the log line and
  `results.jsonl` as the floor, and the mean itself into `meta['score_unfloored']` and the
  history's flags.  The log line reads `score=0.0 (floored from -0.416, mean of 3, sd 1.20)`,
  and the live panel gives the mean beside the score.
- The draws keep their own scores.  The calibration's revisit reads the means
  (`Runner._unfloored_y`), so a contrast it resets is the one it was.  The validation's medians
  are not floored.
- TPE ranks the trials, so a floor of 0 changes a proposal only when more than `1 - gamma` of
  them score below 0.  Where trials are ranked, ties at the floor go by evaluation order.
- `--score-floor off` keeps the means.  Runs saved before 2026-11-01 resume without a floor, and
  `--from-idl-setup` runs go without one, as the IDL does.
- Tests in `tests/test_score_floor.py`.
- **The source count line claims no full rings over a starved ring.**  The line of ed44e29 said
  each ring keeps at least 6 apertures even where the next line said one source's ring keeps
  fewer.  As merged with e4ac73e (the next entry), a starved ring gets the count alone and the
  starved-ring line, and `tests/test_injection_floor.py` holds both cases.

## Unreleased — 2026-11-01 (the count line claims only the rings it saw)

- **An annulus' count line no longer contradicts the starved-ring line under it.**  The line of
  ed44e29 for an annulus the cap leaves alone said each ring keeps at least `min_ring` clean
  apertures whenever the count was not lowered, so close to the star the log read `annulus 1: 1
  source a draw, as asked, and each separation's Mawet ring keeps at least 6 clean apertures`
  and then `annulus 1: one source at 0.275" keeps 5 clean apertures in its Mawet ring, fewer
  than 6, ...`.  The cap never asks a single source (`_ring_survives` passes n <= 1), and its
  blank probe can differ from the sources' own rings close to the star.  The claim now follows
  the probe at the sources, which `_nsrc` asks first: a starved ring gets the count alone
  (`annulus 1: 1 source a draw, as asked`) and the starved-ring line, and rings that cannot be
  measured get no claim.  The sidelobe rule's wording is treated the same way.  The source count
  itself is unchanged.
- `tests/test_injection_floor.py` and `tests/test_inner_guard.py` had failed since ed44e29: they
  count the lines naming the Mawet ring, and the count line named it too.  The roomy annulus of
  `test_one_source_that_starves_its_ring_is_logged`, whose count line names the Mawet ring by
  design, now looks for the warning itself.  New tests in `tests/test_count_line.py`.

## Unreleased — 2026-11-01 (the card's memory, shared among its workers)

- **Each card worker holds its CuPy pool to its share of the card** (NEAR2's second s6 test
  run, 2026-10-31: three jobs ran out of memory in annulus 2 and the card left the run).
  `GPUKLIPReducer.limit_memory` sets `MemoryPool.set_limit` to 90 % of the card over the workers
  (`parallel.CARD_MEMORY_FRACTION`), and the card line in the log gives the limit.
- **After every job the worker gives the pool's cache back** (`GPUKLIPReducer.after_job`), so
  each job starts from the same memory.
- **A job past its worker's share goes to the CPU, and the card stays.**  The worker sends it
  back as a `parallel.CardMemoryError` with the job's tag, plain Python so the parent needs no
  CuPy.  It does not count toward `CARD_MAX_ERRORS`, and the log names the first five.  With the
  limit fixed, the same jobs go to the CPU when the run is made again.  The per-annulus card line
  counts them, and `final_results.json` keeps the total in `card.memory`.  Other failures now
  name the job's tag too.
- `gpu_reducer` version 0.7.1.  The step that asked for 22 GB is the GPU session's to split.
- Tests in `tests/test_card_worker.py` and `tests/test_card_counts.py`.

## Unreleased — 2026-11-01 (`--use-contrast` past its end, in the docs)

- The help of `--use-contrast` and `--ann-extra`, `docs/RUNNING.md` and `CalibrationConfig`'s
  docstring now say that an annulus past the end of `--use-contrast` is calibrated, as one given
  0 is.  `--n-iter`, `--n-init` and `--n-sources` repeat their last entry, and
  `--use-contrast` does not.  The note of fb08f7c had said all four repeat (NEAR2, 2026-10-31
  20:40).  The code is unchanged, and a test in `tests/test_overlap_annuli.py` now holds it.

## Unreleased — 2026-11-01 (overlapping annuli)

- **`--ann-extra IN:OUT ...`** (`RunConfig.ann_extra`) adds annuli beside those of `--ann-edges`,
  which may overlap them (NEAR2 s6 note, section 5).  All are numbered by centre radius
  (`RunConfig.zones`), and each is searched, calibrated, validated, gridded and verified over its
  own zone.
- **The stitch takes each radius from the annulus with the nearest centre** where annuli
  overlap (`RunConfig.tiles`, `stitch.annulus_tiles`).  The tile boundary is the midpoint between
  the centres, kept within the overlap, with the 2 px blend of an edge between annuli.  Annuli
  that meet keep their shared edge.  The running and final stitches, the per-night cubes, the
  param maps, the seam patching, the contrast curve, `rereduce` (its verify sources listed by
  tile) and `fit-chain`'s basis use the tiles.
- `final_results.json` records the zones and tiles, `klip_stitched_params.txt` adds the tile
  columns, the final stitch's history lines name each tile, and the log lists them at the start.
  `rereduce` refuses a run whose recorded tiles are not those its zones give.  Zones that cannot
  be tiled (one holding another, the same twice, empty) are refused, and so is `--opt-width`
  with `--ann-extra`.
- Without `--ann-extra` the tiles are the zones: a synthetic run before and after this change
  writes the same images, curve and tables.
- Tests in `tests/test_overlap_annuli.py`.

## Unreleased — 2026-11-01 (the count each annulus keeps, and what the card took)

- **Every annulus logs the source count it keeps** (NEAR2 s6 note, section 4).  The line that
  said when the rule lowered the count now has a twin for an annulus the rule leaves alone:
  `annulus 3: 2 sources a draw, as asked, and each keeps at least 4 noise apertures outside the
  sources' ADI sidelobes (+/- 150 deg at the outer edge)`.
- **After each annulus' search the log says what the card took** (section 6): `annulus 2: the
  card reduced 312 of the 330 jobs marked for it, and turned away 18 (extras 18)`.  The pool
  counts the jobs marked for the card and in its share, and the ones its reducer turns away by
  reason (`GPUKLIPReducer.refusal`, which `supports` now reads).  `final_results.json` keeps the
  totals in `card.marked` and `card.refused`.
- Tests in `tests/test_card_counts.py`, `tests/test_card_worker.py` and
  `tests/test_sidelobe_rings.py`.

## Unreleased — 2026-11-01 (the sidelobe rule in the verify and the candidate search)

- **The verify takes the run's sidelobe rule** (NEAR2 s6 note, section 4).  Path A and the
  subsets of `verify_report.txt` and `stitched_verify_report.txt`, with `rereduce
  --verify-sources` too, leave out of each ring the ADI arcs of the source, of the known
  companions and of the injection block's other sources, as the run's own S/N does since
  6e4e47c (`verify.ring_snr`).  The sources are given, not counted, so where the arcs leave
  fewer than 4 samples the source's own arc narrows to let in the farthest, then the other
  sources' arcs are let in, then the known companions'.  The last is the ring without the rule.
  The STIM annulus and the solved contrasts leave out what the source's Path-A ring left out.
  The report describes the rule and lists the rings that fell back, and each row has `noise`.
- **The candidate search takes it too.**  Each peak's S/N (per night, even / odd, combined)
  leaves out its own arc and the known companions'.  A candidate at a known companion is not
  left out of its own ring as a companion.  The S/N maps, `klip_stitched_snr.fits` and the
  running and injected ones, and the blind search's map leave out the known companions' arcs
  alone.  Without a known companion they are unchanged.
- The verify's fallback is the farthest samples in `clean` mode too, since the subsets and the
  candidates have no clean ring through the source.
- `sidelobes off`, and every run saved before 2026-10-31, keeps every number as before.
- `metrics.sidelobe_snr` takes `only=` (one source of several) and `drop=` (what the fallback
  lets in, in order), and records the `arcs` each measurement left out.  The run's own S/N is
  unchanged.  The offline verify books (`display.render_verify_books`) take the run's rule from
  its setup.
- Tests in `tests/test_verify_sidelobes.py`.

## Unreleased — 2026-11-01 (the live panel says what each S/N is)

- **Under `--n-remeasure` the S/N titles say they are a mean of draws** (ALES note,
  2026-11-01).  An evaluation scores the mean of its draws, and its images and per-source labels
  are the last draw's, so a title of corr 3.62 sat beside a label of 1.5.  The Test and Best S/N
  cells now read `Test S/N, mean of 3 draws` above `orig 6.33 / corr 3.62`, with `' medians` or
  `' means` when a draw has more than one source, and name the draw they show with its own score
  (`shown: draw 3 of 3, 2.8/1.5`).  With one draw the titles keep their one line, and name the
  median or mean only over more than one source (it read `Best median S/N` for one source).
  The classic panel's titles add `(mean of 3 draws, last shown)`.
- The display keeps each draw's raw score (`draw_raw_scores`) beside its score.
- Test in `tests/test_display_labels.py`.

## Unreleased — 2026-11-01 (each frame's own true north)

- **NEAR reads each frame's true north** from a night's `AB_truenorth_clean.txt` (NEAR2 note,
  2026-10-31: the astrometry of the 2026 cubes), one number per line with `#` comments.
  `load_night` checks the count against the cube's and applies `--max-frames` and `--drop-frames`
  to it as to the angles (`Dataset.north`).  A night without the file stays at 36.5 deg.
- **The reducer derotates each bin by its frames' mean angle plus their mean north**
  (`klip.bin_values`, `KLIPReducer.binned_north`), and injects each frame at its own north, on
  the CPU and on the card (`gpu_reducer` 0.7).  The noise-weighted combine rotates the frames back
  by the angles less the constant, so they line up as with one north.  The frame cut, the binning
  and the reference selection read the parallactic angles alone, as before.  A file of one value
  is that angle, and reduces as the constant does, to the bit.  pyKLIP's and VIP's backends
  derotate by one angle and refuse frames with their own.
- **`--north files|constant`.**  A new run takes the files.  `run_setup.json` records each
  night's source, the file's SHA-1 and the values' range (`provenance["north"]`), and `resume`,
  `extend`, `fit-chain` and `rereduce` keep the run's own.  A recorded file that has changed or
  gone is refused, and a run that recorded none, made before today, gets 36.5 deg.  The log has
  a line per night.  The stitched headers say `TRUENORT = 'per frame (ICRS)'`, with each night's
  values in `TN_<night>`.
- `replay`, `compare` and a new `near --from-idl-setup` mirror IDL runs, so they take the IDL's
  0.0456"/px and 36.5 deg unless told otherwise.  Since ecfc9ef they had taken the new plate
  scale.
- The contrast curve's throughput comes from the run's `--psflib`, not always `ROOT/psflib`.
- Tests in `tests/test_true_north.py`: the file and the frame plan, the record and its refusals,
  the CLI's choice per run, each frame's north in the injection and the derotation, one value
  per frame against the constant to the bit (both preparation paths, KLIP-FM and the extras), a
  planet put in with a drifting north found at its PA, the card against the CPU, a backend that
  refuses, the headers.

## Unreleased — 2026-11-01 (the production search space in a module of its own)

- **`make_space`, `pa_span_max` and `production_defaults` move to
  `klip_tpe.instruments.search_space`.**  NEAR, the generic adapter, NOMIC and ALES all build their
  spaces with them, and they lived in `instruments/near.py`, so a change to the ALES space edited
  NEAR's module.  `near.make_space`, `near.pa_span_max` and `near.production_defaults` name the same
  objects, so every script and tutorial that builds a space through `near` works unchanged.
  `generic` and `nomic` import the new module.  Test in `tests/test_search_space_module.py`.

## Unreleased — 2026-11-01 (NEAR's plate scale per run, and the PSF library's own separations)

- **NEAR's plate scale is 0.04450"/px for a new run** (NEAR2 note, 2026-10-31: the astrometry of
  the 2026 cubes).  lambda/D, the FWHM and the binning rule's FWHM follow
  (`instruments.near.near_constants`).  The reducer records them in its `provenance`, which
  `run_setup.json` keeps.  `resume`, `extend`, `fit-chain` and `rereduce` read them back, and a run
  that recorded none, made before today, gets 0.0456 (`NEAR.legacy_pxscale`), so every old run
  reproduces to the bit.  `--pxscale` (the generic option, now for NEAR too) sets it.
- **`--psflib DIR`**, the PSF library's directory (default `ROOT/psflib`), recorded the same way.
  A recorded library that is not on the machine is refused rather than replaced.
- **The library's own separations.**  `N4Library` reads each slice's separation from the v2
  index (`n4_psf_cube_index.csv` with `v1_grid_mas`), else from the header's `SEP00`.., else the
  75-mas grid.  v1's index has a `sep_arcsec` column klip-tpe never read, so v1 keeps the grid.
  The averaged last pair is labelled with its mean.  The log gives the library's path, stamps and
  range, and `rereduce.json` records the constants it used.
- `make_guard` and `default_config` take the reducer's scale instead of the class's.
- Tests in `tests/test_near_scale.py`.

## Unreleased — 2026-10-31 (each draw scored where it was reduced)

- **Each draw's search score is made in the thread that ran its reduction** (`Runner.SCORE_EARLY`),
  as soon as its images and the trial's clean ones are back.  The main thread finds the trial
  scored when its turn comes, and spends that time on the next proposal, the files and the log.
  The scores are the same objective on the same images at the same positions, so every record is
  the one the main thread's scoring made.  Scoring is mostly convolution and array work, which
  leave the interpreter to the main thread: two threads scored 1.7x as fast as one.  Not for a
  metric that needs a forward-model pass of its own, and not on a serial reducer.
- **`scripts/bench_main_thread.py`** times the main thread's own work per evaluation, with every
  reduction returned at once.  On this sandbox's two cores, six 150 px nights at NEAR's FWHM, five
  draws a trial: 316 ms per evaluation before 6a4b9dd, 194 ms with its cache, 178 ms with the early
  scoring, and 67 ms with the scoring stubbed.  With spare cores the early scoring runs beside the
  main thread, so the pace on patrick should come closer to the stubbed figure.
- `Runner._reduce` passes `card=` to `reduce_config` only for a marked draw, so a `reduce_config`
  of the old signature (a wrapper, a test's spy) serves every other reduction.  Three tests in
  `tests/test_fmmf.py` had failed on 3370563 for that reason.
- Tests in `tests/test_score_early.py`.

## Unreleased — 2026-10-31 (the card's reducer, from the GPU session)

- **`klip_tpe.gpu_reducer` and `klip_tpe.klip_gpu`**, written in the GPU session (version 0.6).
  `GPUKLIPReducer.from_cpu` takes a loaded `KLIPReducer` and reduces on the card the requests
  `supports` accepts: no KLIP-FM pass, k-scan, extras, reference library or SDI pool, destriping
  or fast path.  It does the injection, high-pass, binning, annular KLIP in the Gram form with
  the sectors of a night in one solver call, derotation and combine on CuPy.  CuPy is loaded only
  in the card workers.  The images agree with `KLIPReducer.reduce` to about 1e-5 of the noise on
  NEAR2's frames, and the same job twice gives the same bits.  With them, `--gpu-share` has a
  card to send work to.
- `--gpu-share auto` is 30 where Linux shows a card and CuPy is installed (found, not imported).
- `tests/test_gpu_reducer.py`: ten configurations against `KLIPReducer.reduce` on synthetic
  nights, on NumPy everywhere and on the card where there is one.  `tests/test_card_worker.py`
  runs the real reducer, on NumPy, in the card workers.  `scripts/check_gpu_reducer.py` checks a
  finished NEAR2 run's frames and configurations on the card.
- `pip install -e ".[gpu]"` installs CuPy for CUDA 12.
- `PartitionedReducer.reduce` passes a request's `card` on.  The card tests that run a search
  are marked slow.

## Unreleased — 2026-10-31 (the card as a worker in the pool)

- **A share of the search's injected draws can go to an NVIDIA card** (`--gpu-share`,
  `--gpu-workers`, `PartitionedReducer.card_share`, `parallel.CardSpec`).  Card worker processes
  take them from a queue of their own, beside the CPU workers.  A hash of each job's tag picks
  them (`parallel.card_slot`), so a run and its resumes send the same jobs there.  The clean
  reductions, the validation, the verify and the products stay on the CPU.  A run keeps its share
  across resumes (`card.json`).  See "The card" in docs/RUNNING.md.
- If the card cannot start, a worker dies, or 3 jobs fail on it, its jobs go back to the CPU
  workers and the run goes on without it, and the log says so.
- Each record lists the nights the card reduced (`meta.card`, `meta.draw_card`).
  `final_results.json` and `bench_summary.txt` give the card's jobs and how busy its workers were.
- The card's reducer, `klip_tpe.gpu_reducer`, comes from the GPU session.  Until it is in the
  package, `--gpu-share auto` is 0.  The tests use a stand-in card that runs the CPU reducer in
  the card's processes (`tests/test_card_worker.py`).

## Unreleased — 2026-10-31 (each image declipped and filtered once)

- **Each image goes through the declip and the matched filter once** (`metrics.PREPARED_CACHE_SIZE`,
  `metrics.clear_prepared_cache`).  A trial's clean image was filtered again for each of its draws.
  Since the sidelobe rule, each source and each fallback attempt filtered the same image again as
  well.  The prepared images are kept by their bytes, so an image changed in place is prepared
  again, and every number is the one the repeats gave.  On a 150 px frame at NEAR's FWHM a draw's
  search score took 64 ms with the rule and takes 30 ms (41 ms before the rule).  On a 432 px frame
  it took 323 ms and takes 205 ms (284 ms before the rule).
- The matched filter's pixel grids are made once per image shape.

## Unreleased — 2026-10-31 (the grid's reason for a ring too small, and the clean ring through the source)

- **A grid position whose whole ring holds fewer than 4 apertures says so.**  Inside about
  1.1 FWHM the ring has 6 apertures and only 3 lie outside 1.5 FWHM of the source, so neither
  fallback reaches 4.  The log blamed the sidelobes ("0 noise apertures left beside the +/- 149
  deg sidelobes").  It now reads "3 noise apertures on the whole ring (fewer than 4)", or "on
  the clean reduction's ring".  `metrics.sidelobe_snr` records the fallback it tried
  (`fallback_tried`) and the most apertures it found (`n_fallback`).  `n_arcs` now counts 1 or
  2 apertures as such.  The matched filter's `nclean` reads 0 below 3, and its new `n_left`
  gives the count.
- **The clean ring runs through the injected source** (`--sidelobes clean`).  The matched
  filter located the source on the clean image too, where there is none, and so ran the ring
  through a noise peak up to 1.5 px away, at another radius.  Whether that ring held 4
  apertures depended on the noise.  It now runs through the source where the injected image
  located it (`mawet_peak_snr(peak_xy=...)`).
- The settled positions' log line says "the 4 or more apertures farthest from the source".  The
  apertures come in pairs, so the farthest can number 5.

## Unreleased — 2026-10-31 (noise rings without the sources' sidelobes, and NEAR2's note on the grid, the curve file and the rim)

- **Every S/N leaves the ADI sidelobes out of its noise ring** (`RunConfig.sidelobes`,
  `--sidelobes`, `metrics.Sidelobes`, `metrics.sidelobe_snr`).  Search, calibration and
  validation now do what the contrast grid did.  The arcs beside each injected source and known
  companion are left out, +/- the data's PA coverage and never under 2 FWHM of arc.  They are
  the same for every configuration, so no configuration gets more noise samples than another.
  Where fewer than 4 apertures are left, the 4 farthest from the source stand in (`farthest`,
  the default) or the clean reduction's ring (`clean`).
- **One injection at a time, and more only where they bias nothing.**  The source count goes
  down until every source keeps 4 apertures outside all the arcs and none sits in another's
  arc, and the sampler draws no source in another's arc.  On NEAR, with about 150 deg of
  rotation, a pair on one ring becomes one source.  RX J0534's pair, at +/- 62 deg, stays two.
- **The contrast grid inside 1" on NEAR** (NEAR2's `run_20261030_185422`).  The rotation arcs
  left 2 or 3 apertures there, every position failed, and the curve fell back to the
  validation injections without saying so.  The grid now measures with at least 4 apertures
  under the same rule.  The log counts the positions measured on the farthest apertures or the
  clean ring, and the ones that failed, with the reason, and `contrast_grid.json` keeps each
  position's `noise`.
- **`contrast_curve.txt` names the annuli of each method** when only some annuli have a grid
  curve.
- **The candidate search stops a FWHM inside the last ring every night covers in full**
  (`candidates.coverage_rim`).  In that run the stitch reached 72 px, the frames covered only
  part of the rings past 71 px, and the list's first candidate was an edge artifact there.
- A run saved before resumes with its old rings (`off`).  The test suite keeps the old rings
  unless a test asks for the new ones (`tests/test_sidelobe_rings.py`, and
  `KLIP_TPE_TEST_SIDELOBES` for the whole suite).

## Unreleased — 2026-10-31 (the partition map with many partitions)

- `partition_map.png` (`display.render_nightmap`) gives each of its three panels a row of the
  full width when there are more than 10 partitions, and the inclusion matrix grows with their
  number.  With ALES's 20 wavelength groups the partition-effect panel shared a row with the
  count panel, and its labels ran into each other.
- The partition-effect labels drop the prefix all partitions share (`n2_g00` reads `g00`, and
  the axis label names `n2_`) and stand on end past 10 partitions.  Past 300 evaluations its
  points are drawn small and translucent and the group means outlined, so that the means show
  on the clouds.
- The title fits the figure: a run name too long for one line goes on a line of its own, smaller
  if need be.  Centred and wider than the figure, it lost both its ends.
- Up to 10 partitions the layout is as before.  Tests in `tests/test_partition_map.py`.

## Unreleased — 2026-10-31 (KLIP-FM one source at a time, and the finished panel on the winner's injections)

- **The finished annulus's KLIP-FM square models the winner's own injections**, the ones in
  `best_inj.fits` and the best cells, beside their injected-PSF model.  It showed the
  cross-check's test spiral, up to 24 sources in one model.  The injected-PSF square now shows
  those same injections too: the committed trial's, which are validation's fresh draw, where it
  showed the search evaluation's.  The model is `annulusNN/best_fm_inj.fits`, and
  `best_fm.fits` stays the spiral's.
- **KLIP-FM one source at a time.**  `RunConfig.fm_one_at_a_time` gives each test source of the
  cross-check a forward-model pass of its own and reads its response there, so none is read
  through another's self-subtraction lobes.  The model is linear in the sources, so the single
  models sum to the joint one.  A reduction per source.  Off by default.
- `scripts/fm_one_at_a_time.py` compares, on a finished run, the cross-check's spiral in one
  pass and one source per pass, and the forward model at the injection grid's positions with the
  cross-check's noise and with the grid's own S/N, against the grid.  It rebuilds the reducer of
  RX J0534 or HD 95086.
- `Runner._grid_geometry` and `Runner._grid_snr` hold the grid's measurement, which the script
  shares.  `products.fm_responses`, and `fm_contrast_curve(resp=...)`.
  `run_rxj0534.make_reducer` and `readme_panel.hd95086_reducer` build the scripts' reducers.
- On the finished frame the "green dashed = KLIP-FM" label sits under the grid's, at the top
  right.  At the foot of the panel the KLIP-FM curve ran through it.
- The `fm_preview` docstring said it was off by default.  It is on.

## Unreleased — 2026-10-30 (tutorial 7: a planet in a disk)

Tutorial 7 is rewritten around the c-tuned MWC 758 searches of 2026-10-18 to 10-29
(`docs/ALES.md` sections 8-10), as a tutorial for ALES data with a planet and a disk.

- The injections have c's spectrum, the KLIP zones are the paper's, and g17's PSF is the
  matched filter.  Two disk masks in `tutorials/data/` keep the disk out of the noise and the
  injections: `mwc758_disk_mask.fits`, the arms (391 spaxels), and `mwc758_disk_mask_neg.fits`,
  the arms and their ADI troughs (592), both made by `scripts/make_disk_mask.py` from the
  paper's ADI image.
- New sections: the paper's reduction inside klip-tpe, with c placed among the empty positions
  of its ring and the arms' flux as the reference; how the disk gets eaten, from the paper's
  step one setting at a time (angsep 0, 18 and 25 modes, the noise cut, a 98° rotation window,
  and the correlation cut, which lifts the injections most and keeps the arms); two searches
  with the disk-eating routes held, injections at 0.6" capped at 2e-5 and 3000 evaluations each,
  the band of the paper's Fig. 1b held (the run of 2026-10-27/28, 5 dimensions) and all 20 groups
  with their flags searched (2026-10-28/29, 25 dimensions); the second one's group selection
  checked on common draws from one reduction of all 20 groups per draw, with and without the
  correlation cut, against the first one's winner, and by greedy selection; c group by group
  against the injections.  The contrast-curve cell draws the injection grid when a run made one.
- A finished run is read from its `final_results.json` without being written to, and
  `KLIP_TPE_TUT7_FIXED` and `KLIP_TPE_TUT7_FULL` point the notebook at finished runs made
  elsewhere; section 11 has the `scripts/run_mwc758_ales_clike.py` command lines that make them.
  The star-colored search of the earlier version is a variation.  The notebook is stored with
  its outputs, from the two finished runs (16 minutes on the Mac that made them).
- `run_mwc758_ales_clike.py`: `ALPHA_DEFAULT` is the fit's 6.7616 rather than 6.76, so a run
  without the contrasts file injects what one with it does; the docstring calls the
  star-colored search the earlier tutorial 7.

## Unreleased — 2026-10-30 (the README panel's injections in pairs, 180 deg apart)

- `scripts/run_rxj0534.py --even-pa` spaces the injected sources evenly in angle, 360/N apart,
  so a pair sits 180 deg apart.  They stay on the band's mid-radius, the companion's separation
  for the default annulus, and the anchor is still drawn afresh for every evaluation.  Without
  it the angles are independent and random, as before.
- `scripts/readme_panel.py` injects two at a time on RX J0534 (`--n-sources`), with
  `--even-pa`.

## Unreleased — 2026-10-30 (the README panel on RX J0534)

- `scripts/readme_panel.py` makes the README's panel from RX J0534 b (LBTI/LMIRCam L', four
  nights) by default.  It runs `scripts/run_rxj0534.py --partitions 4` for 3,000 evaluations,
  with the contrast grid at half-FWHM steps (five separations from 0.29" to 0.49" in the
  annulus, the companion's separation +/- 2 FWHM) and the title "RX J0534".  `--target
  hd95086` runs the earlier panel on public data.
- `LiveDisplay(title=...)` names the run on the panels and the annulus books in place of the
  run directory's name.
- `scripts/run_rxj0534.py` takes `--title`, `--panels` (the panels without a window) and the
  contrast grid's options (`--contrast-grid`, `--cg-pa`, `--cg-step`, `--cg-target`,
  `--cg-snr`).

## Unreleased — 2026-10-30 (the contrast curve from an injection grid, one source at a time)

The protocol of Kevin Wagner's IDL contrast generators (`contrastcurve_*.pro`), after
validation at each annulus's winning configuration (`RunConfig.contrast_grid`,
`klip_tpe.contrast_grid`).

- **One injected source per reduction**, so no injection biases another's signal or noise, at
  12 position angles (`--cg-pa`) on separations a FWHM apart (`--cg-step`), the annulus less a
  FWHM at each edge.  `--contrast-grid random` draws `--cg-samples` positions instead, from a
  generator of their own.
- **Each position iterated on its own contrast** until its S/N is within 10 % (`--cg-precision`)
  of 5 (`--cg-target`), by the IDL's rule: `c * 5 / snr`, ten times `c` for a source not seen.
  From the sixth reduction on, a position at or above the target is accepted at its last
  contrast.  From the eighth, one still short of 90 % of it is dropped as blocked.  The first
  guesses come from the KLIP-FM curve, so on HD 95086 a position takes about two reductions.
- **The S/N** is the run's matched-filter Mawet S/N, or the IDL's aperture photometry
  (`--cg-snr aperture`, `metrics.aperture_mawet_snr`).
- **The noise rings** leave out the injected source, the known companions and their ADI
  sidelobes.  A sidelobe is the arc the field rotation sweeps, `+/- min(PA span, anglemax)`,
  never less than 2 FWHM of arc, the IDL's two apertures each side (`--cg-sidelobe`,
  `--cg-sidelobe-fwhm`).  No test
  position goes on a companion's sidelobes.  `mawet_peak_snr` and `aperture_mawet_snr` take the
  arcs as `excl_arcs`.
- **The curve** is the median over position angle at each separation, with the 16th and 84th
  percentiles (`AnnulusResult.grid_curve`).  The final frame draws it with its band beside the
  KLIP-FM curve, in place of the fit to the validation injections.  It leads the run-level
  `contrast_curve.txt` and has a section in each annulus's.  `contrast_grid.json` keeps every
  position's trials and `contrast_grid.txt` the curve.
- On by default.  A run saved before it resumes without it, the benchmark harness leaves it
  off, and the test suite turns it off unless a test asks for it.  The grid draws nothing from
  the run's generator.

## Unreleased — 2026-10-30 (known companions out of the live contrast preview)

- The live contrast preview (this evaluation's curve and the best evaluation's) leaves known
  companions out of its noise rings, as the run's own curve and the KLIP-FM cross-check
  already did.  HD 95086 b had put a spike in tutorial 02's preview at 0.62", about 1.7 times
  the limit beside it.  The panels `klip-tpe render` draws afterwards get the same.

## Unreleased — 2026-10-30 (the finished annulus's contrast panel, the README panel's script)

- The finished annulus's frame no longer draws the best evaluation's preview curve.  The
  preview is that evaluation's own few injections, and validation's curve replaces it.  The
  IDL panel colours both alike, so the final frame showed two solid curves that disagreed for
  no reason a reader could see.  While the search runs, the preview stays.
- `scripts/readme_panel.py` makes the README's panel.  It is tutorial 02's search on HD 95086
  with the same data, seed and settings, run for 3,000 evaluations instead of 300, long enough
  to show the climb and the plateau after it.

## Unreleased — 2026-10-29 (the full-band c-tuned MWC 758 run in docs/ALES.md)

- docs/ALES.md §10: the search on all 20 Nov 14 groups with the group flags searched
  (`run_mwc758_ales_clike.py --max-excluded 19 --p-include 0.5`).  It settled its selection by
  evaluation 222, and on common draws at its own settings g15-g19 scores higher; c is strongest on
  the selection it kept, and does not brighten to the red as the c-coloured injections do.
- `scripts/compare_mwc758_fig1b_clike.py` names a winner's groups when they are not contiguous
  (`g00, g02, g10, g12-g19`, where it printed `g00-g19`).

## Unreleased — 2026-10-28 (a final round of validation on common draws)

From the addendum to the GPU session's note of 2026-10-28.  On its 200 common draws the
validation list of NEAR2's run_20261027_222223 held a better reduction than the elected one in
four of seven annuli, by 1 to 3 % (by 12.6 % in an annulus of run_20261024_153342), each time
outside the bootstrap's 16–84 % interval.

- **A final round** (`ValidationConfig.n_final`, `n_final_draws`, `--n-final K`,
  `--n-final-draws M`, off by default).  The K candidates with the largest validated medians
  are scored on M common draws, the same injections for each, and the largest median there is
  elected, the better first-round median on a tie.  The first round's medians are each on draws
  of their own and scatter by a few tenths of S/N, about as far as the top candidates lie
  apart.  The candidates' scores correlate at 0.92 to 1.00 across draws, so on common draws
  their differences scatter far less.  The GPU session suggests 5 × 200, about 1,000 more
  reductions an annulus, which roughly doubles a NEAR2 validation on patrick.
- The round's draws come from a generator seeded from the run's, which stays where it stood.
  The first round, the search after it and a resume are what they were, and a resumed run makes
  the same round again.  The winner is then scored on fresh draws (`n_rescore`), and
  `election_score` is its median in the round.
- `winner.json: final_round` keeps the entrants' medians and trials, `validation_final.json`
  the draws as well.  The validation panel draws the round's medians as diamonds.
- README and docs/BUDGET.md now describe the winner's fresh draws of c66828e.

## Unreleased — 2026-10-28 (distinct reductions in validation, the winner on fresh draws)

From the GPU session's note of 2026-10-28.  It re-validated every annulus of NEAR2's
run_20261024_153342 and run_20261027_222223 on 200 common draws per configuration, with a port
that reproduces klip-tpe's validation trials to 6e-6.

- **The candidates are distinct reductions** (`ValidationConfig.dedup = "image"`,
  `--validation-dedup`).  The 25 candidates of an annulus were 7 to 20 distinct reductions.  The
  copies were apart from an earlier candidate only in parameters the reduction never reads (a
  deselected night's, frame cuts with no frame between them, an even high-pass width, which
  `klip.highpass` runs as the next odd one).  74 of run_20261027_222223's 175 validation slots
  re-scored a reduction already in the list, and the election among copies went by draw noise.
  Validation now makes each configuration's clean image first (its first reduction anyway) and
  skips one equal to an earlier candidate's, bit for bit, for the next in the search's order,
  `dedup_depth x n_top` deep.  That costs one clean reduction per copy and takes no draw.
  `winner.json` lists the copies as `validation_duplicates`.  `"vector"` compares the vectors
  only, as the IDL does.
- **The winner's validated score is its median on fresh draws** (`ValidationConfig.n_rescore`,
  `--n-rescore`, `n_valid` by default).  The election takes the largest of the candidates'
  medians, so the elected one is high on its own draws.  Against the 200 common draws the
  winners were high by 0.22 S/N on average in run_20261027_222223 (up to 0.43) and by up to 0.94
  in run_20261024_153342, while the candidates not elected were unbiased (+0.005).  After the
  election the winner is reduced on `n_rescore` fresh injection sets.  Their median is
  `winner_score` (`best_SNR`, the per-annulus SNR line, `bench_summary.txt`), the trial nearest
  it is the committed one (the products, the final verify's injections), and their per-source
  S/N give the contrast curve.  The election's median stays as `election_score`, the trials as
  `rescore_trials`.  The draws come from a generator seeded from the run's, which stays where it
  stood, so everything after is what it would have been.  A lone candidate (`n_top=1`, or one
  median among failures) is not re-scored, since its draws were not selected on, so its run
  gives what it gave before.  `--n-rescore 0` reports the election's median, as the IDL does.
- A run saved before 2026-10-28 resumes with the vectors and the election's median, so its
  annuli stay alike.  `--from-idl-setup` (`idl_compare.matched_run_config`) mirrors the IDL's
  validation too, unless `--validation-dedup` or `--n-rescore` is given.  The validation panel
  draws the fresh median as a star and gives both.

## Unreleased — 2026-10-28 (the thread cap off by default)

From the GPU session's A/B of eb3ce34 on patrick (2026-10-27), with the same farm benchmark of
NEAR2's annulus 5 as before.

- **`PartitionedReducer.cap_threads` is False.**  Holding the jobs running together to the
  budget took a six-night reduction from 0.205 s to 0.339 s at 96 / 2 / batch 4, 1.65x slower
  and slower than the old 192 / 4 layout (0.267 s).  At 128 and 192 workers it was as bad
  (0.347 and 0.355 s), so the loss is the policy, not the budget.  With 48 workers and a budget
  of 96, `ProcessPool._fit` kept a thread for each idle worker, so the few jobs sent first took
  8 threads and nearly every later one, the heavy nights included, ran on 1.  Each trial then
  waited on one-thread stragglers, and the pool sat 25 % busy at a load average of 39.
  Uncapped, the plan's jobs hold a load average of 133 on the budget of 96, which patrick's 192
  logical CPUs absorb, and that is the fastest layout measured there.  `cap_threads = True`
  turns the cut on again, for measuring a bound.  A pinned `--workers N` can again be exceeded
  for a while by the jobs a long reduction is given.
- `--workers auto` = physical cores and `--threads-per-job 2` stay: uncapped, 96 / 2 ran at
  0.205 s, the best of the thirteen layouts measured over two days.

## Unreleased — 2026-10-27 (the worker farm: a thread per physical core, 2 per job, the budget held)

From the GPU session's farm benchmark on patrick of 2026-10-26.  It replayed 200 recorded
evaluations of run_20261024_153342's annulus 5 through `PartitionedReducer.reduce_config` as
the pipelined search sends them, 6 min per layout on an idle machine (96 cores, 192 hardware
threads).  A six-night reduction took 0.267 s at the production layout (`--workers 192
--threads-per-job 4`, 48 processes of 4 threads), 0.213 s at 96 / 2 (48 processes of 2,
1.25x), 0.221 s at 128 / 2, 0.230 s at 96 / 1 and 0.245 s at 192 / 2.  The second hardware
thread of a core added nothing, and 24 x 8 lost (0.79x).

- **`--workers auto` is one thread per physical core** (`parallel.physical_cores`: each
  allowed CPU's siblings in sysfs on Linux, `sysctl hw.physicalcpu` on macOS, else the logical
  count).  `--workers all` (or `logical`, `max`) is every logical CPU, what `auto` was, and
  `-k` is `auto` less k.  On a machine without SMT nothing changes.
- **`--threads-per-job` is 2 by default** (4 before), on the command line and in
  `PartitionedReducer`.  With the new `auto` that is the layout patrick ran fastest, 48 x 2,
  now held to its budget of 96 (below).
- **The jobs running together never use more threads than the budget.**  The by-cost plan
  gives a long job up to 4x the base and a short one 1, and the long jobs run longest, so the
  jobs in flight held more than the budget: a load average of 234 on 192 CPUs at a base of 4,
  134 on a budget of 96 at a base of 2.  `ProcessPool` now cuts a job's threads, when it sends
  it, to what the running jobs leave, keeping one for each idle worker
  (`PartitionedReducer.cap_threads`, True, a switch for measuring the two).  A pinned
  `--workers 8` now uses at most 8 threads.  The images do not depend on the thread count
  (`tests/test_job_threads.py`), so none of this changes a result.

## Unreleased — 2026-10-25 (the main thread: no per-night S/N in the search, no wait in validation)

From the NEAR2 session's note of 2026-10-25 on run_20261024_153342 (seven annuli of 10,000
evaluations, 21.3 h on patrick, 5 draws, batch 4).  The main thread set the search's pace there,
0.6-0.75 s per evaluation in five of six annuli, with the farm 55-70 % busy.  It set
validation's pace too.

- **The search measures the combined image only.**  Each draw of each trial scored the
  combined images, injected and clean (the score), and then every selected night's own image
  for `EvalRecord.partition_snr`.  That was 25-30 S/N measurements per 5-draw trial beside the
  10 that make the score, and the record kept only the last draw's.  Nothing in the search read
  them.  Kevin decided that only the combined S/N matters.  New records carry
  `partition_snr = {}`, as failed ones did, so `results.jsonl` keeps its fields and old runs
  read as before.  `Runner._score_stack` stays for scripts, and `klip-tpe plots`' per-partition
  figure and the classic panel's per-partition curve say the values were not computed.
- **Validation does not wait for the display.**  A validation trial that found the render
  thread busy waited out the search's 0.25 s grace on the main thread before going without a
  panel.  A validation panel takes several times longer to draw than a trial takes to score, so
  nearly every trial waited, about 5 of each annulus' 12-14 min in the NEAR2 run.
  `LiveDisplay.VALIDATION_GRACE` (0) skips such a panel at once, and the annulus' data is built
  once per validation instead of per trial (77 ms at 10,000 evaluations).  The suite holds
  both graces open (`tests/conftest.py`), and `tests/test_display_lag.py` runs validation with
  the production values.
- **Measured** on a NEAR2-shaped synthetic run in the sandbox (six nights of 150 px frames at a
  tenth of NEAR2's frame counts, NEAR's loader, space, guard and objective, 5 draws, batch 4,
  100 trials, validation 3 x 8, 2 cores).  The main thread's CPU per search trial went from
  825 to 222 ms, a trial was scored 0.34 s after its last reduction was back instead of
  1.24 s, and validation's display work per trial went from 0.27 s to 0.6 ms.  The records
  are the same apart from their times and `partition_snr`, and so are the validation table,
  the stitches and `final_results.json` (its paths aside).  On 2 cores the workers set the pace, so the run took
  564 s against 592 s.  On patrick the farm has room, and the note expects the search to run
  at the farm's pace, 1.3-1.6x faster in such annuli.

## Unreleased — 2026-10-24 (holding a searched parameter in the c-tuned ALES script)

- **`scripts/run_mwc758_ales_clike.py --pin NAME=VALUE`** (may repeat) holds a searched
  parameter at a value for every evaluation, through `make_space(pin=)`: `--pin noise_max=3`
  takes the noise cut out of the search, since no frame of Nov 14's g15-g19 has more than 2.8
  times the mean noise.  A name the run does not search, or a value outside its range, is
  refused; the run directory is tagged `_NAMEVALUE` (`_noisemax3`), a run is not resumed with
  other parameters held, and `clike_summary.json` lists what was held and what was searched.
  The 2e-5 run's winner took its gain from the noise cut (at 1.12 times the mean it drops a
  third of the frames, from the ends of the sequence, and the arms keep 0.41 of their flux).  On
  these data the three cuts overlap: `corr_thresh` at 0.993-0.996 drops 95-98 % of the frames
  that noise cut drops (the correlation follows the noise, r = -0.8 to -0.95), and
  `coronoise_max` cuts only between about 0.8 and 1.3 times its mean.
- **`near.make_space(..., corr_range=(lo, hi))`** (and through it `generic.make_space` and
  `ales.make_space`), with **`run_mwc758_ales_clike.py --corr-range LO HI`**: `corr_thresh`
  searched over lo-hi instead of 0-1, its default clipped into the range.  Frame correlations sit
  just below 1 (Nov 14, g15-g19: 0.944-0.999, median 0.997), so a threshold under about 0.945
  cuts nothing and the frame-selection guard records it at the floor, the no-cut corner; over 0-1,
  463 of the first 480 evaluations of the run holding the noise cuts and `anglemax` sat there, and
  only random draws (about 6 % of them) tried a cut.  The floor is then the least cut a
  configuration makes: the script refuses one that would drop more than 1 % of a group's frames
  and lists the outlier frames it drops otherwise (with all 20 groups, 0.94 drops 27 of them in
  every evaluation, none in g15-g19 and up to 6 in g05, whose lowest correlation is -0.24).  The
  run directory is tagged `_corrLO-HI`, and a run is not resumed with any parameter's range
  changed.  Searched over 0.94-1 on g15-g19, the cut went to 0.993-0.995 in all of the top 50.
- **`run_mwc758_ales_clike.py --p-include P`**: the chance that a random (warm-up or explore)
  draw switches a group on, 0.75 by default (about 15 of 20 groups, so a random draw almost never
  tries a set of five); 0.5 explores the small sets too.  The TPE models the flags itself.  Tagged
  `_pincP`; a run is not resumed with another value.

## Unreleased — 2026-10-24 (frames left out of a NEAR night at load)

From the NEAR2 session's note of 2026-10-23, revised at night (its section 5, n4's frame 551).

- **`--drop-frames NIGHT:INDEX[,INDEX...]`** (near, on `near`, `resume`, `extend`,
  `fit-chain`, `rereduce`, `replay` and `compare`), **`near.load_night(drop_frames=[551])`**
  and **`near.make_reducer(drop_frames={"n4": [551]})`**: frames left out of a night at load,
  by their index in the night's cube counted from 0, before the frame tags, the frame cut, the
  binning, the injections and KLIP-FM see them.  `texp` scales with the frames kept, and the
  files are not changed.  n4's last frame, 551, has its parallactic angle recorded as 12.07 deg
  where its neighbors are at 24.1 deg (its header's angle at the end of the exposure is 0), and
  a frame-tag correlation of 0.16 against a median of 0.995.  The frame cut keeps it wherever a
  configuration sets the correlation threshold below 0.16, as run_20261015_171115's n4 blocks
  in annuli 1, 3 and 5 do, and wherever the cut would leave fewer than bin x k frames.  In
  those three blocks, on n4 alone, dropping it changes the clean residual by 3, 31 and 23 % of
  the annulus' RMS.  In annulus 3 it raises the S/N of six planets injected one at a time at
  every position, by 2 to 15 %, with frame 25 held out of both reductions (the coronoise cut
  compares each frame with the mean, which frame 551 pulls down).  Where the cut removes the
  frame already, a rereduce of a test run on nights 4 and 6 with `--drop-frames n4:551` gives
  the same products, to the bit.  An index past the cube, a night not loaded and a list that
  leaves no frame are refused.  generic, nomic and ales refuse the option.
- **The run's record.**  The list goes into the reducer's `data_edits` as `dropped_frames`,
  and so into `RunConfig.data_edits`, the checkpoint and `describe()`.  `resume`, `extend` and
  `fit-chain` take it from the checkpoint when it is not typed and refuse a typed list that
  differs, and the `Runner` refuses a resume whose reducer drops other frames.  `rereduce`
  takes a typed list in place of the run's (`none` for none) and writes `NDROPFR`, the number
  of frames dropped, into its FITS headers.

## Unreleased — 2026-10-24 (angsep off the auto-fast corner)

Every c-tuned MWC 758 winner so far has `angsep` 0 and `anglemax` 127 deg, the night's PA span:
the corner where `klip_annular` takes the auto-fast shortcut, one basis per zone from all the
frames with each target frame inside its own (the IDL's rule, `reduce_near_2.pro` L1839-1845),
where any positive `angsep` leaves the target out.  The corner is not of measure zero:
`Param.sanitize` clips a proposal past the bound onto it, and the reference-count guard
projects onto 0 as well, so in the 4e-5 run 74 % of the TPE's proposals and 93 % of the local
search's had `angsep` exactly 0.  It costs the disk.  The 4e-5 winner keeps 0.18 of the paper's
arm flux; the same configuration at `angsep` 0.01 keeps 0.55 (at 1e-6 the same, and with
`anglemax` 120, where the shortcut stands down, 0.53), and c comes out at S/N 2.9 against 2.4.

- **`near.make_space(..., angsep_range=(lo, hi))`** (and through it `generic.make_space` and
  `ales.make_space`): `angsep` searched over lo-hi lambda/D instead of 0-3, its default clipped
  into the range.  A floor above 0 keeps every evaluation on the per-target path.
- **`scripts/run_mwc758_ales_clike.py --angsep-min 0.01`** (the paper's value),
  **`--n-remeasure N`**, the injection draws averaged per evaluation (3, as before, by default),
  and **`--k-max K`**, the most KL modes searched (`make_space(k_klip_max=)`; 100 here by
  default).  Off the corner the objective still trades the disk for point-source S/N along k:
  at the paper's step with the 4e-5 winner's frame cuts the arm flux goes from 1.01 at 15 modes
  to 0.66 at 18 and 0.38 at 25, while with the winner's 13-px box the injections' S/N gains
  22 % from 15 to 18 modes (`_sync/check_objective_floor.py`).  The
  run directory is tagged `_asA`, `_nrmN` and `_kmaxK`, a run is not resumed with another
  floor, count or cap, and `clike_summary.json` records all three.

## Unreleased — 2026-10-23 (injections at a chosen separation)

- **`RunConfig.inject_rho`** (arcsec): every injection of every stage (search, k-scan re-score,
  calibration, validation, param_verify) at that one separation, in place of the band the
  annulus gives.  Two sources are still 180 deg apart, and the sampler's floor still applies.
  A radius outside an annulus the run scores is refused.  None, the default, keeps the band;
  checkpoints written before the field resume with None.
- **`scripts/run_mwc758_ales_clike.py --inject-rho 0.6`**: the injections at c's own
  separation (0.603") instead of the 0.4-0.8" annulus' area-weighted mid radius, 0.632".  The
  annulus, its zone and its scoring are unchanged.  The run directory is tagged `_rinjR`, and a
  run is not resumed with its injections elsewhere.  The disk mask covers 8% of the noise band
  at 0.6", against 2% at 0.632".

## Unreleased — 2026-10-23 (a disk of any shape out of the noise and the injections)

The MWC 758 winners leave the disk's spiral arms all but gone, so the c-tuned run gets a way to
block the disk.  `pa_wedge_mask` and `forbidden_pa` covered a disk seen near edge-on; arms and
rings follow no wedge.

- **`metrics.disk_mask_from_image(img, fwhm_px, nsig=2, r_range=, min_beams=2, grow_fwhm=1,
  smooth_fwhm=1, protect=[(rho, pa)], pxscale=)`**: True on the bright extended structure of an
  image of the disk.  The image is smoothed by a FWHM and cut at `nsig` robust sigma; pieces
  under `min_beams` beams are dropped and the rest grown by `grow_fwhm` FWHM, the matched
  filter's reach; protected positions (a companion) stay clear.
- **`disk_mask_from_image(..., nsig_neg=, neg_reach_fwhm=2)`** adds the disk's ADI negatives:
  the troughs `nsig_neg` robust sigma deep, in pieces of at least `min_beams` beams, that come
  within `neg_reach_fwhm` FWHM of the bright structure; a trough nowhere near the disk stays.
  `make_disk_mask.py --neg-nsig S [--neg-reach-fwhm 2]`.  On MWC 758 at 2 sigma the mask grows
  from 391 to 592 px, and from 7.5 to 9.2% of the noise band at 0.6".
- **`PositionSampler(forbidden_mask=, mask_pxscale=, mask_clear_fwhm=0)`**: no injection on the
  mask, or within `mask_clear_fwhm` FWHM of it.  With a mask the sampler tries up to 400
  anchors, since two opposite sources must both miss it; without one the draws are what they
  were.  `describe()` adds `forbidden_mask_px` only when a mask is set.
- **`default_config(..., disk_mask=, disk_mask_clear_fwhm=0)`** (generic, ales): one mask for
  both halves, OR-ed into the metric's `pixel_mask` and given to the sampler.
- **`scripts/make_disk_mask.py IMAGE --fwhm PX --out MASK.fits`**: the mask from any FITS image,
  its parameters and the image's SHA-1 in the header, and a preview.
- **`scripts/run_mwc758_ales_clike.py --disk-mask MASK.fits`**: the run scored with the disk
  masked.  A copy goes into the run directory, c's S/N at the end is measured with it, the run
  directory is tagged `_disk`, and a run is not resumed with another mask or without one.
  **`compare_mwc758_fig1b_clike.py`** measures a masked run with its own mask (`--disk-mask
  FITS|none` overrides), drops the ring positions on the mask from the empty ones, and draws
  the mask on every panel.
- On MWC 758 the arms lie inside 0.6": a mask of them (arms above 2 sigma in the paper's ADI
  image, grown a FWHM) covers about 2% of the noise band at 0.632", where the runs inject.
- `docs/ALES.md` section 9; `tests/test_disk_mask.py`.

## Unreleased — 2026-10-21 (the c-tuned run's groups: how many may drop, or held)

- **`scripts/run_mwc758_ales_clike.py --max-excluded N`**: how many groups the search may switch
  off, half of them by default (10 of November 14's 20) as before.  The paper's ADI band,
  3.4-4.15 µm (g09-g19), is within that bound and its Fig. 1b, 3.8-4.15 µm (g15-g19), is not;
  `--max-excluded 15` reaches it.  A bound other than the default tags the run directory
  `_maxexN`, and a run is not resumed with another bound.
- **`--fixed-groups LO-HI`** of the same script holds the combination at those groups for every
  evaluation (`15-19`, the 3.8-4.15 µm of Fig. 1b): only they are loaded, the space has no group
  flags and the guard no group bound.  The matched filter, with the FWHM and lambda/D of the
  metric, the sampler and the guards, is then the band's middle group's (g17, 3.97 µm, for
  15-19), since g10 lies outside the band; **`--kernel-group gNN`** picks another.  Run directory
  tags `_gLO-HI` and `_mfgNN`; a run is not resumed with other groups or another matched filter.
- **`--max-contrast C`** of the same script (in since 60573ad, not logged then): a cap on the
  injected contrast through the calibration and every re-calibration
  (`CalibrationConfig.ceiling`); with c's spectrum it is the contrast at 3.8 µm.  The cap tags
  the run directory `_cmaxC`, and a run is not resumed with another cap.
- **`scripts/compare_mwc758_fig1b_clike.py --kernel-group gNN`**: every panel's c S/N and ring
  with that group's PSF as the matched filter, by default the run's own; the files are then
  `fig1b_clike_mfgNN.*`.  A run with its groups held gets one winner panel.

## Unreleased — 2026-10-24 (the verify on the stitched image, TABLE 3, tau's cap named)

From the NEAR2 session's notes of 2026-10-20 (the verify's combined image) and 2026-10-23
(revised that evening and at night, on limits for faint planets and at small separations).

- **The final verify measures the stitch itself.**  Path A, the combined S/N and FAP of the
  candidates and the injections and the limit tables, ran on the equal-weight mean of the
  per-night stitches (`klip_stitched_nights*.fits.gz`), as the IDL does.  That is not the
  stitch.  At an edge between two annuli each tile reaches into the other annulus, a night
  kept by only one of the two holds that annulus' value there at full weight, and the stitch
  weighs the annuli by their sensitivity, not by night.  In NEAR2's run_20261015_171115, n4,
  dropped by annulus 2 and kept by annuli 1 and 3, filled 43 % of annulus 2 with those annuli's
  reductions.  The final verify now measures `klip_stitched.fits` and `klip_stitched_inj.fits`
  (`verify_candidates(..., combined=, combined_inj=)`), and each annulus' verify and the
  verify books measure the annulus' combined image.  Path B (STIM, bootstrap, subsets) stays
  on the per-night images.  The candidate list measures its combined S/N, FAP and PSF-likeness on
  the stitch too (`find_candidates(image, ...)`), and its header says so.  On one annulus, or
  where neighboring annuli keep the same nights, nothing changes.
- **TABLE 3 in the verify report.**  With the clean image beside the injected one, each
  injection's S/N is solved on clean + a (injected - clean), the image's noise as it is and
  only the source's response scaled (`verify.solved_contrasts`).  Per bin TABLE 3 gives the
  mean of the contrasts at which each source reaches tau + tau_(1-TAP), with the exact tau
  (TABLE 1 solved instead of scaled), the faintest contrast at which 90 % of the bin's
  sources are detected, and how many are detected at TABLE 1's c@TAP90, both with every
  source evaluated at that contrast.  Each source's first detected contrast and solved
  c@TAP90 follow.  TABLE 1 stays the headline, as in the IDL, and the injection lines keep
  their format.
- **TABLE 1 says where tau's cap binds.**  `t_thresh` caps tau at 50, as the IDL's bisection
  does, while `t_fap`, which decides detection, is exact.  With six noise samples or fewer
  the exact tau at the operating FAP is 57 to 1.1e6, so a source at TABLE 1's c@TAP there
  does not reach the FAP.  A planet's own residual in its ring also caps its S/N there (6 to
  14 for NEAR2 inside about 0.56"), so no contrast reaches it.  TABLE 1 keeps the IDL's
  numbers and names those bins below the table, and TABLE 3 shows `inf` there.
  `contrast_limit` and `t_thresh` are unchanged.

## Unreleased — 2026-10-23 (the params table's summary row, the candidate list's header)

From the NEAR2 session's note of 2026-10-23.

- **`klip_stitched_params.txt`'s summary row** is the median over the partitions the winner
  keeps, as its header said, rather than over all of them (`winner_config.params`).  Its values
  and those of the per-partition block carry 6 significant digits, so they can be rounded again
  without the error of a second rounding.
- **The candidate list's header** gives the look-elsewhere FAP as it is computed, 1 - (1 -
  p)^N_resel, where it said "x N_resel".  The IDL `near2_candidates` header has the same
  wording (line 379) over the same formula (line 294).

## Unreleased — 2026-10-20 (tutorial 7 on November 14)

- **Tutorial 7** searches 2019 November 14 alone, the longer of the paper's two nights: 20
  wavelength groups as 20 partitions, `n2_g00` to `n2_g19`, the labels of the two-night data
  set.  It downloads that night only, 491 MB in 21 files, with `datasets.fetch(...,
  roles=...)`, and the guard lets the search drop up to 10 groups.  January 5, and the
  partition weights by exposure time, are a variation now.  Its run directory is
  `runs/mwc758_ales_nov14`, so an earlier two-night run is not resumed into it.
  `docs/TUTORIALS.md` and the README follow.

## Unreleased — 2026-10-20 (the ALES paper's processing geometry, held)

The c-tuned two-night run searched the KLIP zone's reach beyond the annulus and the number of
sectors, and its winner processed 11.5-27 spaxels in one sector, where the paper processes one
5-27 spaxel annulus in six.

- **`make_space(..., pin={name: value})`** (near, generic and ales): reduction parameters held
  at a value for every evaluation, out of the search (`SearchSpace.fixed`).
- **`zone_center`** and **`zone_angles`** (KLIPReducer parameters; `set_zone_center(red, (x, y),
  angles)` sets them on every reducer): the point the zones are drawn about, by default
  `(nx / 2, ny / 2)`, and how sector angles are counted, `'ccw'` from +x by default or
  `'getzone2015'`, atan2 + 180 as the 2015 IDL `getzone` counts them.  `KLIPParams.zone_angles`,
  `klip.zone_indices(..., angles=)`.  With `(30, 30)` and `'getzone2015'` the zones of the
  MWC 758 ALES reduction are its pixels, sector by sector.  Unset, every reduction is as it was.
- **`scripts/run_mwc758_ales_clike.py --geometry paper`**, now the default: the zone held at the
  paper's 5-27 spaxels about (30, 30) in six sectors, the injections and the score still in the
  0.4-0.8" annulus; `--free-sectors` searches the sectors; `--geometry searched` is the run of
  2026-10-18.  A run is not resumed with another zone centre.
- **`scripts/compare_mwc758_fig1b_clike.py`**: a finished run's winner next to Fig. 1b's source.

## Unreleased — 2026-10-20 (the verify measures each injection without the others)

The NEAR2 session's note of 2026-10-20 found that the final verify counted the other injected
planets as noise.

- **`verify_injections`** (the calibration block of the per-annulus and final verify, the
  verify books and `rereduce`) leaves out of each injected source's noise ring, in the
  combined image and the four subsets, the other sources of the block and the known ones,
  within the metric's keep-out of their positions (`excl_fwhm`, 1.5 FWHM by default), as the
  metric does in the search.  The STIM FAP's annulus drops them within the same keep-out.
  Two sources 180 deg apart at one radius put a ring sample on the other source when `nap`
  is even, and two beside it when `nap` is odd, so each S/N came out low.  Now each source
  gets the S/N it gets injected alone, to the noise (`tests/test_verify_stack.py`).  The
  runner and the verify books pass the metric's `excl_fwhm` to the verify, which used its
  own default.
- **The limits of earlier runs' final images change.**  Wherever two injections share a
  separation, their S/N rises and the TABLE 1 and TABLE 2 contrasts of `verify_report.txt`
  and `stitched_verify_report.txt` fall.  On run_20261013_194614 the NEAR2 session found the
  pairs' S/N doubled (7.3 and 9.4 to 14.6 and 20.2 at 0.77") and c@TAP90 fell by 1.4 to 3.2
  times.  An annulus with one source does not change, and neither do the search, its scores
  or `verify_curve.txt`, whose S/N is the metric's.
- **To verify a finished run again,** run `klip-tpe rereduce` on its own frames.  The products
  are the run's, to the bit, and `<run>_rereduce/stitched_verify_report.txt` holds the new
  calibration block.  A report says above that block how its rings were measured, so an
  earlier one can be told apart.
- The candidates' STIM FAP drops the known sources from its annulus, as their S/N rings
  always did.  The verify books (`verify_limits.pdf`, `verify_subsets_inj.pdf`) pass the
  run's known sources and angle convention, as the runner's verify does.
- The IDL `near2_verify` calls `near2v_snrfap` without `exclude` (verify 588-591 and
  655-656) and keeps every pixel of the STIM annulus (660).  So its calibration block, and
  `near2v_collect` behind its `verify_curve.txt` (430), leave the other injections in the
  rings, and since 2026-09-05 `near2m_randpos` puts an annulus' two sources at one radius,
  180 deg apart.  The module docstring lists this with the other deliberate deviations.

## Unreleased — 2026-10-18 (coloured injections; the ALES paper's ADI step in the space)

Tutorial 7's winner suits star-coloured injections and not MWC 758c, a much redder source
(S/N 1.9 against 3.6-3.7 in the paper's November 14 images), and two steps of the paper's
reduction were outside the space.

- **`PartitionedReducer.set_injection_spectrum`** (`ales.make_reducer(spectrum=,
  spectrum_norm=, spectrum_label=)`): the injected sources get a spectrum across the
  partitions, a function of wavelength, a table or one factor per partition, normalised at
  the representative partition, another one or a wavelength.  Every injection of the run gets
  it (search, calibration, validation, KLIP-FM, the SDI pool's borrowed frames); a negative
  source keeps its contrast.  None, the default, is the flat spectrum, to the bit.  Recorded
  under `injection_spectrum` in the reducer's description.
- **`zone_in`, `zone_out`** (KLIPReducer parameters, px, default 0): the KLIP zone reaches
  beyond the annulus, as the paper's one 5-27 spaxel zone does.  `angsep`'s arc and the
  bin's PA span stay the annulus' (`KLIPParams.arc_radii`, the SDI pool's `mid_px`).
  **`post_hp`** (default 1): 0 derotates the KLIP residuals without the second high-pass, as
  the paper's ADI images are made.  `make_space(zone_range=(lo, hi), search_post_hp=True)`
  (near, generic and ales) searches them, seeded from `defaults`; without them the space and
  every reduction are as they were.  The live display labels them `zin`, `zout` and `hp2`.
- **`scripts/run_mwc758_ales_clike.py`**: tutorial 7's search with c's spectrum (a power law
  fitted to the c contrasts of the paper's injection tests), these dimensions, the paper's
  configuration as the seed and square-root-exposure weights; `--nights nov14`, `--sdi`,
  `--quick`.  `docs/ALES.md` section 8; `tests/test_ales_clike.py`.

## Unreleased — 2026-10-17 (tutorial 7 on the two ALES nights of Wagner et al. 2023)

- **`datasets.fetch("lbti_ales_mwc758")`** is now 2019 Jan 5 and Nov 14, the two ALES nights
  of Wagner et al. (2023): 583 frames of 1.48 s (71 deg of rotation) and 1594 of 2.46 s
  (127 deg), 670 MB in 42 files, on the same 20-group grid.  2019 Nov 13, which the paper does
  not use, is its own data set, **`lbti_ales_mwc758_20191113`** (21 files); merged with the
  two, `load_release` reads three nights, `n1` to `n3`.  The data sets' `texp_frame` in
  `datasets.INSTRUMENT` is per night (each meta header's `EXPTIME`, which `load_release`
  reads).  The January 5 files go into the `tutorial-data` release.
- **Tutorial 7** searches the paper's two nights, `n1` = Jan 5 and `n2` = Nov 14.
  `docs/ALES.md` section 7, `tests/test_ales_release.py` and `tests/test_dataset_cache.py`
  follow.
- **Live display:** `show="inline"` outside a notebook falls back to a window at the full panel
  size (shrunk to fit the screen).  It used to keep the scale meant for a notebook cell
  (tutorial 7 asks for 0.55), which made that fixed-size window too small to read when the
  tutorial ran as a script.

## Unreleased — 2026-10-15e (a finished run's winners on other frames, sources added at load, the verify's injections given)

From the NEAR2 session's reply of 2026-10-15 15:30 MST: the checks on the line need
run_20261013_194614's winners reduced on frames with the line subtracted, and planets put on
the line.

- **`klip-tpe rereduce` / `Runner.rereduce`**: each annulus' winning configuration reduced
  again on the frames the command line asks for (the run's own for every option it leaves
  out), stitched with the run's weights and seam patching, with the S/N map, the injected and
  per-night stitches and the final verify, in `<run>_rereduce/` beside the run, which it only
  reads.  On the run's own frames the products are the run's, to the bit.  `rereduce.json`
  records the frames, the weights and the injections, and an earlier re-reduction is not
  written over without `--overwrite`.  `Runner.resume(..., same_frames=False)` builds the
  runner for it, and a plain resume on other frames is refused as before.
- **`--verify-sources FILE`** (rereduce): the final verify's calibration injections at given
  rho, PA and contrast, all of them in every annulus' injected reduction, in place of the
  winners' validation draws.
- **`--inject-sources FILE`** and **`KLIPReducer.inject_sources` / `PartitionedReducer.inject_sources`**
  (`near.make_reducer(inject_sources=)`): point sources added to the frames once, at load,
  after any subtraction, by the path `--subtract-sources` takes with the sign the other way.
  Recorded in `RunConfig.data_edits` as `injected_sources`, kept on resume and extend, checked
  by the `Runner`, and measured as the subtraction is (`injected_kept`).  An all-negative list
  is refused, pointing to `--subtract-sources`.
- **The all-negative refusal of `--subtract-sources`** now says when the minus applies: to a
  list of the negatives to inject.  A line in its own sign goes in as it is, and columns
  after the third are ignored.
- `_final_stitch(weights=, extra_header=)` and `_final_verify(header=)` for the re-reduction.
- `docs/RUNNING.md` (a section on `rereduce`, `--inject-sources`), `docs/CLI.md` (now with
  `rereduce`), `tests/README.md`.  New tests in `test_rereduce.py`, more in
  `test_subtract_sources.py` and `test_near_data_edits.py`.

## Unreleased — 2026-10-15d (edited frames, another cube or point sources taken out at load, a line through the star, the chain fit)

From the NEAR2 session's note of 2026-10-15 on the alpha Cen A-B line (PA 13/193 deg) in
run_20261013_194614's final image.

- **`KLIPReducer.subtract_sources` / `PartitionedReducer.subtract_sources`** take point sources
  out of `data.cube` once, at load, through `inject_frames` with the contrasts negated, so the
  placement, true north, center, flux unit and throughput are a draw's.  Every reduction sees
  the edited frames (the clean pass, the draws, `_clean_bins`, validation, param-verify) and the
  KLIP-FM model cube does not.  Contrasts of 0 are skipped, so a list of zeros changes nothing
  to the bit.  The edited frames are a copy, and a partitioned reducer refuses once its worker
  processes run.  The edit is in the reducer's `data_edits` and `describe()`.  The fraction of
  the sources' flux that left the frames is measured on 32 frames against the sources in zeros
  (`subtracted_kept`, in the log), and a loss to float32 rounding above 0.1 % warns.  This
  replaces the per-source headroom check there, which warned for the faintest sources of a
  chain whose contrasts pass through 0, where they carry almost none of the chain's flux.  On
  NEAR nights 4 and 6 a 216-source line left the frames to 1.3e-4 or better.
  `injection.read_sources` reads `rho pa contrast` files.
- **`--cube-name NAME`** (near: the cube in each night's directory) and **`--subtract-sources
  FILE`** (near, generic, nomic, ales) on `near`, `generic`, `resume`, `extend`, `replay` and
  `fit-chain`; `near.make_reducer(cube_name=, subtract_sources=)`.
- **`RunConfig.data_edits`**: a new run records the reducer's `data_edits` (cube name,
  subtracted sources, the file), so the checkpoint holds them.  `resume` and `extend` take them
  from the checkpoint when the options are not typed and refuse typed values that differ, and
  the `Runner` refuses a resume whose reducer reduces other frames.
- **`--forbidden-pa` on `near`** (`near.default_config(forbidden_pa=, pixel_mask=)`), and
  **`--mask-line PA HALFWIDTH`** (near, generic, ales): the strip about a line through the star
  left out of the noise apertures, `metrics.line_mask`.
- **`klip-tpe fit-chain`** (`klip_tpe.chainfit`): a chain's node values fitted to a finished
  run's final image.  Each node's basis goes through every annulus' winner as the KLIP-FM model,
  the FM images are stitched with the final stitch's weights, and the fit is noise-weighted in a
  strip about the line, with masks, the run's known sources and chosen candidate tiers left out,
  inside the run's annuli or `--rho-range RMIN RMAX`.  A node with no signal in that region is
  refused rather than fitted to 0 +- 0.  It writes the values with errors, the fitted chain for
  `--subtract-sources`, and the model, residual, basis and region images, beside the run
  (`<run>_chainfit/`), which it only reads.  On synthetic data with a two-node line it recovers
  0.991 +- 0.023 and 0.605 +- 0.023 for 1.0 and 0.6, and the 8 values of a four-node line on
  both half-lines come back within 0.6 sigma.  `--per-night` fits one amplitude per night to the
  fitted chain (`fit_per_night`).
- **A line by its nodes** (`read_line_nodes`, `line_chain`, `line_basis`,
  `psf_line_integral`): the PA, the step, `rho_max` and the ridge's peak contrast at each node on
  both half-lines, piecewise linear and held at the last node.  The chain puts a source every
  `step` px at `a(s) step / L`, with `L` the injection PSF's line integral along the radius
  (7.6 px for NEAR's n4 library PSF, and 7.1 and 7.2 px for the B templates of nights 4 and 6
  beyond 1.05").
  `--subtract-line FILE` subtracts it at load, `fit-chain --line-nodes FILE` fits the node values
  and writes `line_fitted.txt`.
- **`--subtract-sources` refuses a file whose contrasts are all negative**: it takes the
  sources' own contrasts, and a chain written to be injected (`c = -a step / L`) would double
  the line.
- **The float32 headroom check reads the 99.9th percentile of the bright pixels** in place of
  the brightest one (`injection.cube_peak`).  On NEAR night 6 one pixel at 1.9e3 counts, 29 px
  out, made it warn that 1e-6 sources at 0.5" would be lost, where they land on pixels of order
  10 counts.  The new level there is 67 counts.
  It judges a negative contrast by its size, as before, and only ever warns.
- Tests: `test_subtract_sources.py`, `test_near_data_edits.py` (one slow, the command line from
  `near` to `resume`), `test_chainfit.py` (one slow, `klip-tpe fit-chain` on generic cubes),
  `test_line_model.py`.

## Unreleased — 2026-10-15c (ALES over several nights: a data set in the release layout, the MWC 758 data of tutorial 7)

- **`ales.load_release`** reads an ALES data set in the release layout as one partition per
  night and wavelength group, `<night>_<group>` (`n1_g07`).  Per night the layout has a meta
  file (a template per group, then `ANGLES`, `FRAMES`, `GROUPS` and `WAVES`) and one
  `(frame, y, x)` cube per group, and every night shares one group grid, so a group is one
  band on all of them.  Nights whose grids differ are refused.  `nights=` picks nights by date
  or label (a night loaded alone keeps its label), `only=` picks groups on every night, and
  `labels=` renames the nights.  The plate scale and the angle convention come from the meta
  header.  `ales.release_nights` lists a data set's nights.
- **`datasets.fetch("lbti_ales_mwc758")`**: LBTI/ALES of MWC 758 on 2019 Nov 13 and 14, from
  the `tutorial-data` release.  It holds 959 and 1594 frames of 2.46 s, 109 and 127 deg of
  rotation, as 20 groups over 2.90-4.15 um, 786 MB in 42 files.  The frames come from
  K. Wagner's IDL ALES reduction, and they are the frames with the star at the center.
  `fetch(..., roles=[...])` downloads part of a set.
- **`make_reducer(..., sdi=True)` refuses partitions from more than one night**: the SDI
  pool would lend one night's frames to the other's groups.
- **Command line:** `--ales-dataset NAME` in place of `--root`, and `--ales-nights NIGHT ...`.
  `klip-tpe resume` restores both.
- **Tutorial 7** (`tutorials/07_lbti_ales_mwc758.py` and its notebook, without outputs until it
  has run on the data): the two nights as 40 partitions, MWC 758c (0.603", PA 228.5 deg in the
  Nov 14 data, Wagner et al. 2023) as a known source, a search of 0.4-0.8" with c in its
  middle at the production budget of `docs/BUDGET.md` (3000 evaluations, 200 of them warm-up),
  the group flags bounded at 20 and bins from 5, and the winner's partitions, images and
  contrast curve.  README and `docs/TUTORIALS.md` list it.
- `docs/ALES.md` section 7.  `tests/test_ales_release.py`: the loader on two synthetic nights,
  picking nights and groups, mismatched grids, SDI across nights, the space (one block and a
  flag per partition), the data set entry and the command line, and a tiny search (slow).
  `tests/test_dataset_cache.py` uses a three-file set by name, since the ALES set now sorts
  first, and checks `roles`.
- **The quick suite passes on macOS.**  The Wayland tests of `tests/test_winsize.py` set a
  Linux platform for the session they simulate, and the pyklip/numpy test simulates a numpy
  with `reshape(copy=)` as well as one without, so neither depends on the machine (a Mac with
  numpy 1.26 failed five tests).
- **`klip-tpe view` shows the calibration panels.**  While an annulus calibrates its
  injection contrast, for minutes before the search draws its first panel, the window
  showed a black frame.  It now shows the newest `steps/calib_annNN_trialNNNN.png` until a
  search panel is newer.

## Unreleased — 2026-10-15b (one Gram matrix per zone for the per-target KLIP behind `--klip-gram zone`, KLIP-FM on the basis' own decomposition)

From the NEAR2 session's note of 2026-10-14 on the per-target KLIP.  At a small bin a night job
is KLIP-bound, and for every target the per-target path formed the covariance `R Rᵀ` of its
references from their pixels and all M of its modes, of which it kept k.

- **`KLIPParams.gram`, the request parameter `klip_gram`, `--klip-gram {target,zone}`.**
  `zone` forms one Gram matrix `G = D Dᵀ` per zone before the targets (the pool's under a
  searched library, with the targets' products with it beside), reads each target's
  covariance off it as `G[refs, refs]`, and projects the target on its first k modes as a
  weighted sum of its references, `T - w R`, with `w` from `G[t, refs]` and the eigenvectors,
  without forming the modes.  The k-scan takes every k from one set of cumulative weights,
  `spat_mean` centres the zone once, and `temp_mean` keeps the per-target path.  The fast path
  forms only the k modes it keeps.  It is the same KLIP to float64 rounding, not to the bit,
  so `target` stays the default.
  - On NEAR2 night 6, one thread, the night's KLIP: bin 5 with annulus 5's zones (37.4-50.7
    px, two zones, k 45, about 200 references per target) 7.61 s against 3.51 s, bin 9
    1.36 s against 0.76 s, bin 20 0.21 s against 0.08 s, zones of 56-69 px at bin 5 8.75 s
    against 3.89 s, and an inner annulus with five zones and about 300 references 19.4 s
    against 15.2 s, where the eigendecomposition dominates.  Up to 18 residual pixels in a
    million differ, by one float32 unit.
  - Over the 52 A/B reductions (NEAR2 nights 6 and 4, a searched library, an ALES cube), 108
    of 113 arrays are the same to the bit, and 26 pixels of 211,670 differ, by at most 1.2e-7
    of the image's noise.  NaN masks, dropped targets and reference counts are the same.
- **A run keeps its mode.**  A command line that changes it writes the new mode and its time
  into `klip_gram.json` in the run directory, and every later resume reads it back, however it
  is typed.  `klip-tpe resume --klip-gram zone` switches a stopped run from there on.
  `docs/RUNNING.md`.
- **KLIP-FM takes the basis' eigendecomposition** (`klip_fm_zone(..., eig=)`) instead of
  decomposing the same references a second time, per target and in the fast path.  The numbers
  are the same to the bit, FM images included, and at bin 5 with annulus 5's zones a reduction
  with KLIP-FM takes 23.7 s where it took 29.9 s (20.7 s with `zone`).
- `klip_tpe.reducer.set_klip_gram(reducer, mode)` sets the mode on every partition.
  `tests/test_klip_gram.py` holds the two modes to each other on ADI, the k-scan, KLIP-FM,
  `spat_mean`, dropped targets, the fallback below four references, the fast path, a searched
  library and ADI + SDI + RDI, on one thread and three.  It holds `target` to the old
  per-target path to the bit, and checks the command line and the run's record.

## Unreleased — 2026-10-14c (the frames before KLIP one bin group at a time: a night read once per reduction, no injected cube held)

From the NEAR2 session's note of 2026-10-14 on the per-frame passes of a draw (its items 1 and
2).  Before KLIP a draw wrote and read whole cubes about seven times (the injected copy of the
night, the compact copy of its kept frames, the high-pass, the binning), a clean reduction about
five times.

- **`KLIPReducer.prepare` goes one bin group at a time** (`_prep_fused`).  A batch of whole
  groups, at most five frames of 150² past its first group, is copied out of the night, given
  its sources, high-passed, destriped when asked and averaged into its binned frames while it is
  in the processor's cache.  The groups are spread over the job's threads.  A job reads its kept
  frames from memory once and writes only the binned cube.  Each step is the whole-cube step's
  own function on the same frames in the same order, so every number is the same to the bit.
  `prep_fused=False` keeps the whole-cube path, the reference the tests hold the fused one to.
- **No injected cube.**  The sources go straight into the batch
  (`klip_tpe.injection.place_source`, the arithmetic of `inject_frames` in the same order), and
  the KLIP-FM model cube is made the same way from zero frames.  A set of sources reduced a
  second time on a night (param-verify's fixed set, a fixed-source search) keeps its stamps from
  then on, about 70 MB a night for three sources on NEAR, where the frame cache held the whole
  injected night.  After a run of draws on one NEAR night a worker's resident peak is 546 MB,
  where it was 884 MB.
- **The float32 headroom check** sampled the cube for its peak on every new set of sources, so
  on every draw.  Its stride touches most of the cube's cache lines, which made it most of
  another read of the night.  The reducer now takes the peak once (`KLIPReducer.cube_peak`,
  `klip_tpe.injection.cube_peak`).
- New helpers: `klip_tpe.klip.group_mean` (the binning's mean, which `bin_by_groups` now calls)
  and `group_bounds`, and in `klip_tpe.injection` `stamp_crop` and `add_crop` (where `add_stamp`
  puts a stamp and what it adds there) and `prepare_sources`.
- On NEAR2 night 6 on one thread, with memory kept warm, a draw's preparation takes 1.15 s where
  the whole-cube path takes 1.25 s at bin 29, and 1.16 s for 1.26 s at bin 20.  That machine's
  260 MiB cache holds most of a night, so the passes cost little there.  Where many workers
  share the memory bus each pass goes to main memory.  Each cube-sized temporary of the
  whole-cube path is also a fresh mapping, which the kernel zeroes on first touch, and the new
  path makes none.
- `tests/test_prep_fused.py` holds the fused frames to the whole-cube ones to the bit: 22
  configurations on 1 and 3 threads, every injection model, NaN frames, empty bins, a float64
  cube, whole reductions, the searched library's ranking, the kept stamps, how often the
  headroom check runs, two threads at once and pickling.  On NEAR2 nights 6 and 4, a synthetic
  searched library and an ALES cube with NaN registration edges, every image of 52 reductions
  (113 arrays with the FM, nosub and cADI images and the frame counts) is the same to the bit
  as before, on 1 and 2 threads.  So are the prepared frames themselves (the binned cube, its
  angles, groups and kept bins, the model cube) of 180 preparations on the two nights, ten
  settings each clean, injected and with KLIP-FM, for a new set of sources, the same set again
  and the set from its kept stamps.

## Unreleased — 2026-10-14b (ADI, SDI and RDI in one KLIP step for IFS data, reference means within observing blocks)

From the ALES reduction's answer of 2026-10-14 (its sections 1 and 2).  An IFS cube loaded as
wavelength groups gets a third kind of reference pool: the other groups' frames, rescaled to the
target group's wavelength, with their count searched, so ADI, SDI and RDI are points of one
space and the optimizer elects the mix.

- **`klip_tpe.rescale`**: `rescale_frames` magnifies frames about the star by `s` with a
  NaN-aware cubic B-spline (`scipy.ndimage.map_coordinates`, the ALES reduction's own choice),
  `displacement_px` is how far a planet at the annulus' mid radius moves between a target and a
  reference rotated by `dPA` and magnified by `s`: `r sqrt(1 + s^2 - 2 s cos dPA)`, the ADI chord
  at `s = 1`, the spectral shift `r |s - 1|` at `dPA = 0`.
- **`ReferenceGroup(scales=...)`** (`reflib.py`): a pool of rescaled rows, one scale per row,
  eligible by the displacement rule at the library's `mid_px` (the arc `angsep` asks for, in
  pixels, within `anglemax` of rotation), no fallback; `is_plain_adi` counts it among the pools
  that must be at zero.
- **`KLIPReducer.prepare`** is the first half of `reduce` (selection, injections, model cube,
  high-pass, binning), and a request with `stage="prepare"` returns it as `SiblingFrames`.
  `set_reference_library(sdi={...})` declares the SDI pool (`n_frames`, `cap`, `lenders`);
  `reduce` with `ReductionRequest.siblings` rescales every sibling's prepared frames to its own
  wavelength (`_sdi_rows`), puts them between the science frames and the reference star's in the
  basis `[bcube | sdi | ref]`, ranks them at zero lag against this evaluation's target frames
  (never cached: a cached ranking would depend on which evaluation came first, a clean prep of
  every sibling would double the rescaling), and gives KLIP-FM the siblings' model cubes rescaled
  the same way, so the forward model's planet sits at `r s`.  `cost_estimate` counts the extra
  rows and the rescaling.
- **`PartitionedReducer`** runs a first round of `prepare` jobs over the lending partitions when
  the configuration's `nkeep_sdi` is above 0 (nothing otherwise: that point is plain ADI at plain
  ADI's cost) and hands the frames to the partition jobs in one shared-memory block
  (`klip_tpe.parallel.SharedArrays`, a descriptor the jobs carry, attached without a resource
  tracker registration of their own) with worker processes, as they are with threads.
  `sdi_lenders` is `"all"` or `"selected"`; `describe()` records it.
- **ALES: `--ales-sdi`**, `--ales-sdi-cap N` (100), `--ales-sdi-lenders {all,selected}`:
  `nkeep_sdi` joins the shared block beside `nkeep_psfref`, both seeded at 0; a reference star
  given is the third pool, searched; `run_setup.json` records the pools, the rule, the rescaling
  and the ranking; `resume` restores the options.  `docs/ALES.md` section 4.
- **Reference means within observing blocks**: `reference_means(blocks=...)` never lets a mean
  straddle a block, the blocks come from the `block` column of `<ref>_frametags.csv` beside the
  products (`frame_blocks`), the whole sequence is one block without it; `run_setup.json` records
  the block sizes.  A reference star's means now match the reduction's own `bin5` column, where
  one straight run had put means across the gaps between its blocks.
- `tests/test_sdi.py` (the rescaling, the displacement rule, the shared arrays from a forked
  child, `nkeep_sdi = 0` to the bit through the partitioned reducer with processes and threads,
  the three pools together and the pure-SDI corner, the FM rows at `r s`, the lenders switch,
  the cost estimate) and `tests/test_ales.py` (the adapter, the command line, a tiny run with the
  three pools and KLIP-FM on worker processes).  Checked on an ALES cube over three annuli:
  `nkeep_sdi = nkeep_psfref = 0` is plain ADI to the bit, the SDI count changes the images from
  1 up.  The run itself is reported with the data.

## Unreleased — 2026-10-14 (a searched reference library for one rotating sequence: the ADI rule as its eligibility, a reference star's count from plain ADI to the whole pool)

From the ALES reduction's note of 2026-10-14.  A searched library (`klip_tpe.reflib`) chose a
target's science references by partition label alone: the roll, night or channel a frame
belongs to.  One continuously rotating sequence has no label to exclude by, and under the
library `reference_mask`'s rule (`angsep`, `anglemax`) was not applied, so switched on as it was
the library would have admitted references with no rotation and left `angsep` and `anglemax`
dead.

- **`ReferenceGroup(rotation=True)`** (`reflib.py`): a science pool the ADI rule selects from, per
  target and per annulus.  `ReferenceLibrary` carries the frames' angles; `eligible` admits the
  rows with `angsep_deg <= |dPA| <= anglemax`, never the target, the label rule on top only when
  there is more than one label, and falls back to every other row below 4 as `klip_annular` does;
  `select` and `mask` take the two angles, and a `census` argument asks for the count before the
  fallback (what the starved-target rule reads).  `is_plain_adi(keep)` says whether a count
  vector is the ADI point: every eligible science frame kept, no reference frame.
- **`klip_annular`** passes `angsep` and `anglemax` into the library path, and at the ADI point
  runs the ADI code itself (`info['library_as_adi']`), its shortcuts and k cap included, so "no
  reference frames" is plain ADI to the bit and not a per-target imitation of it.
- **`KLIPReducer.set_reference_library(rotation=..., searched=...)`**: `rotation` builds the
  science pool that way and hands the binned angles to the library; `searched` names the pools
  whose counts are search dimensions (default: all).  A pool left out is not a dimension at all,
  every one of its eligible frames is in the basis, as without a library.  `describe()` records
  the library (metric, floor, pools and which are searched).  `generic.make_guard` adds
  `ReferenceLibraryGuard` only when every pool is searched, since the guard reads the basis size
  off the searched counts.  `tests/test_reflib_rotation.py`: the rule decides the rows, a
  one-label pool without the rule stays empty (the NIRCam precondition), the full library is
  plain ADI to the bit through `klip_annular` and the reducer at several `angsep` / `anglemax`
  and with KLIP-FM, a truncated pool is not.
- **ALES: `--ales-ref NAME --ales-reflib`** searches the reference star as a library: each
  target frame's basis is the ADI-eligible science frames plus the `nkeep_psfref` reference means
  most correlated with it in the annulus, `nkeep_psfref` one more dimension of the shared block
  from 0 (plain ADI, the seed) to the whole pool.  `--ales-ref-bin N` (5) takes the reference
  frames in consecutive means first, so the count means one thing whatever the science `bin` is;
  the cache keeps them unbinned.  `--ales-reflib-science {all,searched}` keeps the science pool
  whole (default) or searches `nkeep_altroll` as well, with the library guard then last.
  `run_setup.json` records the pool (`reducer.provenance.reference_library`, and per group).
  `resume` restores the three options.  `docs/ALES.md` section 3, `tests/test_ales.py`.
- **`--bin-max N`** (generic and ALES): the top of the searched temporal-bin range, for a winner
  that sits on it.
- Checked on an ALES cube over the whole field: `nkeep_psfref = 0` through the adapter is
  plain ADI to the bit (the clean image, every group, an injected image and its score), and the
  count changes the images from 1 up; at bin 5 on two cores the whole pool costs a 20-group
  evaluation about a third more than ADI.  The run itself is reported with the data.

## Unreleased — 2026-10-14 (LBTI/ALES integral-field cubes: wavelength groups as partitions with on/off flags)

From the ALES reduction's handoff of 2026-10-13 (the package's first IFS data set).

- **`klip_tpe.instruments.ales`, `klip-tpe near --instrument ales`** reads an ALES reduction's
  products (the `(wavelength, frame, y, x)` cube, `LBT_PARA`, the wavelengths, the per-channel
  template) and makes one partition per wavelength group: the usable channels 6-88 cut into
  20 groups of equal width in ln λ (the handoff's rule, §6.2, reproduced to the channel), each
  group's channels meaned into one cube, with its own wavelength and FWHM (1.03 λ/D), its own
  template normalised in 3 spaxels, its own quality tags from 2 spaxels out, and the group
  mean of a reference star's cube as its RDI library when asked.  The angles carry the +180°
  once.  The group table and each group's channels go into `run_setup.json`.  `docs/ALES.md`.
  - One parameter block is shared by every group and `selection='binary'` adds a 0/1 flag per
    group.  `GroupCountGuard` bounds the flags: a proposal with more than `max_excluded` (10)
    groups off has groups switched back on, nearest 3.7 µm first, at random for a random draw.
  - `PartitionedReducer` takes a `representative` partition whose FWHM, λ/D and matched filter
    stand for the combined image (the first partition before, the bluest group here); the
    adapter names the group at the mean wavelength.  `describe()` records it, the partition
    label and a `provenance` dict.
  - `KLIPReducer` default `hp_nan_aware` (False as before): the science frames' high-pass with
    `smooth(/nan)` semantics.  The registered ALES frames carry NaN along their edges, and IDL's
    boxcar carries a NaN along the whole frame, which empties every bin holding such a frame.
    The adapter sets it.
  - The adapter's metric does not de-spike (`declip_nsig=None`): at 2.1-3.0 spaxels per FWHM a
    source's peak stands 6 robust σ above its 3 x 3 median and was replaced by it.
  - `--bin-min N` on the command line floors the temporal bin (`MinBinGuard`) for the generic
    and ALES guards; `--forbidden-pa PA HALFWIDTH` reaches the sampler for both.
  - On the first ALES cube the derotation puts the known companion where the reduction puts it,
    and the reduction's own parameters give it close to the S/N the reduction measures.  The
    run itself is reported with the data.  `tests/test_ales.py`.
  - `generic.make_reducer` centres a template at the loader's `meta['psf_center']` when there is
    one (the ALES header's `STARX`, `STARY`), and at the centroid of its peak otherwise, as before.

## Unreleased — 2026-10-13 (injection only into the kept frames and on the job's threads, the display's annulus books in a process of their own, `--n-sources`, `--min-r-fwhm`, the metric's inner guard at the source's own radius, failed draws that say why)

From four NEAR2 notes of 2026-10-13: the parallelism note, the note on the source count, the
note on the injection floor and the note on the metric's inner guard.

- **A job injects only the frames its selection keeps, on its own threads.**  On patrick
  `inject_sources` was the largest fixed cost of a job, 0.42-0.49 s per n6 job at any bin,
  on one thread and into all 2024 frames of the night.
  - The frame selection reads the frame tags, not the pixels, so `KLIPReducer.reduce` now
    selects first and injects the kept frames alone.  Each night keeps the frames it has
    injected for its latest sources, so a reduction of the same sources with another
    selection injects only the frames it adds.  The KLIP-FM model cube works the same way.
  - `inject_sources` takes `frames` and `threads`, and the new `inject_frames` writes the
    injected frames into a cube the caller holds.  The frames go to the job's threads in
    blocks.  Within a block one `rotate_ccw_many` call rotates a source's stamp to every
    frame's angle, without the GIL.  The shift and the add stay frame by frame.
  - Every injected frame is the same as before, bit for bit.  Each frame takes its stamps in
    the order of the sources, with the sines, cosines, sample positions and interpolation
    calls of the old loop.  `tests/test_injection_frames.py` compares the injection with
    the old loop for a stamp shared by all frames (rotated or not), the fallback template, a
    PSF per frame and a throughput per frame, on one to three threads.  Whole reductions of
    NEAR2 n4 and n6 gave the same images, KLIP-FM, nosub and cADI images as 7fbe593, with
    cuts that act and cuts below `k_klip × bin`, a reused cache, k-scan, `hp_order="binned"`,
    destriping and the searched reference library.
  - On the sandbox (2 cores, n6, 3 sources, median of 5 draws, three runs), the injection
    took 1.0-1.2 s per job before.  It now takes 0.87-0.91 s on one thread and 0.66-0.73 s
    on two with every frame kept, 0.61-0.71 s and 0.52 s with 1349 frames kept, and 0.12-0.14 s
    and 0.08-0.09 s with 165.  A whole n6 reduction with 1934 frames kept went from 2.3-2.6 s
    to 2.0-2.1 s on one thread and 1.4-1.6 s on two.  Three fifths of what is left are the two
    scipy interpolations, whose cost per pixel does not change with the batch.
  - The cost estimate that orders the jobs counts the injection per kept frame, at the
    measured cost relative to the high-pass.
  - The high-pass already ran after the frame selection, as in `reduce_near_2`.  A job that
    high-passes all 2024 frames of n6 kept all of them, because a cut that would leave fewer
    than `k_klip × bin` frames (at least 3) is skipped, the rule of `near2_framekeep.pro`.
- **The display's annulus books are drawn by a process of their own.**  `heartbeat.json` and
  the stall note named the candidate search for the minutes between annuli.  On the running
  stitch of `run_20261008_093817` the search takes 0.15 s in the sandbox (20 peaks), and the
  final, verified pass 5 s.  The minutes were the display's books, drawn on the run's main
  thread after the hooks while every worker waited.  In that run (Mac-Pro-5, 10,000
  evaluations in annulus 1) param_verify finished at 15:23:54, `corner.pdf` was written at
  15:27:46, `landscapes.pdf` at 15:46:08 and the final panel at 15:49:54, and annulus 2 began
  calibrating at 15:50:06.  Its parameter walks were still drawn line by line, which 7fbe593
  replaced.  The "expected ~38s" was the stall threshold of the evaluations before
  (300 s / 8).
  - The ten books of an annulus (corner, landscapes, parhist, edf, partition map, kbook,
    importance, paracoord, rank, slice) are drawn by `python -m klip_tpe.books` from a
    pickled snapshot of the same annulus data, with the same functions in the same order
    (`klip_tpe/books.py`).  At 5,000 evaluations the run spent 218 s on them and now spends
    0.09 s handing them over, and the process wrote all ten in 205 s, byte for byte the same
    files (with `SOURCE_DATE_EPOCH` set, which fixes the PDFs' creation date).
  - The process runs at a lower priority than the workers.  The display reports the books
    in the log once they are written, and the run waits for the last of them at its end.  A
    Ctrl-C of the run does not stop the process, which finishes the books.  When it ends
    without finishing, the run draws them from the snapshot.  `KLIP_TPE_BOOKS=inline` draws
    them on the main thread as before.
  - The verify books and the products sheet read the run directory as it stands, and the
    validation panel and the annulus' last frames come from images the run holds in memory.
    They stay on the main thread, a few seconds under the stage `annulus N display books`.
    The post-annulus hooks and these carry no stall threshold, as the final products do, and
    the next evaluation sets it again.
- **`--n-sources` on the command line.**  `klip-tpe near` and `klip-tpe generic` take
  `--n-sources N [N ...]`, the injected sources per annulus, the last value repeating, and a
  0 asks for the rule in that annulus.  It sets `RunConfig.n_sources`, which the command line
  never set before, and `run_setup.json` and `run_setup.txt` record it with the other fields.
  Each annulus' first log line gives the count used and where it came from, as in
  `2 sources (n_sources 2)` or `6 sources (the rule)`.  The cap that keeps each source's noise
  ring clean still applies, and its own log line says when it binds.
- **The injection floor on the command line.**  `--min-r-fwhm X` (`near`, `generic` and
  `--instrument nomic`) keeps every injection outside X FWHM of the star, 1.5 by default as
  before.  It sets `RunConfig.min_r_fwhm`, which puts the floor on the run's one sampler, so
  search, calibration, validation, param_verify and the products inject with it, and a resume
  puts it back on the sampler the resumed run builds.  On NEAR 1.0 FWHM is 1.0 λ/D to half a
  percent (0.284″).  With the NEAR2 annuli from 0.10″, annulus 1's single source moves from
  0.427″, where the old floor clamped it, to its mid-radius of 0.312″.
  - When the count used still leaves a source's Mawet ring fewer than `min_ring` clean
    apertures, the log says so once per annulus, since that source's S/N then comes from the
    radial band.  It counts the apertures at the source over 12 azimuths, because where the
    source falls on the pixel grid moves the count by one.  On NEAR annulus 1 a source keeps
    3 to 4 at 0.312″, and 5 to 6 at 0.427″.  The candidate search keeps its own inner limit.
- **The metric's inner guard asks where a source was put.**  `run_20261013_170907`
  (`--min-r-fwhm 1.0 --n-sources 1 2 --n-remeasure 5`) was stopped after 443 evaluations with
  1,110 of its 2,219 draws failed.  Annulus 1's one source sat at 0.312″, 1.10 FWHM.
  `mawet_peak_snr` locates a source as the filtered image's peak within 1.5 px and gave no S/N
  to a peak inside 1 FWHM, as `near2_snrpk` does.  On the injected image that peak is the
  planet.  On the clean image it is the highest noise pixel nearby, which lay inside 1 FWHM
  about half the time, so the clean term was NaN and the draw failed.  It depended on position
  angle through the pixel grid, it left `partition_snr` empty for 7-14 % of the pairs of
  evaluation and night, and it made calibration trial 3 a NaN, so the annulus ran
  uncalibrated.  IDL's 1.5 FWHM floor never let a peak move that far in.
  - The guard, and the rule that a ring needs at least 5 apertures, are now asked of the
    radius the source was given.  The ring is still laid through the located peak.  Wherever
    the old guard passed, the S/N is the same.  Of 2,729 random sources both versions scored,
    all scored the same to the bit, and only sources put inside 1 FWHM lost a score.  On NEAR2
    n6 the same short run of annulus 1 failed 14 of its 30 draws before and none now, and a
    calibration trial that came back NaN before is gone.
  - The threshold is `MawetPeakSNR.inner_fwhm`, 1.0 as before, also on `FMMFSNR`.  The Runner
    lowers it to the injection floor when the floor is closer in, so a run with
    `--min-r-fwhm 0.9` is scored from 0.9 FWHM, and says so.  It never raises it.
    param_verify's contrast curve scores with the same guard, `run_setup.json` records it
    under the objective, and a resume puts it back.  Below 0.80 FWHM a ring holds fewer than 5
    apertures and a source there still has no S/N.
- **A draw without a score says why.**  `score=failed` said nothing else for 400 evaluations.
  - Its log line gives the reason, as in `draw 3/5 score=failed (clean S/N NaN (inside the
    inner guard))`.  The reason names the image that had no S/N and the metric's own reason
    (`inside the inner guard`, `fewer than 5 apertures on its ring`, `no noise samples on its
    ring or band`), or the error of a reduction that raised.  `results.jsonl` keeps it as
    `meta['why']`, and a trial's draws as `meta['draw_why']`.  `calibration.json` and
    `validation.json` keep theirs as `why` and `trial_why`.
  - A trial's line counts its failed draws, as in `(mean of 5, sd 0.38, 2 failed)`, and the
    calibration and validation lines count theirs with the commonest reasons.  The log warns
    once per annulus when a tenth or more of at least 20 draws have failed, and the end of each
    search gives the count.

## Unreleased — 2026-10-12 (checkpoints that survive a machine crash, less work per evaluation on the main thread, each trial's own times on the panel)

From three NEAR2 notes of 2026-10-12: the checkpoint-durability note, the 552d9cc section of
the parallelism note, and the note on per-trial timing.

- **Checkpoints survive a crash of the machine.**  patrick went down hard 2.7 h into
  `run_20261011_145111`, and every file the run wrote in its last ~30 s came back with 0
  bytes, `checkpoint.json` among them, so the run could not resume.  Writing a temporary file
  and renaming it made each write atomic but not durable.
  - Every checkpoint write fsyncs the new file before the rename and the directory after it
    (`klip_tpe/durable.py`).  On macOS the new file also gets `F_FULLFSYNC`, since `fsync`
    stops at the drive's cache there.
  - The save before the newest moves to `checkpoint.prev.json` before the new one takes the
    name, so a crash at any moment leaves one complete checkpoint.  A `checkpoint.json` that
    cannot be read never replaces a good `checkpoint.prev.json`.  A resume still reads every
    `checkpoint*.json` and takes the one furthest along, so the interim copies
    (`checkpoint.bak.json`) keep working, and the backup loop can stop once patrick runs this.
  - `results.jsonl` and `results.txt` are fsynced before each checkpoint write, so no
    checkpoint counts a line that a crash can take away.  The products a resume reads back
    for a finished annulus (`best_*.fits`, the partition stacks, `winner.json`,
    `contrast_curve.txt`), the verify tables and the param_verify maps reach the disk before
    the checkpoint that records them.  `validation.json` and `val_candNN.pkl` reach it before
    the checkpoint that pairs with their RNG state, and are now written atomically as well.
    `run_setup.json`, `run_setup.txt` and `calibration.json` go with the next checkpoint.
    `final_results.json`, which marks a run finished, is written durably after the final
    stitch it lists.
  - The fsyncs come with the checkpoint writes, at most every 10 s in a search plus once per
    validation candidate and post-annulus hook.  On the sandbox's disk a 4.6 MB checkpoint
    took 9-15 ms to write with them and 5-9 ms without.
  - A resume cuts a half line off the end of `results.jsonl` and `results.txt` before it
    appends, since the next record would fuse with it.  `klip-tpe runs` counts complete lines
    only, and the bench and plot readers skip a half line or an empty JSON file.  The run
    registry starts each record on a line of its own.
  - The validation pickles carry the RNG state from before and after their candidate's
    draws.  A resume from `checkpoint.prev.json`, after a crash between its two renames, then
    draws the next candidate's positions as an uninterrupted run does.
  - An extend's saves outrank everything from before it (`extends` in the checkpoint).  A
    re-validation adds no evaluation and goes back an annulus, so by the other counts the
    finished run's `checkpoint.prev.json` looked further along.
  - A param_verify cache entry cut short by a crash is reduced again instead of failing the
    hook, which the checkpoint would then have recorded as done.  Its entries are fsynced
    before their rename, and so are downloaded data sets.
  - An empty `heartbeat.json` already read as "unknown" in `klip-tpe runs`, and a test now
    keeps it that way.
- **Less work per evaluation on the main thread.**  With four trials in flight (552d9cc) the
  NEAR2 search slowed from 0.50 s/eval over evaluations 501-2500 to 0.67 s over 4501-5040, at
  a constant bin mix.  Three things the main thread did after every evaluation took longer as
  the history grew.
  - The routine checkpoint is still taken after every evaluation, but serialized only when
    it is written, at most every 10 s.  `json.dumps` of the whole history took ~100 ms at
    5,040 evaluations of a 56-D space.  A save held back is written as it stood when taken.
  - A TPE proposal computes its 48 candidates' densities with one call per dimension instead
    of one per candidate.  The proposals and the generator state after them are the same bit
    for bit (`tests/test_optimizers.py` compares them with the old loop).
  - The live display rebuilt its annulus data from every record after each evaluation, 66 ms
    at 5,000 records, for a panel drawn one evaluation in `--display-every`.  It now does
    that, and the contrast preview, only for an evaluation it draws.
  - The parameter-walk pages of `landscapes.pdf`, drawn on the run's main thread at the end
    of an annulus, draw each pair's walk as one collection.  One line per step made 180,000
    artists per partition page at 5,000 evaluations.  A page took 16 s at 1,000 evaluations,
    growing with them, and now takes 3 s at 5,000 and looks the same.
  - A NEAR2-shaped synthetic search (6 nights, 56 dimensions, 3 draws, 4 trials in flight,
    fast reductions), resumed at evaluation 4,800 in the sandbox, ran evaluations 4800-5000 at
    346-354 ms each and now runs them at 209-214 ms.  Its main thread never waited, so that is
    the main thread's time per evaluation.  From evaluations 200-400 to 4800-5000 it now grows
    by 38 ms.  At 5,000 evaluations scoring takes 71% of it, the TPE proposal 21% and the
    evaluation's files 7%.  With the live display attached (`--display-every 20`) the same
    evaluations took 1.97 s each on average and now take 1.20 s, with a median of 0.97 s in both.
    The panel renderer holds the GIL while it draws, and on two cores it then sets the main
    thread's pace.
  - `KLIP_TPE_PROFILE_MAIN=S` profiles the main thread from inside a run
    (`klip_tpe/profiling.py`).  Every `S` seconds `main_thread_profile.txt` lists the share of
    the time each function held it, over the last `S` seconds and since the start, and the
    share spent waiting.
- **Each trial's own times on the panel and in `run.log`.**  With four trials in flight the
  panel read "avg 0.6 s/eval (2.1 s reduce)".  The interval between two evaluations is the
  throughput, and `wall_s` runs on to a trial's scoring, so it also holds the wait for workers
  and for the main thread.
  - A record carries `reduce_s`, from its dispatch until the last of its reductions was back,
    and its dispatch time (`meta["t_dispatch"]`).  `wall_s` keeps its meaning.
  - The display is now the last thing the runner does for a trial, after its files, the
    checkpoint and the running stitch.  The panel shows `avg eval X s (reduce Y s)` over the
    last 50 trials and `last eval X s (reduce Y s)` for the newest, with `eval` counted from
    the dispatch until the trial was processed.  `1 done every X s (N in flight)` gives the
    throughput, which still sets both ETAs.  The classic panel's `wall` line shows the same
    two times.
  - Each `run.log` evaluation line ends `reduce Xs / eval Ys`.
  - With one trial at a time, the two numbers mean what the panel's numbers meant before
    trials overlapped.

## Unreleased — 2026-10-11 (pipelined batches, a job's per-frame steps on its threads, the longest job first; high-pass after binning under test)

From the NEAR2 session's second note of 2026-10-11.  It measured da36baf on patrick at 1.66x
(`--workers 96`) and 2.50x (`--workers 192 --batch 2`), with the machine at about 10% CPU.

- **`--batch` keeps its trials in flight.**  A whole batch waited for its slowest trial, often
  one with a KLIP-heavy job, while most of the pool idled.  Now, as soon as the oldest trial is
  in, it enters the history, the next proposal is asked and its reductions go out, and only
  then are the finished trial's files, display and checkpoint written.
  - Every generator call still happens on the main thread in index order, so a seed gives one
    trajectory on any machine and however the reductions finish.  The trials in flight enter
    the optimizer's history unscored, so they count toward the warm-up and the grid.  Guided
    proposals start at eval `n_init`, and a grid never repeats a cell.
  - The checkpoint records the trials in flight (`pending`), and a resume reduces them again
    before it asks for anything new, so the resumed run is the run that never stopped.
  - A re-calibration drops the trials in flight and puts the generator back where it was
    after the trial that triggered it.
  - `RunConfig.batch_mode` (`--batch-mode`): `"pipeline"`, the default, or `"sync"`, whole
    batches as in da36baf.  A run saved before the field existed resumes with `"sync"`.  The
    k-scan modes, whose draws pick their k as they run, use `"sync"`.
- **A partition job runs its per-frame steps on its own threads.**  The high-pass, binning,
  derotation and `nw_ang_comb` ran on one core, and only the KLIP loop used the job's threads.
  - The high-pass filters a few frames per `ndimage` call, which runs without the GIL.  Frame
    by frame, the per-call overhead held it.
  - Derotation and the rotations of `nw_ang_comb` go to the job's threads, and `nw_ang_comb`
    still sums in frame order.
  - A rotation of a finite frame skips its validity interpolation, which marks nothing there.
    All three rotations per frame in `nw_ang_comb` are of finite frames, so at 229 binned
    frames of 150 x 150 it took 2.1 s and now takes 1.1 s on one thread.
  - Every step gives the same numbers on any thread count, bit for bit, and so does a whole
    reduction, checked against the previous code on real KLIP reductions.  One 2024-frame job
    of 150 x 150 frames went from 2.2 to 1.5 s at bin 22 and from 4.4 to 2.6 s at bin 8, on two
    threads of a two-core sandbox.
- **The longest job first, and threads by expected cost.**  `KLIPReducer.cost_estimate`
  predicts a job's single-thread time from the frames kept, the frames after binning, the zone
  and the reference counts.
  - A job gets threads in proportion to its predicted cost against the mean of the latest
    jobs, a power of two from 1 to 4 x `--threads-per-job`, so the average stays at
    `--threads-per-job`.
  - The worker pool keeps only as many jobs in its queue as it has workers, and a free worker
    takes the waiting job with the smallest key.  Among jobs submitted together that is the
    longest.  An older job goes ahead of a newer one unless the newer is longer by more than
    the time between them.
  - A lone partition job goes to the workers too, instead of running in the runner's process.
  - Neither the thread count nor the order changes an image.
- **A forked worker starts its thread pools afresh.**  It inherited the parent's per-target
  pools without their threads, and work submitted to a pool that had all its threads never
  ran, so the worker hung.  The command line starts its workers before any reduction and is
  not expected to have met this.  In the test suite, a pool started after earlier tests had
  used the thread pools did hang.
- **High-pass after binning, under test.**  `hp_order="binned"` in a reduction's parameters
  bins the frames first and high-passes the binned frames.  The means are taken in double
  precision, since the frames still carry their background when they are binned.  It is off
  by default and not on the command line.  `scripts/compare_highpass_order.py` re-reduces a
  run's evaluations both ways and reports the image and score differences against the run's
  own draw-to-draw spread, and one job's time both ways.  On two synthetic nights the scores
  agreed to 8 x 10^-7 and the images to 4 x 10^-6 of their scatter, also under a 10^4-count
  pedestal.  A 2024-frame job at bin 22 took 1.06 s instead of 1.52 s on one thread.
- `tests/test_job_threads.py` checks the steps and whole reductions across thread counts, the
  cost estimate, the thread plan, the pool's order and a worker forked after the parent used
  its thread pools.  `tests/test_concurrency.py` adds the pipeline on one process and on many,
  a resume with trials in flight, the warm-up and the grid, and the generator after a
  re-calibration.

## Unreleased — 2026-10-11 (several reductions in flight: one round per trial, validation in parallel, a pool sized by the thread budget, `--batch`)

From the NEAR2 session's note of 2026-10-11 (proposals 1 to 4).  The first three change when
a reduction runs, never what it returns.  A run writes the records the one-at-a-time schedule
wrote, and a stopped run resumes to them.

- **The worker pool hands each result to its caller at once.**  Every caller of
  `ProcessPool.map` read the shared result queue itself.  A result another caller read first
  waited until its owner's next read timed out, 0.1 s with a live window in the process and
  1 s without one.  A trial's injected and clean reductions are two such callers.  With six
  jobs of 0.5 s each on 12 processes, a round of the two took 1.13 s on average instead of
  0.50 s.  One collector thread now settles each job's future, and the round takes 0.50 s.  A
  synthetic run on 4 worker processes took 32 s against 5.6 s on one process, and now takes
  5.8 s.  A worker that dies still fails the jobs it held.
- **A trial's reductions go out in one round.**  On a parallel reducer the clean image and all
  `--n-remeasure` injected images are reduced together, `(n + 1) x partitions` jobs, and each
  draw is scored as soon as its image and the clean image are back.  They went in two rounds:
  the first draw with the clean image, then the other draws two at a time.  The positions are
  drawn first, in order, and the tags stay `a1_e123_d2_inj`.  A failed clean reduction still
  fails the first draw, and the later draws reduce their own.
- **Validation runs several trials at a time.**  A candidate's trial positions are drawn
  first, in order, each record keeping the generator state after its own draw.  The clean
  image and the trials are then reduced a few at a time, enough to fill the pool, and scored,
  checkpointed and reported in trial order.  param_verify reduces its configurations' clean
  and injected pairs the same way, and so do the calibration remeasurements, the calibration
  k-scan and the scan pair of the k-scan modes.  The KLIP-FM curve is a single reduction.
- **The worker pool is sized by the thread budget.**  `PartitionedReducer` forked
  `min(workers, 2 x partitions)` processes, 12 for NEAR2's six nights whatever `--workers`
  said, so a larger budget only raised the threads per job.  It now forks
  `workers // threads_per_job` processes, never fewer than before, and gives each job
  `workers // processes` threads.  `--threads-per-job` sets it (default 4).  At
  `--workers 96` six nights get 24 processes of 4 threads, and a trial at `--n-remeasure 3`
  (24 partition jobs) runs in one round.  At `--workers 50` the pool stays at 12 processes.
  The thread-pool fallback keeps its old rule.
- **`--batch B` evaluates B proposals concurrently** (`RunConfig.batch`, default 1).  Each
  proposal is projected, given its eval index and its draws in proposal order.  Then all
  their reductions go out together, and the trials are scored and appended in index order.
  The same batch evaluated one proposal at a time gives the same history.  TPE proposes a
  batch from one posterior, which changes the search's trajectory, so it stays off by
  default, and `run_setup.txt` records it.
  - A batch is checkpointed once it is all in, also when it is evaluated one proposal at a
    time.  A run stopped part way through a batch resumes at its start and repeats it
    exactly.
  - A re-calibration inside a batch drops the proposals after it and puts the generator back
    where a one-at-a-time loop leaves it.
- After the search and after validation the log reports the worker processes' peak resident
  memory and what they hold together (Linux), for sizing the pool against the machine.
- The worker processes are forked before the heartbeat thread and before any reduction
  thread starts.
- `tests/test_concurrency.py` compares a serial run with the same run on worker processes,
  record for record, with reductions finishing out of order on purpose.  Runs stopped
  mid-round, mid-validation-chunk and mid-batch resume to the same records.  A concurrent
  batch matches the batch evaluated one proposal at a time, with a re-calibration and a
  failed clean reduction inside it.

## Unreleased — 2026-10-11 (annulus edges padded only where two annuli meet)

- **Only the edges between annuli are padded.**  The inner edge of the innermost annulus and
  the outer edge of the outermost were padded like every other edge: the KLIP zone by the
  reducer's `zone_pad` (2 px), the stitch tile by 2 px, a seam re-run by 3 px and a
  param_verify map by 1 px.  Now each of these applies only to an edge another annulus
  shares, so the reduction and the stitch end where the searched range ends.  On
  `--ann-edges 8 20 32` the stitch used to reach from 6 to 34 px, and now runs from 8 to 32
  px, with the two annuli still overlapping at 20 px.
  - `RunConfig.edge_padding` (`--edge-padding`): `"between"`, the default, or `"all"`,
    which pads every edge as the IDL does.  With `opt_width` an outer edge counts as the
    last when it reaches `r_cap`, or leaves less than the smallest width, where the run
    stops.
  - The runner marks each reduction request with `pad_in` / `pad_out`, and `KLIPReducer`,
    with the pyKLIP and VIP backends and `FunctionReducer` behind it, pads only the marked
    edges.  A request without the marks pads both, so direct reducer calls are unchanged.
  - A run saved before the field existed resumes with `"all"`, so its evaluations stay
    comparable.  `klip-tpe compare`, `klip-tpe replay` and `--from-idl-setup` keep `"all"`,
    since they reproduce IDL reductions.
  - `stitch_tiles`, `stitch_stacks` and `param_verify.stitch_param_maps` take per-tile
    pads, and `products.stitch_annuli` leaves the two end edges unpadded unless `pad_ends`.

## Unreleased — 2026-10-10 (the live window keeps one size and shows the panel sharp; tutorials 3, 5 and 6 with outputs; the trace figure)

- **The live window opens at its size, keeps it, and shows the panel sharp.**  On a 1920 ×
  1080 GNOME session the 1850 × 990 window (the CLI default, `--window-scale 1`) opened
  maximized.  GNOME maximizes a resizable window that covers most of the screen as it
  appears, and the window was fixed only after it appeared.  The 1850 × 990 panel was then
  resampled into the larger window, which blurred the text.  Two seconds later the window was
  un-maximized, and every later put-back aimed at the maximized size it had adopted while it
  settled.  Reproduced on mutter 46, the GNOME of Ubuntu 24.04.  Now:
  - `winsize.open_panel_window` makes the window hidden, shrinks the panel to the room on the
    screen, fixes the size, and only then shows it.  On 1920 × 1080 the window opens at
    1850 × 990, and a title double-click and Super+Up leave it there.  On 1440 × 900 it opens
    at 1424 × 762 (the panel at 0.77), and the log says so.
  - The panel is drawn pixel for pixel on the screen's own pixels (`winsize.show_panel`,
    centered on black, never stretched).  After each panel the render thread draws the figure
    once more at the window's pixel size (about 1 s, against about 4 s for the panel), so the
    text is rendered for the screen instead of resampled to it.  Checked at scale 1, at 2×
    (3700 × 1980 device pixels) and at GNOME's fractional 1.5× (2775 × 1485).
  - With GNOME's fractional scaling the window stays native Wayland.  There GNOME draws an
    XWayland window at scale 1 and enlarges it, which blurs it.  The layout is read from
    mutter's `DisplayConfig` through `gdbus`.  Desktops other than GNOME keep the window
    native, since they draw a Wayland window's frame themselves.  `KLIP_TPE_WAYLAND=x11`
    forces XWayland.
  - A maximized size or a larger one is never adopted, and put-backs stop after ten that do
    not take (a tiling window manager), with one line in the log.
  - A window that runs through X11 on a GNOME session with fractional scaling, as a Tk window
    always does, gets a line in the log: GNOME enlarges it, so the panel is soft, and with
    PyQt6 installed and `KLIP_TPE_BACKEND` unset the window opens native and sharp.
  - Every run's log starts with the version, the git commit and the folder klip-tpe runs
    from (`klip-tpe 0.1.0 (git d2fbb74) from ...`), and `klip-tpe --version` prints the
    same line.  A copy installed with `pip install .` reads `(installed copy)`.  It keeps the
    code it was installed with when the repository is updated.
  - `klip-tpe view` picked the macOS backend on Linux and failed, since `matplotlib.use` only
    records a name before pyplot is imported.  It now tries Qt, Tk and GTK in turn.
- **The live window holds its size on GNOME's Wayland desktop too.**  On Ubuntu's GNOME
  session (port 3389 remote login included) the window could still be maximized and resized,
  and then jumped back and forth.  A native Wayland Qt window draws its own frame, and GNOME
  maximizes it on a double-click whatever size Qt has fixed.  Reproduced on mutter 46 with
  Qt 6.11's GNOME decorations: a `setFixedSize` window maximizes to 1920 × 1162.  Now:
  - on a Wayland session Qt and GTK open through XWayland (`QT_QPA_PLATFORM=xcb;wayland`,
    `GDK_BACKEND=x11,wayland`, set only when unset and before the toolkit starts), where
    mutter draws the frame and refuses both: a corner drag and a title double-click leave
    the live window at 1017 × 544.  Qt's xcb plugin needs `libxcb-cursor0`; without it Qt
    stays native and the log says how to install it.  `KLIP_TPE_WAYLAND=native` opts out;
  - `keep_window_size` reads the toolkit window's own size, un-maximizes, and restores
    through the toolkit (Tk `geometry`, Qt `showNormal`/`resize`, GTK `unmaximize`/`resize`,
    wx `SetSize`).  A window manager that resizes a Tk window leaves the figure's size
    alone, so the old check missed it, and Tk ignores a size requested by the canvas after
    such a resize.  Resized from outside with no window manager to stop it, Tk and Qt live
    windows and `klip-tpe view` return to their size within 0.6 s.  On native Wayland a
    maximized live window is un-maximized at the next GUI turn;
  - a size is adopted only while the window settles (2 s after it opens, or after a dpi
    change from moving to a screen with another scale).  Later sizes are always put back,
    at most every 0.5 s and every 5 s after ten requests that did not take.  Adopting any
    size held for 2 s let a user's resize or a maximize stick;
  - the run log names the backend and the windowing system: `live window: QtAgg on x11,
    1017 x 544 px, fixed size`.
  Checked under metacity, xfwm4 and mutter (X11, and Wayland with Xwayland), with Tk and Qt,
  at 96 and 192 dpi.
- **The paper's trace figure (f2) shows only the evaluations at each annulus' final injected
  contrast** (`paper_runs/figs.py`).  The β Pic and NIRCam panels began with the ten
  evaluations made before the warm-up check rescaled the contrast.  On NIRCam those ran at
  1.6× the final contrast, and one of them set the panel's running maximum (9.18, against
  8.95 at the final contrast and a validated 8.92).
- `docs/BACKENDS.md` gives the MASK335R inner working angle as the JWST documentation does,
  0.64″ (it said 0.63″).
- **Notebooks 3, 5 and 6 are stored with their outputs**, from runs on a Mac with the MAST
  data and the STPSF cache.  The searches took 11.1 and 13.4 minutes (tutorial 3), 116.5
  minutes (tutorial 5) and 18.8 minutes (tutorial 6).  The text now quotes what the runs
  give.  Tutorial 3: the planet's S/N in each `mode` at the default configuration (ADI 14.1,
  RDI 12.3, ADI+RDI 12.8), the two re-calibrations that make its log 320 evaluations long,
  both validated winners, and why the PSF-filter winner gives the planet 13.3, less than
  default ADI (only the injections are optimized).  Tutorial 5: the calibration contrast of
  9.95 × 10⁻⁵, and the k-scan's edge hit at the cap of 20, with how to raise it.  Tutorial 6:
  its run time against tutorial 5's.  Home-directory paths in the outputs are written as `~`.
- Tutorials 1 to 6 read more plainly: colons that joined two sentences are two sentences, and
  in tutorial 6 the inner dust belt and planets d and e are placed inside the annulus's inner
  edge, and e at 1.2 λ/D closer in than a radial stamp library can be trusted.
  `docs/TUTORIALS.md` gives the measured run times and says that building a notebook without
  `--execute` replaces its stored outputs.
- **The live window keeps one size, `window_scale` × 1850 × 990 px, for the whole run.**
  `klip_tpe.winsize.fix_window_size` switches the toolkit's resizing off: Tk
  `resizable(False, False)`, Qt `setFixedSize`, GTK `set_resizable(False)`, wx min = max
  size.  matplotlib's macOS backend has no such switch, so there the resize control is
  removed through PyObjC when it is installed (`pip install pyobjc-framework-Cocoa`).
  Without it, `keep_window_size`, called on every GUI turn, puts a resized window back.  A
  size the window manager will not give up for 2 s (a screen smaller than the window) is
  kept instead of being fought over.  The run log says which applies: `live window: 1017 x
  544 px, fixed size`.  Checked on QtAgg under Xvfb: a resize to 500 × 300 leaves the window
  at 1017 × 544, and with the switch lifted a resize to 600 × 400 is put back.
- The panel is drawn with `aspect="equal"`, so a window held smaller than asked shows it
  whole with black margins instead of stretched.
- `klip-tpe view` does the same, and the Jupyter inline panel is given its width and
  height and shown unconfined, so the notebook's width no longer rescales it and an update
  no longer collapses the cell while the next frame loads.

## Unreleased — 2026-10-08 (the dead-dimension check warns and reads the frame tags; display cadence; tutorials and docs reviewed)

- **The command line's dead-dimension check warns instead of stopping** (`--strict-liveness`
  stops).  Added earlier today, it refused the tutorials' own terminal commands: on the NaCo
  β Pic cube it called `corr_thresh` dead, and on HD 95086 `coronoise_max_K2`.  Both act, but
  only in a sliver of their range.  The frame correlations of the β Pic cube run from 0.980
  to 0.997, so `corr_thresh` acts on 2% of its [0, 1] range and the 41-value grid stepped
  over it.  A frame-selection threshold is now moved first to the cut points of the frames'
  own tags (midpoints between consecutive tag values, nearest its value first), which change
  the selection one frame at a time.  Both commands now pass the check, in 0.9 s and 17 s (it
  took 158 s to refuse the second).  `liveness_check` takes `"warn"`, `"strict"` (or `True`)
  and `"off"` (or `False`).  With `--backend vip` it reports `anglemax` dead, which is right:
  VIP has no such parameter.
- **The panel's PDF and progress movie are due every `pdf_every` / `movie_every`
  evaluations**, whatever the panel cadence, and a due PDF is never skipped.  Both used to be
  decided after the `every` gate, and against a `last` that the loop time had overwritten, so
  every drawn panel wrote a PDF and asked for a movie, and with `every=2` neither came round
  at the evaluations named.
- **No broken `opt_steps.mp4` without imageio-ffmpeg.**  imageio handed `.mp4` to its TIFF
  writer, which left an 8-byte file behind; the writer is now asked for by name.
- **Tutorials 1–6 reviewed for accuracy and rewritten for clarity.**  The code changes:
  - tutorials 3, 5 and 6 skipped their PSF-model cells whenever STPSF could not be imported,
    even with its cache present, and tutorial 3 then injected a Gaussian with a flux unit of
    1, which no contrast can calibrate.  They now read the cache, and stop with the name of
    the missing file when neither STPSF nor the cache is there.  A run made in the fallback
    state has to be deleted, not resumed;
  - tutorial 2's terminal command gave the star fluxes ×1347 (`2.91e9 2.66e9`; `2.16e6
    2.47e6` is right), and tutorials 1 and 2 now give `--n-remeasure 3 --k-max 30 --seed`
    and say which settings have no flag;
  - tutorial 5 loads both rolls into one partition (with one per roll, ADI+RDI was RDI),
    keeps the resolved disk HD 141569A out of the RDI library (`ref_targets="HIP-68245"`, as
    the paper run does), and leaves out `angsep` / `anglemax`, as `scripts/run_miri.py` does;
  - tutorials 5 and 6 average three draws per trial (the 3 had been set on the calibration
    instead), and their fetch commands are the ones `scripts/fetch_jwst_ar.py` accepts;
  - HIP 65426 b is at the 0.820″, PA 149.9° of Carter et al. (2023, Table 3).

  Notebooks 1, 2 and 4 are re-executed with these changes (tutorial 2 took 27 minutes on two
  cores and keeps K1 alone, as all six validated candidates do).  Notebooks 3, 5 and 6 are
  stored without outputs until they are run on a machine with the MAST data and the STPSF
  model.
- **Docs corrected**: `docs/BACKENDS.md` (the spaceKLIP database key is `NRCALONG`; a
  unit-flux Gaussian is not "fine for ranking"; the STPSF stamps are not rotated; it is this
  package's pyKLIP backend that has no analytic KLIP-FM), `docs/FLUX_CALIBRATION.md` (a wrong
  star flux cancels only within the calibration's reach; β Pic's unset flux unit is off by
  7.65 × 10⁵; HIP 65426 b is ΔF444W = 8.796 ± 0.092), `datasets.PHOTOMETRY` and
  `scripts/check_betapic_contrast.py` (ΔL′ = 7.81 ± 0.08, 1.1σ), `docs/RUNNING.md`,
  `docs/BUDGET.md`, `docs/TUTORIALS.md` and the README's tutorial table.

## Unreleased — 2026-10-08 (runs: one clean reduction per trial, a linear validation checkpoint, the CLI's TPE default, a dead-dimension pre-flight)

All of these were found by the NEAR2 / IDL session while it set up the Python NEAR2 production
run (`--n-remeasure 3`, validation 25 x 50).  None changes a score.

- **An averaged trial reduces its clean image once** (`Runner.evaluate_mean`).  Each of a
  trial's `n_remeasure` draws used to run a complete `evaluate`, injected and clean image
  both, but the clean image depends on the configuration alone: 2n reductions where n + 1 do,
  6 where 4 do at n = 3.  Every draw's positions are now drawn first, in order, by the same
  generator calls, so positions, scores and the RNG stream are the per-draw loop's (a run
  started on the old code resumes on the new one).  On a parallel reducer the injected
  reductions after the first run two at a time, the pair the thread budget was already sized
  for, so the saving shows in wall time: tutorial 1's search, headless on one core, took 2.48
  min instead of 3.34 with an identical history, and a trial on its reducer 0.47 s instead
  of 0.65 on one core, 0.38 s instead of 0.56 on two.  The k-scan modes keep the
  per-draw loop, since each draw picks its own k there.  A trial's `wall_s` is now its elapsed
  time rather than the sum of its draws'.
- **The validation trial checkpoint is linear in `n_valid`.**  `val_candNN_trials.pkl` was
  rewritten whole after every trial (the clean image and every trial image so far, ~1,300
  image sets per candidate at 50 trials) and `checkpoint.json` with it (the whole search
  history, 14 MB at 10 000 evaluations, once per trial).  It is now a header plus one appended
  record per trial carrying the RNG state after its draw, which is what the per-trial
  `checkpoint.json` was for; a resume restores it.  Files written by the old code still
  resume, a record cut short by an interruption is dropped and cut off, and a failed write
  rewrites the stream whole at the next trial.  `checkpoint.json` is written once when
  validation starts.
- **`klip-tpe near` / `generic` default to `--blocks univariate`**, as `RunConfig.blocks` and
  `TPE` have since 2026-09-06 (IDL addendum 2: block-multivariate lost on real data and was the
  least stable of the three).  Until now a command line without `--blocks` silently ran
  `partitions`.  Both NEAR scripts pass the flag, so production runs are unaffected; the README's
  and the tutorials' terminal examples do not pass it.
- **`check_live_dimensions` no longer calls a narrow-band threshold dead.**  It moved each
  dimension only to its bounds and its midpoint, and on the first real run against the
  56-dimensional NEAR2 space that called `noise_max` dead on nights 3–5 and
  `coronoise_max` on night 4.  Each acts only in a band a few tenths wide: above it the cut is
  above every frame's tag ratio and removes nothing, below it the night drops under its
  minimum frame count and the guard snaps the cut back.  None of the three probe values
  lands in the band.  Whatever that first pass
  leaves unmoved is now re-probed on a 41-value grid (`dense=`), nearest its own value first,
  at the same points before it is called dead, and the verdict says what was probed.  A
  healthy dimension still costs one reduction.
- **`klip-tpe near` / `generic` check every searched dimension before searching**
  (`RunConfig.liveness_check`: a warning on the command line, `--strict-liveness` to stop the
  run instead, `--no-liveness-check` to skip; off in the Python API).  A new run first moves
  each reduction dimension alone and reduces annulus 1's clean image
  (`klip_tpe.liveness.check_live_dimensions`, about one reduction per dimension); a dimension
  that never changes it is reported before the first evaluation, one the guards never let
  move alone is logged.  The search RNG is put back, so a seeded run
  is the same run with or without the check, and a resume is not re-checked.  The JWST
  drivers have done this since 2026-09-23; the NEAR launcher, whose 56-dimensional space is
  where the IDL `parstr` omission left 18 dimensions dead, never did.
- **docs/IDL_FINDINGS.md corrected**: the §1 snippet was the first version of the
  frame-selection fix, which references serial-only variables and fails on the parallel
  path (now the applied version); the §3 bisection call needs `fast=0`, production's
  per-target path (`reduce_near_2` defaults to the single-basis `fast=1`); `dthmax` is
  forwarded since 2026-10-07; run_20260906_173000 continued to 4881 evaluations after the
  4469 that §6.1 compared, and was retired on 2026-10-07; the TPE default noted in §4 was stale.

## Unreleased — 2026-10-08 (tutorials: one budget, and injections clear of the companions)

- **Every tutorial search uses tutorial 1's budget**: 300 evaluations, the first 40 of them
  warm-up, the six best candidates validated on eight fresh injection sets each, and three
  draws averaged per trial (tutorial 3 keeps one draw, to hold its two pyKLIP searches to
  about two hours each).  Tutorials 2, 3, 5 and 6 had demo
  budgets of 50–80 evaluations with 15–20 warm-up, which tutorial 1 and docs/BUDGET.md
  explain give a meaningless answer rather than a rough one.  docs/TUTORIALS.md has the new
  run times.
- **Injections are kept clear of the companion where its position is given**
  (`sampler.excl_fwhm`): 4 FWHM for β Pic b (tutorial 1) and for HIP 65426 b on NIRCam
  (tutorial 3), 6 for HD 95086 b (tutorial 2), 3 for HIP 65426 b on MIRI (tutorial 5).  The
  default 1.5 FWHM (the IDL's) is enough for the search score, which subtracts the S/N the
  same reduction gives at each injection site without the injection, but it let about one
  injected source in twenty land within 3 FWHM of HD 95086 b, and beside it in every image
  of the panel.  Tutorial 4 shows what the
  radius does; tutorial 6 still leaves its planets' positions to the reader, and now says
  what that costs.  The default is unchanged.
- **Tutorials 1, 2 and 4 re-executed** with this release's display.  Tutorial 1's text now
  quotes its own run (injections from S/N 4.2 at the default configuration to 6.5 validated,
  β Pic b from 15.4 to 20.9).  Tutorials 3, 5 and 6 need the MAST data and STPSF and are
  executed separately.
- **The MIRI tutorials read `<data>/mastDownload` when it exists**: an archive download beside
  a reprocessing of the same exposures (`reproc/`) made the recursive search find each exposure
  twice, which `load_calints` refuses.

## Unreleased — 2026-10-07 (live display: validation panels gated, one rc context at a time; `klip-tpe render`)

- **Validation panels wait their turn.**  `LiveDisplay.on_validation_trial` now passes the
  render gate the search panels already used.  Every validation trial (`n_top x n_valid`, 48
  in the README's first run) was queued unconditionally, so where a panel draws slower than a
  trial runs, the window fell minutes behind and the annulus then waited in `_wait_renders`
  for the backlog: 3.7 min on that run on two cores, long enough for the heartbeat to report a
  stall in `param_verify` that was really the display.  A trial is skipped while the render
  thread is busy; the annulus-done frame is drawn regardless.
- **One rc context at a time.**  Every rc context the package opens (`display._rc`,
  `plots._style`) now holds one reentrant lock (`plots._RC_LOCK`) for its whole extent.
  rcParams is a single dict per process, and the panel (dark, on the render thread) and the
  annulus books (light, on the main thread) used to be open together: 4 of that run's 122
  panels came out with white axes and black-on-black text, every one drawn while
  `corner.pdf` ... `products.pdf` were being written, and the wrong order of exits could
  leave the dark theme behind for figures made afterwards.  Pinning the light colours in
  `_RC` had fixed only the books' side of the race.
- **`klip-tpe render --run-dir <dir> [--every N] [--annulus K ...] [--out DIR]`** draws every
  evaluation's step panel after the fact, from the log and the saved per-eval crops, into
  `<dir>/steps_rebuilt/` with its own `opt_steps.gif` -- the live `steps/` (which also holds
  the calibration and validation frames) and the live movie are left as they are.  The live
  display's skip notice, tutorial 1 and docs/BUDGET.md have all pointed at this command, which
  did not exist; `display.render_steps` was there, Python-only.  `render_steps(movie_dir=)`
  puts its movie beside the panels.  docs/CLI.md regenerated, which also adds the
  `--n-remeasure` the README's terminal example already uses.

## Unreleased — 2026-09-30 (MIRI frames: hot pixels, provenance, one exposure once; replayable draws)

- **Static hot pixels the DQ array misses** (`load_calints(hot_pixels=None)`, on whenever
  there are background pointings; `static_hot_pixels`).  On the blank-sky median of the
  dedicated background pointings, a pixel above (or below) both the median of its seven row
  neighbours and that of its seven column neighbours by more than `max(10 robust sigma, 5)`
  MJy/sr is flagged in every science and reference frame and repaired like a DQ pixel.  The
  AND keeps the 4QPM glow sticks off the list.  ERS 1386 F1140C has one five pixels (0.6")
  from the star, 52 MJy/sr above its neighbours on the blank sky, that the pipeline's
  background subtraction leaves at +12-15 MJy/sr in the science frames and the loader's at
  +25-30 in the references: a fixed detector feature no ADI+RDI reduction can fit, which sat
  at 11:30 o'clock in every reduction.  75 pixels flagged on the archive calints.
- **One exposure, once.**  `load_calints` refuses a file list in which a product name occurs
  twice.  A tree holding the archive calints and a re-reduction of them from `uncal`
  (`reproc/stage2/` beside `mastDownload/`) was found whole by the drivers' recursive search
  and stacked: every F1140C frame twice, from two pipelines.  `paper_runs/miri_fig.py` and
  `companion_tests.py` now default to `~/Data/JWST/hip65426_miri/mastDownload` when it exists.
- **The run records its frames.**  `info['provenance']` (in every Dataset's `meta`, and through
  `KLIPReducer.describe()` in `run_setup.json` as `reducer.partitions.<id>.frames`): the
  files, `CAL_VER` and `CRDS_CTX` from their headers, the pixel scale as read (0.1103"/px in
  jwst 2.0.1 MIRI products, 0.1100 in jwst 1.13.4), the repaired pixels, what was
  background-subtracted, and how many frames registration left unshifted.
  `frames_provenance(reducer)` / `frames_signature(provenance)` name a frame treatment;
  `miri_fig.miri_negfc` caches the companion fit per treatment (the original file keeps the
  frames it was made on).
- **Rebuilding a finished run** (`library_ablation._args_for` / `_rebuild`, `miri_fig`,
  `companion_tests`) repairs hot pixels exactly when the run did
  (`library_ablation.hot_pixels_for_rebuild`).  A run from before the repair stays unrepaired
  on its own frames, recognised by the pixel scale it recorded, and gets the loader's default
  on other frames; with only a run's `config` to go on it is rebuilt unrepaired.
  `--hot-pixels on|off` (`run_miri.py`, `library_ablation.py`) and `hot_pixels=` override.
- **Every draw recorded, and recorded draws replayed.**  A trial averaged over several draws
  now keeps every draw's sources and raw score (`meta['draw_sources']`,
  `meta['draw_raw_scores']`), and validation rows keep their trials' sources
  (`trial_sources`).  `positions.ReplaySampler` / `Runner.replay_draws(recorded)` inject
  recorded positions instead of drawing, and `library_ablation.py --draws-from JSON` scores a
  run on another ablation's recorded injections.  A sampler's draws depend on the frames (their
  rolls and dead zones set its forbidden sectors), so the same seed does not reproduce them on
  another processing of the same data.
- **pyKLIP on macOS no longer spends most of a search starting processes.**  pyKLIP builds a
  worker pool for every reduction, and macOS's `spawn` start method makes each worker a fresh
  interpreter that imports numpy, scipy and pyklip: MIRI's v7 pyKLIP search took a median 24 s
  per three-draw evaluation on the Mac against 5 s for the built-in engine.  On macOS the
  backend now gives pyKLIP a `forkserver` context (`KLIP_TPE_PYKLIP_START` overrides).
  Measured with spawn forced: 18.0 / 12.6 s per evaluation against 8.7 / 4.0 s with the
  forkserver, scores identical.  The built-in engine spends 85% of a MIRI evaluation in the
  per-target KL basis (BLAS), 2-15 s per three-draw evaluation; a shortcut computing only the
  first k modes changes the last bits of the basis, so it is not taken.
- **Carter et al. (2023) as published** (`library_ablation.py`, configuration
  `carter_published`, `CARTER_PUBLISHED`): their Figure 3 reduction from their configuration
  file -- the first integration of every exposure dropped (80 + 81 frames), pyKLIP ADI+RDI over
  the whole illuminated field (211x211 px, one zone), every mode (121), mean-combined -- scored
  on the search's central 81x81 px.  `CARTER` (the k = 6 mapping) keeps its meaning for the
  scripts that import it.  `paper_runs/miri_fig.py` shows it in f13's first panel ("published
  configuration") and scores it for Table 3, over one zone and over the inner annulus.
- **`companion_tests.py miri` also runs with the companion taken out** (`<engine>_<contrast>_removed`):
  the same draws at HIP 65426 b's separation, on frames with b subtracted at its
  negative-injection fit.  Left in, b's own light raises the ring scatter at its separation in
  some configurations (1.8x in v8's pyKLIP winner), which the injections beside it feel and its
  forward-model S/N does not.
- **`paper_runs/miri_v8.sh`**: the paper's MIRI runs on the archive calints with the hot pixels
  repaired -- both searches (v7's spaces, budgets, annuli and seed), both library ablations, the
  companion tests and f13.

## Unreleased — 2026-09-27 (known companions, and the built-in engine's library cache)

- **The built-in engine's searched library handed one reduction another's frames.**
  `KLIPReducer._reflib` cached the basis rows (`[science | references]`) with the ranking,
  keyed on the binned frame count, filter and annulus only.  Every later reduction with the
  same key took its other-roll frames from whichever reduction filled the cache first -- a
  different evaluation's injections, or none -- so an injected source was not self-subtracted
  by the other roll, a clean reduction carried someone else's sources, and a score depended on
  the order of the reductions.  The cache now holds only the selection (groups and the
  similarity ranking, computed on the frames without injections), keyed also on the binning,
  the rotation threshold and the frame-selection mask; the basis is always the reduction's own
  cube.  `tests/test_searched_library.py` has a test that fails on the old code.  Affected:
  every built-in-engine run with a searched library and an other-roll pool (NIRCam DK, D2K,
  H2K; MIRI `v7_klip`; any MWC 758 pilot on the built-in engine).  pyKLIP runs, which build their own basis, and the
  NACO / SPHERE runs are not.  Rerun: MIRI's built-in winner now uses the reference star alone
  inside 2.2″, and the 2026-09-25 head-to-head below is superseded (built-in / pyKLIP on common
  draws: ×0.91, ×1.08, ×0.91 by annulus; HIP 65426 b 9.9 against 10.1).
- **Known companions can be taken out of the frames** (`RunConfig.subtract_known`: a negative
  injection of the template at a fitted position and contrast, in every reduction).  HIP 65426
  b's light, spread over its KLIP sector, set the NIRCam ring scatter at 7-10× its
  companion-free value across the inner annulus, well beyond the 1.5-FWHM exclusion, and the
  searches optimized its suppression.  `paper_runs` stages D2 / D2K and H3 / H3K subtract it
  (`run_demos.hip65426b_negfc`); H3's injection contrast was recalibrated with it gone
  (1.497e-5, `calibrate_bench_contrast.py H3`).
- **`klip_tpe.companion`**: the negative-fake-companion fit (`fit_negative_companion`) and a
  forward-model companion S/N (`companion_snr`): the matched-filter peak of (reduction −
  reduction with the companion subtracted) over the ring scatter of the subtracted reduction,
  so the companion's own light is not in its noise.  `collect.py` reports it for default and
  winner (`companion_fm_default` / `_optimized`) and measures the companion's photometry with
  it; `miri_fig.py` titles its panels with it.
- **Paper numbers from repo code**: `companion_tests.py miri_light` (the F1140C version of the
  NIRCam companion-light test), `scripts/ablation_summary.py` (medians and win counts from
  `library_ablation.py`, which logs means), `scripts/bench_numbers.py` (Table 4: validated
  means, paired t, inflation, speed factors, raw-scale inflation).

## Unreleased — 2026-09-25 (the MIRI head-to-head, and collecting what the paper reads)

- **MIRI v7, head to head** (40 paired draws per annulus, both engines injected at pyKLIP's
  calibrated contrast): the built-in engine's winner beats pyKLIP's by ×1.33 [1.29, 1.37] in
  annulus 1 (0.74–2.21″; better on 39 of 40 draws), and pyKLIP's is ahead by ×1.06 in annulus
  2 (2.21–2.96″) and ×1.07 in annulus 3 (2.96–3.97″).  HIP 65426 b: S/N 13.4 against 7.8.
  Only this direction was run; on NIRCam one annulus' verdict changed with the contrast.
  Results beside each run in `miri_HIP-65426_F1140C_v7_{pyklip,klip}/library_ablation.json`.
- **What the searched library buys there.**  pyKLIP: ×1.5 over taking every frame in annuli
  2–3 and nothing in annulus 1 (×0.99), but its own unsearched choice — keep the k best —
  comes within 2–4 % of the searched `maxnumbasis` everywhere.  Built-in engine: ×1.25–1.41
  over everything in every annulus, and the other roll alone matches its winner in annulus 1
  (×1.00).  Carter et al. (2023)'s MIRI choices, mapped into this space and scored with this
  metric (not their pipeline or their S/N), come out ×2.0–2.7 below either winner on the
  injections, and b at 5.4–5.5 against 7.8 and 13.4.
- **`python3 collect.py` skipped the runs the figures read.**  Its default was `A C D B`: A and
  B are the runs from before 2026-09-14, whose directories are gone, so it refreshed C and D,
  printed two tracebacks and left A2 and B2 as they were.  It now collects everything the
  paper reads (`PAPER`: A2 B2 C D DK E F G H HK), and a target whose run is missing or
  unfinished is one line, not a traceback.  `collect.py D` and `DK` were run end to end.
- **The ablation view, from the v7 pictures.**  Nine configurations ran `rdi_third` into
  `ardi_half`: names now break at their `_`, with the planet level on the third line.  A long
  run name ran the title into the legend: the title shrinks to fit.  The reference line's
  label sits inside the frame on a backing that reads over the last column.  `--plot` of an
  output from before the pixel scale was recorded takes it from the instrument, so the zone
  is shown rather than the injection band; a finished run says how long it took, not "so far".
- **The bench figure drew E2's retired grid arm.**  `figs.py` found the convergence curves by
  globbing `bench_*_*_s*`, which also matches the slots `supersede_bench_mode.py` renamed
  `..._sN_superseded_<date>`: the E2 panel said "grid (16 seeds)" — eight retired, eight
  current — beside bars of the eight.  The curves now come from the slots the summary counts
  (`bench.summary_run_dirs`, which `python -m klip_tpe.bench` uses too); only E2 had retired
  slots, and its bars and every collected number are unchanged.  Rerun `figs.py`.
- **E2's grid arm ran 800 evaluations; tpe and random ran 1000.**  The arm was retired and
  re-run on 2026-09-20 with the command `supersede_bench_mode.py` printed —
  `BENCH_MODES=grid python3 paper_runs/run_demos.py E2` — which leaves out the
  `BENCH_NITER=1000` that `long_run.sh` had run the batch under, so the stage fell back to
  its own 800.  The convergence panel shows it (the grid curve stops at 800), and the bars
  compare grid's validated winners at 800 with the others' at 1000.  The tool now prints the
  budget of the arms the re-run will be compared with (and knows H2's per-engine
  directories), and `run_benchmark` refuses to run a slot into a batch whose rows are at
  another `n_iter`/`n_init` — a resume with nothing left to run still only reads.  Re-run at
  1000 on 2026-09-25: grid validates at 6.62 ± 0.29 (6.56 at 800), against random 6.91 ± 0.35
  and TPE 7.91 ± 0.30; paired by seed, TPE leads grid by +1.28 ± 0.17 and random by +1.00 ±
  0.07, 8 of 8 seeds each.  All 24 E2 rows are now at one budget.
- **`supersede_bench_mode.py` re-stamped slots it had already retired.**  It took every
  directory starting `<tag>_<mode>_s`, which includes `..._s0_superseded_20260920_150534`:
  retiring E2's 800-evaluation grid arm renamed the arm retired on 09-20 a second time
  (`..._superseded_20260920_150534_superseded_20260925_095843`).  It now takes the live slots
  only (`<tag>_<mode>_sN`); the eight double-stamped directories were renamed back.
- **Figure legibility, from the regenerated set.**  f7: with H2 on top its bars filled the
  panel and the key sat on them — the panels now leave headroom for the key and the gap
  labels.  f6: the key moved under the row, off β Pic's inner curves.  f12: the seeded
  default printed as k=9.0, b=7.0, f=12.0 beside the winner's k=17, b=1, f=8, and the
  injected sources' S/N labels, green, vanished on the map's dark blue — integers now print
  as integers, and the labels have a white edge.
- **The synced-folder fix held.**  After it and the cleanup, the last eight hours of H2 and
  both MIRI ablations left 6 conflicted copies, in one slot within 12 s; before it, dozens to
  hundreds a day.

## Unreleased — 2026-09-24 (the v7 ablation, and two source-count regressions)

- **`library_ablation.py` crashed on the first pyKLIP-native run.**  Its rebuild check compared
  every winner parameter as a float, and v7 is the first run whose space holds a categorical
  (`mode = "ADI+RDI"`): `ValueError: could not convert string to float`.  Categoricals now
  compare by equality.  The whole v7 chain — pyKLIP ablation, klip ablation with
  `--contrast-from`, `--versus` — was then run end to end on the real runs before handing it
  back.
- **"Take everything" was out of reach on pyKLIP at any bin but 1.**  `PyKLIPLibraryGuard`
  clipped `maxnumbasis` to the pool (95 at bin 9), and the sanitize after it snapped that to
  the grid neighbour below (90).  pyKLIP keeps `min(maxnumbasis, pool)` frames, so the guard
  now clips to the first grid point at or above the pool (100): every search state and the
  ablation's "all" variant can use every frame.  Interior values — every v7 winner — are
  unchanged, so the finished runs rebuild exactly.
- **RX J0534 injected 2 sources, not 3.**  On 2026-09-22 (471c017) the NIRCam limit of two —
  a small coronagraphic field, where simultaneous sources perturb each other's basis — was
  also applied to `run_rxj0534.py`'s `--n-sources` default, with NIRCam's reason in its help.
  RX J0534 is LMIRCam, and three is its documented choice (three plus the planet leave the
  noise ring ~13 apertures).  Restored.  No run was made with the wrong default: every
  directory under `~/klip_tpe_runs/rxj0534` predates it.
- **A 0 in a per-annulus `n_sources` injected nothing.**  The documented meaning is "this
  annulus uses the rule", but only `None` was converted; `[0, 3]` asked annulus 1 for zero
  sources and the ring-survival loop had nothing to try.  0 now means the rule, in a list
  and as a single value.
- These were the three slow-suite failures noted on 2026-09-23 (they failed identically
  before that day's changes).
- **`library_ablation.py` does NIRCam too** (`--instrument`, read from the run's pixel scale
  by default).  A NIRCam run is rebuilt by `run_demos`'s own `run_D` recipe, needs no
  `--data`, and leaves out the Carter et al. configurations, which encode their MIRI
  reduction and the 4QPM's inner working angle.  The ablation now also injects the run's own
  `n_sources` — it had always used the rule, which matched MIRI v7 (recorded `None`) by luck
  and would not have matched D's 2.
- **D vs DK, head to head** (40 paired draws per annulus, both engines injected at one
  contrast, done both ways): pyKLIP's winner beats the built-in engine's in annulus 1
  (injections at 0.92″) by ×1.12–1.13 at either engine's contrast, and in annulus 2 (2.18″)
  ties at pyKLIP's fainter contrast (×0.98 [0.94, 1.02]) and wins ×1.13 at klip's.  HIP 65426 b
  in annulus 1: S/N 16.7 vs 14.0.  pyKLIP's winning library is pure ADI with its two
  other-roll frames (its top-2-correlated ADI+RDI reduces identically); the built-in
  engine's own search left a better library on the table in annulus 1 (its best third of the
  reference star beats its winner).  Results in `paper_runs/D_hip65426_{pyklip,klip}/`.
- **The ablation has a live view.**  It called the reducer directly, so none of the search's
  display callbacks fired and it ran blind.  `AblationDisplay`: per annulus, each
  configuration's injected-source S/N draw by draw with its running mean ± standard error,
  coloured by role (the run's winner, library variants, baselines — validated dark-surface
  palette), the planet's S/N under each name rather than on the injected-S/N axis (14–17
  against 4–8), the other run's winner as a dashed reference with `--versus` when the
  injections match, the latest clean and injected reductions in the search display's own
  stretch, and the paired result at the end.  On by default (`--no-show`), PNG beside
  `--out` either way, written at most every 30 s (Dropbox); a display error turns it off
  and never stops the ablation.  `versus()` now also returns its numbers, and `--plot JSON`
  draws the same view for an ablation that has already finished (its S/N panels; an
  ablation's reductions are not stored).

## Unreleased — 2026-09-23 (runs that survive a synced folder)

`paper_runs/` and the MIRI run directories live in Dropbox, and a fast search outran it.
Twenty minutes into H2K (~1 s per evaluation) its slot held 115 conflicted copies of
`heartbeat.json` and 49 of `checkpoint.json` (MIRI klip at ~3 s: 53; MIRI pyKLIP at ~30 s:
none), and Dropbox had put its own older, online-only version back under the name
`checkpoint.json` while the runner's newest save (800 evaluations, annulus done,
param_verify recorded) sat in `checkpoint (… conflicted copy … 48).json`.  Every
`results.jsonl` was intact; the exposure was a resume, which trusted the name.

- **Resume takes the checkpoint furthest along.**  `klip_tpe.runner.load_checkpoint` reads
  `checkpoint.json` and every sync-client copy beside it (`checkpoint (… conflicted copy
  …).json`, `checkpoint 2.json`, `checkpoint (1).json`, `checkpoint.sync-conflict-…`) and
  takes the one with the most evaluations (then annuli finished, hooks run, wall time; ties to
  the real name), saying so when it is a copy.  `Runner.resume`, `Runner.extend`, every
  auto-resume, and `bench`'s "resumable" all use it.  A test replays the H2K swap end to end:
  with the old loader it resumes from the stale save and logs evaluations twice.
- **Routine checkpoints are written at most every 10 s** (`Runner.CHECKPOINT_EVERY_S`).  The
  save after each evaluation is still taken every time — serialised on the spot, so it is
  exactly the state between two evaluations — but held when the last write was under 10 s
  ago, and flushed on any exit: Ctrl-C and exceptions included, so a resume is as exact as
  before (tested against an uninterrupted run: same evaluations, same scores).  Only a hard
  kill loses the held save, and then a resume replays at most 10 s from the same RNG state,
  whose re-logged records every reader drops (`figs.py` now reads through
  `bench.read_records` like the rest).  Phase saves stay immediate: annulus ends, hooks,
  segment starts, and validation candidates and trials, whose pickles pair with the RNG state.
- **The heartbeat's per-step stages wait for the next stamp.**  `Heartbeat.stage(...,
  write=False)` for the per-evaluation and per-validation-trial stages: live at once for the
  stall check, on disk with the thread's next 5 s stamp.  Phase changes still write at once.
- **`RUNS_DIR` moves the paper runs out of the synced folder.**  `run_demos.OUT` (and with it
  `collect.py`'s summary and `figs.py`'s figures), `rerun_paper.sh`'s finished / live /
  retire checks and `long_run.sh`'s progress ticker all follow it; `~` is expanded, I2 keeps
  `RXJ_OUT`.  Default unchanged.  `run_miri.py --out` already takes any path.
- Safe to land under running searches: they keep the modules they started with.  The one
  late import, `bench` from `plots.load_run`, falls back to the old checkpoint test when the
  process's `runner` predates `checkpoint_candidates`.

## Unreleased — 2026-09-23 (a head-to-head needs one contrast, and the run's own engine)

- **`library_ablation.py --versus` paired two runs' injections by position only.**  Each run
  calibrates its own contrast per annulus, the ablation injects at its run's, and S/N scales
  with the injected flux — so a pyKLIP-run-versus-klip-run ratio would have carried the two
  calibrations inside it.  Measured on v6's annulus 3, built-in engine, same winner, same
  positions: S/N 3.63 at the run's contrast and 6.33 at twice it, which `versus` would have
  reported as a ×0.57 head-to-head.  Now `--contrast-from RUN_DIR` injects at another run's
  contrasts (same annuli required), and `versus` refuses to pair unless positions AND
  contrasts are identical; it also pairs by annulus number and refuses, rather than
  crashes, on a different draw count.  Repeating a configuration at matched contrast gives
  ×1.000 exactly.
- **The engine defaults to the run's own.**  `--backend` defaulted to pyKLIP, and winners
  are carried across by name — so a klip run ablated without `--backend klip` would have
  dropped its `nkeep_*` silently and reduced "the winner" at pyKLIP's library defaults,
  while a rebuild check that compared only the names both spaces had passed it.  On the
  run's own engine the searched dimensions must now match exactly (v6 on pyKLIP is refused:
  its dead counts have no counterpart); naming the other engine is a cross-engine test and
  is noted as one.
- The `make_reducer` docstring no longer says pyKLIP cannot search a library.
- **Run on an unfinished run, the ablation now says so.**  Started a minute after the v7
  searches, it raised a bare `FileNotFoundError` on `run_setup.json`.  It now checks
  `--run-dir` and `--contrast-from` for a finished run (`run_setup.json` appears once the
  search starts, `final_results.json` when it ends) and points at the run's `run.log`, and
  it checks that the `--versus` file exists before the first reduction rather than failing
  at the end of hours of them.

## Unreleased — 2026-09-23 (both libraries, and a check that every searched dimension is live)

- **pyKLIP's own library, searched.**  `PyKLIPReducer.set_native_library` makes `mode`
  (ADI / RDI / ADI+RDI) and `maxnumbasis` (how many of the most-correlated frames of those
  pools each target keeps, per sector) searched dimensions, contributed through
  `reference_params()` exactly as the built-in engine's counts are.  `maxnumbasis` now
  reaches pyKLIP — it never did, so it was `k_klip` — and defaults to the space's `k_klip`
  default, so the seeded configuration is what pyKLIP always did.  `PyKLIPLibraryGuard`
  keeps `k_klip <= maxnumbasis <= pool(mode, bin)`: pyKLIP clips the KL count to the frames
  it kept (`klip_math`), so outside that region one of the two changes nothing.
- **Both engines, in both drivers.**  `run_miri.py --backend pyklip` searches `mode` +
  `maxnumbasis`, `--backend klip` the two counts.  `run_demos.py`: D and H2 on pyKLIP, new
  DK and H2K on the built-in engine, each into a directory nothing older can be resumed
  from (`D_hip65426_pyklip`, `D_hip65426_klip`, `H2_bench_jwst_pyklip`,
  `H2_bench_jwst_klip`), wired through `collect.py` (D, DK, and D0 for the valid mode-only
  run of 2026-09-20; H, HK), `figs.py`, `rerun_paper.sh` and `long_run.sh`.  The old
  `H2_bench_jwst` is no longer collected: its newest slots searched the dead counts.
- **`klip_tpe.liveness.check_live_dimensions`, before every search.**  It moves each
  searched dimension alone — after the space's guards, rejecting a move they undo or one that
  drags another dimension along, so a difference is never credited to the wrong one —
  reduces, and compares bit for bit.  `run_miri.py` (also under `--check`;
  `--no-liveness-check` to skip) and D / DK / H2 / H2K refuse to start with a dimension that
  changes nothing.  On the real data every searched dimension is live on both engines: six
  for MIRI F1140C (6 s on pyKLIP, 2 s built-in), five for NIRCam D.  Run v6's configuration —
  the counts on pyKLIP — comes back dead, and a test replays exactly that.
- A dimension can be inert in one direction and live in another: pyKLIP's ADI+RDI keeping
  its 3 best frames reduces exactly like ADI when all 3 come from the other roll, while RDI
  from the same point does not.  So the check tries every candidate value before it calls a
  point dead.
- `scripts/library_ablation.py` handles both engines' libraries (pyKLIP variants: all / rdi
  / adi / top_k), categorical parameters, and `--versus`, a paired head-to-head of two runs'
  winners on identical injection draws (refused when the draws differ).  A first look at v6's
  annulus 3, two draws only: pyKLIP keeping its 20 best-correlated frames scores 6.23 against
  3.56 with all 99 — how many frames matters a great deal on pyKLIP's per-sector ranking,
  where it barely did on the built-in engine's per-annulus one.

## Unreleased — 2026-09-23 (the searched library was never applied on pyKLIP)

- **Retraction: `nkeep_altroll` / `nkeep_psfref` changed nothing on the pyKLIP backend** —
  which is every JWST run since the entry below that introduced them.
  `set_reference_library` lives on the built-in `KLIPReducer` and adds the two counts to the
  search space; `PyKLIPReducer._subtract` never used the basis they select, handing
  `klip_parallelized` the whole reference cube every time.  MIRI F1140C run v6 searched both
  for 600 evaluations.  Re-reduced on 40 common injection draws per annulus
  (`scripts/library_ablation.py`), pure ADI (41, 0), pure RDI (0, 90), everything (41, 90)
  and the elected counts give **bit-identical** scores in all three annuli, and the same
  HIP 65426 b S/N.  The "RDI inside, ARDI outside" pattern was where TPE left two dead
  dimensions, and their apparent importance in the panel is what an inert dimension picks
  up as a search converges.
- **NIRCam `run_D` / `H2` lost a live dimension to it.**  That entry replaced the `mode`
  categorical — live on pyKLIP — with the two counts, and those stages build pyKLIP with
  `mode="RDI"` fixed, so as configured they could not choose ADI / RDI / ADI+RDI at all.
- **Guard.**  A backend that overrides `_subtract` now refuses `set_reference_library`
  (`NotImplementedError`) and contributes no dimensions unless it declares
  `_honours_reference_library`.  `run_miri.py` refuses at build time, before any
  reduction, and names the two ways forward; `run_D` / `H2` stop with the same choice.
  New tests: the built-in engine's reduction must *change* with the counts — the property
  the feature rests on, which no earlier test reduced anything to check — and pyKLIP, VIP and
  `FunctionReducer` must refuse.
- **`spaceklip.make_reducer(backend="klip")`, `run_miri.py --backend klip`**: the built-in
  annular KLIP with the STPSF 2-D injection model, the one engine that applies the library.
- **pyKLIP was already ranking references.**  Per target frame and per sector, pyKLIP 2.10's
  ADI+RDI keeps the `maxnumbasis` most-correlated frames of the union of both pools — and our
  backend never set `maxnumbasis`, so it defaulted to `k_klip`.  On every pyKLIP run,
  `k_klip` has been tuning a one-pool library size as well as the KL truncation.
- **The first real test of the library** (built-in engine, v6's other parameters, 40 common
  draws per annulus): *which* pool matters a great deal and *how many* frames much less.  The
  other roll alone beats anything involving φ Cen by ×1.41 at 1.1–1.8″ (S/N 10.68 against
  7.56 for every frame), ×1.14 at 2.6″ and ×1.20 at 3.3–3.6″; keeping the best-correlated
  third of φ Cen instead of all 90 moves the injections by under 5%.  HIP 65426 b at 0.82″
  reverses it — the roll moves it only 0.37 FWHM, so ADI takes 12.4 (top-third RDI) down to
  4.9.  At the same parameters pyKLIP is much the stronger engine at 2.6–3.6″ (6.79 against
  4.52), consistent with it re-ranking references per sector where the built-in library
  ranks per annulus.
- **What v6 does show** (pyKLIP, 40 common draws per annulus): its validated winners beat the
  untuned default by ×1.37 at 1.1–1.8″, ×1.28 at 2.6″ and ×1.01 at 3.3–3.6″, and take
  HIP 65426 b from S/N 9.3 to 12.2.  Its injection-calibrated 5σ curve (2.06e-4 at 0.99″,
  5.0e-5 at 3.09″) sits on Carter et al. (2023)'s (~2e-4 at 1″, ~5e-5 beyond 3″) — at par,
  not ahead, with the caveat that the two 5σ definitions differ.
- Display: the library counts are labelled `nkalt` / `nkref` instead of both `nkeep_`, and
  no two parameters can share a label any more; the KLIP-FM cell says why it is empty on a
  backend without forward modelling instead of promising a model "(after 1st best)".
- Carter et al. (2023) F1140C, corrected in `datasets.py` and tutorial 05: the companion is
  ΔF1140C = 8.264 ± 0.021 (4.95e-4, 31.5 µJy), not the "~2e-4 / 13.8 µJy" quoted — that
  was their 5σ *limit* at 1″.  Their Table 3 then implies a star of 0.0637 Jy, 8.3% below
  ours (1.3σ), a real flux-scale check the old note missed.

## Unreleased — 2026-09-23 (a tutorial budget that can actually find something)

A student ran tutorial 1, stopped at ~20 evaluations because nothing seemed to be happening,
and concluded it was not working.  Both halves of that were the package's fault.

- **Fix: `show="inline"` outside a Jupyter kernel silently displayed nothing.**  Inline mode
  pushes the panel to an IPython display handle, which renders nothing in a terminal — no
  window, no warning, no hint that a live display exists at all.  The tutorials ship as
  `.py` files as well as notebooks, so running one as a script hit exactly this.  It now
  falls back to a window and logs why.  Tutorial 1 also asked for `"inline"` explicitly
  where `"auto"` was meant.
- **The tutorial's budget could not have worked, and now there are numbers for that.**
  Four 1200-evaluation searches plus eight 300-evaluation searches on the tutorial's own
  data, with every incumbent re-scored on fresh injections rather than trusted at its
  search value:
  - the per-injection-set scatter of the objective is **σ = 0.87 S/N** (853 repeated-draw
    trials) against a landscape only **1.44** wide, so a single-draw score barely separates
    two configurations at all;
  - the answer improves steeply to **~100–120 evaluations** and is flat after that, while
    the best score *seen* keeps climbing — selection bias reaching **+1.6 S/N at 1200**,
    which matches `σ/√n_remeasure × Φ⁻¹(1−1/N)` to 0.02;
  - `n_init=15` leaves TPE four points in nine dimensions and measurably loses ~0.4 S/N
    against 40, 100 or 200, which are indistinguishable;
  - the configuration a search ranks **first** was the truly-best of its own top eight in
    **none** of twelve runs, so `n_top` matters more than `n_valid`.
  Tutorial 1 goes to `n_iter=300, n_init=40, n_top=6, n_valid=8, n_remeasure=3`, and the
  README's quick start with it.  New `docs/BUDGET.md` carries the measurements and the
  rules of thumb (`n_init` ≈ 4–8 × dimensions, `n_iter` ≈ 30 × dimensions).
- **The quick start now points at the live display before the code**, says what each phase
  looks like on the panel and when it starts to mean something, and mentions `klip-tpe view`
  for attaching to a run in progress.
- **New `--n-remeasure` CLI flag.**  It was reachable only from the API, so every
  command-line run was single-draw.  Default stays 1; nothing existing changes.
- **Measured: drawing the live panel is not free.**  60 evaluations took 43 s headless,
  171 s at `every=5` and 290 s at `every=1` on one core.  The display already skips frames
  rather than blocking, but on a machine short of cores the panel dominates the wall clock,
  so tutorial 1 throttles to `every=2` and `docs/BUDGET.md` says to raise `every` before
  cutting `n_iter`.
- **Tutorial 1 no longer implies the winner must improve β Pic b.**  It is an independent
  check and is allowed to disagree: across fifteen runs the validated winner put β Pic b
  between 11 and 22 against ~16 for the default, because the objective medians over position
  angle while the planet sits at one (within a single winner, an injected source varies
  across PA with sd 1.5 on a mean of 9 — the same fractional scatter).  Section 5 now prints
  β Pic b for every validated candidate so the spread is visible in the reader's own run,
  and uses the objective's own metric — one built without `known=` counts β Pic b as noise
  in its own ring and reads ~3× low.

## Unreleased — 2026-09-23 (the NIRCam stages remeasure too)
- **`run_D` and `H2` now score each trial as the mean of 3 fresh draws**, as the MIRI driver
  does.  They had `n_remeasure=3` on `CalibrationConfig` — the calibration's own, older
  setting — while `RunConfig.n_remeasure` stayed at its default of 1, so every NIRCam trial
  was a single measurement and the new error bars had nothing to draw.  That looked like a
  plotting bug and was not; `draw_ranges` correctly adds nothing for a one-draw run.
- A benchmark exists to separate TPE from random, and on MIRI a single draw scatters with
  sd 0.84 against a useful range of ~6 — most of what such a benchmark measures is that
  noise.  NIRCam reductions are **2.2 s** against MIRI's 22.6, so H2's 16 slots × 800
  evaluations go from ~8 h to ~24 h.  This batch is already incomparable to E2/F2/G2 (search
  space, radprof, the reference library, source count), so nothing further is lost by also
  fixing what it measures.
- `_bench_hi` takes `n_remeasure`, defaulting to **1**, so E2/F2/G2 are untouched until they
  are re-run deliberately.  Pinned by a test, because the setting is easy to lose in a
  refactor and its absence is invisible: the run completes, the panels just have no bars.

## Unreleased — 2026-09-23 (the draw bars went into a panel nothing draws)
- **Fix: the error bars were added to `panel_trace`, which only `render_step_classic` calls.**
  The live window and the step PDFs go through `render_step` → `panel_convergence_idl`, so
  neither showed anything — the feature was invisible in exactly the two places it was asked
  for.  `panel_convergence_idl` now draws them too, in each point's own series colour
  (grey for warm-up/explore, the TPE and local colours otherwise) with the flowing legend
  gaining a `bars: min-max of N` word.
- That panel sets its own y-range from the means, and the draws reach past them by
  construction, so the range is widened to contain them: a clipped error bar is worse than
  none.
- Three regression tests, which fail on the old behaviour: both panels draw a bar per
  remeasured trial, the convergence panel's limits contain the extreme draws, and a
  single-draw run still adds nothing.

## Unreleased — 2026-09-23 (nkalt / nkref replace the ADI/RDI mode, on NIRCam and MIRI)
- **The searched reference library is wired into both JWST paths.**  `nkeep_altroll` and
  `nkeep_psfref` — how many correlation-ranked frames to keep from the other roll and from
  the reference star — replace the ADI / RDI / ADI+RDI categorical on `run_D` / `H2`, and
  arrive on MIRI for the first time.  `nkeep_psfref = 0` **is** ADI and
  `nkeep_altroll = 0` **is** RDI, and unlike the categorical either pool can contribute
  *part* of itself, ranked per target frame.  `ReferenceLibraryGuard` already floors the two
  counts' sum at `n_min_ref`, so the empty basis is unreachable while both pure modes stay
  reachable, and it clamps `k_klip` to the basis the counts buy.
- **MIRI defaults to `--partition all`.**  This is a precondition, not a preference: under
  `partition='roll'` each partition holds only its own roll and `ref_cube` is the reference
  star alone, so `ReferenceLibrary.eligible` — which drops every frame sharing the target's
  label — returns nothing for the alternate-roll pool.  The price, as the loader's own
  docstring has always said, is one `bin`/`n_ang`/`filter`/`k_klip` block for both rolls
  instead of one per roll; the dimension count goes *down*, not up.  `--partition roll` still
  works and now says plainly that the library cannot be searched there.
- Ranges, from the headers: F444W `nkeep_altroll` 0–2 over 4 science frames with 18 φ Cen;
  F1140C 0–41 over 82 with 90 φ Cen; F1550C 0–60 over 120 with 171.  **F1065C has no
  HIP 65426 data at all** — no science and no φ Cen — so that filter is not available for
  this target whatever the STPSF cache holds.
- **`ref_targets` restricts the library by star, and the composition is now always logged.**
  "Science, and everything else is the library" is right for one programme's download and
  wrong for a directory holding several.  HIP 65426's MIRI directory also holds HD 141569A
  and HD 141569A's own reference HD 140986, so F1140C's "16 reference files" were 90 frames
  of φ Cen, 20 of HD 140986 and **12 of HD 141569A — a resolved disk, in the KL basis of a
  bare star**.  Nothing in the numbers said so, because the loader only ever reported a file
  count.  At Kevin's direction the MIRI runs now pass φ Cen alone; the loader names every
  star in the library with its file count either way, and refuses a `ref_targets` that
  matches nothing rather than reducing with an empty library.
- H2's `n_min_ref` drops 4 → 2: it is now the floor on the two counts' sum, i.e. the basis
  size, rather than on an angular reference census the searched library does not use.

## Unreleased — 2026-09-23 (destriping left 24 rows and 24 columns uncorrected)
- **My bug, spotted by Kevin as "striping at 90 degrees".**  Columns were already being
  destriped — but the star disc (r < 45) and the 4QPM boundary band (< 12 px) cross AT the
  star, and between them they covered **rows 101–124 and columns 108–131 outright** on
  MASK1140.  24 of each, with no unmasked pixel, so `nanmedian` returned NaN and
  `np.where(isfinite…)` quietly substituted a zero offset.
- A line with no offset is worse than no destriping at all: every neighbour loses its offset
  while that one keeps it, turning a gradient into a step — and the crop is centred on
  exactly those lines.  Measured on a real F1140C integration, line-to-line steps inside the
  81×81 crop went from **1.87 raw to 4.05 "destriped"** along rows.  The uncorrected
  24-column band is a vertical stripe, which is what was visible.
- **The global sky metric never noticed**: 1.826 against 1.827.  The damage was confined to
  the one region the science comes from, which is why the 1.28× in-pipeline gain reported
  earlier was real and yet the product was worse where it mattered.
- Fixed with a per-line fallback (`min_line_px`): where the full mask leaves a line too thin
  to measure, that line falls back to the star disc alone.  The ~200 rows away from the
  boundary keep their glow-stick protection and the ones crossing it are still corrected.
  In-crop row steps now **1.87 → 1.45** (1.28× better), columns 0.77 → 0.56 (1.39×), sky
  scatter unchanged at 1.69×, stellar peak −1.86% as before.
- **A repair I measured and rejected.**  Rows crossing the glow stick are also emptied, by
  the sigma clip rather than the mask, and the tempting fix is to use their unclipped median.
  On the real frame that rule empties 31 rows and **91 columns** — those run through the PSF
  wings, not sky, and their unclipped medians are 240–470 MJy/sr.  Subtracting them took the
  stellar peak from **627 to 256**.  A line with no sky in it has no sky offset to measure,
  so it is left alone; the untreated band is now ~9 rows at |y − y*| ≤ 4 instead of 24 + 24.
- Two regression tests, both of which fail on the old behaviour: one that every row the mask
  would have emptied is still corrected, and one that recovers a known injected offset row by
  row away from the glow stick.

## Unreleased — 2026-09-23 (the draws as an error bar)
- **Every score plot now shows the min-to-max span of the draws** behind each trial when
  `n_remeasure > 1`: the live panel's convergence trace (`panel_trace`) and the saved
  figure (`plots.plot_trace`, hence the PDFs and `plot_all`).  Without it a panel presents a
  mean as though it were a measurement, and on this objective the draws span ~1.4 in S/N
  against a useful range of ~6 — the uncertainty is a large fraction of the axis and ought
  to be on it.
- The observed range, not `± sd`: with three draws a standard deviation is a
  two-degree-of-freedom estimate dressed as a confidence band, whereas min-max is exactly
  what was measured.  Drawn in grey beneath the points so the trial's score still reads as
  the datum and the bar as its uncertainty, and labelled with the draw count
  (`draw range (min-max of 3)`).
- `plots.draw_ranges` / `plots.draw_scores_of` are shared by both callers (`display` imports
  them lazily, since `plots` must not import `display`).  A single-draw run adds nothing at
  all — no bar and no legend entry — and a wholly failed trial is skipped rather than
  plotted at zero.

## Unreleased — 2026-09-23 (per-trial remeasurement; dead search dimensions removed)
- **Search trials are scored as the mean of `RunConfig.n_remeasure` fresh source draws**
  (`Runner.evaluate_mean`), 3 by default on MIRI via `--n-remeasure`.  The objective's only
  stochastic input is the injected sources' azimuth anchor, and it is not small: on
  HIP 65426 F1140C, repeated evaluations of *identical* configurations scatter with
  **sd 0.84** against a total useful range of 0.86–7.11.  A search that cannot separate 0.84
  of S/N spends much of its budget ranking noise — it is also why the winner's curse runs
  ~1.13× and why single-dimension effects were invisible in v3's 1000 evaluations.
- Averaging 3 draws measured **0.48**, a factor 1.74 — the √3 an independent draw predicts,
  which is itself the evidence that the draws are independent.  The **mean**, not the median:
  median-of-3 reached only 0.68 on the same data, because the residuals are mildly
  left-skewed (−0.85) with no excess kurtosis (−0.03), so there are no heavy tails for a
  median to earn its efficiency back on.  `CalibrationConfig.n_remeasure` (the calibration's
  own, median-based) is untouched.
- One trial stays one history entry however many draws it took; appending them individually
  would let the optimizer read one configuration as n and triple the apparent budget.  The
  record carries the mean in `score` and everything positional from the **last** draw, so the
  panel shows one real measurement beside the average, and says so: `= mean of 3 draws
  [5.2, 5.8, 5.2]  sd 0.35  (image is the last draw)`.  `meta['draw_scores']` /
  `draw_sd` / `draw_spread` make the run report its own noise as it goes.  A failed draw is
  dropped from the mean rather than counted as zero.
- New `RunCallback.on_draw` carries each draw to the display.  Deliberately not `on_eval`:
  that hook's timestamps are the source of s/eval and both ETAs and it drives the panel
  cadence, so feeding draws through it would report the gap between draws as the cost of a
  trial and divide the ETA by `n_remeasure`.
- **MIRI drops `angsep` and `anglemax`** (`search_angles=False`) — 12 searched dimensions to
  8.  They are not weak on two-roll data, they are inert: each partition is one roll, so
  every science frame in it shares a position angle and `reference_mask`'s
  `dpa = |angle − angle[target]|` is identically zero.  Then `dpa <= anglemax` holds for any
  `anglemax >= 20` (the parameter's own floor), and `dpa >= angsep_deg` fails for every frame
  once `angsep > 0`, which empties the mask and falls through
  `if refs.sum() < 4: refs = all but the target` — exactly the `angsep = 0` set.  The same
  basis by two routes.  Corroborated in v3: groups differing only in `anglemax` spread 1.31
  in score, against 1.41 for groups differing in *nothing*.
- **A parameter whose range has collapsed to a point is pinned, not searched.**  NIRCam hit
  this for real — its cubes are short enough that `bin_range` came out `(1, 1)`, so every
  HIP 65426 run has carried `bin : [1.000, 1.000]` as a search dimension.  `fixed` reaches
  the reducer through `decode`, so the value is unchanged and only the coordinate goes away.
- **Fixed a latent crash:** `anglemax_hi` was taken from the sequence's PA span while the
  parameter's floor stayed at 20, so any span in (5, 20]° built `Param(20, span)` and raised
  `anglemax: hi < lo` in `make_space`, before a single evaluation ran.  Such a span cannot
  constrain anything, so `anglemax` is now pinned open at 360 instead.
- `n_ang` is **kept** as a searched dimension.  It is azimuthal subdivision of the KLIP zone,
  which changes the reduction whatever the number of rolls, so the two-roll argument that
  retires `angsep`/`anglemax` does not reach it.
- `tests/test_display.py::test_resume_restores_best_images` asserted the pre-crash incumbent
  was still best after the resumed evaluations finished, which tests the score landscape
  rather than the resume; the radprof change moved the landscape and eval 5 now wins
  legitimately.  It now checks that the restored images are the pre-crash incumbent's at the
  moment of restore, and that the images on hand afterwards belong to whatever is best then.

## Unreleased — 2026-09-22 (correction: what destriping is actually worth)
- **The destriping gain below is overstated, and this is the number to use: 1.28x, not
  1.63–1.77x.**  Measured in the running pipeline on HIP 65426 F1140C — per-row sigma 1.05,
  per-column 0.327, frame scatter 1.27 → 0.991.  The 1.63–1.77x was measured on a *raw*
  calints integration, and in the pipeline the destriper runs **after** the blank-sky
  background subtraction, which has already removed most of the pattern.
- The two are consistent, and the reconciliation is the interesting part.  The row pattern
  correlates at +0.997 between integrations, i.e. it is static; being static makes it
  largely common-mode, so subtracting a blank-sky median takes most of it away on its own.
  What destriping removes is the part that differs between the science and background
  pointings.  Still worth having — 28% in noise — but it is not the 1.7x the earlier entry
  claims, and the earlier claim was never measured anywhere the pipeline actually runs.

## Unreleased — 2026-09-22 (three MIRI annuli, and the packing cap measured properly)
- **The packing cap was testing a geometry the sampler never produces.**  My own bug, from
  the commit before this one: `max_sources_for_noise` assumes every source sits on the
  same ring.  `PositionSampler.sample`'s default strategy steps `rho` ACROSS the injection
  band, so sources sit at different radii and mostly stay out of each other's exclusion
  zones.  Measured with the real sampler and the real estimator, MIRI's 6.7–36 px annulus
  holds **8 sources with 10 clean apertures on the worst ring, and still passes at 14** —
  where the co-radial formula said 2.  `Runner._ring_survives` now samples actual positions
  and scores them with `mawet_peak_snr` itself, so it cannot drift from the estimator it is
  protecting; `max_sources_for_noise` stays as a cheap bound for callers with no sampler,
  documented as co-radial-only.  `_band` gained `_band_for(ia, n)` so the check can ask what
  a candidate count would place without recursing.
- **The ring criterion is almost never the binding constraint** once sources spread in
  radius — NIRCam passes at 8 too (14 apertures).  It bites only in the co-radial cases:
  `fixed_pa`, a collapsed band (`opt_width`), and the `pair_area_midpoint` pair.  So
  NIRCam's 2 rests entirely on mutual contamination, as Kevin said, and not on the ring.
- **MIRI now runs three annuli instead of one** (`run_miri.default_annuli`, `--ann` takes
  any number of increasing edges).  F1140C goes from `[6.68, 36]` to
  `[6.68, 20.05, 26.86, 36.00]`, i.e. 4.0 / 2.0 / 2.7 FWHM wide, with `n_sources_rule`
  supplying **4 / 6 / 6** — so more than two everywhere, which was the ask.  One annulus
  over 2–11 FWHM averages the inner working distance together with the background-limited
  outside, and the best KLIP parameters are not the same at both ends.
- **The first annulus ends at 6 FWHM because that is where the measurement puts it**, not
  by taste.  With the 4QPM dead zones eating ~10% of the ring and HIP 65426 b sitting on
  it, an inner zone ending at 6 FWHM leaves 8 clean apertures for 3 sources and 7 for 4;
  ending it at 5 FWHM leaves room for **2**, and at 4.5 FWHM the 1-FWHM inset collapses the
  band entirely.  Shrinking it further and keeping more than two sources are in direct
  tension, and 6 FWHM is where they meet.
- The two outer zones split at the geometric mean, so they are comparable in log radius
  rather than one thin and one huge; any zone under 1.5 FWHM wide is merged away, which is
  what takes **F1550C** to two annuli (its FWHM is 4.5 px, so the three-way split would
  leave sub-FWHM slices that cannot carry their own parameters).
- The forbidden sectors are now computed at the **innermost** annulus' mid-radius.  A dead
  zone of fixed physical width subtends a larger angle closer in, so one radius has to be
  chosen; over-masking the outer rings, which have aperture budget to spare, is the safe
  direction.

## Unreleased — 2026-09-22 (MIRI destriping, source packing, the display's model orientation)
- **The display's injected-PSF model was built at the wrong roll.**  Spotted by Kevin:
  the matched-PSF panel's lobes pointed the wrong way.  `injected_model_image` injected
  into a single `parang = 0` frame and derotated by the true-north offset alone — it
  assumed the telescope had been pointed at roll 0.  That was invisible while the
  injector span the stamp by the source's azimuth, and became glaring once the template
  went spacecraft-fixed (`815fc55`), because the derotation is then the *only* thing
  carrying lobe structure into the sky frame.  Measured on HIP 65426's rolls of 108.0 and
  117.4°, the panel's lobes sat **112° away** from what is in the data.  It now builds at
  the data's own angles (distinct rolls only, weighted by frame count) and derotates and
  combines them as the science frames are, so a multi-roll set shows the real
  superposition.  The *metric's* matched filter was never affected: `kernel_from_profile`
  azimuthally averages the stamp, so it is circularly symmetric and has no orientation to
  get wrong — which is also to say it discards the lobe structure entirely.
- **MIRI is destriped in the detector frame by default** (`spaceklip.destripe_detector`,
  `--no-destripe` to skip).  On a real F1140C integration the per-row offset has a scatter
  of 3.1–3.7 MJy/sr against a pixel-to-pixel scatter of 3.0–3.7 — *the striping is as
  large as the read noise* — and removing it drops the sky scatter by **1.63–1.77×**.
  Columns carry only ~0.3× and are taken too.  The row pattern correlates at **+0.997**
  between integrations of one exposure, so this is a static detector pattern, not random
  1/f per frame; it survives into the KLIP residual as a fixed shape that derotation then
  smears round the field instead of cancelling.
  It runs on the **full subarray, after the background subtraction and before the crop**.
  That is not a preference: a row of MIRI's 288×224 MASK1140 subarray is mostly sky, but
  every row of the 81×81 crop the reducer works with passes through the coronagraphic PSF,
  so destriping the crop would subtract the target.  The star (r < 45 px) and the 4QPM
  boundaries (< 12 px, where the glow sticks run) are masked out of the estimate, then
  what is left is sigma-clipped; the offset is subtracted from the whole row regardless.
  The existing per-evaluation `do_destripe` (the IDL's, on the crop) is untouched and
  still off.
- **Injected source counts now respect the noise ring.**  `positions.max_sources_for_noise`
  computes how many sources a ring can hold while leaving `min_ring` (6) clean apertures
  for the Mawet S/N, from `mawet_peak_snr`'s own geometry — the CHORD test it actually
  applies, not an arc approximation — and `n_sources_rule` caps on it, at the annulus's
  **inner** edge, where apertures are scarcest.  It applies to an explicit `n_sources`
  too, because past the cap the estimator abandons the ring for the radial band and the
  extra sources cost every separation its noise estimate; `Runner._nsrc` logs when it
  binds.  `mawet_peak_snr`'s details now report `nclean` / `ring_used`, so the number is
  visible rather than inferred.
- **What that measured, which was not what we expected.**  On the real `D_hip65426`
  stitch, NIRCam holds 4 sources with **9** clean apertures (5 with 7) — it passes
  comfortably.  MIRI is the one that starves: at its inner edge 3 sources already drop the
  ring to **4**, because the 4QPM dead zones eat ~10% of it before any source lands.  So
  the packing cap takes MIRI to 2 and leaves NIRCam alone.
- **NIRCam is set to 2 anyway, for a different reason.**  Kevin's call: four sources at one
  contrast in that small a field perturb the KLIP basis each other sees, which is mutual
  contamination and is invisible to an aperture count.  `run_D`, the `H2` bench,
  `calibrate_bench_contrast`'s H2 entry and `run_rxj0534`'s default all go to 2.
  **`run_mwc758.py` is deliberately left at 3**: its contrast is forced "as the IDL run had
  it" and changing the source count breaks that cross-check.  Say the word and it moves.

## Unreleased — 2026-09-22 (radial-profile subtraction off by default)
- **`radprof` is no longer applied anywhere by default.**  At Kevin's direction.  The
  azimuthal integer-radius-bin mean subtraction was the IDL's default and was inherited
  here as nine *independent* defaults — the three metrics, the FMMF map, the display
  panels, the saved stitches, the FM contrast curve, the verify subsets, `param_verify`
  and the candidate search.  Six of those were not switches at all: they called
  `radprof()` unconditionally, so there was no way to turn them off and no record in the
  output that they were on.  All nine now take `flatten=`, defaulting to `False`.
- **Why it is wrong as a default.**  `radprof` subtracts the mean of each integer-radius
  bin from every pixel in that bin, so anything that is not azimuthally uniform at a
  given radius leaks into that mean and is then removed from the whole ring — a bright
  companion subtracts a fraction of itself, and on MIRI the 4QPM dead zones and
  glow-stick residuals bias the ring they sit on.  Worse on a masked ring, where the
  mean is taken over the surviving pixels and removed from all of them.
- **The saved products now follow the metric** (`Runner.flatten_products`) instead of
  flattening regardless.  Previously a run could be optimised on one image and shipped
  with another, and the FITS header said `radprof-flattened` either way; the `IMGTYPE`
  strings now carry the tag only when it is true.
- **This changes the numbers, and not by a little.**  On a synthetic frame with an
  `exp(-r/8)` halo, the same source measures **S/N 34.5 flattened and 3.2 unflattened** —
  the radial gradient across each reference aperture inflates the ring scatter.  Real
  post-KLIP residuals are far shallower than that, but the direction holds: absolute S/N
  falls wherever a radial gradient survives, so the calibration lands at a different
  contrast and **no number from before this commit is comparable to one after it**.  That
  is the intended effect — the optimiser must now suppress the gradient itself rather
  than lean on `radprof` to hide it afterwards.  Every benchmark (E2/F2/G2/H2) and every
  MIRI contrast predates the change.
- Pass `flatten=True` anywhere to restore the IDL behaviour.  `tests/test_metrics.py`
  pins all nine defaults and both halves of the 34.5/3.2 split, so a silent flip fails.
- **Not changed, and needing a decision**: `scripts/check_hip65426_contrast.py`,
  `check_betapic_contrast.py` and `check_hd95086_klipfm.py` still call `radprof()`
  explicitly.  They are published-value cross-checks, and the HIP 65426 one is the source
  of the ΔF444W = 8.796 ± 0.092 below — changing them moves a manuscript number.

## Unreleased — 2026-09-22 (the injected PSF's orientation)
- **The injector rotated the PSF template by the source's position angle, and should not
  have.**  Spotted by eye on a live display: the injected sources' side lobes pointed the
  wrong way.  `stpsf_psf.library` and `miri.library` set `refpa_deg=0`, so `inject_sources`
  span the stamp by the source's detector azimuth — but what you can see in a JWST
  coronagraphic PSF (the Lyot stop's pattern, the segmented pupil's lobes) is fixed to the
  **spacecraft**, not to where a companion happens to sit relative to the mask.  It does not
  turn as the companion moves round the field, so neither should the template.  Measured
  against STPSF on F1140C at 2″: rotating by 90° misplaces **23%** of the stamp's flux
  (3.7% at 180°, where the mask and stop are symmetric).  The IDL reduction this package
  ports settles it — `reduce_nircam_v13.pro` reads one WebbPSF template per filter, centres
  it with `cntrd` + `fshift`, and at injection does `fshift(big_ref * contrast, …)` per frame
  and nothing else: one template per data set, in the spacecraft's orientation, never
  rotated.  Both libraries now default to `refpa_deg=None`; pass a number to reproduce an
  older run.
- **This moves the F444W cross-check**, which is the end-to-end test of the whole flux axis:
  HIP 65426 b now measures **ΔF444W = 8.796 ± 0.092** against Carter et al. (2023)'s
  8.703 ± 0.055, where it read 8.74 before.  That is +0.056 mag, *away* from the published
  value — 1.0σ instead of 0.4σ, still a pass, and still with nothing tuned.  Recorded because
  the physics decided it and not the agreement: the ±3% on the stellar flux density is
  ±0.033 mag on its own, so the previous closeness was partly luck.  Anything quoting 8.74
  (including the manuscript) needs updating.

## Unreleased — 2026-09-22 (the k-scan's argmax)
- **The calibration k-scan reported an edge of its own range as an optimum, twice.**  Chasing why
  the HIP 65426 F1140C run picked `k_default = 1`: with the background-mismatched RDI library the
  S/N-vs-k curve was flat to **1.5%** over k = 4..20 with k = 1 on top by 1.6%, which is the
  signature of a basis whose leading KL mode is the sky pedestal rather than the star — removing
  it was the only subtraction that helped, so nothing after k = 1 added anything.  That confirms
  the background mixture (`2b8a148`) was the cause.  But with the background fixed the argmax
  moved to **k = 20**, the *other* end of the range, winning by **0.1%**.  Neither was an interior
  optimum, and `--k-max 20` caps the *search* as well as the scan, so the run was working against
  a ceiling the data had already reached.  `Runner._scan_k` now names an argmax at either end as
  an edge hit (and at the top says which knob is limiting), keeps the draw-to-draw spread it used
  to discard with the median (`info["kscan_draw_spread"]`), and keeps the incumbent when the win
  is inside that spread rather than moving the run's seed on noise.  This is the guard
  `locate_boundaries` has always applied to its own scan — "an extremum at the edge of the window
  means the window is wrong" — finally applied to this one.  New `tests/test_kscan.py`, in the
  quick suite because the curve is dictated by a stub and no reduction happens.

## Unreleased — 2026-09-22 (the cache, on a machine without STPSF)
- **A missing cache file failed as `ModuleNotFoundError: stpsf`, six frames down.**  The cache
  exists precisely so a machine without STPSF can run from a copied one — the Mac this is
  developed against runs Python 3.9, which STPSF will never install on — so a cache miss there
  means "you are missing one file", not "install STPSF", and the error has to say *which* file.
  `throughput_map` already did this; `unocculted_ee` and `offaxis_grid` did not, and the new
  automatic flux route reaches `unocculted_ee`, so the F1140C run died on a bare ImportError
  after loading 26 files.  Both now check `have_stpsf()` before touching STPSF and name the
  exact cache filename and directory to copy it into.
- Shipped `eeunocc_MIRI_F1140C_…` and `eeunocc_MIRI_F1065C_…` to the cache, so both filters'
  flux units resolve offline (F1065C: S = 0.0781 Jy, EE(4.50 px) = 0.4753, star_flux = 1.2981e5).
  F1550C still needs its throughput map computed before that filter can run at all.

## Unreleased — 2026-09-22
- **The RDI library mixed background-subtracted and unsubtracted frames.**  A programme's
  *science* targets get dedicated background pointings and Image2 subtracts them
  (`S_BKDSUB='COMPLETE'`); its pure *PSF reference* stars usually do not get one, so the step
  never runs on them.  On ERS 1386 at F1140C that is both HIP-65426 rolls and both HD-141569A
  exposures subtracted, against HIP-68245 (9 files) and HD-140986 (5) not — so 14 of 16
  reference frames arrived carrying a ~19 MJy/sr sky pedestal and the 4QPM glow sticks, and
  `load_calints` stacked all of it into ONE KLIP library beside science frames with neither.
  The library's dominant common mode is then the background rather than the stellar PSF.
  (**Correction, 2026-09-22:** this entry and the `2b8a148` commit message went on to predict
  that the mismatch would push the optimizer towards a hard high-pass, to hide the pedestal,
  and that fixing it would bring the filter width down.  The paired 1000-evaluation runs say
  otherwise: the mismatched run chose `filter = 5` and the fixed one `filter = 6`.  The
  prediction was wrong.  Where the mismatch *did* show is the k-scan curve — see the entry
  above — and the calibration contrast, which fell from 2.27e-4 to 1.63e-4, so the default
  configuration reaches S/N 5 on a source 28% fainter.  The fix stands on the mixture itself
  and on those two measurements, not on the high-pass argument.)
  `load_calints` now reads `S_BKDSUB` per exposure and subtracts the median of the
  programme's own blank-sky pointings (`blank_sky`, new) from whichever frames lack it,
  leaving the rest alone; a mixture with no background to fix it with raises rather than
  proceeding, and `background=False` stacks it anyway for anyone reproducing an old run.
  Measured on the real files: reference-library median 22.20 → 3.14 MJy/sr against the
  science frames' 0.52, and the glow-stick excess along the horizontal mask boundary
  **+12.70 → +4.31 MJy/sr**.  The residual is plausibly the *starlight* scattered by the mask
  — present in proportion to each star and so not removable by any blank-sky frame — which is
  exactly what a PSF reference is supposed to carry and RDI to remove.  `calints` are in
  MJy/sr, a rate, so exposures of different length subtract with no scaling.

## Unreleased — 2026-09-21 (the flux unit)
- **The MIRI search spent two hours ranking noise, because `star_flux` defaulted to 1.0.**
  `make_reducer(star_flux=None)` becomes `star_flux or 1.0`, and 1.0 is not a neutral default
  — it makes one unit of *contrast* worth one count, against a MIRI cube whose pixels reach
  several hundred MJy/sr.  For HIP 65426 in F1140C the right value is **1.1238e5**, so every
  injected source was 1.1e5 times too faint.  The evidence is unmistakable once looked at: the
  calibration walked its entire ladder — 3e-5, 3e-4, 3e-3, 3e-2, 1e-1 — and got median S/N of
  −0.11, 0.00, −0.02, −0.31, −0.04.  A response flat over four orders of magnitude is not a
  faint source, it is an inert one.  The run then reported "could NOT be calibrated", blamed
  the injected sources limiting each other, pinned the contrast at the 1e-1 cap and searched
  on for 300 evaluations.  `reducer.py`'s existing `flux_unit is 1` warning did not fire: it
  tests whether the injection is *representable* in float32, not whether it is detectable, and
  at 1e-1 it was representable.  `scripts/run_miri.py` now derives the flux unit or refuses to
  start — `--star-flux`, `--flux-density-jy` (converted with the frames' own `PIXAR_SR` and the
  injection library's own EE radius, via the new `miri.star_flux_from_flux_density`), or
  `datasets.PHOTOMETRY['<target>_<filter>']`.  `--star-flux 1` still works, because a raw-units
  run is legitimate — but it has to be asked for.
- `datasets.PHOTOMETRY` gains `hip65426_f1065c` / `_f1140c` / `_f1550c` (0.07813 / 0.06899 /
  0.03739 Jy).  Same star and same method as the F444W entry, and deliberately **ratio-anchored**
  to it rather than computed from scratch: the Planck-through-the-bandpass recipe reproduces
  0.40259 Jy to −3.3% (photon-weighted), inside its own ±3%, and the residual is the 2MASS
  zero-point convention, which the ratio cancels.  Teff = 8600 K is Carter et al. (2023)'s own
  PHOENIX fit, so both rest on one model.  The photosphere is the right thing to use: the only
  excess those authors report is 3.5σ at 24 µm with T_dust ≈ 300 K, negligible at 11 µm.
  Independent check — at S = 0.0690 Jy the paper's ~2.7 µJy F1140C sensitivity is a 3.9e-5
  contrast floor against their ~2e-4 for the companion; the two hang together, and would not if
  S were wrong by a factor.

## Unreleased — 2026-09-21 (display)
- **`run_miri.py` wrote no panels unless a window was open.**  It built its `LiveDisplay` only
  under `--show`, so a run started without it produced no panel PNGs at all — and then
  `klip-tpe view --run-dir`, which the script itself prints as the way to watch a run, had
  nothing to watch, for the whole run, with no way to attach later.  The advice and the
  behaviour contradicted each other.  `klip_tpe.cli` has always kept the two apart, and this now
  does too: `--display` (default on) writes, `--show` opens a window, plus `--no-display`,
  `--display-every` (10) and `--pdf-every` (0).
- **`klip-tpe view` stole the foreground once a second.**  Its refresh loop ended in
  `plt.pause(interval)`, which raises *and focuses* the window on every call — on macOS that
  makes the terminal running the optimizer unusable, which defeats the point of watching from a
  second shell.  It now uses `draw_idle()` + `flush_events()`, the idiom
  `display.LiveDisplay`'s own live window already used with the comment "no show()/pause -> the
  window is never raised" on the line.  The wait between refreshes is chopped into 50 ms pieces
  so the window still answers clicks and resizes.  New `tests/test_viewer.py` pins both, and
  pins the two modules to keep agreeing.
- `run_miri.py --star-center X Y`, because `load_calints` logs "pass star_center= if you have
  one" on every MIRI run and the driver could not.  Measured on GO 1386 F1140C: the most
  point-symmetric centre is 0.39 px (45 mas, 0.12 FWHM) from CRPIX with the two rolls agreeing
  to 0.05 px, so CRPIX is adequate there.  Measure it by point symmetry, not with a flux
  centroid — on a four-quadrant residual the centroid is biased by the pattern and lands 0.4 px
  on the *opposite* side, varying by 0.4 px with the aperture radius.

## Unreleased — 2026-09-21 (later)
- **`load_calints` returned a cube that was 100% NaN, and said nothing.**  This is what actually
  killed the HIP 65426 F1140C run (GO 1386).  A MIRI MASK1140 subarray is 27.6% DQ `DO_NOT_USE`
  — the unilluminated border outside the coronagraph field — and that region is far too wide for
  `fill_dq_neighbours` to close from its rim, so 13.3% of each frame is still NaN when the
  alignment runs.  Both sub-pixel resamplings in `load_calints` (the cross-correlation shift and
  the crop's fractional offset) went through `ndimage.shift(..., order=3)`, whose spline
  prefilter is a *recursive* IIR filter: a single non-finite pixel propagates to every pixel of
  the output.  Measured on a real frame: 13.3% NaN in, **99.2%** NaN out (`order=1` gives 13.3%).
  Two such calls took the returned cube to 100% NaN, and the failure surfaced two steps
  downstream in the reducer as "every frame was dropped as empty" — which reads like a masking
  problem and is not one.  New `shift_keeping_gaps` zero-fills the gaps for the interpolation and
  runs the same interpolator over the finite-ness mask, which is a partition of unity: pixels
  where it does not come back at exactly 1 are the ones that would be carrying invented values,
  and those come back NaN.  The mask is extended with `mode='nearest'` so the frame border — a
  boundary condition, not a gap — is not flagged, and a frame with no gaps returns
  `ndimage.shift` unchanged, so NIRCam results are bit-for-bit as before.  The crop then closes
  what the two splines widened.  Verified end to end on the real data: cube 0.00% non-finite,
  reduced image 100% finite inside the search annulus.
- **The frame registration reported the corner of its search box as a measurement.**  `_xs` took
  `np.fft.rfft2` of a frame that could contain NaN — which makes the whole transform NaN, and
  `np.argmax` of an all-NaN array returns 0, decoding to a confident `(-6, -6)` px shift for
  every frame of every MIRI cube.  Even with the gaps zero-filled, `argmax` returns *something*
  when there is no peak inside the box, and on HIP 65426 F1140C the peak sits 100+ px away with
  zero lag a local *minimum*: the 41 integrations of one exposure have no relative offset to
  measure.  `_xs` now subtracts the median and zero-fills before the FFT, and returns
  `(0, 0, ok=False)` when the peak is on the box boundary or not positive; those frames are left
  **unshifted** rather than moved by the highest corner, and the count is logged.  On the real
  cube 37 of 41 frames register (interior, positive) and 4 do not.
- **The DQ-fraction warning counted the wrong pixels.**  It reported the flagged fraction of the
  whole subarray — 27% for MIRI — when the returned stamp is 81×81 and 44 of its 6,561 pixels
  (0.7%) were flagged.  Alarming about pixels nothing downstream sees sent one debugging session
  after the wrong thing entirely.  The log now gives both, the warning keys off the stamp, and
  `info` gains `repaired_fraction_crop` and `nonfinite_fraction`.
- **`run_miri.py --check`**: the cube's non-finite fraction and the filter width are now printed
  *before* the reduction rather than after it (a diagnostic printed after the step that fails
  never prints — that is why this took two runs to see), a non-finite cube plus a high-pass is
  refused with the reason, and the check no longer passes a reduction whose search annulus is
  empty.  It measures finite pixels *inside the annulus*, not over the frame: with one roll and
  no references the old check reported "finite 0.0%" and then said "check passed".

## Unreleased — 2026-09-21
- **The MIRI driver NaN'd the dead zones into the cube it was about to high-pass.**  Found while
  chasing the F1140C crash below, and it was *not* the cause of it — but it is the same mistake
  and would have caused it on its own.  `run_miri.py` set the 4QPM dead zones to NaN
  (`miri.apply_quadrant_mask`) before the reducer, which high-passes at `nan_aware=False`; that
  is `ndimage.uniform_filter`, a running-sum filter, so a NaN poisons everything *downstream of
  it along each axis* rather than a box the filter's width — one NaN near the corner of an 81×81
  frame takes 73% of it, and the dead zones are lines through the star reaching all four frame
  edges.  `np.nansum` of an all-NaN frame is 0.0, `bin_frames` drops zero-sum bins, and the
  reduction is left with no frames.  No crop fixes it — the dead zones cross the middle of the
  array.  The pixels are attenuated measurements, not missing ones, so they now
  stay in the cube and in the KLIP basis and are excluded from the *statistic* instead:
  `miri.dead_zone_pixel_mask` carries the detector geometry through every roll into the
  de-rotated frame and goes in as `MawetPeakSNR.pixel_mask`, paired with the `forbidden_pa`
  sectors it agrees with by construction (100% agreement on the ring `forbidden_pa` is evaluated
  on, measured against the real F1140C map: 8 sectors of ±2° at PA 5/85/95/175/185/265/275/355
  for a two-roll sequence, 11.4% of the search annulus excluded).  Note the sign of the bias
  this fixes: where the phase mask takes the starlight it takes the speckles too, so a dead-zone
  pixel is *quieter* than its ring — leaving it in depressed σ, inflated every S/N, and gave the
  optimizer an incentive to choose parameters that preserved the dead zones.  Taking it out
  raises σ and lowers the reported contrast.  `apply_quadrant_mask` survives for a reduction with
  no high-pass at all, behind `--nan-dead-zones`, with what it breaks written on it;
  `--no-mask-quadrants` is now `--no-dead-zones` (old spelling still accepted).
  `tests/test_run_miri.py` (the one-NaN propagation measurement, the cube arriving finite, the
  mask agreeing with the sectors, `--nan-dead-zones` costing most of the frame, and the reducer's
  guard) and `tests/test_miri.py` (`dead_zone_pixel_mask` geometry, rolls, and the empty-angles
  case masking only the unsampled core).

## Unreleased — 2026-09-17
- **The calibration k-scan was choosing the seed's k by noise.**  `Runner.calibrate` scanned k once
  at the *starting* contrast (`contrast0`, 3e-5) and only then walked the contrast into the S/N 4–6
  window — faithful to `optimize_near_2_tpe`, whose starting contrast was NEAR's per-annulus
  `use_contrast` and therefore already close.  On the public data sets 3e-5 is orders of magnitude
  from the calibrated values (8.8e-3 … 3.5e-6), the sources scored S/N ~0 (β Pic) or ~40 (HD 95086)
  at the scan, and `argmax_k` of that curve was a coin: the seeds of runs A2, B2, C and D came out
  k = 4/6/13, 8, 4/1 and 18/6 — a different "default" per annulus, and the k each contrast was
  calibrated at.  The scan now runs once the contrast has reached the window at the configured
  default k (median over `n_remeasure` draws instead of one), and the window is re-measured at the
  k it picks, with a full trial budget to walk the contrast back if the S/N moved.  A forced
  contrast still scans at that contrast and keeps its single trial (the benchmark slots are
  unchanged).  `calibration.json` gains `k_default_initial`, `kscan_contrast` and a `k` per trial;
  the log says `k-scan at contrast …`.  `tests/test_runner.py::
  test_the_k_scan_happens_at_the_calibrated_contrast_not_the_starting_one`.  **Runs A2, B2, C and D
  are to be redone under this protocol** (`FORCE=1 ./rerun_paper.sh A2 B2 C D`); E2 and F2 also
  predate the rank-collapse fix of 16037ac and go after them.
- **`collect.py` measured a default no run ever evaluates.**  Its "default" was
  `space.default_vector()` unprojected — angsep 1.923 λ/D, anglemax 26° — while the Runner seeds
  the guard-*projected* default (angsep 0, anglemax = the PA span, k capped) at the calibration's
  k; and it compared that with the run's validated score from a different set of draws, whose
  draw-to-draw scatter is a factor ~1.4.  collect now re-scores the projected seed (at the run's
  `k_default`), the configured default (k from `RunConfig.defaults`, before the k-scan) and the
  validated winner on the SAME `N_TRIALS = 8` injection sets with the validation metric, and
  records `winner_remeasured`, paired `gain`, `paired_wins`, `gain_vs_validated`,
  `default_flat_*`; the anchor check uses the companion annulus' projected seed.  `figs.py` scales
  the default curve by the paired gain.  On the reruns of 2026-09-17/18 (all four science runs under
  the new calibration), the paired gain is ×1.38 / ×1.73 / ×1.14 (A2), ×1.64 (B2), ×1.13 / ×1.30 (C)
  and ×1.21 / ×1.67 (D) — the winner better on **8 of 8** injection sets in every annulus — and the
  companion checks land at 0.91, 1.10, 1.29 and 1.13 times the published contrast (+0.10, −0.11,
  −0.28, −0.14 mag), against 1.55 / 3.03 / 1.23 / 1.10 before.
- **A calibration that could not see its sources ran away; now it changes k, then stops.**  Run A2's
  [6, 12] px annulus (three sources four FWHM apart on a 9-px ring, every reference frame holding the
  source): at k = 10 the median S/N sat at 0–1 from 3e-5 to 76, the walk went on ×10 per trial, the
  re-calibration revisit pushed it further, and the run searched at contrast **4.6e+03** — a source
  4,600 times the star.  (The 2026-09-13 A2 had done the same to 88, and only the four ×0.1 revisits
  brought it back to 8.8e-3.)  `CalibrationConfig.max_contrast = 0.1`: when the contrast is about to
  pass a tenth of the star, the k-scan is asked whether *any* k detects the sources at the last
  measured contrast — at that radius k = 1 sees them at S/N 7–9 where k = 10 gives 1 — and the walk
  restarts from the starting contrast at that k (A2 annulus 1 calibrated at 1.7e-3, k = 1, in the
  rerun, and its winner went 8.89 → 12.26).  If no k detects them either, the contrast stays AT the
  cap, the annulus is marked `uncalibrated` in `calibration.json`, the log says what that costs, and
  the search runs anyway — a default configuration that cannot see an injection is a statement about
  the default and not about the problem, and the synthetic RX J0534 fixture is exactly that (an
  earlier version of this guard raised there instead, and took all 18 of its end-to-end tests with
  it).  `collect.py` reads the flag and refuses to let such an annulus into the table unremarked.
  The revisit caps at the same value, as IDL's `cmax_cal` did.  `RunConfig.n_sources` now takes a
  per-annulus list, which is the other way out.  Four tests in `test_runner.py`.
- **`rerun_paper.sh` runs one instance, one run per directory.**  Launched under `nohup` it prints
  nothing, which read as "it didn't start" and got it started again 34 s later; the second instance
  found a 34-second-old `A2_betapic` (no `final_results.json` yet, so no skip) and launched a second
  A2 into it — two searches appending to one `results.jsonl`.  A pid file refuses a second instance,
  no stage starts into a directory whose heartbeat is younger than five minutes (checked before
  anything could retire it), and the header says to follow with `tail -f rerun_paper.log`.
- **`FORCE=1 ./rerun_paper.sh <science stage>` did not redo anything.**  It got past the
  finished-stage skip and launched the stage into its existing directory, where `Runner.run()`
  auto-resumes the checkpoint, finds every annulus complete, rewrites the products and reports
  "done in 2 min".  A finished science run is now retired to `<dir>_superseded_<stamp>` like a
  benchmark batch; I2 (days of LMIRCam compute) is never retired by a flag.  `DRY=1` says what
  FORCE would do.  `tests/test_paper_runs_stages.py` (+3).
- CI: the two RX J0534 tests that ran the default band on the 48-px tree now use the 140-px one
  (the all-failed guard stops such a run, correctly); `test_display_pdfs_never_ask_freetype_for_u_fffe`
  is matplotlib-3.11 aware.  Slow job green on Python 3.12 / numpy 2.5 / matplotlib 3.11.

## Unreleased — 2026-09-16
- **`load_calints` was median-filtering the planet.** Its repair step was a 5×5 median filter plus a
  7σ clip against the *frame-wide* robust scatter of the residual — a scatter set by empty sky, which
  every structured pixel of a coronagraphic PSF exceeds.  On ERS 1386 F444W it rewrote ~4,600–5,500
  pixels per 320×320 frame, of which only 1,564 were DQ-flagged; the rest was the star's Lyot pattern
  and HIP 65426 b, median-filtered.  The companion came out as one smeared blob at 39% of its peak
  (7.3 vs 18.6 MJy/sr) instead of the three-bar "hamburger" core of Carter et al. (2023)'s Fig. 3, and
  because the set of rewritten pixels depends on each frame's own values, a residual that differed
  between the two rolls was left beside it and was diagnosed — twice — as a speckle.  The repair now
  fills DQ `DO_NOT_USE` pixels from their eight neighbours (spaceKLIP's treatment, new
  `fill_dq_neighbours`) and touches nothing else; `repair='sigma'` (`sigma_clip_repair`) is kept,
  with a loud warning, only to reproduce old runs.  `scripts/check_hip65426_fig3.py` reproduces
  Carter's Fig. 3 panels from the MAST calints (one annulus, one subsection, ADI 2 / RDI 18 /
  ADI+RDI 20 modes) and injects the STPSF off-axis PSF at their published flux: F_measured/F_Carter
  = 1.01 ± 0.10 (ADI+RDI) and 1.16 ± 0.13 (RDI).  `tests/test_calints_repair.py` pins it.
- **`optics_transmission` for HIP 65426 is 1.0, not 0.561 — and the Carter comparison is now a check,
  not a calibration.** Fakes are injected *after* the repair, so they kept their cores while the
  companion's had been flattened: the companion looked 1.9× too faint relative to them, and the 0.561
  "anchored on HIP 65426 b" was 1/1.9.  `PHOTMJSR` for `PUPIL=MASKRND` is derived from standards
  observed through the coronagraphic optics, so the calints already put an off-mask source at its
  true flux; the earlier "no occulting-mask column in photom" argument confused the occulter
  (spatially varying, not in photom) with the substrate (uniform, in it).  With the repair fixed and
  nothing tuned, `scripts/check_hip65426_contrast.py` gives **ΔF444W = 8.735 ± 0.094 against Carter
  et al.'s 8.703 ± 0.055**.  `star_flux_from_flux_density` now warns when the value is *not* 1.
- **HIP 65426's star centre re-solved on clean frames**: (149.65, 172.96), 0.78 px from CRPIX, the two
  rolls agreeing to 0.12 px — against Carter et al.'s F444W astrometry (820 mas, 149.9°).  The old
  (150.54, 172.98) was the same solve on median-filtered frames, whose smeared companion peak had
  moved; the rolls disagreed by 0.71 px then, which was the tell.
- **H2's forced contrast re-measured**: `1.637e-04` (median S/N 4.05) on DQ-filled frames with
  `T_optics = 1` and the new centre, replacing `2.324e-04` (`scripts/calibrate_bench_contrast.py H2`, new entry).  **Every
  archived HIP 65426 result — runs D, H2, the psf-shape investigation and its figures — was made on
  median-filtered frames and is void.**  `scripts/check_hip65426_psf_shape.py` is removed; its
  "roll-2 over-subtraction" finding was the repair.
- **Fixed**: the STPSF cache was invisible across the two `KLIP_TPE_DATA` layouts.  `cache_dir()` is
  `$KLIP_TPE_DATA/stpsf_cache` when set, else `~/.klip_tpe/stpsf_cache`; a grid computed with
  `KLIP_TPE_DATA=~/.klip_tpe/data` therefore sat in `~/.klip_tpe/data/stpsf_cache`, where a shell
  without the variable never looked — and on a machine without STPSF that stopped paper run D at
  start-up ("the grid is not in the cache").  Reads now try both layouts (`_cache_path`); writes
  still go to `cache_dir()`.
- **A run that cannot reduce now stops instead of finishing.**  Paper run D on 2026-09-17: pyklip 2.10
  calls `numpy.reshape(copy=False)` (numpy ≥ 2.1 only, undeclared) against an older numpy, so every
  reduction raised the same TypeError; the Runner logged 350 failures, wrote a `final_results.json`
  with `winner_index -1`, and `rerun_paper.sh` said "done in 3 min".  Now: `PyKLIPReducer` refuses to
  construct on that pyklip/numpy pair, naming both remedies (`_check_pyklip_numpy`); `Runner.calibrate`
  raises when the default reduction fails on every attempt of its first trial; `_finish_annulus`
  raises instead of logging when no evaluation succeeded; and the driver retires a stage whose
  `final_results.json` has no winner to `<dir>_failed_<stamp>` rather than skipping it (after the
  `DRY` check).  `tests/test_all_failed_run.py`.
- **Notebook warnings.**  `draw_walk` and the parameter-history page set identical axis limits on a
  pinned dimension (one matplotlib UserWarning per cell per page; the KDE corner already widened them
  via `_widen_flat`, these two now do too).  The "Glyph 65534 (\ufffe) missing from font" lines were
  matplotlib's Type 3 font embedding asking FreeType for cp1252's five undefined slots, whose own
  `catch_warnings()` guard a concurrent `catch_warnings()` on the reducer's thread wiped at random;
  the display and paper-figure rc now embed TrueType (`pdf.fonttype 42`), which never builds that
  table and gives the PDFs real, selectable text.  Two regression tests in `test_display.py` (the
  Type 3 leak is a matplotlib ≤ 3.10 phenomenon — 3.11 builds the widths from the font's charmap and
  no longer imports `warnings` in `backend_pdf` — so on 3.11+ the test only checks that the rc
  selects Type 42 and the PDFs stay warning-free).
  pyKLIP's `klip_parallelized` draws a tqdm bar per call whatever `verbose` says — in a notebook with
  ipywidgets that is one widget per reduction (tutorial 03: 426 of them, 3.7 MB of widget state) —
  so the backend swaps pyklip's `trange`/`tqdm` for disabled ones (`KLIP_TPE_PYKLIP_PROGRESS=1`
  keeps them).  All four notebooks rebuilt: no warnings, no widgets.
- **pyKLIP ADI / ADI+RDI were subtracting each frame from itself.**  pyKLIP selects references with
  `moves >= movement` and nothing else, so at `angsep = 0` (`movement = 0`) the target frame — and every
  frame at its PA — sat in its own KL basis, and a companion came back at round-off (run D: peak 3e-7
  in ADI, 2e-6 in ADI+RDI, 2.8 in RDI).  The paper's "RDI 7.8 / ADI+RDI 1.7 / ADI 0.03" and tutorial
  03's "ADI −0.2 / ADI+RDI 1.2" were this, not the other roll eating the planet.  `movement` now floors
  at `MIN_MOVEMENT_PX = 1e-6`, which excludes exactly the zero-motion frames (the frame and its
  same-roll twins).  `test_pyklip_adi_at_angsep_zero_does_not_subtract_the_frame_from_itself`.
- **`load_calints(partition='all')`.**  A partition is reduced on its own, so with one partition per
  roll every frame in it shares a PA: ADI has no references and ADI+RDI *is* RDI — the other roll is
  never in the basis.  `'all'` puts both rolls in one partition, where pyKLIP's `mode` is a real
  choice (ERS 1386 F444W, k=10: injected S/N 6.2 ADI, 6.9 RDI, 7.2 ADI+RDI).  Default stays `'roll'`.
- **`paper_runs/collect.py`**: the "default" column now uses the vector the run was seeded with
  (`RunConfig.defaults` on top of the space's defaults — k=10, not the space's k=6); the companion
  anchor compares matched-filter *peaks* (fakes in inj−clean) instead of S/N values, which the
  NIRCam PSF's lobes in the noise ring biased by ~1.9×, and records `flux_scale` as a check without
  rescaling the axis unless `ANCHOR_APPLY=1` (`figs.py` follows `flux_scale_applied`).  Earlier
  β Pic / HD 95086 anchor values were made with the S/N method and must be re-collected.
- Tutorial 03's `repair()` cell — the version students copy — now fills DQ pixels only, and the
  text says why a value-based outlier filter must never be run on a coronagraphic PSF.  The notebook
  now builds ONE partition with both rolls (section 2 explains why per-roll partitions make `mode`
  meaningless) and its mode comparison is real: at k=10 in [6, 45] px the companion is at S/N 13.3
  (ADI), 12.8 (RDI), 13.2 (ADI+RDI); the 50-evaluation search elected ADI with a strong high-pass
  filter.  `docs/BACKENDS.md`, `docs/TUTORIALS.md` and `docs/FLUX_CALIBRATION.md` corrected likewise.

## Unreleased — 2026-09-15
- **Flux calibration audited end to end** (`docs/FLUX_CALIBRATION.md`): what PSF is injected, what the
  star flux is and over what aperture, for every observation the package ships or the paper uses.  Three
  axes were wrong and are fixed, each checked against the companion's published brightness:
  - **β Pic** — the distributed `naco_betapic_psf.fits` is a *normalised* template (unit flux inside
    r = 2.000 px), so its own counts are not the star; unset, `star_flux` put the axis 9.4e5 from a
    contrast.  Now `3.3268e6`, converted from VIP's published `starphot` by the new
    `generic.star_flux_from_aperture_photometry` + `datasets.PHOTOMETRY`.  **Verified**: β Pic b measures
    ΔL′ = 7.81 ± 0.08 against Absil et al. (2013)'s 8.01 ± 0.16 from the same data — 1.1 σ
    (`scripts/check_betapic_contrast.py`).
  - **HD 95086** — the SPHERE flux frames are already on the science frames' scale; applying
    `dit_science/dit_flux/nd_transmission` a second time over-counted the star by 1347×.
  - **HIP 65426** — had no stellar photometry at all (`flux_unit = 1.0`, `flux_scale = 2.35e5`).
    It now has a full chain (see below), and runs D and H2 build it rather than falling back to a
    Gaussian.  **Runs D and H2 have to be redone**: both the flux scale and the star centre changed.
- **`star_flux_from_halo` removed**, with no opt-in (also the `--star-flux halo` CLI value).  Fitting an
  off-axis template to a *coronagraphic* halo compares two different functions: the same method on the
  same data gave star fluxes 5.28× and 8.04× apart on paper runs A2 and B2.  A PSF template is now
  **required** — the old `GaussianPSF(flux_unit=1)` fallback silently called raw detector units a contrast.
- **HIP 65426 / NIRCam coronagraphy — the flux chain, and the term neither side supplies.**
  New `stpsf_psf.unocculted_ee` and `stpsf_psf.star_flux_from_flux_density` turn a stellar flux
  density into `flux_unit` for MJy/sr JWST data: `S / (10^6 PIXAR_SR) x EE x T_optics`, with the
  occulter's `T(rho)` deliberately left out (it multiplies `flux_unit` inside `inject_sources`).
  The `EE` is of the **unocculted-through-the-Lyot-stop** PSF, not an imaging one.  `T_optics`
  covers the *transmissive* losses of the coronagraphic optics (COM sapphire substrate, BaF2 Lyot
  substrate): STPSF's `normalize='first'` models only *diffractive* losses, and the NIRCam `photom`
  reference file has no occulting-mask column ([jwst#10309](https://github.com/spacetelescope/jwst/issues/10309)),
  so neither the model nor the pipeline carries it -- a factor of ~1.8 on the contrast axis.
- **New**: `spaceklip.load_calints` -- stage-2 `*_calints.fits` into partitions without spaceKLIP,
  with an **odd** crop (an even one leaves the star half a pixel off in each axis) and a
  `star_center=` override.  `CRPIX` is the aperture reference point and misses HIP 65426 by 1.48 px.
- **New**: `generic.aperture_sum` (exact partial-pixel circular photometry, no photutils dependency) and
  `generic.star_flux_from_aperture_photometry`.
- **Fixed**: `inject_sources` builds the cube in float32, so an injected stamp below the float32 quantum
  of the science pixels it lands on was silently rounded away — a quarter of the flux at 1e-4 counts, and
  worse as the contrast falls, which bends every curve derived from it.  Now a `RuntimeWarning` naming
  `flux_unit` as the likely cause.  No paper run was affected.

## Unreleased — 2026-09-13
- **Public release preparation**: README rewritten for a general audience, `docs/TUTORIALS.md`,
  `docs/PYNOMIC.md` (pyNOMIC start-to-finish guide incl. image groups), `docs/DISPLAY.md` (panel anatomy
  and product glossary), generated `docs/CLI.md` (`scripts/gen_cli_doc.py`), `CONTRIBUTING.md`,
  `CITATION.cff`, CI workflow; private paths removed from the shipped files.
- **Generic cube adapter** (`klip_tpe.instruments.generic`, `klip-tpe generic`): any registered ADI cube
  (+ angles, optional PSF template and reference cube; FITS or arrays, 4-d IFS with `wv_index`) becomes a
  `Dataset` → reducer → space → guard → objective.  Data-derived frame-quality tags (`quality_tags`),
  per-partition wavelength / FWHM dicts (IRDIS K1/K2).  (This entry originally listed a
  `star_flux_from_halo` helper for saturated cores; it was removed on 2026-09-15, see above.)
- **Example data** (`klip_tpe.datasets`): `naco_betapic`, `sphere_sao206462`, `nircam_pds70_*` (VIP_extras)
  and `sphere_hd95086` (SPHERE IRDIS K1+K2 crops, klip-tpe release), downloaded on first use into
  `~/.klip_tpe/data` (`$KLIP_TPE_DATA`).
- **Tutorials** (`tutorials/`, authored as `.py` with `# %%` markers, built and executed by
  `tutorials/_build_notebooks.py`): 01 NACO β Pic end to end (+ VIP / pyKLIP engines), 02 SPHERE HD 95086
  partitions, 03 JWST NIRCam HIP 65426 via spaceKLIP/pyKLIP (+ `tutorials/fetch_jwst_hip65426.py`).
- **JWST / pyKLIP fixes found while building tutorial 3**: `load_spaceklip(partition_by="roll")` is the new
  default (one partition per position angle; `filenums` gave one partition per exposure, often a single
  frame) and the pixel scale is read from the science header when pyKLIP's reader does not carry it;
  the pyKLIP and VIP backends default to `pool="threads"` because they fork their own workers and a
  daemonic worker may not have children.  Backend options are searchable as ordinary parameters — the
  tutorial searches pyKLIP's `mode` and the optimizer picks `RDI` over `ADI+RDI` for a 10-degree roll.
- **Known sources**: `known=[(rho, pa), ...]` (already honoured by the position sampler and the metric) is
  now also excluded from the noise rings of `products.noise_profile` / `contrast_curve`, and `Runner`
  forwards the objective's list automatically — a detected companion no longer inflates the 5-sigma limit
  at its own separation (58% at HD 95086 b).  New tutorial 4 covers the whole topic, incl. `forbidden_pa`
  and `pixel_mask` for disks.
- **Search ranges scaled to the data** (`instruments.generic.make_space`): temporal binning up to
  `nframes / min_bins` (default 8 bins) instead of the NEAR production 5-30 frames per bin, which
  collapsed short sequences to two bins and made the search degenerate; `bin_range=(lo, hi)` overrides,
  `near.make_space(bin_range=...)` too.
- **Inline Jupyter display**: `LiveDisplay(show="inline")` updates one output cell in place;
  `show="auto"` picks inline inside a notebook and a window otherwise; `--show [window|inline|auto]`.

## Unreleased — 2026-09-12
- pyNOMIC image groups as partitions (`--groups auto | <JD splits> | @labels`, `nomic.load_pynomic(groups=...)`):
  the port of pyNOMIC's `hf.image_groups` star-position split (`nomic.image_groups`) or explicit labels make
  every (night x chop state x group) a partition `<name><A|B>g<k>`, so nights and groups go through the
  same selection / per-partition-block / display machinery; `--group-min-frames`, `--group-smooth`;
  `make_space(max_drop=...)` / `--max-drop` sets the number of drop slots for many partitions.
- Progress movie while the run goes: `annulusNN/progress.gif` + `.mp4` rebuilt every `--movie-every`
  evaluations (default = `--pdf-every`, IDL's `annNN_progress.gif` cadence) and at annulus end, on the
  render thread; movies are thinned to 400 evenly spaced frames (last kept) so long annuli stay bounded.
- Display: validation trials now update the live/step display (IDL's `valid` frames):
  `RunCallback.on_validation_trial` fires after every trial with the trial's images, fresh sources and
  score; the panel shows them in the Test cells (title `Valid c/n trial t/n (eval e)`, green header
  `VALIDATION ... median so far`) and the frames join the progress movie.
- Display: the elapsed/ETA block carries IDL's full estimate — `ETA(ann)`, `ETA(full)` and `total`
  (elapsed + remaining) computed as in `optimize_near_2_tpe`: remaining evals of this and future annuli
  at the current per-eval loop time, plus the measured calibration + validation time per annulus for
  each future annulus, this annulus' pending validation (`cal_avg · n_top · (1 + n_valid) / 3` until one
  is measured; per-trial time × trials left during validation) and a reserve for still-available
  re-calibration restarts.  (`ETA(ann)` used to be the remaining-evals-only figure for the whole run.)
- Display, single-night runs: the night-inclusion, night-effect and S/N-vs-#nights panels are dropped and
  IDL's `mwcm_pimppanel` parameter-importance bars (|corr| with S/N, strongest first) take the inclusion
  panel's place; the ETA block reads `Est. total` and adds a `done <clock time>` line.
- Display: evaluation axes of the night-inclusion panel (and the trace / partition-S/N books) grow with
  the evaluations done in the current annulus, `xrange=[0.5, nev+0.5]` with IDL's `near2m_evtick` tick
  rule, so they start over at every annulus instead of spanning the annulus budget.
- Display: live window at IDL's size (1850 × 990, 1:1, `--window-scale`), `last` eval time under `avg`,
  corner bottom-row marginal rotated to share the row's y axis, contrast panel keeps the validated
  winners of earlier annuli, KLIP-FM model square symlog, injected-PSF square derotated by true north.
- Resume with the live window: `on_setup` is emitted on a resume too (window opens at once with the run's
  newest frame, no toolbar), and a restart in the middle of an annulus restores the earlier evaluations of
  that annulus from `results.jsonl`, so the panel shows the whole annulus rather than the post-restart evals.
  The launcher accepts lowercase settings (`show=1`, `smoke=1`, ...).  The incumbent's images are not
  checkpointed, so a resume re-reduces the best-so-far evaluation once (same config, positions and
  contrast; the logged score stands) to refill the Best cells, the KLIP-FM preview and the fallback products
  instead of showing `collecting...` until the next new best.
- Resume without the run id: `scripts/run_near2_production.sh resume` (or `resume last`) and `klip-tpe
  resume` / `extend --run-dir last` (the CLI default) pick the newest `run_*` under `<root>/comb/opt`;
  an explicit run directory or name still works.
- Launcher: `SMOKE=1` end-to-end test preset (25 warm-up + 50 TPE per annulus, 5 candidates × 10 trials).
- IDL calibration display phase (opt-in `--fun` / `LiveDisplay(fun=True)` / `ALIENS=1`): the five-act launch movie (`klip_tpe/intro.py`, port of
  `near2m_intro_frame`) plays in the live window during the first annulus' calibration (animated from the
  main thread while it waits on the workers) and is written as `intro_frames/` + `intro.gif`; every
  calibration trial draws the `near2m_calshow` panel (clean | injected, per-source S/N, trial / contrast /
  target line) to `steps/calib_annNN_trialNNNN.png` and the window (`RunCallback.on_calibration_trial`);
  the calibration frames lead the progress movie like IDL's.
- Reduction: `rotate_ccw` now treats NaN neighbours as 0 in the bilinear stencil (`klip.ROT_NAN_MODE =
  "zero"`), which is what IDL `rot(/interp)` does on the production images: the 1–2 px rim of the padded
  KLIP zone is damped like IDL's instead of a noisy few-frame ring (rim std 0.027 → 0.007 vs IDL 0.006 at
  r 21–22 px on eval 1826).  Images inside the zone are unchanged; scores move by a few % because the
  matched-filter noise apertures near the outer sources reached into the rim.  `"propagate"` restores the
  strict semantics.
- Display: no annulus-edge circles on the image cells (IDL has none), injected-PSF square uses the image
  colour map, panel 17 × 8.6 in (946 px at 110 dpi, fits 1080p with menu bar and dock), rows shifted up,
  no toolbar under the live window.
- Production launcher: `scripts/run_near2_production.sh` and `notebooks/near2_production_run.ipynb` run the
  IDL `run_20260906_173000` protocol from a terminal / Jupyter (docs/RUNNING.md); `--run-dir` defaults to
  `<root>/comb/opt/run_YYYYMMDD_HHMMSS` (IDL layout).
- Parallelism: `--workers auto` (default) uses every core — forked worker processes sharing the loaded data
  (`klip_tpe.parallel.ProcessPool`, the IDL bridges; `--pool threads` for the single-process version),
  injected and clean reductions concurrent, partitions mapped onto the workers, the remainder as per-target
  threads inside `klip_annular` (`KLIPParams.threads`), BLAS pinned to one thread per worker (threadpoolctl).
- Validation checkpoints after every trial (`val_candNN_trials.pkl`) and resumes mid-candidate.
- Live/step display redrawn to the IDL `near2m_show` layout (`render_step(style="idl")`, default): black
  live window, 5+5 image/S-N cells with `raw/corr` per-source labels and the stitched cells, convergence
  trace with SMA20/50 + rotated S/N histogram, KLIP-FM and injected-PSF squares, night inclusion, SNR=5
  contrast with the FM curve dashed, BEST/TEST parameter vectors, elapsed/ETA, night-effect panels and the
  scatter corner on the right; a white snapshot (`annulusNN/step_display_white.png`) at annulus end.
  The previous layout is `style="classic"`.  Runs now save per-eval image crops
  (`annulusNN/evals/evalNNNN_{inj,clean}.fits.gz`, `RunConfig.save_eval_images`, like IDL's
  `evalNNNN_score_inj.fits.gz`) so `render_steps` rebuilds complete frames post hoc; `fm_preview`
  (live KLIP-FM at each new best) is now on by default (`--no-fm-preview`); the annulus-end hook
  writes all books (importance / paracoord / rank / slice / verify / products) and survives a resume.
- Display parity with the IDL figure set: `plot_annulus_books` now also writes `importance.pdf`
  (η² parameter importance), `paracoord.pdf`, `rank.pdf`, `slice.pdf`, `products.pdf` (final images /
  S/N maps / stitches / per-partition winners) and the verify books `verify_limits.pdf`,
  `verify_subsets_inj.pdf` (recomputed from the saved partition stacks).  IDL↔Python product mapping
  and side-by-side sheets: `KLIP-TPE/idl_vs_python/displays/`.
- `klip-tpe compare` / `klip_tpe.idl_compare`: live incremental comparison against a running IDL run.

## 0.1.0 — 2026-09-11 (first shared version)
- Port of the IDL `optimize_near_2_tpe` / `reduce_near_2` optimizer: TPE (univariate default,
  `pbest`=0, `blocks` option), calibration → search → validation protocol, feasibility projections,
  KLIP/ADI/RDI reference reducer with KLIP-FM, injection models, Mawet small-sample metric, products
  (contrast curve, FM cross-check, stitching, S/N maps), verification stack (verify / param_verify /
  candidates), live display + movies, checkpoint / resume at any phase, `extend`, `opt_width`, scan k-modes.
- Instrument adapters: VLT/VISIR NEAR (`instruments/near.py`), LBTI/NOMIC via pyNOMIC
  (`instruments/nomic.py`).
- PSF-subtraction backends: pyKLIP, VIP; spaceKLIP/JWST ingestion; custom-pipeline wrappers
  (`FunctionReducer`, `ExternalReducer`).
- Cross-validation against IDL documented in the (internal) IDL findings notes (incl. the `parstr` frame-selection
  bug found in the IDL production code, now fixed there).
