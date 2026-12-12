---
task: MarineAppliedResearch/marp-inference-worker#91
repos: [marp-inference-worker]
status: verifying
needs: []
---

## Goal

A training that is stopped by a crash, a power cut or a Windows restart carries on from the
last epoch it finished when the restarted worker is given the same job back, instead of
starting again from epoch 1. The per-epoch reports MARP receives carry on from that epoch.
Today only a planned Pause does this (MarineAppliedResearch/MARP_API#319).

## What was found

- **The checkpoint is destroyed at start, before anything could use it.** A job's workspace
  is `state/jobs/<attempt id>/`, one per attempt. At start the worker reports the attempts in
  `in-flight.json` as lost (`report_lost_job()`) and then `_prune_workspaces()` deletes every
  workspace under `jobs/` (#65 R6) -- including the crashed attempt's
  `work/train/run/weights/last.pt`. So even with a resume path, there would be nothing left.
- **The next attempt is a different attempt id**, so it gets a new, empty workspace. The link
  between the two is the job id: every workspace's `envelope.json` records
  `spec.params._job_id`, the model and dataset hashes, the submitter's params and the
  `spec.resume` it was given.
- **The lease is 60 s** (`MARP_API/config/gpu-orchestration.js`). A restart takes longer, so
  MARP has already marked the attempt `abandoned` and re-queued the job by the time the worker
  is back. `publishResult` refuses a result for an abandoned attempt, so the worker cannot
  upload the checkpoint after the fact with the lost report: MARP would not record it. Any
  cross-machine answer needs a MARP_API change.
- **Ultralytics already does the hard part.** `train(resume=True, save_dir=...)` takes a
  `last.pt` from anywhere, continues at `ckpt["epoch"] + 1` with its own `train_args`, and
  writes into the new attempt's folder (`save_dir` is in the resume override list in 8.4.145).
  `_RunState.on_train_start` already reads `trainer.start_epoch`, and `on_epoch_end` numbers
  epochs from `trainer.epoch`, so the per-epoch reports continue at the right number with no
  change -- the same path #319 uses.
- **`last.pt` is not written atomically** (`Path.write_bytes` of the whole checkpoint), so a
  crash during the save leaves a truncated file. A truncated torch zip archive fails to load
  (`PytorchStreamReader ... central directory`). A finished run's `last.pt` has had its
  optimizer stripped and `epoch = -1`; Ultralytics refuses to resume one.
- `JobContext.resume_from` is an unused placeholder ("always None in Milestone 1"). Left
  alone: the ResumeRef path already uses params, and this follows it.

## Requirements

- **R1** -- At start, a workspace that holds a training `last.pt` for a job one of the lost
  attempts belonged to is kept, not pruned. Everything else is pruned as before.
- **R2** -- When a training job is leased, the worker looks for a `last.pt` left on this
  machine by an earlier attempt of the **same job, with the same model, dataset, params and
  starting checkpoint**, and hands it to the engine. Newest first when there is more than one.
- **R3** -- The engine resumes from the first local checkpoint that loads and is part way
  through a run (has an optimizer, `0 <= epoch < epochs - 1`). One that is damaged or finished
  is skipped with a warning; with none usable it falls back to the ResumeRef, then to the
  starting weights -- exactly today's behaviour.
- **R4** -- A run resumed from a local checkpoint reports progress and per-epoch results from
  the epoch it resumed at, and says in its log which checkpoint it resumed from and after which
  epoch.
- **R5** -- When an attempt that was offered local checkpoints ends in anything other than a
  hand-back (succeeded, failed, cancelled) and MARP accepts the result, the workspaces those
  checkpoints came from are removed -- so a checkpoint that breaks a run costs one attempt, not
  all of them, and finished jobs do not leave gigabytes behind.
- **R6** -- Nothing changes for inference jobs, or for a training job with no local checkpoint.

### Follow-up, 2026-12-12: the resumed run lost its best model

Job 1076 crashed after epoch 6, resumed, ran to epoch 14 and **published no weights**: no
epoch after the resume beat epoch 6, so the new attempt's folder never got a `best.pt`, and
`best_weights_path()` looks only there. The worker then deleted both workspaces, so epoch 6
was gone. It also ran 3 epochs past where patience would have stopped it, because
Ultralytics' early-stop counter is not in the checkpoint and restarts from zero.

- **R7** -- A run resumed from a local `last.pt` copies the `best.pt` beside it into its own
  weights folder before training, so the earlier best is still the run's best unless an
  epoch beats it.
- **R8** -- A resumed run's early-stop counter starts from the epoch that best came from, not
  from the resume.
- **R9** -- A succeeded run always hands MARP weights: when there is no `best.pt` at all, the
  final `last.pt` is published as the weights, with a warning saying so.

## Open assumptions

- [ ] **A1 · data-meaning · non-blocking** -- How the worker tells a local `last.pt` belongs to
  this job and is complete. **Recommended:** belongs = the old workspace's `envelope.json` has
  the same `_job_id`, engine, model sha256, dataset sha256, the same value for every param the
  coordinator sent now, and the same `spec.resume` sha256 (or neither had one). Complete = it
  loads with Ultralytics' own loader, carries an optimizer state, and its epoch is part way
  (`0 <= epoch < epochs - 1`). A truncated file fails the load and is skipped. No fallback to
  `best.pt` in this change (it would rescue the rare crash *during* the save; say if wanted).
- [ ] **A2 · cross-repository · non-blocking** -- Upload a checkpoint every epoch so another
  machine can continue? **Recommended: not in this change.** Same-machine resume is what the
  issue asks for and needs no MARP_API change. Uploading after a crash is impossible without
  one (the attempt is `abandoned` before the worker is back, and MARP refuses its result), and
  uploading every epoch would move about 0.5 GB per epoch for a 1280 yolov8x run. If wanted,
  it is a separate piece that needs MARP_API to accept a resume checkpoint mid-attempt.
- [ ] **A3 · behavioural · non-blocking** -- A different worker gets the job. **Recommended:**
  it starts from MARP's ResumeRef if there is one, otherwise from epoch 1 -- today's
  behaviour, unchanged. No affinity is added (that would be MARP_API). This machine keeps its
  checkpoint until it next starts with that job not among its lost attempts, or until an
  attempt of the job ends here (R5).
- [ ] **A4 · destructive / environment · non-blocking** -- R1 is an exception to #65 R6's
  "everything left in `jobs/` goes at start". A kept workspace is about 1 GB for a yolov8x
  1280 run (`last.pt` + `best.pt`). **Recommended:** keep only for jobs named by this start's
  lost attempts, as above. Known gap: if the worker restarts *twice* before it is given the
  job back, the second start no longer has the in-flight record and prunes it.
- [ ] **A5 · behavioural · non-blocking** -- ResumeRef and local checkpoint both present.
  **Recommended:** the local one is only offered when its attempt was started from the *same*
  ResumeRef the new lease carries (or neither had one), which makes it strictly further on.
  A lease carrying a different ResumeRef (a later Pause) wins. If the local checkpoint turns
  out unusable, the engine falls back to the ResumeRef.
- [ ] **A6 · behavioural · non-blocking** -- A crash in the short window after the last epoch
  (final validation, plots, upload) leaves a *finished* `last.pt`. **Recommended:** treated as
  unusable (R3), so that job trains again from the ResumeRef or the start. Publishing the
  finished weights from it instead would be a separate change.
- [ ] **A7 · behavioural · non-blocking · noticed, not changed** -- `report_lost_job()` reports a lost
  attempt as `failed`, but after a restart longer than the 60 s lease MARP has already
  abandoned it and spent an attempt; three crashes exhaust the default budget. Not touched.

## Decisions

- **2026-12-09** -- Local resume is passed as `params["local_checkpoints"]` (a list, newest
  first) alongside the existing `params["resume_checkpoint"]`, so the engine can fall back in
  order. The runner matches by `envelope.json`; only the engine (which already has torch)
  opens a checkpoint.

## Plan

1. `jobs/local_checkpoint.py`: read a workspace's job id and `last.pt`; find matching
   checkpoints for an envelope; say which workspaces to keep at start.
2. `runner.py`: remember lost attempt ids in `report_lost_job()`; keep their jobs'
   checkpoint workspaces in `_prune_workspaces()`; offer matches in `_prepare_job_params()`;
   discard the sources in `_finish_job()` (R5).
3. `training_engine.py`: pick the first usable local checkpoint, else ResumeRef, else fresh;
   say which; `local_checkpoints` is a worker key, not an ignored setting.
4. Tests in `tests/test_local_checkpoint.py`, `tests/test_training_engine.py`,
   `tests/test_job_runner.py`.

## Acceptance criteria

- A workspace left by a crashed training attempt survives the next start; others do not.
- The next lease of that job on this machine trains with `resume=True` from that `last.pt`,
  into the new attempt's own folder, and the first progress report is the resumed epoch.
- A truncated or finished `last.pt` does not fail the job; it trains as it would have today.
- A different job, different settings, or a later ResumeRef never picks up the checkpoint.

## Test plan

See `.marp/verification.md`.

## Status

- **Gate:** verifying
- **Notes:** implemented; targeted tests green (see verification.md). No assumption is blocking; all seven carry a recommendation for the human. Not run on a GPU.
