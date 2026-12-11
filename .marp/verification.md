# Verification — marp-inference-worker#91, resume a training after a crash

## What each test proves

| Requirement | Test | Tier | Proves |
| --- | --- | --- | --- |
| R1 | `test_job_runner.py::test_a_lost_trainings_checkpoint_survives_the_start` | runner, real start sequence (`run_forever`) | The lost attempt's `last.pt` survives the start-up sweep; a checkpoint of a job that was *not* lost, and a plain leftover workspace, are still removed. |
| R1 | `test_local_checkpoint.py::test_the_sweep_keeps_every_checkpoint_of_a_lost_job_and_nothing_else` | unit | Kept by job: an earlier attempt's checkpoint stays when the lost attempt resumed from it and had none of its own. |
| R2 | `test_job_runner.py::test_the_job_back_is_offered_its_checkpoint_and_tidies_it_after` | runner, real child process | A lease for the same job is handed `local_checkpoints` naming the crashed attempt's `last.pt`. |
| R2, R6 | `test_job_runner.py::test_a_different_job_is_not_offered_the_checkpoint` | runner (`_prepare_job_params`) | Another job id gets nothing. |
| R2 | `test_local_checkpoint.py::test_only_the_same_run_of_the_same_job_is_offered` | unit | Different job id, epochs, dataset hash or model hash are not matched. |
| R2 (A5) | `test_local_checkpoint.py::test_a_different_starting_checkpoint_is_a_different_run` | unit | A lease carrying a later ResumeRef is not overtaken by an older local run. |
| R2 | `test_local_checkpoint.py::test_the_newest_checkpoint_comes_first`, `test_nothing_is_offered_without_a_checkpoint_or_a_job_id` | unit | Ordering, and no guess without a checkpoint or a job id. |
| R3, R4 | `test_training_engine.py::test_a_crashed_run_carries_on_from_the_checkpoint_it_left_here` | engine `run()`, stubbed Ultralytics | The local checkpoint wins over the ResumeRef; `train(resume=True, save_dir=<this attempt>)`; the log names "after epoch 21"; through the attached `on_train_start`, the first progress report is 21/30. |
| R3 | `test_training_engine.py::test_a_checkpoint_the_crash_spoilt_is_passed_over` | engine `run()` | Unreadable, finished (`epoch -1`, no optimizer) and at-the-end checkpoints are each skipped with a warning; the next usable one is used. |
| R3, R6 | `test_training_engine.py::test_with_no_usable_checkpoint_a_run_starts_as_it_did_before` | engine `run()` | With nothing usable: the ResumeRef when there is one, otherwise the starting weights with the job's own settings. |
| R3 (A1) | `test_training_engine.py::test_a_real_truncated_checkpoint_is_refused_by_the_real_loader` | engine helper, real torch + real Ultralytics loader | A torch-written checkpoint loads and reports epoch 21; the same file cut in half is refused. |
| R5 | `test_job_runner.py::test_the_job_back_is_offered_its_checkpoint_and_tidies_it_after` | runner, real child | After an accepted success, the earlier attempt's workspace is gone. |
| R5 | `test_job_runner.py::test_a_hand_back_keeps_the_checkpoint_it_was_offered` | runner, real child | After a yield, it stays. |

Everything that already existed in `test_training_engine.py` and `test_job_runner.py`
(the #319 resume tests, the #65 tidying tests) is the R6 regression cover.

## Requirements with no test

- R5's *failed* and *cancelled* outcomes are covered only by sharing the code path with
  *succeeded* (`outcome != "yielded"`); no test drives a failed child with local checkpoints.
- R5's "a workspace whose result is still owed is not removed" guard has no test of its own.

## Edge cases

- Crash during the `last.pt` save: `Path.write_bytes` is not atomic, so the file can be cut
  short. Covered by the real-loader test.
- Crash after the final epoch: `last.pt` has `epoch -1` and no optimizer. Skipped (A6).
- Restarting twice before the job comes back: the second start has no in-flight record, so
  the checkpoint is pruned (A4, known gap, not tested).
- Attempt B resumed from attempt A's checkpoint and crashed before its first epoch: B has
  no `last.pt`; A's is kept because the sweep keeps by job (unit-tested).

## Regression coverage

- #91 itself: the 2026-12-08 restart after 21 of 30 epochs. The R1 runner test fails
  against `develop` with "the lost training's checkpoint was swept away", and the R2 test
  with `KeyError: 'local_checkpoints'` (run on this branch with the source changes stashed).

## Known gaps

- **No real GPU resume.** Nothing here runs Ultralytics' `train(resume=True)` on a real
  checkpoint; the stubbed model only records arguments. That Ultralytics 8.4.145 honours
  `save_dir` on resume was read from its source (`check_resume` override list), and the same
  call is what #319's planned-pause resume already uses on real hardware.
- Different worker gets the job: unchanged behaviour, not tested here (A3).
- Nothing checks that `report_lost_job` is still refused by MARP after the 60 s lease (A7).

## Manual steps

On a machine with a GPU, not this one while a training is being finished by hand:

1. Queue a short training (e.g. 6 epochs, small model) on a machine running this branch.
2. After epoch 2 finishes, kill the worker process tree (Task Manager, or a restart).
   Expected: `state/jobs/<attempt>/work/train/run/weights/last.pt` exists.
3. Start the worker. Expected: `/status` notice "kept 1 job workspace(s) holding a training
   checkpoint to resume from"; the old workspace is still there.
4. Let it lease the job again. Expected: the attempt log says "found this job's checkpoint
   from an earlier attempt on this machine, after epoch 2" and "resumed after epoch 2 of 6";
   MARP's per-epoch rows for the new attempt start at epoch 3.
5. Let it finish. Expected: both workspaces are removed and the final weights are published.

## Walkthrough videos

None.

---

## Results

Run on branch `91-resume-after-crash`, base `origin/develop` at `bf2f81d` (fetched just
before the run), with `.venv312` importing from
`Workspace\MARP\marp-inference-worker\src\marp_inference_worker\__init__.py`.

```
> .venv312\Scripts\python -m pytest tests/test_training_engine.py tests/test_job_runner.py tests/test_local_checkpoint.py -q
........................................................................ [ 42%]
........................................................................ [ 84%]
..........................                                               [100%]
170 passed in 38.07s
```

With the runner and engine changes stashed (tests and `local_checkpoint.py` kept), the new
runner and engine tests fail:

```
E       AssertionError: the lost training's checkpoint was swept away
E       KeyError: 'local_checkpoints'
E       AttributeError: ... training_engine ... has no attribute '_load_checkpoint'
E       AttributeError: module 'marp_inference_worker.engines.training_engine' has no attribute '_resumable_epoch'
```

The whole suite was not run (not asked for; end-of-phase run belongs to the supervisor).
