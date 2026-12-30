# child_main.py
# Created: 2026-09-09
# Author: Isaac Travers
#
# Job child process entry point for the MARP Inference Worker.
# One job runs in one child process pinned to one GPU slot (R6). This file is
# that process: it reads the job it was given, sets the runtime environment for
# it, builds the context, preflights and runs the engine, then reports the
# outcome on stdout as a final event.
#
# A separate process rather than a thread, for three reasons that all cost time
# to learn the hard way: a CUDA out-of-memory or a driver fault takes the process
# down and not the worker; Ultralytics sets global state and re-execs itself for
# multi-GPU; and killing a job is only actually possible if it owns a process.
#
# This process talks to nobody. Every event goes to stdout and the parent decides
# what reaches MARP.

# json reads the envelope and writes the terminal event.
import json

# os sets the per-job Ultralytics environment variables.
import os

# sys reads the arguments and writes the final event.
import sys

# traceback captures a failure in a form worth reporting.
import traceback

# Path types the envelope and workspace paths.
from pathlib import Path

# Any types the loaded envelope.
from typing import Any


# main()
# Runs one job and reports its outcome.
# Inputs: argv[1] is the path to the job envelope JSON written by the parent.
# Output: process exit code -- 0 for success or a clean stop, 1 for a failure.
# Use this only through the parent's subprocess launch; it is not a CLI.
def main(argv: list[str]) -> int:

    # The parent always passes exactly one argument.
    if len(argv) < 2:
        sys.stderr.write("usage: child_main.py <envelope.json>\n")
        return 2

    # Read the job the parent wrote out. A file rather than an argument because
    # a spec with a long params mapping would exceed the command-line limit on
    # Windows, and because a token must never appear in a process listing.
    envelope_path = Path(argv[1])
    envelope: dict[str, Any] = json.loads(envelope_path.read_text(encoding="utf-8"))

    # The workspace this job owns, and the file the parent creates to stop it.
    workspace = Path(envelope["workspace"])
    stop_file = Path(envelope["stop_file"])

    # A worker started before #57 writes no pause file into the envelope. Fall
    # back to the conventional name beside the stop file rather than failing:
    # an envelope is written by the same version that reads it, but a job that
    # survives an update should not die on a missing key.
    pause_file = Path(envelope.get("pause_file") or stop_file.with_name("PAUSE"))
    spec = envelope["spec"]

    # The event channel is taken before anything can print, so nothing a
    # library writes to stdout can land in the middle of it (#277).
    events = _separate_events_from_console(workspace)

    # Set Ultralytics' runtime environment before anything imports it. This is
    # the worker's decision and not the engine's (R16), and it has to happen
    # before the first ultralytics import because the library reads these at
    # import time and caches them.
    _apply_ultralytics_environment(workspace)

    # Imported after the environment is set, for the reason above.
    from marp_inference_worker.engines import engine_registry
    from marp_inference_worker.engines.base_engine import JobUnrunnable
    from marp_inference_worker.jobs.context import ChildJobContext

    # Build the context the engine sees. It is the whole boundary: the engine
    # gets these six calls and no way to reach the coordinator.
    ctx = ChildJobContext(
        params=spec.get("params") or {},
        checkpoint_dir=workspace / "work",
        stop_file=stop_file,
        pause_file=pause_file,
        resume_from=None,
        stream=events,
    )

    # A useful total and phase exist before preflight or the first decoded frame.
    frame_range = spec.get("range") or {}
    start_frame = int(frame_range.get("start_frame", 0))
    end_frame = int(frame_range.get("end_frame", start_frame))
    ctx.report_progress(0, max(0, end_frame - start_frame), "frames", phase="starting")

    # A training job's window, there from the start so a long dataset fetch shows too (#83).
    training_watch = None

    try:
        if _is_training(engine_registry, str(spec["engine"])):
            from marp_inference_worker.watch.training import TrainingWatch

            training_watch = TrainingWatch(spec, workspace, lambda message: ctx.log(message, level="warning"))
            ctx.on_event = training_watch.heard
            training_watch.start()

        # A training job's dataset is fetched here, in the job's own process, so
        # the runner keeps heartbeating everything on the machine while it runs
        # and the transfer is cancellable like any other part of the job (A8).
        _fetch_dataset_if_named(ctx, spec)

        # Resolve the engine by name. A frame-only engine is refused here.
        engine = engine_registry.get_job_engine(str(spec["engine"]))

        # Preflight before any work. A job this machine cannot run fails now,
        # with a reason, instead of starting and dying (R14).
        engine.preflight(spec)

        # Run it. The engine returns a small summary; bulk results were handed
        # over through ctx.publish_artifact().
        summary = engine.run(ctx, spec)

        # A stop that the engine noticed and unwound from is a cancellation, not
        # a success. The engine says which by setting stopped_early.
        outcome = "cancelled" if summary.get("stopped_early") else "succeeded"
        _emit_terminal(ctx, outcome, {"summary": summary})
        return 0

    except _FetchStopped:
        # Stopped while the dataset was still arriving (MARP_API#319): reported as a
        # stop, which the parent turns into `yielded` when a yield was asked for. What
        # arrived stays on disk, and the next attempt resumes the download from it.
        _emit_terminal(ctx, "cancelled", {"summary": {"stopped_early": True, "stopped_during": "fetching_dataset"}})
        return 0

    except JobUnrunnable as error:
        # A refusal is a clean, informative failure and is reported as one.
        _emit_terminal(
            ctx,
            "failed",
            {"reason": "unrunnable", "message": str(error)},
        )
        return 1

    except Exception as error:
        # Anything else is reported with its traceback, verbatim. A job that
        # died has to say how; a summarized failure cannot be diagnosed.
        _emit_terminal(
            ctx,
            "failed",
            {
                "reason": "exception",
                "message": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            },
        )
        return 1

    finally:
        if training_watch is not None:
            ctx.on_event = None
            training_watch.close()


# _is_training()
# Whether an engine trains models rather than running them.
# Inputs: the engine registry and the engine's name.
# Output: True for a training engine; False for any other, or one that is not known.
def _is_training(engine_registry: Any, name: str) -> bool:

    try:
        return engine_registry.get_job_engine(name).describe().get("kind") == "training"
    except Exception:
        # An unknown engine is refused below, with the reason.
        return False


# _FetchStopped
# Raised out of the download when the parent asks the job to stop (MARP_API#319).
# A dataset can take twenty minutes to arrive, and nothing checked the stop file
# until training began, so Pause now during a fetch waited for the 60 s kill.
class _FetchStopped(Exception):
    pass


# _fetch_dataset_if_named()
# Puts the job's dataset on local disk and tells the engine where it is.
# Inputs: the job context and the spec mapping, which is modified in place.
# Output: none.
# Use this before preflight, so an engine always receives a local path and never
# a locator -- the same contract model weights already have.
#
# **The credential comes from the environment and is taken out of it.** The
# parent puts it there rather than in `envelope.json`, because a job workspace is
# never deleted (#65) and a token written into one would outlive the job on a
# volunteer's machine. Popping it means it is not inherited by anything this
# process goes on to start, which for a training job is Ultralytics.
def _fetch_dataset_if_named(ctx: Any, spec: dict[str, Any]) -> None:

    params = spec.setdefault("params", {})
    url = params.get("dataset_url")
    if not url:
        return

    # Imported here so a worker that never trains never pays for it.
    from marp_inference_worker.training import ensure_dataset

    token = os.environ.pop("MARP_FETCH_TOKEN", None)
    headers = {"Authorization": f"Bearer {token}"} if token else None

    # Reported in bytes: a four gigabyte fetch is a real part of the job's
    # duration, and a volunteer watching a worker that says nothing for twenty
    # minutes has no way to tell it apart from one that has hung.
    def on_progress(received: int, total: int | None) -> None:
        ctx.report_progress(received, total, "bytes", phase="fetching_dataset")

        # Checked on every chunk; `should_stop` rate-limits its own file check.
        if ctx.should_stop():
            raise _FetchStopped()

    ctx.report_progress(0, None, "bytes", phase="fetching_dataset")
    result = ensure_dataset(
        url=str(url),
        sha256=str(params["dataset_sha256"]),
        cache_root=Path(str(params["dataset_cache"])),
        headers=headers,
        on_progress=on_progress,
        size_bytes=params.get("dataset_size_bytes"),
        keep_free_bytes=params.get("dataset_keep_free_bytes"),
    )

    # Only set when the dataset actually has one. A classification archive does
    # not, and setting the key to the string "None" would make the engine test
    # a path that cannot exist rather than simply not finding the key.
    if result["data_yaml"] is not None:
        params["data_yaml"] = str(result["data_yaml"])
    params["dataset_path"] = str(result["path"])
    ctx.log(
        f"dataset ready at {result['path']}"
        + ("" if result["fetched"] else " (already on this machine)")
    )


# _separate_events_from_console()
# Gives the job's events a channel of their own, and sends console output to a file.
# Inputs: the job's workspace directory.
# Output: a text stream on the parent's pipe, for the job context to write to.
# Use this once, first thing in the child, before anything can print.
#
# **stdout was the event channel and Ultralytics' console as well.** Its training
# bar is redrawn on stdout with a carriage return and never a newline, so every
# event written mid-epoch landed on the end of a bar line, failed to parse in
# the parent, and was dropped as stray output. Job 21956 wrote about 66,000
# per-batch samples and the coordinator received 101 -- the ones that happened
# to follow a newline (MARP_API#277, #295).
#
# The pipe is kept on a private duplicate of the descriptor, and descriptor 1
# itself is pointed at `console.log`, so a C extension or a subprocess writing
# to fd 1 cannot reach the channel either. The console is kept rather than
# discarded: it is what a person debugging a run on the machine would read.
def _separate_events_from_console(workspace: Path) -> Any:

    sys.stdout.flush()

    # Line buffered, so each event reaches the parent when it is written.
    events = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)

    workspace.mkdir(parents=True, exist_ok=True)
    console = open(workspace / "console.log", "a", encoding="utf-8", errors="replace", buffering=1)

    os.dup2(console.fileno(), sys.stdout.fileno())
    sys.stdout = console

    return events


# _apply_ultralytics_environment()
# Sets the Ultralytics runtime environment for this job.
# Inputs: the job's workspace directory.
# Output: none.
# Use this before importing ultralytics, and only from the child process.
#
# All three matter. YOLO_OFFLINE stops Ultralytics reaching the network mid-job
# for a font, a version check or a dataset. YOLO_AUTOINSTALL stops it pip
# installing into the running environment, which would change what the next job
# runs against. YOLO_CONFIG_DIR points its settings and cache inside this job's
# own workspace, so two jobs on one machine cannot fight over one settings file.
def _apply_ultralytics_environment(workspace: Path) -> None:

    # A per-job config directory, created before Ultralytics looks for it.
    config_dir = workspace / "ultralytics"
    config_dir.mkdir(parents=True, exist_ok=True)

    # No network, no self-installation, and a private config directory.
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = str(config_dir)

    # The habitat engines build DINOv2 through timm, which reaches Hugging Face unless told
    # not to. Their weights always come from MARP, so the network is never needed.
    os.environ["HF_HUB_OFFLINE"] = "1"


# _emit_terminal()
# Writes the job's final event.
# Inputs: the context, the outcome name, and the outcome payload.
# Output: none.
# Use this on every exit path. The parent reads this event to learn the outcome
# rather than inferring it from the exit code, because an exit code cannot carry
# the reason a job was refused.
def _emit_terminal(ctx: Any, outcome: str, payload: dict[str, Any]) -> None:

    # Delegated to the context, which owns the stream and the sequence numbers.
    ctx.emit_terminal(outcome, payload)


# Entry point guard, so the module can be imported by tests without running.
if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
