# MARP Inference Worker

<!-- marp:brand start -->
<!-- Canonical source: MARP/README.md. Do not edit this block in a component repository;
     edit it here and run `marp harness sync`. -->

<p align="center">
  <strong>MARP</strong> is the Marine Analysis and Reporting Platform. It carries an ocean
  survey from the video a dive brings home through to the science: annotation, review,
  machine-learning assistance, processing and reporting, on a platform an organisation
  hosts for itself.
</p>

<p align="center">
  <a href="https://github.com/MarineAppliedResearch/MARP">Umbrella</a> &middot;
  <a href="https://github.com/MarineAppliedResearch/MARP_API">API</a> &middot;
  <a href="https://github.com/MarineAppliedResearch/marp-video-player">Video player</a> &middot;
  <a href="https://github.com/MarineAppliedResearch/marp-inference-worker">Inference worker</a> &middot;
  <a href="https://github.com/MarineAppliedResearch/marp-jellyfin">Video server</a>
</p>
<!-- marp:brand end -->

<p align="center">
  <img alt="Project status" src="https://img.shields.io/badge/status-internal%20production%20%7C%20active%20development-05b9c8">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-service-009688?logo=fastapi&logoColor=white">
  <img alt="GPU" src="https://img.shields.io/badge/GPU-NVIDIA%20or%20CPU-76B900?logo=nvidia&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-a7ec35">
</p>

<table width="100%">
  <tr>
    <td align="center" bgcolor="#03101f">
      <br>
      <img src="assets/marp-logo.png" alt="MARP logo" width="430">
      <br><br>
    </td>
  </tr>
</table>

The MARP Inference Worker turns a computer into a MARP worker. It asks a MARP server for
work, runs machine learning on survey video, and sends back what it finds as it finds it.
It runs on the computers MARE owns and on computers volunteers lend.

## What it does

- **Finds and tracks species** in dive video, with Ultralytics YOLO models and ByteTrack.
- **Classifies habitat** along a dive.
- **Trains models**: detection, segmentation and classification with YOLO, and habitat.
- **Sends results as they are found**, about once a second. If a job is interrupted, the
  next worker carries on from the last frame that was reported.
- **Shows the work** in a window: the video, what was found, and the job, project, dive and
  line it belongs to.
- **Leaves the owner in charge.** A tray icon pauses the work, hides the window, or gives
  the graphics card back at once. On Windows it can also be told to work only while nobody is
  using the computer, or only between set hours.
- **Keeps itself up to date** on Windows. A new version is prepared while the work goes on,
  started between jobs, and undone if it does not start. The version before is then removed.
- **Keeps a log**, and sends it to MARP so that a problem on a computer far away can be
  looked into. "Show the log" in the tray menu opens the folder.

Every call goes out from the worker to the server. Nothing connects in to it, and its own
control page answers only on the computer it runs on.

## What it needs

| | |
|---|---|
| System | Windows 10 or 11, or Linux, 64-bit |
| Graphics card | An NVIDIA card from about the GTX 900 series on. Without one it runs on the processor, which is much slower |
| Driver | `packaging/runtime-variants.json` lists the oldest driver each runtime accepts |

Setup looks at the computer and downloads the runtime that suits it. Nothing has to be
installed first.

## Developing

Python 3.12 is required: `pyproject.toml` sets the range. On Windows one dependency,
`cython-bbox`, is compiled on install and needs the Visual Studio "Desktop development with
C++" workload; on Linux it needs a C compiler.

```powershell
py -3.12 -m venv .venv312
.venv312\Scripts\python -m pip install -e ".[dev]"
.venv312\Scripts\python -m pytest
```

The tests need no graphics card.

To run the worker from a checkout, name the server it should work for:

```powershell
$env:MARP_COORDINATOR_URL = "https://your-marp-server"
.venv312\Scripts\marp-worker --screen window
```

While it runs, `/docs` on its local address describes the control page's routes, and
`/status` says what it is doing.

## Building the installer

`packaging/build-windows.ps1` builds the Windows installer and `packaging/build-linux.sh`
the Linux one. Each script's own header lists what it needs.

## Releasing a version to installed workers

1. Raise `version` in `pyproject.toml` and merge it.
2. On Windows, build the update package and publish it on GitHub:
   `packaging/build-windows.ps1 -UpdatePackageOnly -Development`, then
   `gh release create v0.1.40 <the files in the build's update folder>`
3. Offer it to the workers: open the Workers tab in MARP and press Update every worker.
   `node scripts/approve-worker-release.js 0.1.40` in the MARP_API repository does the same.

Every Windows worker takes it within a minute or so of its running jobs ending. Linux workers
are updated by running a newer installer.

## Finding your way around

| Folder | What is in it |
|---|---|
| `src/marp_inference_worker/jobs` | Asking for work, running it, reporting it |
| `src/marp_inference_worker/engines` | One file for each kind of work |
| `src/marp_inference_worker/tracking`, `reduction` | Turning detections into observations |
| `src/marp_inference_worker/training` | Datasets and habitat training |
| `src/marp_inference_worker/watch` | The window that shows the work |
| `src/marp_inference_worker/installation` | Joining a server, updates, the tray icon |
| `packaging` | The installers, and the runtimes they choose from |
| `src/old_scripts` | Earlier scripts, kept for reference only |

`AGENTS.md` holds the rules for working in this repository.
