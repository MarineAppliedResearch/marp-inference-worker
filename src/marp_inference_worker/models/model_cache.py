# model_cache.py
# Created: 2026-07-11
# Author: Isaac Travers
#
# Model artifact cache for the MARP Inference Worker.
# This file computes deterministic cache paths and ensures model artifacts are
# present locally, complete and correct, before an engine loads them.
#
# The correctness part is the point of this module and was the bug in its first
# version: it computed a sha256 and never compared it to anything, so a truncated
# download, a proxy error page saved as a .pt, or the wrong model entirely would
# be cached under the right name and loaded without complaint. Every path out of
# ensure_artifact_cached() now verifies the hash before returning (R13).
#
# Cache layout, fetching and verification belong here. Engine loading does not.

# hashlib verifies a cached artifact against its expected sha256.
import hashlib

# os reads where the worker keeps its state, and marks a model as just used.
import os

# shutil copies local-file artifacts into the cache.
import shutil

# URL parsing identifies local versus remote artifact locators.
from urllib.parse import urlparse

# Path handles filesystem-safe cache path creation and file checks.
from pathlib import Path

# Callable types the progress hook a fetch reports through (#84).
from typing import Callable

# ModelSpec provides validated artifact metadata and model identity.
from marp_inference_worker.models.model_spec import ModelSpec


# The cache used by a checkout, which has no state directory of its own.
_CACHE_ROOT = Path("models") / "cache"


# How much disk the cache may hold before the models used longest ago are removed.
#
# Nothing used to be removed at all. A model is about 130 MB, so this is every model a
# computer is likely to be given, and a removed one is simply fetched again.
_CACHE_LIMIT_BYTES = 10 * 1000 * 1000 * 1000


# cache_root()
# Where models are cached.
# Inputs: none; reads MARP_WORKER_STATE_DIR.
# Output: a folder every version of an installed worker shares.
#
# It was a path relative to the running version, so every upgrade fetched every model
# again and left the old copies behind (#86).
def cache_root() -> Path:

    state_dir = os.environ.get("MARP_WORKER_STATE_DIR")
    return Path(state_dir) / "models" if state_dir else _CACHE_ROOT


# adopt_version_caches()
# Moves models cached inside old versions into the shared cache.
# Inputs: the folder holding the versions.
# Output: how many models were moved.
# Use this at start. A copy the shared cache already has is removed. Never fatal: a
# model left behind is fetched again, which is what always happened before.
def adopt_version_caches(versions: Path) -> int:

    moved = 0
    root = cache_root()
    for old in versions.glob("*/runtime/Scripts/models/cache/*"):
        try:
            if not old.is_dir():
                continue
            if (root / old.name).exists():
                shutil.rmtree(old)
                continue
            root.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old), str(root / old.name))
            moved += 1
        except OSError:
            continue
    return moved


# _cached_models()
# Every cached model, the one used longest ago first.
# Inputs: none. Output: (last used, bytes, folder) for each.
def _cached_models() -> list[tuple[float, int, Path]]:

    models = []
    try:
        folders = [folder for folder in cache_root().iterdir() if folder.is_dir()]
    except OSError:
        return []
    for folder in folders:
        try:
            files = [file.stat() for file in folder.iterdir() if file.is_file()]
        except OSError:
            continue
        if files:
            models.append((max(f.st_mtime for f in files), sum(f.st_size for f in files), folder))
    return sorted(models, key=lambda model: model[0])


# cache_report()
# How much the model cache holds, for MARP.
# Inputs: none. Output: a JSON-safe mapping.
def cache_report() -> dict[str, int]:

    models = _cached_models()
    return {"bytes": sum(size for _used, size, _folder in models), "models": len(models)}


# trim_cache()
# Removes the models used longest ago until the cache is within its limit.
# Inputs: the cache key that must stay, which is the one just asked for.
# Output: how many were removed.
def trim_cache(keep: str) -> int:

    models = _cached_models()
    held = sum(size for _used, size, _folder in models)
    removed = 0
    for _used, size, folder in models:
        if held <= _CACHE_LIMIT_BYTES:
            break
        if folder.name == keep:
            continue
        try:
            shutil.rmtree(folder)
        except OSError:
            # A job has it open. It goes next time.
            continue
        held -= size
        removed += 1
    return removed


# How long a fetch may stall before it is abandoned, in seconds.
# The first version used urlretrieve with no timeout at all, which on a stalled
# connection hangs the worker indefinitely -- and a worker stuck in a fetch keeps
# its lease alive by heartbeat while doing nothing.
_FETCH_TIMEOUT_S = 60.0


# How many bytes are read at a time when hashing or downloading.
_CHUNK_BYTES = 1024 * 1024


# ArtifactHashMismatch
# Raised when a cached or fetched artifact does not have its expected sha256.
# A distinct type so a caller can tell "the bytes are wrong" apart from "the
# fetch failed", and re-fetch in the first case.
class ArtifactHashMismatch(RuntimeError):
    pass


# compute_sha256()
# Computes a file's sha256 without loading it into memory.
# Inputs: path to the file.
# Output: lower-case hex digest.
# Use this for both verification and identity; model files are large enough that
# reading them whole matters.
def compute_sha256(path: Path) -> str:

    # Stream in chunks so a multi-gigabyte artifact costs one chunk of memory.
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        while True:
            chunk = file_handle.read(_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


# verify_sha256()
# Checks a file against an expected sha256 and raises when it does not match.
# Inputs: path to the file and the expected lower-case hex digest.
# Output: the digest that was computed.
# Use this before any artifact reaches an engine. Comparison is case-insensitive
# because a coordinator may send either case, but nothing else is forgiven.
def verify_sha256(path: Path, expected_sha256: str) -> str:

    # Compute what is actually on disk.
    actual = compute_sha256(path)

    # Mismatch means the bytes are not the model that was asked for.
    if actual.lower() != expected_sha256.lower():
        raise ArtifactHashMismatch(
            f"artifact {path} has sha256 {actual}, expected {expected_sha256}"
        )
    return actual


# get_cache_key()
# Builds a deterministic cache key for a model artifact.
# Inputs: validated ModelSpec object.
# Output: cache key string.
# Use this so different hashes of the same model ID do not collide.
def get_cache_key(model_spec: ModelSpec) -> str:

    # Use the immutable artifact hash when available.
    if model_spec.artifact.sha256:
        return f"{model_spec.model_id}_{model_spec.artifact.sha256}"

    # Fall back to model ID when a hash is not provided.
    return model_spec.model_id


# get_artifact_cache_path()
# Builds the expected local artifact path in the cache.
# Inputs: validated ModelSpec object.
# Output: Path to cached artifact file.
# Use this to keep cache layout stable across route and manager calls.
def get_artifact_cache_path(model_spec: ModelSpec) -> Path:

    # Resolve the model-specific cache subfolder key.
    cache_key = get_cache_key(model_spec)

    # Derive the output filename from the artifact locator.
    artifact_name = Path(urlparse(model_spec.artifact.url).path).name
    if not artifact_name:
        artifact_name = cache_key

    # API resource routes end in `/artifact`, not the host filename. Engines
    # such as Ultralytics select their loader from the local suffix, so retain
    # the format declared in the model spec when the route has no extension.
    if not Path(artifact_name).suffix:
        suffix = ".pt" if model_spec.artifact.format in {"pt", "ultralytics_pt"} else ".bin"
        artifact_name = f"{artifact_name}{suffix}"

    # Return <cache root>/<key>/<artifact_name>.
    return cache_root() / cache_key / artifact_name


# is_remote_url()
# Checks whether an artifact locator should be downloaded over HTTP(S).
# Inputs: artifact locator string.
# Output: True when locator is HTTP/HTTPS, otherwise False.
# Use this to choose download versus local file copy behavior.
def is_remote_url(locator: str) -> bool:

    # Parse locator and classify only HTTP and HTTPS as remote.
    parsed_locator = urlparse(locator)
    return parsed_locator.scheme in {"http", "https"}


# download_artifact()
# Fetches a remote artifact to a local path, with a timeout.
# Inputs: source url and destination path.
# Output: none.
# Use this rather than urlretrieve, which takes no timeout. The download lands
# on a temporary name and is renamed on completion, so an interrupted fetch
# cannot leave a partial file that the next run would find and trust.
def download_artifact(
    url: str,
    destination: Path,
    request_headers: dict[str, str] | None = None,
    on_progress: Callable[[int, int | None], None] | None = None,
) -> None:

    # Imported here because the API process may never fetch anything.
    import httpx

    # Write beside the destination so the rename is on the same filesystem.
    partial_path = destination.with_suffix(destination.suffix + ".partial")

    # Stream to disk; a model file is far too large to hold in memory.
    try:
        with httpx.stream(
            "GET",
            url,
            headers=request_headers,
            timeout=_FETCH_TIMEOUT_S,
            follow_redirects=True,
        ) as response:
            response.raise_for_status()

            # Bytes so far and the whole, for whoever is reporting the fetch
            # (marp-inference-worker#84). Raising from it abandons the download.
            length = response.headers.get("content-length")
            total = int(length) if length and length.isdigit() else None
            done = 0

            with partial_path.open("wb") as file_handle:
                for chunk in response.iter_bytes(_CHUNK_BYTES):
                    file_handle.write(chunk)
                    done += len(chunk)
                    if on_progress is not None:
                        on_progress(done, total)
    except Exception:
        # Leave nothing behind that a later run could mistake for a complete
        # download; the hash check would catch it, but only after wasting a load.
        partial_path.unlink(missing_ok=True)
        raise

    # Only now does the file get its real name.
    partial_path.replace(destination)


# ensure_artifact_cached()
# Ensures a model artifact exists at its cache path and is the right bytes.
# Inputs: validated ModelSpec object.
# Output: cache state dictionary for API responses and manager state.
# Use this before engine load, so engines always receive a local path to an
# artifact whose hash has been checked.
def ensure_artifact_cached(
    model_spec: ModelSpec,
    request_headers: dict[str, str] | None = None,
    on_progress: Callable[[int, int | None], None] | None = None,
) -> dict[str, object]:

    # Compute deterministic cache key and artifact target path.
    cache_key = get_cache_key(model_spec)
    artifact_path = get_artifact_cache_path(model_spec)
    expected_sha256 = model_spec.artifact.sha256

    # Ensure parent cache folders exist before copy/download.
    artifact_path.parent.mkdir(parents=True, exist_ok=True)

    # An already-cached artifact is still verified, not assumed. A file can be
    # truncated by a full disk after it was written, and the cache key contains
    # the hash, so a mismatch here means the file is corrupt rather than stale.
    if artifact_path.is_file():
        verified_sha256 = _verify_if_expected(artifact_path, expected_sha256)

        # Marked as used now, so the models removed for space are the ones nobody needs.
        try:
            os.utime(artifact_path)
        except OSError:
            pass
        return {
            "cache_key": cache_key,
            "artifact_path": str(artifact_path),
            "is_cached": True,
            "cache_action": "cached",
            "sha256": verified_sha256,
            "sha256_verified": expected_sha256 is not None,
        }

    # Fetch or copy the artifact into the cache path.
    if is_remote_url(model_spec.artifact.url):
        download_artifact(
            model_spec.artifact.url,
            artifact_path,
            request_headers=request_headers,
            on_progress=on_progress,
        )
        cache_action = "downloaded"
    else:
        # Copy local artifacts into cache for local development workflows.
        source_path = Path(model_spec.artifact.url)
        if not source_path.is_file():
            raise FileNotFoundError(f"Model artifact does not exist: {source_path}")
        shutil.copy2(source_path, artifact_path)
        cache_action = "copied"

    # Verify what arrived before anything is allowed to load it. On a mismatch
    # the bad file is removed, so a retry re-fetches rather than finding it
    # cached and failing the same way forever.
    try:
        verified_sha256 = _verify_if_expected(artifact_path, expected_sha256)
    except ArtifactHashMismatch:
        artifact_path.unlink(missing_ok=True)
        raise

    # One more model has arrived, so this is when the cache can have grown too big.
    trim_cache(keep=cache_key)

    # Return normalized cache state metadata.
    return {
        "cache_key": cache_key,
        "artifact_path": str(artifact_path),
        "is_cached": artifact_path.is_file(),
        "cache_action": cache_action,
        "sha256": verified_sha256,
        "sha256_verified": expected_sha256 is not None,
    }


# _verify_if_expected()
# Verifies an artifact when a hash was supplied, or just measures it when not.
# Inputs: path to the artifact and the expected digest or None.
# Output: the artifact's sha256.
# Use this so the two return paths above verify identically.
#
# A spec with no sha256 is still hashed, and the digest is returned and reported
# so a caller can see what it got -- but it cannot be verified against anything.
# ModelSpec.artifact.sha256 is optional for the local-development frame routes;
# a job spec's model always carries one, and the job runner requires it.
def _verify_if_expected(path: Path, expected_sha256: str | None) -> str:

    # With an expectation, a mismatch is fatal.
    if expected_sha256:
        return verify_sha256(path, expected_sha256)

    # Without one, report the digest and let the caller decide.
    return compute_sha256(path)
