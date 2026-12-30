# test_model_cache.py
# Created: 2026-07-07
# Author: Isaac Travers
#
# Tests for model cache path planning in the MARP Inference Worker.
# This file verifies deterministic cache keys and artifact paths before real
# model downloading and hash verification are implemented.

# Model cache utilities are tested directly because they define local paths.
from marp_inference_worker.models import model_cache

# ModelSpec validates representative model metadata used by cache planning.
from marp_inference_worker.models.model_spec import ModelSpec

# Path is used to create temporary local model artifact files in tests.
from pathlib import Path

# UUID creates unique model IDs so cache tests do not reuse prior artifacts.
from uuid import uuid4
import hashlib
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread


# test_cache_key_uses_model_id_without_hash()
# Verifies that model ID is used as the cache key when no hash is available.
# Inputs: none.
# Output: pytest pass/fail result based on computed cache key.
# Use this to protect early cache behavior for models without hashes.
def test_cache_key_uses_model_id_without_hash() -> None:

    # Create a model spec that represents an artifact without a hash.
    model_spec = ModelSpec(
        model_id="demo_yolo",
        engine="ultralytics",
        model_arch="yolo11",
        task="detect",
        artifact={
            "url": "https://model-server/models/demo_yolo.pt",
            "format": "ultralytics_pt",
            "sha256": None,
        },
    )

    # Confirm the cache key falls back to the model ID.
    assert model_cache.get_cache_key(model_spec) == "demo_yolo"


# test_cache_key_uses_hash_when_present()
# Verifies that the artifact hash becomes part of the cache key when present.
# Inputs: none.
# Output: pytest pass/fail result based on computed cache key.
# Use this to prevent different model artifacts from colliding in cache.
def test_cache_key_uses_hash_when_present() -> None:

    # Create a model spec that includes a fake artifact hash.
    model_spec = ModelSpec(
        model_id="demo_yolo",
        engine="ultralytics",
        model_arch="yolo11",
        task="detect",
        artifact={
            "url": "https://model-server/models/demo_yolo.pt",
            "format": "ultralytics_pt",
            "sha256": "abc123",
        },
    )

    # Confirm the cache key includes both model identity and artifact hash.
    assert model_cache.get_cache_key(model_spec) == "demo_yolo_abc123"


# test_artifact_cache_path_uses_cache_root_key_and_filename()
# Verifies that artifact paths are built under models/cache.
# Inputs: none.
# Output: pytest pass/fail result based on computed path suffix.
# Use this to protect the local artifact cache layout.
def test_artifact_cache_path_uses_cache_root_key_and_filename() -> None:

    # Create a model spec with a URL filename that should become the local filename.
    model_spec = ModelSpec(
        model_id="demo_yolo",
        engine="ultralytics",
        model_arch="yolo11",
        task="detect",
        artifact={
            "url": "https://model-server/models/demo_yolo.pt",
            "format": "ultralytics_pt",
            "sha256": None,
        },
    )

    # Compute the local cache path for the artifact.
    artifact_path = model_cache.get_artifact_cache_path(model_spec)

    # Confirm the path points into the expected cache location.
    assert artifact_path.parts[-4:] == ("models", "cache", "demo_yolo", "demo_yolo.pt")


# test_is_remote_url_detects_http_urls()
# Verifies that only HTTP and HTTPS locators are treated as remote URLs.
# Inputs: none.
# Output: pytest pass/fail result based on URL classification.
# Use this to protect local-file versus remote-download behavior.
def test_is_remote_url_detects_http_urls() -> None:

    # Confirm HTTP and HTTPS locators are treated as remote model artifacts.
    assert model_cache.is_remote_url("http://model-server/demo.pt") is True
    assert model_cache.is_remote_url("https://model-server/demo.pt") is True

    # Confirm local paths are not treated as remote model artifacts.
    assert model_cache.is_remote_url("test_models/demo.pt") is False
    assert model_cache.is_remote_url("C:\\models\\demo.pt") is False


# test_local_artifact_is_copied_into_cache()
# Verifies that a local artifact path is copied into the model cache.
# Inputs: temporary pytest directory.
# Output: pytest pass/fail result based on copied file existence and cache action.
# Use this to test local development model loading without a model server.
def test_local_artifact_is_copied_into_cache(tmp_path: Path) -> None:

    # Create a temporary local artifact file to act like a staged model.
    source_model_path = tmp_path / "demo_mock.pt"
    source_model_path.write_bytes(b"fake model bytes")

    # Create a unique model ID so this test does not reuse cache from prior runs.
    model_id = f"demo_mock_local_test_{uuid4().hex}"

    # Create a model spec that points artifact.url at the local file.
    model_spec = ModelSpec(
        model_id=model_id,
        engine="mock",
        model_arch="mock_detector",
        task="detect",
        artifact={
            "url": str(source_model_path),
            "format": "mock",
            "sha256": None,
        },
    )

    # Ensure the artifact is present in the worker cache.
    cache_state = model_cache.ensure_artifact_cached(model_spec)

    # Confirm the local file path was copied instead of downloaded.
    assert cache_state["cache_action"] == "copied"

    # Confirm the artifact is now reported as cached.
    assert cache_state["is_cached"] is True

    # Confirm the copied artifact exists at the reported cache path.
    assert Path(cache_state["artifact_path"]).is_file()

    # Confirm the cached file contains the expected bytes.
    assert Path(cache_state["artifact_path"]).read_bytes() == b"fake model bytes"


def test_authenticated_download_is_verified_then_reused(tmp_path: Path, monkeypatch) -> None:
    payload = b"served model bytes"
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, _format, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(model_cache, "_CACHE_ROOT", tmp_path / "cache")

    try:
        spec = ModelSpec(
            model_id=f"served-{uuid4().hex}",
            engine="mock",
            model_arch="mock",
            task="detect",
            artifact={
                "url": f"http://127.0.0.1:{server.server_port}/model.pt",
                "format": "pt",
                "sha256": hashlib.sha256(payload).hexdigest(),
            },
        )
        headers = {"Authorization": "Bearer worker-test-token"}
        first = model_cache.ensure_artifact_cached(spec, request_headers=headers)
        second = model_cache.ensure_artifact_cached(spec, request_headers=headers)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert requests == ["Bearer worker-test-token"]
    assert first["cache_action"] == "downloaded"
    assert second["cache_action"] == "cached"
    assert Path(second["artifact_path"]).read_bytes() == payload


# test_a_second_version_finds_the_model_the_first_one_cached()
# Verifies #86: the cache belongs to the worker, not to the version that is running.
# Inputs: monkeypatch and tmp_path. Output: pytest pass/fail result.
# Each version runs from its own folder, which is what the old relative path followed.
def test_a_second_version_finds_the_model_the_first_one_cached(monkeypatch, tmp_path) -> None:

    source = tmp_path / "model.pt"
    source.write_bytes(b"weights")
    spec = ModelSpec(
        model_id="243", engine="ultralytics", model_arch="yolo11", task="detect",
        artifact={"url": str(source), "format": "pt", "sha256": hashlib.sha256(b"weights").hexdigest()},
    )
    monkeypatch.setenv("MARP_WORKER_STATE_DIR", str(tmp_path / "state"))

    actions = []
    for version in ("0.1.39", "0.1.40"):
        folder = tmp_path / "versions" / version
        folder.mkdir(parents=True)
        monkeypatch.chdir(folder)
        actions.append(model_cache.ensure_artifact_cached(spec)["cache_action"])

    assert actions == ["copied", "cached"]
    assert not (tmp_path / "versions" / "0.1.40" / "models").exists()


# test_models_left_inside_old_versions_are_moved_or_removed()
# Verifies the copies earlier versions kept are reclaimed.
# Inputs: monkeypatch and tmp_path. Output: pytest pass/fail result.
def test_models_left_inside_old_versions_are_moved_or_removed(monkeypatch, tmp_path) -> None:

    monkeypatch.setenv("MARP_WORKER_STATE_DIR", str(tmp_path / "state"))
    for version, model in (("0.1.4", "a"), ("0.1.5", "a"), ("0.1.5", "b")):
        folder = tmp_path / "versions" / version / "runtime" / "Scripts" / "models" / "cache" / model
        folder.mkdir(parents=True)
        (folder / "model.pt").write_bytes(b"weights")

    assert model_cache.adopt_version_caches(tmp_path / "versions") == 2
    assert sorted(p.name for p in (tmp_path / "state" / "models").iterdir()) == ["a", "b"]
    assert not list((tmp_path / "versions").glob("*/runtime/Scripts/models/cache/*"))


# test_the_models_used_longest_ago_go_first_when_the_cache_is_full()
# Verifies the cache stays within its limit and keeps the model just asked for.
# Inputs: monkeypatch and tmp_path. Output: pytest pass/fail result.
def test_the_models_used_longest_ago_go_first_when_the_cache_is_full(monkeypatch, tmp_path) -> None:

    monkeypatch.setenv("MARP_WORKER_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(model_cache, "_CACHE_LIMIT_BYTES", 250)
    for age, model in enumerate(("oldest", "older", "newest")):
        folder = tmp_path / "models" / model
        folder.mkdir(parents=True)
        (folder / "model.pt").write_bytes(b"x" * 100)
        os.utime(folder / "model.pt", (1000 + age, 1000 + age))

    assert model_cache.trim_cache(keep="oldest") == 1
    assert sorted(p.name for p in (tmp_path / "models").iterdir()) == ["newest", "oldest"]
    assert model_cache.cache_report() == {"bytes": 200, "models": 2}
