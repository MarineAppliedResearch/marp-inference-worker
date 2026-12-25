# File: test_joining.py
# Created: 2026-12-24
# Author: Isaac Travers
#
# Tests for joining a MARP server with no activation code and for pointing an
# installed worker at a different server. Isaac, 2026-12-24: workers are given
# to people to run, so nobody should have to handle a token, and the server must
# be changeable. No network: the HTTP call and the exit are replaced.
#
# Belongs here: activation without a code, when a worker must join again, and the
# server change. Not here: the coordinator's side, which marp-api tests.

# Standard library: reading what the code wrote.
import json
from pathlib import Path

# pytest for the raised errors.
import pytest


# _fake_post()
# Replaces the activation's HTTP call, recording what was sent.
# Inputs: the activation module and a dict to fill. Output: none.
def _fake_post(monkeypatch, activation, sent: dict) -> None:

    class _Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"worker_id": 7, "credential": "svc_x", "token_prefix": "svc_x"}

    def _post(url, json=None, timeout=None):
        sent["url"] = url
        sent["body"] = json
        return _Response()

    monkeypatch.setattr(activation.httpx, "post", _post)
    monkeypatch.setattr(activation.server_trust, "apply", lambda *a, **k: None)
    # Writes a real file, so needs_activation sees a credential afterwards.
    monkeypatch.setattr(activation.credential_store, "save", lambda path, value: Path(path).write_text(value))


# test_a_worker_joins_with_no_code_and_remembers_the_server()
# Verifies an open join sends no code and records which server it joined.
def test_a_worker_joins_with_no_code_and_remembers_the_server(tmp_path, monkeypatch) -> None:

    from marp_inference_worker.installation import activation

    sent = {}
    _fake_post(monkeypatch, activation, sent)
    activation.activate("https://marp.example:3001/", None, tmp_path)

    assert sent["url"] == "https://marp.example:3001/api/v2/gpu/workers/activate"
    assert "activation_code" not in sent["body"]
    assert activation.server_path(tmp_path).read_text(encoding="utf-8") == "https://marp.example:3001"


# test_a_code_is_still_sent_when_there_is_one()
# Verifies an installer built with a code still uses it.
def test_a_code_is_still_sent_when_there_is_one(tmp_path, monkeypatch) -> None:

    from marp_inference_worker.installation import activation

    sent = {}
    _fake_post(monkeypatch, activation, sent)
    activation.activate("https://marp.example:3001", "abc123", tmp_path)

    assert sent["body"]["activation_code"] == "abc123"


# test_a_worker_joins_again_only_for_a_different_server()
# Verifies when a worker must join before it can work.
#
# No credential: join. A credential for this server: do not. A credential for
# another server: join that one. A credential from before servers were recorded
# counts as this server's, so an update does not join again for nothing.
def test_a_worker_joins_again_only_for_a_different_server(tmp_path) -> None:

    from marp_inference_worker.installation import activation

    assert activation.needs_activation("https://a:3001", tmp_path)
    activation.credential_path(tmp_path).write_text("svc_x")
    assert not activation.needs_activation("https://a:3001", tmp_path)
    activation.server_path(tmp_path).write_text("https://a:3001")
    assert not activation.needs_activation("https://a:3001/", tmp_path)
    assert activation.needs_activation("https://b:3001", tmp_path)


# test_join_until_joined_waits_for_a_server_that_is_not_up()
# Verifies a refused join is retried, not the end of the worker.
def test_join_until_joined_waits_for_a_server_that_is_not_up(tmp_path, monkeypatch) -> None:

    from marp_inference_worker import worker_main
    from marp_inference_worker.installation import activation

    tries = []

    def _activate(url, code, state_dir):
        tries.append(code)
        if len(tries) < 3:
            raise ConnectionError("refused")
        activation.credential_path(state_dir).write_text("svc_x")
        activation.server_path(state_dir).write_text(url)
        return {"worker_id": "7", "token_prefix": "svc_x"}

    monkeypatch.setattr(activation, "activate", _activate)
    worker_main.join_until_joined("https://a:3001", tmp_path, wait_s=0)

    assert tries == [None, None, None]


# test_a_typed_address_is_checked_and_tidied()
# Verifies the address someone types in the tray.
def test_a_typed_address_is_checked_and_tidied() -> None:

    from marp_inference_worker.installation.server_change import normalise_server

    assert normalise_server(" https://marp.example:3001/ ") == "https://marp.example:3001"
    # A bare host and port is the usual thing to type; MARP serves https.
    assert normalise_server("10.0.0.5:3001") == "https://10.0.0.5:3001"
    for bad in ("", "ftp://x", "https://"):
        with pytest.raises(ValueError):
            normalise_server(bad)


# test_changing_server_saves_it_and_asks_the_launcher_to_restart()
# Verifies the change writes config.json and the restart flag, then exits with 75.
def test_changing_server_saves_it_and_asks_the_launcher_to_restart(tmp_path, monkeypatch) -> None:

    from marp_inference_worker.installation import server_change

    (tmp_path / "config.json").write_text(json.dumps({"coordinator_url": "https://localhost:3001", "screen": "window"}))
    monkeypatch.setenv("MARP_WORKER_INSTALL_ROOT", str(tmp_path))
    monkeypatch.delenv("MARP_WORKER_STATE_DIR", raising=False)
    timers = []

    class _Timer:
        def __init__(self, delay, function, args=()):
            timers.append((function, args))

        def start(self):
            return None

    monkeypatch.setattr(server_change.threading, "Timer", _Timer)
    result = server_change.change_server("marp.example:3001")

    assert result == {"coordinator_url": "https://marp.example:3001", "previous": "https://localhost:3001", "restarting": True}
    config = json.loads((tmp_path / "config.json").read_text())
    assert config == {"coordinator_url": "https://marp.example:3001", "screen": "window"}
    assert (tmp_path / "state" / "restart-requested").is_file()
    assert timers[0][1] == (server_change.RESTART_EXIT_CODE,)


# test_changing_server_outside_an_install_is_refused()
# Verifies a worker run from source, with no config.json, says so rather than half-changing.
def test_changing_server_outside_an_install_is_refused(tmp_path, monkeypatch) -> None:

    from marp_inference_worker.installation import server_change

    monkeypatch.setenv("MARP_WORKER_INSTALL_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        server_change.change_server("https://marp.example:3001")
