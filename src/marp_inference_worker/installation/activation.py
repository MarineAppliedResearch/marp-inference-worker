"""One-time installation activation for a Windows worker."""

import getpass
import os
import socket
from pathlib import Path

import httpx

from marp_inference_worker.installation import credential_store, server_trust
from marp_inference_worker.installation.platform_info import current_platform, installed_compute_runtime
from marp_inference_worker.jobs.identity import load_or_create_identity, save_identity
from marp_inference_worker.jobs.worker_state import worker_version


def credential_path(state_dir: Path) -> Path:
    return state_dir / "worker-credential.dpapi"


# server_path()
# Where the address of the server this worker's credential belongs to is kept.
# A credential is one server's: pointed somewhere else, the worker joins again.
def server_path(state_dir: Path) -> Path:
    return state_dir / "activated-server.txt"


# needs_activation()
# Whether this worker has to join the server before it can work for it.
# Inputs: the server's address and the state directory.
# Output: True with no credential, or with one recorded for a different server.
# A credential from before servers were recorded is taken to be this server's,
# so updating a worker does not make it join again for nothing.
def needs_activation(coordinator_url: str, state_dir: Path) -> bool:
    if not credential_path(state_dir).is_file():
        return True
    try:
        recorded = server_path(state_dir).read_text(encoding="utf-8-sig").strip()
    except OSError:
        return False
    return recorded.rstrip("/") != coordinator_url.rstrip("/")


def activate(coordinator_url: str, activation_code: str | None, state_dir: Path) -> dict:
    identity_path = state_dir / "worker-identity.json"
    identity = load_or_create_identity(identity_path)
    # The server's certificate, remembered now when no public authority vouches for it,
    # so this request and every later one trust it (#18).
    server_trust.apply(coordinator_url, state_dir)
    system, architecture = current_platform()
    response = httpx.post(
        f"{coordinator_url.rstrip('/')}/api/v2/gpu/workers/activate",
        # No code joins openly (2026-12-24); an administrator removes a worker that
        # should not be there. A code, when there is one, is still sent and spent.
        json={
            **({"activation_code": activation_code} if activation_code else {}),
            "local_id": identity.local_id,
            "name": socket.gethostname(),
            "platform": system,
            "architecture": architecture,
            "compute_runtime": installed_compute_runtime(),
            "worker_version": worker_version(),
        },
        timeout=30,
    )
    response.raise_for_status()
    result = response.json()
    credential_store.save(credential_path(state_dir), result["credential"])
    identity.worker_id = str(result["worker_id"])
    save_identity(identity_path, identity)
    server_path(state_dir).write_text(coordinator_url.rstrip("/"), encoding="utf-8")
    return {"worker_id": identity.worker_id, "token_prefix": result["token_prefix"]}


def main() -> None:
    coordinator = os.environ.get("MARP_COORDINATOR_URL") or input("MARP API URL: ").strip()
    code = os.environ.pop("MARP_ACTIVATION_CODE", None) or getpass.getpass("Activation code (Enter for none): ") or None
    state_dir = Path(os.environ.get("MARP_WORKER_STATE_DIR") or Path.home() / "AppData" / "Local" / "MARP" / "Worker")
    result = activate(coordinator, code, state_dir)
    print(f"Activated worker {result['worker_id']} ({result['token_prefix']}…)")


if __name__ == "__main__":
    main()
