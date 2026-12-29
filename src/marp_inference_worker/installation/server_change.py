# File: server_change.py
# Created: 2026-12-24
# Author: Isaac Travers
#
# Points an installed worker at a different MARP server. The address goes into
# the install's config.json, where the launcher reads it on every start, and the
# worker then exits so the launcher starts it again on the new server. There it
# joins by itself (worker_main.join_until_joined), so nobody handles a token.
#
# Belongs here: the change of address and the restart request. Not here: joining,
# which is activation.py's, or starting processes, which is the launcher's.

# Standard library: reading and writing the config, and the delayed exit.
import json
import os
import threading
from pathlib import Path
from urllib.parse import urlparse


# The exit code the launcher reads as "start me again", shared with updates.
RESTART_EXIT_CODE = 75

# How long the worker waits before exiting, so the tray hears its answer first.
_EXIT_DELAY_S = 1.0


# install_root()
# The installed worker's folder: where config.json and the state folder live.
# Inputs: none. Output: the folder, from the launcher's environment or the default.
def install_root() -> Path:

    local_app_data = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    return Path(os.environ.get("MARP_WORKER_INSTALL_ROOT") or local_app_data / "MARP" / "Worker")


# restart_flag()
# The file that tells the launcher an exit is a restart, not the end.
# Inputs: the install folder. Output: the flag's path, inside the state folder.
def restart_flag(root: Path) -> Path:

    state_dir = Path(os.environ.get("MARP_WORKER_STATE_DIR") or root / "state")
    return state_dir / "restart-requested"


# normalise_server()
# Checks an address someone typed and puts it in the form the worker uses.
# Inputs: the typed address. Output: scheme, host and port, no trailing slash.
# Raises ValueError for anything that is not an http or https address.
def normalise_server(text: str) -> str:

    value = (text or "").strip()
    # A bare host and port is the common thing to type; MARP serves https.
    if value and "://" not in value:
        value = f"https://{value}"
    # Checked before the trailing slash goes, so "https://" alone is not a host.
    address = urlparse(value)
    if address.scheme not in {"http", "https"} or not address.hostname:
        raise ValueError("The server address must look like https://host:port.")
    return value.rstrip("/")


# current_server()
# The server this install is set to work for.
# Inputs: none. Output: the address in config.json, or None when not installed.
def current_server() -> str | None:

    try:
        config = json.loads((install_root() / "config.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return config.get("coordinator_url")


# change_server()
# Saves a new server address and restarts the worker onto it.
# Inputs: the typed address. Output: what was saved, for the caller to show.
# Raises ValueError for a bad address and FileNotFoundError outside an install,
# where there is no launcher to start the worker again.
def change_server(text: str) -> dict[str, object]:

    url = normalise_server(text)
    root = install_root()
    config_path = root / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError("This worker is not an installed one, so there is no config.json to change.")

    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    previous = config.get("coordinator_url")
    config["coordinator_url"] = url
    # Written beside and swapped in, so a crash never leaves half a config.
    temporary = config_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(config, indent=2), encoding="utf-8")
    temporary.replace(config_path)

    flag = restart_flag(root)
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.write_text(url, encoding="utf-8")

    # Exit after answering: the launcher sees the flag and starts the worker again.
    threading.Timer(_EXIT_DELAY_S, os._exit, args=(RESTART_EXIT_CODE,)).start()
    return {"coordinator_url": url, "previous": previous, "restarting": True}
