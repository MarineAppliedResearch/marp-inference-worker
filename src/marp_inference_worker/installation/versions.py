# versions.py
# Created: 2026-12-29
# Author: Isaac Travers
#
# Removes the versions of the worker that are no longer used.
# Each version is a folder of its own, so that an update can be built while the old one runs
# and undone if the new one does not start. Nothing ever removed the old folders, and a
# computer lent to MARP filled up with them.
#
# What belongs here: which version folders may go. Building one is updater.py's, and
# switching between them is the launcher's.

# json reads which version is active.
import json

# shutil removes a folder.
import shutil

# sys says which version this process is running from.
import sys

# Path names the folders.
from pathlib import Path


# remove_old_versions()
# Removes every version folder except the active one.
# Inputs: the install folder and the state folder.
# Output: the names of the folders removed.
# Use this only once the active version has been seen to work. It removes nothing while an
# update is waiting to be switched to, because the old version is then the way back. The
# folder this process runs from is kept too: Windows will not delete a running program, and
# half a version is worse than a whole one.
def remove_old_versions(install_root: Path, state_dir: Path) -> list[str]:

    versions = Path(install_root) / "versions"
    try:
        active = str(json.loads((Path(install_root) / "active.json").read_text(encoding="utf-8-sig"))["release"])
    except (OSError, ValueError, KeyError):
        return []

    # An active version that is not there means something is wrong; that is no time to tidy.
    if not active or not (versions / active).is_dir() or (Path(state_dir) / "pending-update.json").exists():
        return []

    running = Path(sys.prefix).resolve()
    removed = []
    for folder in versions.iterdir():
        if not folder.is_dir() or folder.is_symlink() or folder.name == active:
            continue
        if folder.resolve() in running.parents:
            continue

        # Renamed first: that fails whole when anything in it is still open, so a version is
        # either untouched or gone, and the rest of a removal cut short is finished next time.
        doomed = folder if folder.name.startswith(".removing-") else versions / f".removing-{folder.name}"
        try:
            if doomed != folder:
                folder.rename(doomed)
            shutil.rmtree(doomed)
            removed.append(folder.name)
        except OSError:
            continue
    return removed
