# test_linux_installer.py
# Created: 2026-12-29
# Author: Isaac Travers
#
# Which runtime the Linux installer chooses for a computer. Nothing is installed: the script
# is run with --check-only, against a stand-in nvidia-smi that answers as a given card and
# driver would.
#
# What belongs here: what the Linux installer decides. The Windows one is
# test_windows_installer.py.

# os.environ carries the search path the stand-in goes at the front of.
import os

# shutil finds a shell to run the script with.
import shutil

# subprocess runs the script.
import subprocess

# sys says whether this is a system the script is for.
import sys

# Path finds the script from this file.
from pathlib import Path

import pytest


# The script a volunteer's download runs.
_SCRIPT = Path(__file__).resolve().parent.parent / "packaging" / "bootstrap-linux.sh"

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the script is for Linux")


# _check()
# Runs the installer's check on a computer with the given card.
# Inputs: a working folder, and what nvidia-smi says the capability and driver are; None for
#   a computer without one.
# Output: (exit code, everything it printed).
def _check(folder: Path, capability: str | None, driver: str | None) -> tuple[int, str]:

    programs = folder / "bin"
    programs.mkdir()

    # The tools the script insists on before it looks at the card. A runner may lack any.
    for tool in ("cc", "unzip"):
        (programs / tool).write_text("#!/bin/sh\nexit 0\n")
    if capability is not None:
        (programs / "nvidia-smi").write_text(
            "#!/bin/sh\n"
            'case "$1" in\n'
            f"  *compute_cap*) echo '{capability}' ;;\n"
            f"  *driver_version*) echo '{driver}' ;;\n"
            "  *name*) echo 'A test card' ;;\n"
            "esac\n")
    for program in programs.iterdir():
        program.chmod(0o755)

    # A real card on the machine running this must not answer for the stand-in.
    path = [str(programs)] + [p for p in os.environ["PATH"].split(os.pathsep) if not (Path(p) / "nvidia-smi").exists()]
    done = subprocess.run(
        [shutil.which("sh"), str(_SCRIPT), "--check-only"], capture_output=True, text=True, timeout=60,
        env={**os.environ, "PATH": os.pathsep.join(path), "MARP_INSTALL_ROOT": str(folder / "install"),
             # So a small disk on the runner does not decide the answer.
             "HOME": str(folder)},
    )
    return done.returncode, done.stdout + done.stderr


# test_the_runtime_suits_the_card_and_its_driver()
# Verifies each kind of computer is given a runtime its driver can use.
@pytest.mark.parametrize("capability, driver, runtime", [
    ("8.9", "580.95.05", "cu126"),
    ("12.0", "573.13", "cu128"),
    ("7.5", "525.60.13", "cu126"),
    # Too old for CUDA 12: the card is used, with CUDA 11.
    ("7.5", "510.47.03", "cu118"),
    ("7.5", "450.80.02", "cu118"),
    # Too old to say what the card can do, as well.
    ('Field "compute_cap" is not a valid field to query.', "460.32.03", "cu118"),
])
def test_the_runtime_suits_the_card_and_its_driver(tmp_path, capability, driver, runtime) -> None:

    code, said = _check(tmp_path, capability, driver)

    assert f"selected CUDA runtime: {runtime}" in said, said
    assert code == 0 or "Not enough free disk space" in said, said


# test_a_driver_too_old_for_any_runtime_is_refused_with_the_version_it_needs()
def test_a_driver_too_old_for_any_runtime_is_refused_with_the_version_it_needs(tmp_path) -> None:

    code, said = _check(tmp_path, "7.5", "450.51.06")

    assert code == 1 and "450.80 or newer" in said, said


# test_a_computer_without_a_card_runs_on_its_processor()
def test_a_computer_without_a_card_runs_on_its_processor(tmp_path) -> None:

    code, said = _check(tmp_path, None, None)

    assert "selected runtime: cpu" in said, said
    assert code == 0 or "Not enough free disk space" in said, said
