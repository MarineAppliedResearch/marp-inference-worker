# test_downloads.py
# Created: 2026-12-29
# Author: Isaac Travers
#
# Tests that a worker can be installed from MARP alone (MARP#40): that downloads.json names
# everything the locks do, that a version describes itself to MARP properly, and that the
# installers carry the list. A package missing from it would only show on a volunteer's
# computer, on the day PyPI could not be reached.

# json, re and the rest are the standard library.
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGING = Path(__file__).resolve().parents[1] / "packaging"
FILES = json.loads((PACKAGING / "downloads.json").read_text(encoding="utf-8"))["files"]
LOCKS = sorted(PACKAGING.glob("requirements-*.lock.txt"))


# test_every_locked_package_is_listed()
# Verifies each runtime's lock can be installed from the listed files and nothing else.
@pytest.mark.parametrize("lock", LOCKS, ids=lambda path: path.name)
def test_every_locked_package_is_listed(lock: Path) -> None:

    needed_by = re.fullmatch(r"requirements-(.+)\.lock\.txt", lock.name).group(1)
    platform = needed_by.split("-")[0]
    listed = {one["sha256"] for one in FILES if one["kind"] == "package" and {platform, needed_by} & set(one["for"])}

    # Each package's own hashes, one of which has to be the file MARP keeps.
    entries = re.split(r"(?m)^(?=[A-Za-z0-9][\w.\-]*==)", lock.read_text(encoding="utf-8"))[1:]
    assert len(entries) > 50
    missing = [entry.split(" ")[0] for entry in entries if not listed & set(re.findall(r"sha256:([0-9a-f]{64})", entry))]

    # The Windows installer carries this one already built.
    assert missing == (["cython-bbox==0.1.5"] if platform == "windows" else [])


# test_the_setup_tools_are_listed()
# Verifies the files setup fetches by their own locks, and Python, are in the list too.
def test_the_setup_tools_are_listed() -> None:

    listed = {one["sha256"]: one for one in FILES}
    for lock in PACKAGING.glob("*-x64.lock.json"):
        about = json.loads(lock.read_text(encoding="utf-8-sig"))
        assert listed[about["sha256"]]["size_bytes"] == about["size_bytes"], lock.name
    for platform in ("windows", "linux"):
        assert len([one for one in FILES if one["kind"] == "python" and one["for"] == [platform]]) == 1


# test_the_list_is_one_file_to_a_line()
# Verifies the shape bootstrap-linux.sh reads it by, since a shell has no JSON reader.
def test_the_list_is_one_file_to_a_line() -> None:

    lines = [line for line in (PACKAGING / "downloads.json").read_text(encoding="utf-8").splitlines() if '"kind"' in line]
    assert len(lines) == len(FILES)
    for line, one in zip(lines, FILES):
        found = re.search(r'"name": "([^"]*)".*"url": "([^"]*)".*"sha256": "([^"]*)"', line)
        assert found.groups() == (one["name"], one["url"], one["sha256"])


# test_a_version_describes_itself()
# Verifies release.json names its own files and only its platform's downloads.
def test_a_version_describes_itself(tmp_path: Path) -> None:

    package = tmp_path / "marp-worker-1.2.3-windows-x86_64.zip"
    package.write_bytes(b"package")
    out = tmp_path / "release.json"
    subprocess.run([sys.executable, str(PACKAGING / "release-manifest.py"), "--version", "1.2.3", "--platform", "windows",
                    "--commit", "abc", "--package", str(package), "--out", str(out)], check=True)

    said = json.loads(out.read_text(encoding="utf-8"))
    assert said["package"]["name"] == package.name and said["package"]["size_bytes"] == 7
    assert said["installer"] is None
    assert "cuda11.8" in said["compute_runtimes"]
    names = {one["name"] for one in said["downloads"]}
    assert "chrome-win.zip" in names and "chrome-linux.zip" not in names
    assert all(one["url"].startswith("https://") for one in said["downloads"])


# test_the_installers_carry_the_list()
# Verifies both builds put downloads.json where setup reads it.
@pytest.mark.parametrize("build", ["build-windows.ps1", "build-linux.sh"])
def test_the_installers_carry_the_list(build: str) -> None:

    assert "downloads.json" in (PACKAGING / build).read_text(encoding="utf-8")
