# list-downloads.py
# Created: 2026-12-29
# Author: Isaac Travers
#
# Writes downloads.json: every file a worker install fetches, where from, its size and its
# SHA-256. MARP keeps a copy of each (MARP#40), so a computer that can reach MARP can install a
# worker when one of these sites cannot be reached. The installers read the same list to know
# what to ask MARP for.
#
# Run it after changing a lock, and commit what it writes. Nothing here is chosen: the locks
# decide the versions, and this only says where those versions are.
#
#   python packaging/list-downloads.py --uv <path to uv>
#
# What belongs here: turning the locks into that list. It runs on a build machine, never on a
# volunteer's.

# argparse, json and the rest are the standard library, plus `packaging` for wheel tags.
import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import tomllib
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# packaging decides which of a package's wheels a platform takes, as pip and uv do.
from packaging.tags import cpython_tags, compatible_tags
from packaging.utils import parse_wheel_filename

HERE = Path(__file__).resolve().parent

# Each runtime an installer can choose, by the name its lock goes by.
RUNTIMES = {
    "windows": ("cu128", "cu126", "cu118", "cpu"),
    "linux": ("cu128", "cu126", "cu118", "cpu"),
}

# What uv calls each platform, and the wheel tags it accepts there, best first.
UV_PLATFORM = {"windows": "x86_64-pc-windows-msvc", "linux": "x86_64-unknown-linux-gnu"}
WHEEL_PLATFORMS = {
    "windows": ["win_amd64"],
    "linux": [f"manylinux_2_{minor}_x86_64" for minor in range(28, 16, -1)]
    + ["manylinux2014_x86_64"]
    + [f"manylinux_2_{minor}_x86_64" for minor in range(16, 4, -1)]
    + ["manylinux2010_x86_64", "manylinux1_x86_64", "linux_x86_64"],
}

# What building the worker itself needs, and on Linux the one dependency with no wheel.
BUILD_REQUIREMENTS = {"windows": ["setuptools", "wheel"], "linux": ["setuptools", "wheel", "cython", "numpy"]}

# Packages the Windows installer carries already built.
CARRIED = {"windows": {"cython-bbox"}, "linux": set()}


# ask()
# Opens an address. Some of these sites refuse a client that gives Python's default name.
# Inputs: an address and the HTTP method. Output: the open answer.
def ask(url: str, method: str = "GET"):

    return urllib.request.urlopen(
        urllib.request.Request(url, method=method, headers={"User-Agent": "worker-build/1.0"}), timeout=120)


# compile_lock()
# Asks uv where each package in a lock is.
# Inputs: uv's path, a requirements file, the platform, and the PyTorch it is for, or None.
# Output: the packages, as uv's pylock format gives them.
def compile_lock(uv: str, requirements: Path, platform: str, backend: str | None) -> list[dict]:

    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "pylock.toml"
        command = [uv, "pip", "compile", str(requirements), "--python-version", "3.12", "--python-platform",
                   UV_PLATFORM[platform], "--no-deps", "--format", "pylock.toml", "-o", str(out), "-q"]
        if backend:
            command += ["--torch-backend", backend]
        subprocess.run(command, check=True)
        return tomllib.loads(out.read_text(encoding="utf-8"))["packages"]


# choose()
# Picks the one file of a package that a platform installs.
# Inputs: a package from pylock and the platform.
# Output: its address, SHA-256 and size (None when the index does not say).
def choose(package: dict, platform: str) -> dict:

    platforms = WHEEL_PLATFORMS[platform]
    order = {tag: at for at, tag in enumerate(
        [*cpython_tags((3, 12), platforms=platforms), *compatible_tags((3, 12), "cp312", platforms)])}
    best = None
    for wheel in package.get("wheels", []):
        name = urllib.parse.unquote(wheel["url"].rsplit("/", 1)[-1])
        ranks = [order[tag] for tag in parse_wheel_filename(name)[3] if tag in order]
        if ranks and (best is None or min(ranks) < best[0]):
            best = (min(ranks), wheel)
    chosen = best[1] if best else package.get("sdist")
    if chosen is None:
        raise SystemExit(f"{package['name']} {package.get('version')} has nothing to install on {platform}")
    return {"url": chosen["url"], "sha256": chosen["hashes"]["sha256"], "size_bytes": chosen.get("size")}


# python_download()
# Where uv fetches the Python it installs, which is fixed by uv's own version.
# Inputs: uv's path and the platform.
# Output: its address, and the SHA-256 and size of what is there.
def python_download(uv: str, platform: str) -> dict:

    listed = subprocess.run(
        [uv, "python", "list", "3.12", "--only-downloads", "--show-urls", "--all-platforms", "--output-format", "json"],
        check=True, capture_output=True, text=True).stdout
    wanted = f"-{platform}-x86_64-{'none' if platform == 'windows' else 'gnu'}"
    found = [one for one in json.loads(listed) if one["key"].startswith("cpython-3.12.") and one["key"].endswith(wanted)]
    newest = max(found, key=lambda one: int(re.match(r"cpython-3\.12\.(\d+)-", one["key"]).group(1)))
    with ask(newest["url"]) as answer:
        body = answer.read()
    return {"url": newest["url"], "sha256": hashlib.sha256(body).hexdigest(), "size_bytes": len(body)}


# size_of()
# Asks a server how large a file is. PyTorch's index does not say.
# Inputs: an address. Output: bytes.
def size_of(url: str) -> int:

    with ask(url, "HEAD") as answer:
        return int(answer.headers["Content-Length"])


def main() -> None:

    parser = argparse.ArgumentParser(description="List every file a worker install downloads.")
    parser.add_argument("--uv", default="uv", help="the uv to ask; use the version in the uv locks")
    uv = parser.parse_args().uv

    # By SHA-256, since most packages are shared by every runtime.
    files: dict[str, dict] = {}

    def add(kind: str, needed_by: str, found: dict) -> None:
        name = urllib.parse.unquote(found["url"].rsplit("/", 1)[-1])
        entry = files.setdefault(found["sha256"], {"name": name, "kind": kind, "url": found["url"],
                                                   "size_bytes": found["size_bytes"], "sha256": found["sha256"], "for": []})
        if needed_by not in entry["for"]:
            entry["for"].append(needed_by)

    for platform, runtimes in RUNTIMES.items():
        for lock in sorted(HERE.glob(f"*-{platform}-x64.lock.json")):
            add("tool", platform, json.loads(lock.read_text(encoding="utf-8-sig")))
        add("python", platform, python_download(uv, platform))

        with tempfile.TemporaryDirectory() as scratch:
            needs = Path(scratch) / "build.in"
            needs.write_text("\n".join(BUILD_REQUIREMENTS[platform]), encoding="utf-8")
            for package in compile_lock(uv, needs, platform, None):
                add("package", platform, choose(package, platform))
        for runtime in runtimes:
            for package in compile_lock(uv, HERE / f"requirements-{platform}-{runtime}.lock.txt", platform, runtime):
                if package["name"] not in CARRIED[platform]:
                    add("package", f"{platform}-{runtime}", choose(package, platform))

    unsized = [entry for entry in files.values() if entry["size_bytes"] is None]
    with ThreadPoolExecutor(8) as pool:
        for entry, size in zip(unsized, pool.map(lambda one: size_of(one["url"]), unsized)):
            entry["size_bytes"] = size

    listed = sorted(files.values(), key=lambda one: (one["kind"], one["name"].lower(), one["sha256"]))
    lines = ",\n".join("  " + json.dumps(one) for one in listed)
    note = "Written by list-downloads.py from the locks. Do not edit."
    (HERE / "downloads.json").write_text(
        f'{{"note": {json.dumps(note)}, "files": [\n{lines}\n]}}\n', encoding="utf-8", newline="\n")

    total = sum(one["size_bytes"] for one in listed)
    print(f"{len(listed)} files, {total / 1e9:.1f} GB")
    for needed_by in sorted({name for one in listed for name in one["for"]}):
        mine = [one for one in listed if needed_by in one["for"]]
        print(f"  {needed_by}: {len(mine)} files, {sum(one['size_bytes'] for one in mine) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
