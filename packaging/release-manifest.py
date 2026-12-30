# release-manifest.py
# Created: 2026-12-29
# Author: Isaac Travers
#
# Writes release.json, which is how a worker version describes itself to MARP (MARP#40): its
# update package, its installer, and every file the installer downloads, each by SHA-256. MARP
# hosts the first two and fetches its own copy of the rest.
#
# What belongs here: that one file, for both platforms. The two builds call this rather than
# each writing the format their own way.

import argparse
import hashlib
import json
from pathlib import Path

# As a running worker names its runtime to MARP (platform_info.py), which is how MARP matches a
# version to a worker. Not the names the locks go by.
RUNTIMES = ["cuda12.6", "cuda12.8", "cuda11.8", "cpu"]


# describe()
# Inputs: a file's path. Output: its name, size and SHA-256.
def describe(path: Path) -> dict:

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return {"name": path.name, "size_bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def main() -> None:

    parser = argparse.ArgumentParser(description="Describe a worker version for MARP.")
    parser.add_argument("--version", required=True)
    parser.add_argument("--platform", required=True, choices=("windows", "linux"))
    parser.add_argument("--commit", required=True)
    parser.add_argument("--package", type=Path, help="what an installed worker updates from")
    parser.add_argument("--installer", type=Path, help="what a new computer runs")
    parser.add_argument("--out", type=Path, required=True)
    said = parser.parse_args()

    listed = json.loads((Path(__file__).resolve().parent / "downloads.json").read_text(encoding="utf-8"))["files"]
    downloads = [
        {field: one[field] for field in ("name", "url", "size_bytes", "sha256")}
        for one in listed
        if any(needed_by.split("-")[0] == said.platform for needed_by in one["for"])
    ]
    said.out.write_text(json.dumps({
        "version": said.version,
        "platform": said.platform,
        "architecture": "x86_64",
        "compute_runtimes": RUNTIMES if said.package else [],
        "worker_commit": said.commit,
        "package": describe(said.package) if said.package else None,
        "installer": describe(said.installer) if said.installer else None,
        "downloads": downloads,
    }, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"Described {said.version} for {said.platform}: {len(downloads)} downloads, "
          f"{sum(one['size_bytes'] for one in downloads) / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
