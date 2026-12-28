"""Fetch one target's pinned wheels, verify bytes, then install offline in a venv."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
from http.client import HTTPException
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
TARGETS = (
    "linux-oss-check",
    "linux-oss-cuda",
    "linux-check",
    "linux-cuda",
    "macos-arm64",
    "macos-x86_64",
)
SOURCES = (
    "files.pythonhosted.org",
    "download.pytorch.org",
    "download-r2.pytorch.org",
    "github.com",
    "release-assets.githubusercontent.com",
    "objects.githubusercontent.com",
)
BLOCK = 2**20


def host_check(name):
    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
        raise ValueError("Create a CPython 3.12 virtual environment")
    if sys.prefix == sys.base_prefix:
        raise ValueError("Activate a fresh virtual environment before installing")
    system = platform.system()
    arch = platform.machine()
    if name.startswith("macos-"):
        if system != "Darwin" or name != "macos-" + arch or int(platform.mac_ver()[0].split(".")[0]) < 14:
            raise ValueError("Choose the matching macOS 14+ target and native Python architecture")
    else:
        libc, version = platform.libc_ver()
        # The CUDA extension wheels require GLIBC_2.32 even though PyTorch uses a 2.28 tag.
        minimum = (2, 32) if name.endswith("-cuda") else (2, 28)
        if (
            system != "Linux"
            or arch != "x86_64"
            or libc != "glibc"
            or tuple(map(int, version.split("."))) < minimum
        ):
            raise ValueError(f"Use x86-64 Linux with glibc {minimum[0]}.{minimum[1]}+")


def valid(path, spec):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != spec["bytes"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == spec["sha256"]


def wheel(spec, dest, offline):
    address = spec["url"]
    url = urlsplit(address)
    name = spec["filename"]
    if (
        url.scheme != "https"
        or url.netloc not in SOURCES
        or Path(name).name != name
        or unquote(url.path.rsplit("/", 1)[-1]) != name
        or not name.endswith(".whl")
    ):
        raise ValueError("Unexpected wheel origin or filename")
    file = dest / name
    if valid(file, spec):
        return file
    if offline:
        raise ValueError(f"Offline cache is missing a verified copy of {name}")
    # Keep partial downloads in a private wheel cache on interruption. A prefix is
    # never installed. Hash the entire file before exposing it to pip, including resumed bytes.
    import fcntl

    partial = dest / (name + ".part")
    if partial.is_symlink() or file.is_symlink():
        raise ValueError("Choose a cache without symbolic links")
    retries = 0
    size = spec["bytes"]
    with partial.open("a+b") as out:
        fcntl.flock(out.fileno(), fcntl.LOCK_EX)
        if valid(file, spec):
            return file
        while True:
            out.seek(0, os.SEEK_END)
            start = out.tell()
            if start >= size:
                if valid(partial, spec):
                    os.replace(partial, file)
                    return file
                out.truncate(0)
                retries += 1
                if retries >= 3:
                    raise ValueError(f"Size or SHA-256 mismatch for {name}")
                continue
            headers = {"Accept-Encoding": "identity"}
            if start:
                headers["Range"] = f"bytes={start}-"
            try:
                with urlopen(Request(address, headers=headers), timeout=180) as response:
                    final = urlsplit(response.geturl())
                    if final.scheme != "https" or final.netloc not in SOURCES:
                        raise ValueError("Unexpected download redirect")
                    if response.status == 206:
                        cr = response.headers.get("Content-Range", "")
                        if not cr.startswith(f"bytes {start}-") or not cr.endswith(f"/{size}"):
                            raise ValueError(f"Unexpected byte range for {name}")
                    elif response.status == 200:
                        if start:
                            out.truncate(0)
                            out.seek(0)
                            start = 0
                    else:
                        raise OSError("Failed to transfer a wheel")
                    while block := response.read(BLOCK):
                        out.write(block)
                        if out.tell() > size:
                            raise ValueError(f"Oversized wheel {name}")
                    out.flush()
                    if out.tell() == start:
                        raise OSError("Empty response")
            except (OSError, HTTPException):
                out.flush()
                if out.tell() > start:
                    retries = 0
                retries += 1
                if retries >= 6:
                    raise
                time.sleep(min(2**retries, 20))


def install(paths, records):
    # Direct file references avoid resolving any package from other indexes or cache entries.
    args = [sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check"]
    with tempfile.TemporaryDirectory() as work:
        req = Path(work) / "requirements.txt"
        req.write_text(
            "".join(
                f"{path.resolve().as_uri()} --hash=sha256:{entry['sha256']}\n"
                for path, entry in zip(paths, records, strict=True)
            ),
            encoding="utf8",
        )
        subprocess.run(
            args
            + [
                "install",
                "--no-index",
                "--no-deps",
                "--require-hashes",
                "--only-binary=:all:",
                "--force-reinstall",
                "-r",
                str(req),
            ],
            check=True,
        )
    subprocess.run(args + ["check"], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", choices=TARGETS)
    p.add_argument(
        "--cache",
        type=Path,
        default=Path.home() / ".cache" / "skydive-neo" / "wheels",
        help="Root directory for per-target wheel folders",
    )
    p.add_argument(
        "--fetch-only",
        action="store_true",
        help="Download and validate for any target without installing",
    )
    p.add_argument("--offline", action="store_true", help="Use cached wheels only")
    p.add_argument("--jobs", type=int, choices=range(1, 13), default=4)
    a = p.parse_args()
    if sys.version_info[:2] < (3, 11):
        p.error("Fetching requires Python 3.11+. Use CPython 3.12 for installation.")
    if not a.fetch_only:
        host_check(a.target)
    spec = json.loads((HERE / (a.target + ".json")).read_text(encoding="utf8"))
    if spec["target"] != a.target or spec["python"] != "3.12":
        p.error("Target does not match lock")
    folder = a.cache.expanduser() / a.target
    folder.mkdir(parents=True, exist_ok=True)
    records = spec["wheels"]
    print(
        f"Checking {len(records)} wheels ({sum(r['bytes'] for r in records) / 1e6:.1f} MB)",
        flush=True,
    )
    paths = []
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        for path in pool.map(lambda r: wheel(r, folder, a.offline), records):
            paths.append(path)
            print("Verified", path.name, flush=True)
    if not a.fetch_only:
        install(paths, records)
    print("Complete", a.target)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, HTTPException, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
