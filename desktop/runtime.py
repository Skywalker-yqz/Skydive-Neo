"""Fetch or verify the native desktop audio libraries without installing a Python package."""

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
LOCK = json.loads((BASE / "runtime.json").read_text(encoding="utf-8"))


def host():
    os_name = {"Darwin": "macos", "Windows": "windows"}.get(platform.system())
    arch = platform.machine().lower()
    if os_name == "windows" and arch in {"x86_64", "amd64"}:
        return "windows-x64"
    if os_name == "macos" and arch in ("arm64", "x86_64"):
        return f"macos-{arch}"
    return None


def sha(data):
    return hashlib.sha256(data).hexdigest()


def install(path, data, digest):
    if sha(data) != digest:
        raise ValueError(f"Checksum mismatch for {path.name}")
    if path.is_symlink():
        raise ValueError(f"Refusing to replace a symbolic link at {path}")
    if path.exists() and sha(path.read_bytes()) == digest:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def prepare(p):
    lock = LOCK[p.target]
    dest = p.out or BASE / "runtime" / p.target
    wheel = p.cache / lock["filename"]
    if not p.check:
        if not wheel.exists():
            if p.offline:
                raise FileNotFoundError(f"Supply {wheel} or run once without --offline")
            print("Fetching", lock["filename"])
            with urllib.request.urlopen(lock["url"], timeout=120) as r:
                install(wheel, r.read(lock["bytes"] + 1), lock["sha256"])
        if wheel.stat().st_size != lock["bytes"] or sha(wheel.read_bytes()) != lock["sha256"]:
            raise ValueError(f"Corrupt wheel, replace {wheel}")
        with zipfile.ZipFile(wheel) as z:
            for src, item in lock["assets"].items():
                install(dest / item["name"], z.read(src), item["sha256"])
    for item in lock["assets"].values():
        path = dest / item["name"]
        if not path.is_file() or path.is_symlink() or sha(path.read_bytes()) != item["sha256"]:
            raise ValueError(f"Missing or unverified asset {path}")
    print(f"{p.target} | {lock['package']} {lock['version']} | {dest.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", choices=sorted(LOCK), default=host(), required=not host())
    ap.add_argument("--cache", type=Path, default=BASE / "runtime" / "cache")
    ap.add_argument("--out", type=Path, help="Override the target-specific output directory")
    ap.add_argument("--offline", action="store_true", help="Read an existing wheel from --cache")
    ap.add_argument("--check", action="store_true", help="Only verify the extracted libraries")
    try:
        prepare(ap.parse_args())
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        sys.exit(str(error))
