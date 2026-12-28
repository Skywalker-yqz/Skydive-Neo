#!/usr/bin/env python3
"""Launch exactly one Skydive-Neo architecture in a fresh process."""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--arch", choices=("oss", "internal"), default="oss")
    choice, rest = parser.parse_known_args(argv)
    if "-h" in rest or "--help" in rest:
        print(
            "Select with --arch oss (default) or --arch internal. Each architecture has its own options.",
            flush=True,
        )
    os.environ.setdefault("SKYDIVE_MODEL", str(ROOT.parent / "Model"))
    os.environ.update(
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        TORCH_COMPILE_DISABLE="1",
    )
    if choice.arch == "internal":
        os.environ["SKYDIVE_PYTHON"] = sys.executable
        os.execvp("bash", ["bash", str(ROOT / "internal/server/serve.sh"), *rest])
    for k, v in {
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "2",
        "TORCH_CUDA_ARCH_LIST": "9.0",
        "NCCL_P2P_LEVEL": "NVL",
        "MAX_JOBS": "2",
    }.items():
        os.environ.setdefault(k, v)
    if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    for name in ("oss/engine", "oss/server"):
        sys.path.insert(0, str(ROOT / name))
    from settings import parse_server_args, launch_command

    a = parse_server_args(rest, launcher=True)
    if a.check:
        return
    cmd = launch_command(a)
    if a.print_command:
        print(shlex.join(cmd))
        return
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main()
