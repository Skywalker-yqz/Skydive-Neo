#!/usr/bin/env python3
"""Select one trainer per process. torchrun options go before train.py."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--arch", choices=("oss", "internal"), default="oss")
    parser.add_argument("--task", choices=("bridge", "mtp"), default="bridge")
    choice, rest = parser.parse_known_args(argv)
    if choice.arch == "oss" and choice.task == "mtp":
        parser.error("OSS uses Qwen4 native MTP. --task mtp is specific to --arch internal.")
    if any(opt in rest for opt in ("--help", "-h")):
        print(
            "Choose --arch oss (default) or internal and --task bridge (default) or mtp (Internal only).",
            flush=True,
        )
    os.environ.setdefault("SKYDIVE_MODEL", str(ROOT.parent / "Model"))
    os.environ.update(
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    entry = ROOT / choice.arch / "training" / f"train_{choice.task}.py"
    os.execv(sys.executable, [sys.executable, "-B", "-u", str(entry), *rest])


if __name__ == "__main__":
    main()
