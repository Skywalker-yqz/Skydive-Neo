"""Default locations, overridden by command-line arguments in each process."""

from __future__ import annotations

import os
from pathlib import Path

MODEL_ROOT = (
    Path(os.environ.get("SKYDIVE_MODEL") or Path(__file__).resolve().parents[3] / "Model")
    .expanduser()
    .resolve()
)
BUNDLE = MODEL_ROOT / "oss"
QWEN4_MODEL_DIR_DEFAULT = BUNDLE / "qwen4"
BRIDGE = BUNDLE / "Skydive-Neo-OSS.safetensors"
AUDIO_DIR = BUNDLE / "hearing"
QWEN3_OMNI_DIR_DEFAULT = AUDIO_DIR / "thinker"
STREAMING_AUT_MERGED_DEFAULT = AUDIO_DIR / "streaming-aut.safetensors"
CAM = AUDIO_DIR / "campplus.bin"
CACHE = (
    (Path(os.environ.get("SKYDIVE_CACHE") or Path.home() / ".cache" / "skydive-neo") / "oss")
    .expanduser()
    .resolve()
)
