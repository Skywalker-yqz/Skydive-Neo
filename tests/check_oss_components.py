"""Offline CPU checks on local model weights. --full also reads the large Thinker prefix."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
for sub in ("engine", "server"):
    sys.path.insert(0, str(ROOT / "oss" / sub))

from causal_cam import CausalCAMExtractor
import omni_hearing as hearing
from operations import estimate_au_chunks
from qwen4_model import (
    build_and_load_qwen4_bridges_from_ckpt,
    encode_patchified_images_qwen4_vit,
    load_frozen_qwen4_vit,
)
from settings import add_paths, check_paths, resolve_paths
from visual_inputs import pil_to_qwen_patches_720p

CPU = torch.device("cpu")


def reference_grouped_mm(x, matrices, offs):
    """Multiply one expert at a time on the CPU. This helper is confined to this test."""
    pieces = []
    start = 0
    for i, stop in enumerate(offs.tolist()):
        if stop > start:
            pieces.append(x[start:stop] @ matrices[i])
        start = stop
    assert start == len(x)
    return torch.cat(pieces)


def check_vision(args):
    vision = load_frozen_qwen4_vit(args.qwen4_dir, device=CPU)
    assert len(vision.state_dict()) == 333
    img = Image.new("RGB", (192, 128), (42, 123, 43))
    pixels, grid = pil_to_qwen_patches_720p(
        img, min_pixels=128 * 192, max_pixels=128 * 192
    )
    states, _ = encode_patchified_images_qwen4_vit(vision, [pixels], [grid], device=CPU)
    assert torch.isfinite(states).all() and states.shape[-1] == 2048
    print("Visual encoder | 333 tensors |", tuple(states.shape), flush=True)


def check_audio(args):
    mel = hearing.Qwen3OmniWhisperMelFrontend(args.thinker_dir, device=CPU)
    aut = hearing.StreamingQwen3OmniAudioTower(
        args.thinker_dir, merged_streaming_ckpt=args.streaming_aut, device=CPU
    ).eval()
    assert len(aut.state_dict()) == 525
    signal = np.sin(np.arange(7680) * np.float32(0.39)).astype("f") * 0.1
    chunks = estimate_au_chunks(len(signal))
    x, taps = aut.forward_streaming_causal([signal], [chunks], mel)
    _, _, state = aut.advance_streaming_causal_kv(signal, 1, mel)
    y, _, _ = aut.advance_streaming_causal_kv(signal, chunks, mel, state)
    cosine = F.cosine_similarity(x.float().flatten(), y.float().flatten(), dim=0)
    assert x.shape == (2, 3, 2048) and cosine.item() > 0.99 and len(taps) == 16
    cam = CausalCAMExtractor(weights_path=args.cam_weights, device=CPU)
    features = cam.extract_chunk_240ms_512x2([signal], [chunks])
    assert features.shape == (2, 1024) and torch.isfinite(features).all()
    print(
        "Streaming AuT | 525 tensors | cached cosine",
        round(min(1.0, cosine.item()), 6),
        "| CAM++",
        tuple(features.shape),
        flush=True,
    )
    return x, taps, features, chunks


def check_thinker(args, x, chunks):
    thinker = hearing.FrozenQwen3OmniThinker24L(args.thinker_dir, device=CPU)
    assert len(thinker.layer_weights) == 24
    # The source path uses CUDA context managers and grouped expert GEMMs.
    # Restrict the CPU equivalents to this call. The public engines are unchanged.
    with (
        patch.object(torch.cuda, "device", nullcontext),
        patch.object(torch, "_grouped_mm", reference_grouped_mm, create=True),
    ):
        taps = thinker.forward_packed_audio(x, [chunks])
    assert len(taps) == 16 and all(
        i.shape == (chunks, 6144) and torch.isfinite(i).all() for i in taps
    )
    print("Thinker | 24 layers | 16 taps | CPU expert reference", flush=True)
    return taps


def check_bridge(args, x, taps, features, chunks, thinker_taps):
    model, stats = build_and_load_qwen4_bridges_from_ckpt(args.ckpt, device=CPU)
    assert (
        stats["loaded"] == stats["total_bridge_keys"] == 549
        and stats["skipped_shape"] == 0
    )
    with safe_open(str(args.ckpt), framework="pt", device="cpu") as handle:
        assert model.spec == json.loads(handle.metadata()["spec_json"])
        state = model.state_dict()
        for key in handle.keys():
            assert torch.equal(handle.get_tensor(key), state[key]), key
    stations, aux = model.eval().build_station_feats_and_duplex(
        aut_out_3f=x,
        aut_16_taps=taps,
        thinker_16_taps=thinker_taps,
        cam_chunks=features,
        chunk_counts=[chunks],
    )
    assert len(stations) == 16
    values = [v for station in stations for v in station] + [
        v for v in aux.values() if torch.is_tensor(v)
    ]
    assert len(values) == 68 and all(torch.isfinite(v).all() for v in values)
    print("Bridge | 549 matching tensors | 16 stations | 68 finite outputs", flush=True)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_paths(ap)
    ap.add_argument(
        "--full",
        action="store_true",
        help="Load the real Thinker prefix. Allow at least 48 GiB of free RAM.",
    )
    args = ap.parse_args()
    if not __debug__:
        ap.error("Do not disable assertions")
    resolve_paths(args)
    check_paths(args)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(111)
    check_vision(args)
    gc.collect()
    x, taps, cam, n = check_audio(args)
    gc.collect()
    if args.full:
        t = check_thinker(args, x, n)
        gc.collect()
    else:
        print(
            "Using synthetic Thinker states. Pass --full to exercise the real prefix."
        )
        t = [torch.randn((n, 6144), dtype=x.dtype) for _ in range(16)]
    check_bridge(args, x, taps, cam, n, t)


if __name__ == "__main__":
    main()
