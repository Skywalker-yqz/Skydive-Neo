#!/usr/bin/env python3
"""Optional Skydive-Neo-OSS JSON evaluation adapter from the desktop demo.

Use torchrun for GPU inference. --check validates files without a server.
The native Mac and Windows clients use serve.py instead.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import re
import sys

OSS = Path(__file__).resolve().parents[1]
for name in ("engine", "server"):
    sys.path.insert(0, str(OSS / name))

from settings import parse_server_args


def check_pairs(manifest: Path, directory: Path) -> int:
    import numpy as np
    import soundfile as sf

    seen_ids, seen_text = set(), set()
    if not manifest.is_file() or not directory.is_dir():
        raise ValueError(
            "Supply a local JSONL manifest and corresponding WAV directory."
        )
    with manifest.open(encoding="utf-8") as rows:
        for i, line in enumerate(rows, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            task_id, text = str(row["task_id"]), row["text"]
            if (
                not isinstance(text, str)
                or not text.strip()
                or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", task_id)
            ):
                raise ValueError(f"Invalid task_id or text on line {i}")
            instruction = " ".join(text.split())
            if task_id in seen_ids or instruction in seen_text:
                raise ValueError(
                    f"Duplicate task_id or normalized instruction on line {i}"
                )
            path = directory / (task_id + ".wav")
            if not path.is_file():
                raise ValueError(f"Missing WAV for line {i}")
            with sf.SoundFile(path) as raw:
                if raw.samplerate != 16000 or raw.channels != 1 or len(raw) == 0:
                    raise ValueError(f"Expected nonempty 16 kHz mono WAV on line {i}")
                if not all(
                    np.isfinite(part).all()
                    for part in raw.blocks(blocksize=65536, dtype="float32")
                ):
                    raise ValueError(f"Non-finite audio on line {i}")
            seen_ids.add(task_id)
            seen_text.add(instruction)
    if not seen_ids:
        raise ValueError("Empty task manifest")
    return len(seen_ids)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--osworld-manifest", type=Path, help="Task ID and text JSONL")
    parser.add_argument("--osworld-wav-dir", type=Path, help="16 kHz mono task clips")
    parser.add_argument("--audit-jsonl", type=Path, help="Optional local metrics log")
    text_env = os.environ.get("OSWORLD_PURE_TEXT", "").lower().strip() in (
        "1",
        "true",
        "yes",
    )
    parser.add_argument(
        "--input-mode",
        choices=("voice", "text"),
        default="text" if text_env else "voice",
    )
    parser.add_argument(
        "--effort",
        choices=("off", "low", "high"),
        default=os.environ.get("OSWORLD_REASONING_EFFORT", "off"),
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="GPU run with synthetic inputs, no HTTP",
    )
    args = parse_server_args(
        argv, parser=parser, defaults=dict(port=18080, mtp_draft_k=3, max_seq_len=32768)
    )
    if args.precompile_only:
        parser.error("Use serve.py --arch oss --precompile-only for kernel compilation")
    if args.host != "127.0.0.1":
        parser.error("Use a loopback endpoint with SSH forwarding")
    if args.effort not in ("off", "low", "high"):
        parser.error("The demo adapter supports --effort off, low or high")
    if args.check and args.self_test:
        parser.error("Choose --check or --self-test")
    if args.audit_jsonl and args.audit_jsonl.is_dir():
        parser.error("--audit-jsonl must name a file")
    if bool(args.osworld_manifest) != bool(args.osworld_wav_dir):
        parser.error("Set --osworld-manifest and --osworld-wav-dir together")
    if (
        args.input_mode == "voice"
        and not args.self_test
        and args.osworld_manifest is None
    ):
        parser.error("Voice mode needs --osworld-manifest and --osworld-wav-dir")
    if args.osworld_manifest:
        try:
            if (
                args.audit_jsonl
                and args.audit_jsonl.resolve() == args.osworld_manifest.resolve()
            ):
                raise ValueError("Keep --audit-jsonl separate from the task manifest")
            count = check_pairs(args.osworld_manifest, args.osworld_wav_dir)
            if args.check:
                print(f"Checked {count} task and WAV pairs")
        except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
            parser.error(str(exc))
    os.environ["OSWORLD_PURE_TEXT"] = "1" if args.input_mode == "text" else "0"
    os.environ["OSWORLD_REASONING_EFFORT"] = args.effort
    return args


def main(argv=None):
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")
    os.environ.setdefault("MAX_JOBS", "2")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = parse_args(argv)
    if args.check:
        print("JSON adapter arguments OK")
        return
    if os.environ.get("WORLD_SIZE") not in ("2", "4", "8"):
        raise SystemExit("Launch via torchrun with 2, 4 or 8 ranks, or use --check.")
    from http.server import ThreadingHTTPServer
    import numpy as np
    import torch
    import torch.distributed as dist
    from PIL import Image
    from duplex import DuplexHarness, make_tp2_http_handler

    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=24))
    tp_rank = dist.get_rank()
    tp_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", tp_rank))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    harness = DuplexHarness(
        ckpt_path=args.ckpt,
        tp_rank=tp_rank,
        tp_size=tp_size,
        tp_group=dist.group.WORLD,
        device=device,
        qwen4_dir=args.qwen4_dir,
        thinker_dir=args.thinker_dir,
        streaming_aut=args.streaming_aut,
        cam_weights=args.cam_weights,
        mtp_draft_k=args.mtp_draft_k,
        max_seq_len=args.max_seq_len,
        protocol=args.protocol,
        enable_p2p=not args.disable_p2p,
        osworld_manifest=args.osworld_manifest,
        osworld_wav_dir=args.osworld_wav_dir,
        audit_jsonl=args.audit_jsonl,
    )
    if tp_rank > 0:
        harness.run_worker_daemon_rank1()
        torch.cuda.synchronize(device)
        dist.barrier()
        os._exit(0)

    if args.self_test:
        rng = np.random.default_rng(7)
        im0 = Image.fromarray(rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8))
        im1 = Image.fromarray(rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8))
        w0 = rng.normal(0.0, 0.05, 32000).astype(np.float32)

        sid = "tp2_selftest_01"
        harness.create_session(
            session_id=sid, screen_w=1280, screen_h=720, image_max=3, fold_size=2
        )
        pre_ms = harness.pre_encode_screen_while_listening(sid, im0)
        r0 = harness.step(session_id=sid, audio_wav=w0, max_new_tokens=64)
        print(
            f"[GUI self-test Turn0] pre_screen_ms={pre_ms:.1f} "
            f"post_speech_ms={r0['post_speech_to_tool_call_ms']} "
            f"decode_tps={r0['pure_decode_tps']}",
            flush=True,
        )
        for step_i in range(1, 5):
            rk = harness.step(session_id=sid, screenshot=im1, max_new_tokens=64)
            print(
                f"[GUI self-test Step {step_i}] step_ms={rk['post_speech_to_tool_call_ms']} "
                f"decode_tps={rk['pure_decode_tps']} folded={rk['folded_this_step']}",
                flush=True,
            )
        harness.shutdown_workers()
        sys.stdout.flush()
        torch.cuda.synchronize(device)
        dist.barrier()
        os._exit(0)

    try:
        with ThreadingHTTPServer(
            (args.host, args.port), make_tp2_http_handler(harness)
        ) as srv:
            print(
                f"Skydive-Neo-OSS JSON adapter on http://{args.host}:{args.port}",
                flush=True,
            )
            srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        harness.shutdown_workers()
        torch.cuda.synchronize(device)
        dist.barrier()


if __name__ == "__main__":
    main()
