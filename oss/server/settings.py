"""One argument contract for the launcher, direct torchrun and CPU-only path checks."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def add_paths(p, *, training=False):
    files = p.add_argument_group("Skydive-Neo-OSS files")
    files.add_argument(
        "--model-dir",
        type=Path,
        help="Directory containing oss/ and desktop/ (or SKYDIVE_MODEL)",
    )
    if training:
        files.add_argument(
            "--ckpt",
            "--init-ckpt",
            type=Path,
            help="Initialize from a complete OSS bridge. Omit for fresh training.",
        )
    else:
        files.add_argument("--ckpt", type=Path, help="Complete trained bridge")
    files.add_argument(
        "--qwen4-dir",
        "--vlm-dir",
        dest="qwen4_dir",
        type=Path,
        help="Qwen4 directory with its native MTP tensors",
    )
    files.add_argument(
        "--thinker-dir",
        "--qwen3-omni-dir",
        type=Path,
        help="Indexed Qwen3-Omni Thinker subset and mel configuration",
    )
    files.add_argument(
        "--streaming-aut",
        "--streaming-aut-ckpt",
        type=Path,
        help="Merged streaming audio tower",
    )
    files.add_argument("--cam-weights", type=Path, help="CAM++ checkpoint")


def resolve_paths(a):
    a.model_dir = (
        (a.model_dir or Path(os.environ.get("SKYDIVE_MODEL") or ROOT.parent / "Model"))
        .expanduser()
        .resolve()
    )
    bundle = a.model_dir / "oss"
    audio = bundle / "hearing"
    for name, default in {
        "ckpt": bundle / "Skydive-Neo-OSS.safetensors",
        "qwen4_dir": bundle / "qwen4",
        "thinker_dir": audio / "thinker",
        "streaming_aut": audio / "streaming-aut.safetensors",
        "cam_weights": audio / "campplus.bin",
    }.items():
        setattr(a, name, (getattr(a, name) or default).expanduser().resolve())


def check_paths(a, *, require_bridge=True):
    from safetensors import safe_open

    def require_file(path):
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty file {path}")

    for path in (
        a.cam_weights,
        a.streaming_aut,
        a.thinker_dir / "preprocessor_config.json",
    ):
        require_file(path)
    for name in [
        "config.json",
        "tokenizer_config.json",
        "tokenization_qwen4.py",
        "encoding_qwen4.py",
        "tiktoken.model",
    ]:
        require_file(a.qwen4_dir / name)
    config = json.loads((a.qwen4_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen4_moe":
        raise ValueError("Expected Qwen4-35B-A3B in --qwen4-dir")
    for base in [a.qwen4_dir, a.thinker_dir]:
        index = base / "model.safetensors.index.json"
        require_file(index)
        wm = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        if not wm:
            raise ValueError(f"Empty weight index {index}")
        for file in set(wm.values()):
            if Path(file).name != file or not file.endswith(".safetensors"):
                raise ValueError(f"Unexpected shard entry in {index}")
            require_file(base / file)
        if base == a.thinker_dir:
            required = {
                "thinker.model.embed_tokens.weight",
                *(f"thinker.model.layers.{n}.mlp.gate.weight" for n in range(24)),
            }
            if not required.issubset(wm):
                raise ValueError("Expected the prefix embedding and 24 Thinker layers")
            # Both acoustic backbones have layers with these names.
            # The prefix table and expert counts disambiguate their layouts.
            for key, shape in (
                ("thinker.model.embed_tokens.weight", [152064, 2048]),
                ("thinker.model.layers.23.mlp.gate.weight", [128, 2048]),
            ):
                with safe_open(
                    str(base / wm[key]), framework="pt", device="cpu"
                ) as shard:
                    if (
                        key not in shard.keys()
                        or shard.get_slice(key).get_shape() != shape
                    ):
                        raise ValueError(
                            "Expected the OSS Qwen3-Omni Thinker in --thinker-dir"
                        )
        elif not any("mtp" in k.lower() for k in wm):
            raise ValueError("Qwen4 native MTP weights are missing")
    from qwen4_model import inspect_qwen4_bridge_ckpt

    with safe_open(str(a.streaming_aut), framework="pt", device="cpu") as enc:
        if "proj2.weight" not in enc.keys() or enc.get_slice(
            "proj2.weight"
        ).get_shape() != [2048, 1280]:
            raise ValueError("Use the OSS streaming AuT checkpoint in --streaming-aut")

    if require_bridge:
        require_file(a.ckpt)
        inspect_qwen4_bridge_ckpt(a.ckpt)
    if getattr(a, "check", False):
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from shared.checkpoints import check_speaker_model

        check_speaker_model(a.cam_weights)


def parse_server_args(argv=None, *, launcher=False, parser=None, defaults=None):
    p = parser or argparse.ArgumentParser(
        allow_abbrev=False, description="Skydive-Neo-OSS native Qwen4 service"
    )
    add_paths(p)
    p.add_argument(
        "--mtp-ckpt",
        type=Path,
        help="Compatibility alias. Must point to the same Qwen4 directory.",
    )
    p.add_argument("--mtp", choices=["native"], default="native")
    p.add_argument("--mtp-draft-k", type=int, choices=range(1, 12), default=11)
    p.add_argument("--max-seq-len", type=int, default=131072)
    p.add_argument("--protocol", choices=("auto", "v3"), default="v3")
    p.add_argument(
        "--quant",
        choices=("hybrid", "int8", "int4", "bf16"),
        default=os.environ.get("QWEN4_MOE_QUANT", "hybrid"),
    )
    p.add_argument(
        "--reserve-gb",
        type=float,
        default=os.environ.get("QWEN4_PREFILL_RESERVE_FREE_GB", "10.5"),
    )
    p.add_argument(
        "--thinker-split",
        type=int,
        default=os.environ.get("QWEN4_THINKER24_SPLIT_LAYER", "14"),
        help="TP2 only. First of the 24 Thinker layers placed on the second GPU.",
    )
    p.add_argument(
        "--shm-dir",
        type=Path,
        default=Path(os.environ.get("SKYDIVE_SHM_DIR") or "/dev/shm"),
        help="Existing shared-memory root for the per-user Qwen4 PLE cache",
    )
    p.add_argument("--policy", type=Path, help="Optional hot-policy JSON")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18710)
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--use-p2p-engine",
        action="store_true",
        help="Use direct peer communication (default)",
    )
    g.add_argument("--disable-p2p", action="store_true", help="Use collective fallback")
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--check",
        action="store_true",
        help="Check paths and arguments without loading the model or initializing GPUs",
    )
    g.add_argument(
        "--precompile-only", action="store_true", help="Compile kernels and exit"
    )
    if launcher:
        g.add_argument(
            "--print-command",
            action="store_true",
            help="Print the command without launching it",
        )
        p.add_argument("--tp", type=int, choices=(2, 4, 8), default=2)
        p.add_argument("--master-port", type=int, default=29782)
    if defaults:
        p.set_defaults(**defaults)
    a = p.parse_args(argv)
    if (
        not 1 <= a.port <= 65535
        or not a.host.strip()
        or ":" in a.host
        or any(c.isspace() for c in a.host)
    ):
        p.error("Specify an IPv4 address or host and a port from 1 to 65535")
    if launcher and (not 1 <= a.master_port <= 65535 or a.master_port == a.port):
        p.error("--master-port must be in 1..65535 and different from --port")
    if not 4096 <= a.max_seq_len <= 1048576 or a.max_seq_len % 4:
        p.error(
            "--max-seq-len must allow the warm-up and be divisible by four (4096..1048576)"
        )
    if (
        a.quant not in ("hybrid", "int8", "int4", "bf16")
        or not math.isfinite(a.reserve_gb)
        or a.reserve_gb < 0
        or not 0 <= a.thinker_split <= 24
    ):
        p.error(
            "Check quantization, nonnegative memory reserve and Thinker split layer (0..24)"
        )
    a.shm_dir = a.shm_dir.expanduser().resolve()
    try:
        workers = a.tp if launcher else int(os.environ.get("WORLD_SIZE", "2"))
    except ValueError:
        p.error("Expected a numeric WORLD_SIZE")
    if not a.precompile_only and workers == 8 and a.quant in {"hybrid", "int8"}:
        p.error(
            "TP8 gives 64 columns per expert. The INT8 kernel groups 128. Use --quant bf16 or int4, or --tp 2 or 4."
        )
    if a.mtp_ckpt is not None:
        if (
            a.qwen4_dir
            and a.mtp_ckpt.expanduser().resolve() != a.qwen4_dir.expanduser().resolve()
        ):
            p.error("Native MTP must be loaded from --qwen4-dir")
        a.qwen4_dir = a.mtp_ckpt
    resolve_paths(a)
    policy = a.policy or Path(
        os.environ.get("SKYDIVE_HOT_HARNESS_JSON")
        or ROOT / "oss" / "Config" / "hot_harness.json"
    )
    a.policy = policy.expanduser().resolve()
    if not a.precompile_only and not getattr(a, "print_command", False):
        from safetensors import SafetensorError

        try:
            doc = json.loads(a.policy.read_text(encoding="utf-8"))
            if not isinstance(doc, dict):
                raise ValueError(f"Expected JSON object in {a.policy}")
            check_paths(a)
        except (
            ValueError,
            OSError,
            KeyError,
            TypeError,
            RuntimeError,
            SafetensorError,
        ) as exc:
            p.error(str(exc))
    os.environ.update(
        QWEN4_MOE_QUANT=a.quant,
        QWEN4_PREFILL_RESERVE_FREE_GB=str(a.reserve_gb),
        QWEN4_THINKER24_SPLIT_LAYER=str(a.thinker_split),
        SKYDIVE_HOT_HARNESS_JSON=str(a.policy),
        SKYDIVE_SHM_DIR=str(a.shm_dir),
    )
    if a.check:
        print("Skydive-Neo-OSS paths, bridge and arguments OK")
    return a


def launch_command(a):
    cmd = [sys.executable, "-B", "-u"]
    worker = str(ROOT / "oss" / "server" / "live_server.py")
    if a.precompile_only:
        return cmd + [worker, "--precompile-only"]
    cmd += [
        "-m",
        "torch.distributed.run",
        "--master-addr=127.0.0.1",
        f"--master-port={a.master_port}",
        f"--nproc-per-node={a.tp}",
        worker,
    ]
    for key in (
        "model_dir",
        "ckpt",
        "qwen4_dir",
        "thinker_dir",
        "streaming_aut",
        "cam_weights",
        "mtp_draft_k",
        "max_seq_len",
        "protocol",
        "quant",
        "reserve_gb",
        "thinker_split",
        "shm_dir",
        "host",
        "port",
        "policy",
    ):
        cmd += ["--" + key.replace("_", "-"), str(getattr(a, key))]
    cmd.append("--disable-p2p" if a.disable_p2p else "--use-p2p-engine")
    return cmd
