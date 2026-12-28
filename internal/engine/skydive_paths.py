"""Shared local paths for the Skydive-Neo release."""

import os
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = Path(os.environ.get("SKYDIVE_MODEL") or ROOT.parent.parent / "Model").expanduser().resolve()


def component(root):
    # A combined public repository stores this branch in internal/.
    return root / "internal" if (root / "internal").is_dir() else root


def private_audio(root):
    # Authorized users can point at an earlier private audio directory.
    return Path(os.environ.get("SKYDIVE_PRIVATE_AUDIO") or root / "audio").expanduser()


def bridge(root, distilled=False):
    folder = component(root)
    tag = "-MTP" if distilled else ""
    public = folder / f"Skydive-Neo-Internal{tag}.safetensors"
    earlier = folder / f"Skydive-Neo{tag}.safetensors"
    if root == folder and not public.is_file() and earlier.is_file():
        return earlier
    return public


VLM_DIR = component(MODEL_ROOT) / "vlm"
AUDIO_DIR = private_audio(MODEL_ROOT)
BRIDGE = bridge(MODEL_ROOT)
DISTILLED_MTP = bridge(MODEL_ROOT, True)
CACHE = (
    Path(os.environ.get("SKYDIVE_CACHE") or Path.home() / ".cache" / "skydive-neo").expanduser().resolve()
)


def has_embedding_bridge(ckpt_path):
    """Recognize the v3 protocol even when the checkpoint has been renamed."""
    from safetensors import safe_open

    with safe_open(str(ckpt_path), framework="pt", device="cpu") as handle:
        return "link_A_L_embed.a.weight" in handle.keys()


def infer_protocol(ckpt_path):
    """Select by bridge contents. Parent directory names never change inference."""
    if has_embedding_bridge(ckpt_path):
        return "v3"
    return "v2" if "v2" in Path(ckpt_path).name.lower() else "v1"


def check_internal_components(args, checkpoints, head):
    """Reject a mismatched release before opening CUDA contexts."""
    import sys
    from safetensors import safe_open

    if str(ROOT.parent) not in sys.path:
        sys.path.insert(0, str(ROOT.parent))
    from shared.checkpoints import check_speaker_model

    def indexed(directory):
        path = directory / "model.safetensors.index.json"
        wm = json.loads(path.read_text(encoding="utf-8"))["weight_map"]
        if not wm:
            raise ValueError(f"Empty weight index at {path}")
        for name in set(wm.values()):
            if Path(name).name != name or not (directory / name).is_file():
                raise ValueError(f"Invalid or missing shard in {path}")
        return wm

    for ckpt in set(checkpoints):
        with safe_open(str(ckpt), framework="pt", device="cpu") as f:
            if "neutral_emb_L" not in f.keys() or f.get_slice("neutral_emb_L").get_shape() != [5120]:
                raise ValueError("Use the 5120-wide Internal bridge, not the OSS bridge or draft head")
    audio = indexed(args.m15_dir)
    if (
        not {
            "thinker.model.embed_tokens.weight",
            "thinker.model.layers.35.input_layernorm.weight",
            "thinker.audio_adapter.norm.weight",
        }
        <= audio.keys()
    ):
        raise ValueError("Expected the complete authorized Internal acoustic bundle")
    if "model.visual.patch_embed.proj.weight" not in indexed(args.qwen38_dir):
        raise ValueError("The Internal vision index lacks the patch embedding")
    if head is not None and head.is_file():
        with safe_open(str(head), framework="pt", device="cpu") as f:
            if "mtp.fc.weight" not in f.keys() or f.get_slice("mtp.fc.weight").get_shape() != [
                5120,
                10240,
            ]:
                raise ValueError("Expected an Internal MTP checkpoint")
    if head is not None and head.is_dir() and (head / "model.safetensors.index.json").exists():
        wt = indexed(head)
        if not any(k.endswith("mtp.fc.weight") for k in wt):
            raise ValueError("Internal MTP tensor is absent from the selected weights")
    for n in range(64):
        file = args.vlm_dir / f"layer_{n:02d}.safetensors"
        if not file.is_file():
            raise ValueError(f"Missing Internal Q8 file {file}")
    check_speaker_model(args.cam_weights)


def parse_model_args(parser, mode="tp"):
    """Add shared paths, parse once and derive defaults from the selected root."""
    assert mode in ("tp", "single", "bridge", "mtp")
    parser.allow_abbrev = False
    group = parser.add_argument_group("Local model files")
    group.add_argument("--model-dir", type=Path, help="Model root (SKYDIVE_MODEL or ../Model)")
    group.add_argument(
        "--audio-dir",
        "--m15-dir",
        dest="m15_dir",
        type=Path,
        help="Private acoustic trunk, AuT and prompts (SKYDIVE_PRIVATE_AUDIO)",
    )
    group.add_argument(
        "--vlm-dir", type=Path, help="Q8 layers, embeddings and tokenizer (default MODEL/internal/vlm)"
    )
    group.add_argument(
        "--vision-dir",
        "--qwen38-dir",
        dest="qwen38_dir",
        type=Path,
        help="Indexed vision weights and config (default --vlm-dir)",
    )
    group.add_argument("--cam-weights", type=Path, help="CAM++ file (default AUDIO/campplus.bin)")
    if mode in ("tp", "single"):
        group.add_argument(
            "--ckpt", type=Path, help="Bridge (default MODEL/internal/Skydive-Neo-Internal.safetensors)"
        )
        group.add_argument(
            "--mtp-ckpt",
            "--mtp-path",
            "--native-mtp-path",
            type=Path,
            help="Native VLM directory or distilled MTP file"
            + (" (default --vlm-dir)" if mode == "tp" else " (default off)"),
        )
    args = parser.parse_args()
    if getattr(args, "precompile_only", False):
        return args

    args.model_dir = (args.model_dir or MODEL_ROOT).expanduser().resolve()
    args.m15_dir = (args.m15_dir or private_audio(args.model_dir)).expanduser()
    args.vlm_dir = (args.vlm_dir or component(args.model_dir) / "vlm").expanduser()
    args.qwen38_dir = (args.qwen38_dir or args.vlm_dir).expanduser()
    args.cam_weights = (args.cam_weights or args.m15_dir / "campplus.bin").expanduser()
    selected_bridge = bridge(args.model_dir)
    if mode == "bridge":
        args.hotstart_ckpt = (args.hotstart_ckpt or selected_bridge).expanduser()
        args.ref_adapter_ckpt = (args.ref_adapter_ckpt or selected_bridge).expanduser()
        checkpoints = [args.hotstart_ckpt, args.ref_adapter_ckpt]
        head = None
    elif mode == "mtp":
        args.frozen_bridges_ckpt = (args.frozen_bridges_ckpt or selected_bridge).expanduser()
        args.mtp_hotstart = (args.mtp_hotstart or args.vlm_dir).expanduser()
        checkpoints = [args.frozen_bridges_ckpt]
        head = args.mtp_hotstart
    else:
        args.ckpt = (args.ckpt or selected_bridge).expanduser()
        if args.mtp_ckpt is not None:
            args.mtp_ckpt = args.mtp_ckpt.expanduser()
        elif mode == "tp":
            args.mtp_ckpt = args.vlm_dir
        checkpoints = [args.ckpt]
        head = args.mtp_ckpt

    if hasattr(args, "port") and not 1 <= args.port <= 65535:
        parser.error("Expected --port in 1..65535")
    for name in (
        "max_seq_len",
        "max_new_tokens",
        "steps",
        "target_pack_tokens",
        "max_pack_tokens",
        "max_doc_tokens",
        "l0_embed_rank",
    ):
        if getattr(args, name, 1) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if getattr(args, "limit", 0) < 0:
        parser.error("--limit must be nonnegative")
    if hasattr(args, "osworld_manifest"):
        if (args.osworld_manifest is None) != (args.osworld_wav_dir is None):
            parser.error("Pass --osworld-manifest and --osworld-wav-dir together")
        if args.osworld_manifest is not None and not (
            args.osworld_manifest.is_file() and args.osworld_wav_dir.is_dir()
        ):
            parser.error("Check the OSWorld manifest file and WAV directory")
    if getattr(args, "compare_baseline_json", None) and not args.compare_baseline_json.is_file():
        parser.error(f"Missing --compare-baseline-json file at {args.compare_baseline_json}")
    if getattr(args, "profile_only", False) and args.max_seq_len < 2058:
        parser.error("--profile-only needs space for 2048 cached tokens and the draft window")
    if hasattr(args, "bench_json"):
        if not args.bench_json.is_file():
            parser.error(f"Missing --bench-json file at {args.bench_json}")
        if not args.wav_dir.is_dir():
            parser.error(f"Missing --wav-dir at {args.wav_dir}")

    if not (args.m15_dir / "model.safetensors.index.json").is_file():
        parser.error(
            "Skydive-Neo-Internal requires authorized private audio files. Set --audio-dir or SKYDIVE_PRIVATE_AUDIO. The public OSS hearing weights are incompatible."
        )
    # Check required files before initializing distributed collectives or allocating model memory.
    for path in (
        *checkpoints,
        args.m15_dir / "model.safetensors.index.json",
        args.m15_dir / "config.json",
        args.m15_dir / "prompts.json",
        args.cam_weights,
        args.vlm_dir / "embed_norm_head.safetensors",
        args.qwen38_dir / "config.json",
        args.qwen38_dir / "model.safetensors.index.json",
    ):
        if not path.is_file():
            parser.error(f"Missing model file {path}. Check --model-dir and component overrides.")
    if head is not None and not (
        head.is_file()
        or (head / "model.safetensors.index.json").is_file()
        or (head / "model-00018-of-00018.safetensors").is_file()
    ):
        parser.error(f"Expected a native VLM directory or a distilled MTP checkpoint at {head}")
    if getattr(args, "check", False):
        from safetensors import SafetensorError

        try:
            check_internal_components(args, checkpoints, head)
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError, SafetensorError) as exc:
            parser.error(str(exc))
    return args
