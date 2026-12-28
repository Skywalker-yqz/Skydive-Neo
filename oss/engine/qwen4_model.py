"""Skydive-Neo-OSS Qwen4 backbone, native chat encoding and audio bridge assembly."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from _prim.frozen_matgptq import recompute_cache_wq_ctx
from operations import (
    LowRankPhasePort,
    _FrozenShardedExpertMLPFn,
    _meta_to_device,
    apply_partial_rope_bthd,
    build_varlen_meta_cpu,
)
from safetensors import safe_open
from safetensors.torch import save_file
from skydive_paths import QWEN4_MODEL_DIR_DEFAULT
from torch.utils.checkpoint import checkpoint
from visual_inputs import (
    compute_interleaved_mrope_cos_sin,
)

try:
    from flash_attn import flash_attn_varlen_func as _fa_varlen_func
except Exception:
    _fa_varlen_func = None

try:
    from causal_conv1d import causal_conv1d_fn as _cuda_causal_conv1d_fn
except Exception:
    _cuda_causal_conv1d_fn = None

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdr
except Exception:
    _fla_chunk_gdr = None

from transformers.masking_utils import (
    build_selection_mask,
)
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    prepare_compression_groups,
    select_compression_indices,
)
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    torch_chunk_gated_delta_rule as _torch_chunk_gdr,
)

QWEN4_EOS_PAD_ID = 248044  # <|endoftext|> (PLE reset token)
QWEN4_IM_START_ID = 248045  # <|im_start|>
QWEN4_IM_END_ID = 248046  # <|im_end|>
QWEN4_VISION_START_ID = 248053  # <|vision_start|>
QWEN4_VISION_END_ID = 248054  # <|vision_end|>
QWEN4_IMAGE_TOKEN_ID = 248056  # <|image_pad|>
QWEN4_VIDEO_TOKEN_ID = 248057  # <|video_pad|>
QWEN4_TOOL_CALL_O_ID = 248058  # <tool_call>
QWEN4_TOOL_CALL_C_ID = 248059  # </tool_call>
QWEN4_THINK_OPEN_ID = 248068  # <think>
QWEN4_THINK_CLOSE_ID = 248069  # </think>


QWEN4_COUPLED_10_LAYERS: Tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
QWEN4_A_STATION_MAP: Tuple[int, ...] = (1, 3, 5, 6, 8, 9, 11, 12, 14, 15)


QWEN4_COUPLED_16_LAYERS: Tuple[int, ...] = (1, 3, 5, 7, 11, 13, 15, 19, 21, 23, 27, 29, 31, 35, 37, 39)
QWEN4_A_STATION_MAP_16: Tuple[int, ...] = tuple(range(16))
QWEN4_QSA_LAYER_SET = frozenset(QWEN4_COUPLED_10_LAYERS)


# ============================================================================


# ============================================================================
def qwen4_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    group_size: Optional[int] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact differentiable `Qwen4MoeTextRMSNorm`: `(1 + weight)` with optional `group_size`."""
    xf = x.float()
    if group_size is not None:
        xg = xf.reshape(*xf.shape[:-1], -1, group_size)
        normed = (xg * torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + eps)).flatten(-2)
    else:
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * (1.0 + weight.float())).to(x.dtype)


def qwen4_rms_norm_gated_sigmoid(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact differentiable `Qwen4MoeTextRMSNormGated` with `activation='sigmoid'` (`config.output_gate_type`)."""
    dt = hidden_states.dtype
    xf = hidden_states.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    scaled = weight * normed.to(dt)
    return (scaled * torch.sigmoid(gate.float())).to(dt)


def qwen4_hc_gated_residual(
    hyper_input: torch.Tensor,
    hc_norm_w: torch.Tensor,
    down_w: torch.Tensor,
    up_w: torch.Tensor,
    inject_w: Optional[torch.Tensor],
    *,
    hc_count: int = 4,
    hidden_size: int = 2048,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Exact differentiable `Qwen4MoeTextGatedResidual.forward`."""
    hn = qwen4_rms_norm(hyper_input, hc_norm_w, group_size=hidden_size, eps=eps)
    mix = F.silu(F.linear(hn, down_w) / float(hc_count))
    mix = torch.sigmoid(F.linear(mix, up_w)).unflatten(-1, (hc_count, hidden_size))
    mixed_in = (mix * hn.unflatten(-1, (hc_count, hidden_size))).mean(dim=-2)
    if inject_w is None:
        return mixed_in, None
    inj_weights = 2.0 * torch.sigmoid(F.linear(hn, inject_w) / float(hc_count))
    return mixed_in, inj_weights


def qwen4_hc_apply_inject(
    hyper_input: torch.Tensor,
    block_out: torch.Tensor,
    inj_weights: torch.Tensor,
) -> torch.Tensor:
    """Exact `hyper_input + (block_out.unsqueeze(-2) * inj_weights.unsqueeze(-1)).flatten(-2)`."""
    inj = block_out.unsqueeze(-2) * inj_weights.unsqueeze(-1)
    return hyper_input + inj.flatten(-2)


# ============================================================================
# 1b. Native `Qwen4ChatEncoder` (`encoding_qwen4.py`) Tool & System Normalizer
# ============================================================================
_QWEN4_TOOLS_BLOCK_RE = re.compile(
    r"(?:#+\s*Tools\b[^\n]*\n+(?:You (?:have access to|may call)[^\n]*\n+)*(?:You are provided with[^\n]*\n+)*)?"
    r"<tools>\s*(.*?)\s*</tools>"
    r"(?:.*?</IMPORTANT>\s*|\s*(?:For each function call|If you choose to call a function)[^\n]*\n+\s*<tool_call>.*?</tool_call>\s*)?",
    re.DOTALL,
)
_QWEN4_TC_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_QWEN4_FN_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
_QWEN4_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)
_QWEN4_INLINE_JSON_TC_RE = re.compile(
    r'<tool_call>\s*\{[^<]*?"name"\s*:\s*"([^"]+)"[^<]*?\}\s*</tool_call>',
    re.DOTALL,
)
_QWEN4_TOOL_SPLIT_RE = re.compile(r"(<tool_call>\r?\n?|</tool_call>)")


def _qwen4_as_text(v: Any) -> str:
    if isinstance(v, str):
        return v
    return json.dumps(v, ensure_ascii=False)


def _qwen4_infer_schema_type(val: Any) -> str:
    if isinstance(val, bool):
        return "boolean"
    if isinstance(val, int) and not isinstance(val, bool):
        return "integer"
    if isinstance(val, float):
        return "number"
    if isinstance(val, list):
        return "array"
    if isinstance(val, dict):
        return "object"
    if isinstance(val, str):
        s = val.strip()
        if s in ("true", "false"):
            return "boolean"
        if s and s[0] == "[":
            try:
                if isinstance(json.loads(s), list):
                    return "array"
            except Exception:
                pass
        if s and s[0] == "{":
            try:
                if isinstance(json.loads(s), dict):
                    return "object"
            except Exception:
                pass
        if re.fullmatch(r"-?\d+", s):
            return "integer"
        if re.fullmatch(r"-?\d+\.\d+", s):
            return "number"
    return "string"


def _parse_json_tool_objs(inner: str) -> List[Dict[str, Any]]:
    """Robustly parse 1 or more JSON tool-call dicts from `<tool_call>inner</tool_call>`, handling single `{...}`,
    list `[{...}, {...}]`, comma/newline-separated `{...},{...}`, and minor trailing extra `}` braces."""
    s = inner.strip()
    if not s:
        return []
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return [obj]
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
    except Exception:
        pass

    dec = json.JSONDecoder()
    out: List[Dict[str, Any]] = []
    pos = 0
    n = len(s)
    while pos < n:
        while pos < n and s[pos] in " \t\r\n,;":
            pos += 1
        if pos >= n:
            break
        if out and s[pos] == "}":
            pos += 1
            continue
        obj, end = dec.raw_decode(s, pos)
        if isinstance(obj, dict):
            out.append(obj)
        elif isinstance(obj, list):
            out.extend(x for x in obj if isinstance(x, dict))
        else:
            raise ValueError("unexpected non-dict tool json")
        pos = end
    return out


def extract_inferred_tools_for_qwen4(bodies: Sequence[str]) -> List[Dict[str, Any]]:
    """Infer minimal OpenAI-compatible function schemas (function name + parameter names/JSON types ONLY,
    zero target values!) when raw system prompts omit `<tools>...</tools>`."""
    tool_props: Dict[str, Dict[str, str]] = {}
    tool_order: List[str] = []

    def _rec(fn_name: str, p_name: Optional[str] = None, p_type: str = "string") -> None:
        if not fn_name:
            return
        if fn_name not in tool_props:
            tool_props[fn_name] = {}
            tool_order.append(fn_name)
        if p_name and p_name not in tool_props[fn_name]:
            tool_props[fn_name][p_name] = p_type

    for body_txt in bodies:
        if not body_txt or "<tool_call>" not in body_txt:
            continue
        for m in _QWEN4_TC_RE.finditer(body_txt):
            inner = m.group(1).strip()
            fn_m = _QWEN4_FN_RE.search(inner)
            if fn_m is not None:
                fn_name = fn_m.group(1).strip()
                _rec(fn_name)
                for pm in _QWEN4_PARAM_RE.finditer(fn_m.group(2)):
                    _rec(fn_name, pm.group(1).strip(), _qwen4_infer_schema_type(pm.group(2)))
            else:
                try:
                    for jobj in _parse_json_tool_objs(inner):
                        fn_d = jobj.get("function") if isinstance(jobj.get("function"), dict) else {}
                        fn_name = str(jobj.get("name") or fn_d.get("name") or "").strip()
                        args_d = jobj.get("arguments", jobj.get("parameters", fn_d.get("arguments", {})))
                        if isinstance(args_d, str) and args_d.strip():
                            args_d = json.loads(args_d)
                        if fn_name:
                            _rec(fn_name)
                            if isinstance(args_d, dict):
                                for pk, pv in args_d.items():
                                    _rec(fn_name, str(pk), _qwen4_infer_schema_type(pv))
                except Exception:
                    pass

    return [
        {
            "type": "function",
            "function": {
                "name": fn_name,
                "description": f"Execute {fn_name} tool call.",
                "parameters": {
                    "type": "object",
                    "properties": {pk: {"type": pt} for pk, pt in tool_props[fn_name].items()},
                },
            },
        }
        for fn_name in tool_order
    ]


def _normalize_qwen4_tools(tools: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        if isinstance(t.get("function"), dict):
            fn = dict(t["function"])
        else:
            fn = dict(t)
        if isinstance(fn.get("parameters"), str):
            try:
                fn["parameters"] = json.loads(fn["parameters"])
            except Exception:
                pass
        out.append({"type": "function", "function": fn})
    return out


def extract_qwen4_tools_and_clean_sys(
    sys_text: str,
    *,
    inferred_tools: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], str]:
    """Extract normalized OpenAI tool schemas and clean `system` prose (rewriting any legacy inline JSON
    `<tool_call>{"name":...}</tool_call>` examples to native Qwen4 XML `<function=...>` form)."""
    rest = (sys_text or "").strip()
    tool_objs: List[Dict[str, Any]] = []

    m = _QWEN4_TOOLS_BLOCK_RE.search(rest) if rest else None
    if m is not None:
        raw_tools = m.group(1).strip()
        for ln in raw_tools.splitlines():
            ln_s = ln.strip()
            if not ln_s:
                continue
            try:
                obj = json.loads(ln_s)
                if isinstance(obj, list):
                    tool_objs.extend(x for x in obj if isinstance(x, dict))
                elif isinstance(obj, dict):
                    tool_objs.append(obj)
            except Exception:
                pass
        if not tool_objs and raw_tools:
            try:
                parsed = json.loads(raw_tools)
                if isinstance(parsed, list):
                    tool_objs = [x for x in parsed if isinstance(x, dict)]
                elif isinstance(parsed, dict):
                    tool_objs = [parsed]
            except Exception:
                tool_objs = []
        if tool_objs or not raw_tools or inferred_tools:
            rest = (rest[: m.start()] + rest[m.end() :]).strip()

    if not tool_objs and inferred_tools:
        tool_objs = list(inferred_tools)

    if rest:
        rest = _QWEN4_INLINE_JSON_TC_RE.sub(
            r"<tool_call><function=\1>...</function></tool_call>",
            rest,
        ).strip()
    return _normalize_qwen4_tools(tool_objs), rest


def encode_qwen4_native_system_ids(
    sys_text: str,
    effort_mode: str,
    *,
    inferred_tools: Optional[Sequence[Dict[str, Any]]] = None,
    sp_fn: Callable[[str], Sequence[int]],
    dt_fn: Callable[[str], Sequence[int]],
) -> Tuple[List[int], bool]:

    eff = effort_mode if effort_mode in ("off", "low", "high", "xhigh") else "off"
    tools_norm, clean_sys = extract_qwen4_tools_and_clean_sys(sys_text, inferred_tools=inferred_tools)

    ids: List[int] = list(sp_fn("<|im_start|>system\n")) + list(
        dt_fn(f"Reasoning effort is set to {eff}.")
    )
    if tools_norm:
        ids.extend(sp_fn("\n\n"))
        ids.extend(
            sp_fn(
                "# Tools\n\n"
                "You may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n"
                "<tools>\n"
            )
        )
        for t in tools_norm:
            ids.extend(dt_fn(json.dumps(t, ensure_ascii=False)))
            ids.extend(sp_fn("\n"))
        ids.extend(sp_fn("</tools>\n\nIf you choose to call a function, use exactly this format:\n"))
        ids.extend(sp_fn("<tool_call>\n"))
        ids.extend(
            dt_fn(
                "<function={function-name}>\n"
                "<parameter={parameter-name}>\n"
                "{parameter-value}\n"
                "</parameter>\n"
                "</function>\n"
            )
        )
        ids.extend(sp_fn("</tool_call>"))
    ids.extend(sp_fn("<|im_end|>\n"))

    if clean_sys:
        ids.extend(sp_fn("<|im_start|>system\n"))
        ids.extend(dt_fn(clean_sys))
        ids.extend(sp_fn("<|im_end|>\n"))
    return ids, bool(tools_norm)


def encode_qwen4_native_asst_body_ids(
    body_txt: str,
    *,
    sp_fn: Callable[[str], Sequence[int]],
    dt_fn: Callable[[str], Sequence[int]],
) -> List[int]:
    """Convert any legacy JSON `<tool_call>{...}</tool_call>trailing_text` OR XML `<function=...>` assistant turn
    into exact `Qwen4ChatEncoder._render_assistant` (`encoding_qwen4.py:445-482`) token sequence:
    normalized `content` BEFORE `<tool_call>\\n<function=name>\\n<parameter=k>\\nv\\n</parameter>\\n</function>\\n</tool_call>`."""
    if "<tool_call>" not in body_txt:
        return list(dt_fn(body_txt.strip()))
    matches = list(_QWEN4_TC_RE.finditer(body_txt))
    if not matches:
        out_fb: List[int] = []
        for part in _QWEN4_TOOL_SPLIT_RE.split(body_txt):
            if not part:
                continue
            if part.startswith("<tool_call>") or part == "</tool_call>":
                out_fb.extend(sp_fn(part))
            else:
                out_fb.extend(dt_fn(part))
        return out_fb

    text_parts: List[str] = []
    last_end = 0
    parsed_calls: List[Tuple[str, List[Tuple[str, str]]]] = []
    for m in matches:
        seg = body_txt[last_end : m.start()].strip()
        if seg:
            text_parts.append(seg)
        last_end = m.end()
        inner = m.group(1).strip()
        fn_m = _QWEN4_FN_RE.search(inner)
        if fn_m is not None:
            fn_name = fn_m.group(1).strip()
            pairs = [(pm.group(1).strip(), pm.group(2)) for pm in _QWEN4_PARAM_RE.finditer(fn_m.group(2))]
            parsed_calls.append((fn_name, pairs))
        else:
            try:
                jobjs = _parse_json_tool_objs(inner)
                if not jobjs:
                    raise ValueError("empty tool objs")
                for jobj in jobjs:
                    fn_d = jobj.get("function") if isinstance(jobj.get("function"), dict) else {}
                    fn_name = str(jobj.get("name") or fn_d.get("name") or "").strip()
                    if not fn_name:
                        raise ValueError("empty fn_name")
                    args_raw = jobj.get("arguments", jobj.get("parameters", fn_d.get("arguments")))
                    if isinstance(args_raw, str):
                        s_arg = args_raw.strip()
                        args_raw = json.loads(s_arg) if s_arg else {}
                    pairs_j: List[Tuple[str, str]] = []
                    if isinstance(args_raw, dict):
                        for pk, pv in args_raw.items():
                            pairs_j.append((_qwen4_as_text(pk), _qwen4_as_text(pv)))
                    elif isinstance(args_raw, list):
                        for item in args_raw:
                            if isinstance(item, dict):
                                for pk, pv in item.items():
                                    pairs_j.append((_qwen4_as_text(pk), _qwen4_as_text(pv)))
                    parsed_calls.append((fn_name, pairs_j))
            except Exception:
                out_fb2: List[int] = []
                for part in _QWEN4_TOOL_SPLIT_RE.split(body_txt):
                    if not part:
                        continue
                    if part.startswith("<tool_call>") or part == "</tool_call>":
                        out_fb2.extend(sp_fn(part))
                    else:
                        out_fb2.extend(dt_fn(part))
                return out_fb2

    tail_seg = body_txt[last_end:].strip()
    if tail_seg:
        text_parts.append(tail_seg)

    out: List[int] = []
    content_txt = "\n".join(text_parts).strip()
    if content_txt:
        out.extend(dt_fn(content_txt))
    for fn_name, pairs in parsed_calls:
        out.extend(sp_fn("<tool_call>\n"))
        body_pieces = ["<function=", fn_name, ">\n"]
        for pk, pv_txt in pairs:
            body_pieces.extend(("<parameter=", pk, ">\n", pv_txt, "\n</parameter>\n"))
        body_pieces.append("</function>\n")
        out.extend(dt_fn("".join(body_pieces)))
        out.extend(sp_fn("</tool_call>"))
    return out


# ============================================================================


# ============================================================================
def load_frozen_qwen4_vit(
    qwen4_dir: Path | str = QWEN4_MODEL_DIR_DEFAULT,
    device: torch.device | str = "cuda:0",
) -> nn.Module:
    """Load ONLY the `model.visual.*` weights (~0.95 GiB BF16) of `Qwen4-35B-A3B` in ~1.5s!"""
    from transformers import AutoConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel

    qdir = Path(qwen4_dir)
    cfg = AutoConfig.from_pretrained(str(qdir), trust_remote_code=True)
    cfg.vision_config._attn_implementation = "sdpa"
    vit = Qwen4MoeVisionModel._from_config(cfg.vision_config, dtype=torch.bfloat16)

    idx_data = json.loads((qdir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    vis_shards: Dict[str, List[str]] = {}
    for k, sh_name in idx_data["weight_map"].items():
        if k.startswith("model.visual."):
            vis_shards.setdefault(sh_name, []).append(k)

    sd: Dict[str, torch.Tensor] = {}
    for sh_name, keys in vis_shards.items():
        with safe_open(str(qdir / sh_name), framework="pt", device="cpu") as sf:
            for k in keys:
                sd[k[len("model.visual.") :]] = sf.get_tensor(k).to(torch.bfloat16)

    missing, unexpected = vit.load_state_dict(sd, strict=True)
    assert not missing and not unexpected, (
        f"Qwen4 ViT load mismatch: missing={missing}, unexpected={unexpected}"
    )
    vit = vit.to(device=device, dtype=torch.bfloat16).eval()
    for p in vit.parameters():
        p.requires_grad_(False)
    return vit


@torch.no_grad()
def encode_patchified_images_qwen4_vit(
    vit: nn.Module,
    patches_list: Sequence[np.ndarray | torch.Tensor],
    grid_thw_list: Sequence[Tuple[int, int, int]],
    device: torch.device,
    *,
    chunk_images: int = 16,
    out_dim: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batch-encode pre-patchified images through frozen `Qwen4MoeVisionModel` (`-> [N_vis_tokens, 2048]` BF16)."""
    if not patches_list:
        return (
            torch.empty((0, out_dim), device=device, dtype=torch.bfloat16),
            torch.empty((0, 3), dtype=torch.long),
        )
    outs: List[torch.Tensor] = []
    for s in range(0, len(patches_list), chunk_images):
        sub_p = patches_list[s : s + chunk_images]
        sub_g = grid_thw_list[s : s + chunk_images]
        pv = torch.cat(
            [torch.as_tensor(p, dtype=torch.bfloat16) for p in sub_p],
            dim=0,
        ).to(device=device, non_blocking=True)
        g_thw = torch.tensor(sub_g, dtype=torch.long, device=device)
        res = vit(pv, grid_thw=g_thw)
        emb = (
            res.pooler_output
            if hasattr(res, "pooler_output")
            else (res[0] if isinstance(res, tuple) else res)
        )
        outs.append(emb.to(dtype=torch.bfloat16))
    return torch.cat(outs, dim=0), torch.tensor(grid_thw_list, dtype=torch.long)


# ============================================================================


# ============================================================================
@dataclass
class Qwen4TextSpec:
    num_layers: int = 40
    hidden_size: int = 2048
    hc_count: int = 4
    hc_lowrank: int = 256
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    rot_dim: int = 64
    rope_theta: float = 10000000.0
    mrope_section: Tuple[int, int, int] = (11, 11, 10)
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    vocab_size: int = 248320
    eos_token_id: int = 248044
    rms_norm_eps: float = 1e-6
    ple_layer_idx: int = 1  # 0-based (config.ple_layer_ids == [2] in 1-based)
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10000000
    make_ngram_vocab_size_divisible_by: int = 512
    seed: int = 0
    layer_types: Tuple[str, ...] = ()

    @classmethod
    def from_model_dir(cls, model_dir: Path | str) -> "Qwen4TextSpec":
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        tc = raw["text_config"]
        rp = tc.get("rope_parameters") or {}
        hd = int(tc.get("head_dim", 256))
        prf = float(rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)))
        ple_ids = tc.get("ple_layer_ids") or [2]
        return cls(
            num_layers=int(tc["num_hidden_layers"]),
            hidden_size=int(tc["hidden_size"]),
            hc_count=int(tc["hc_count"]),
            hc_lowrank=int(tc["hc_lowrank"]),
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=hd,
            rot_dim=int(round(hd * prf)),
            rope_theta=float(rp.get("rope_theta", 10000000.0)),
            mrope_section=tuple(int(x) for x in rp.get("mrope_section", [11, 11, 10])),  # type: ignore[arg-type]
            indexer_n_heads=int(tc["indexer_n_heads"]),
            indexer_kv_heads=int(tc["indexer_kv_heads"]),
            indexer_head_dim=int(tc["indexer_head_dim"]),
            indexer_budget=int(tc["indexer_budget"]),
            indexer_compress_ratio=int(tc["indexer_compress_ratio"]),
            linear_num_key_heads=int(tc["linear_num_key_heads"]),
            linear_num_value_heads=int(tc["linear_num_value_heads"]),
            linear_key_head_dim=int(tc["linear_key_head_dim"]),
            linear_value_head_dim=int(tc["linear_value_head_dim"]),
            linear_conv_kernel_dim=int(tc["linear_conv_kernel_dim"]),
            num_experts=int(tc["num_experts"]),
            num_experts_per_tok=int(tc["num_experts_per_tok"]),
            moe_intermediate_size=int(tc["moe_intermediate_size"]),
            shared_expert_intermediate_size=int(tc["shared_expert_intermediate_size"]),
            vocab_size=int(tc["vocab_size"]),
            eos_token_id=int(
                tc["eos_token_id"][0] if isinstance(tc["eos_token_id"], list) else tc["eos_token_id"]
            ),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            ple_layer_idx=int(ple_ids[0]) - 1,
            ple_embed_dim=int(tc["ple_embed_dim"]),
            ple_conv_kernel_size=int(tc["ple_conv_kernel_size"]),
            ngram_size=int(tc["ngram_size"]),
            heads_per_ngram=int(tc["heads_per_ngram"]),
            ngram_vocab_size_base=int(tc["ngram_vocab_size_base"]),
            make_ngram_vocab_size_divisible_by=int(tc["make_ngram_vocab_size_divisible_by"]),
            seed=int(tc.get("seed", 0)),
            layer_types=tuple(str(x) for x in tc["layer_types"]),
        )


class FrozenShardedQwen4MoE(nn.Module):
    """Exact frozen `Qwen4MoeTextSparseMoeBlock` (`256` experts Top-8 + gated shared expert)
    with intra-node NVLink `1/ws` expert sharding (`32` experts/GPU at `ws=8`) and Hopper `torch._grouped_mm`!"""

    def __init__(
        self,
        cfg: Qwen4TextSpec,
        layer_idx: int,
        *,
        gate_w: torch.Tensor,  # [256, 2048]
        w_gu_local: torch.Tensor,  # [256//ws, 1024, 2048]
        w_dn_local: torch.Tensor,  # [256//ws, 2048, 512]
        sh_gate_w: torch.Tensor,  # [512, 2048]
        sh_up_w: torch.Tensor,  # [512, 2048]
        sh_dn_w: torch.Tensor,  # [2048, 512]
        sh_router_w: torch.Tensor,  # [1, 2048]
        shard_group: Any,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.hidden_size = cfg.hidden_size
        self.inter_dim = cfg.moe_intermediate_size
        self.shared_inter_dim = cfg.shared_expert_intermediate_size
        self.num_experts = cfg.num_experts
        self.top_k = cfg.num_experts_per_tok
        self.shard_group = shard_group

        self.register_buffer("gate_w", gate_w.to(device=device, dtype=torch.bfloat16).contiguous())
        self.register_buffer(
            "w_gu_local", w_gu_local.to(device=device, dtype=torch.bfloat16).contiguous()
        )
        self.register_buffer(
            "w_dn_local", w_dn_local.to(device=device, dtype=torch.bfloat16).contiguous()
        )
        self.register_buffer("sh_gate_w", sh_gate_w.to(device=device, dtype=torch.bfloat16).contiguous())
        self.register_buffer("sh_up_w", sh_up_w.to(device=device, dtype=torch.bfloat16).contiguous())
        self.register_buffer("sh_dn_w", sh_dn_w.to(device=device, dtype=torch.bfloat16).contiguous())
        self.register_buffer(
            "sh_router_w", sh_router_w.to(device=device, dtype=torch.bfloat16).contiguous()
        )

    def prefetch(self) -> Optional[Tuple[torch.Tensor, Any, torch.Tensor, Any]]:
        if self.shard_group is None:
            return None
        w_gu_full = torch.empty(
            (self.num_experts, self.w_gu_local.shape[1], self.w_gu_local.shape[2]),
            device=self.w_gu_local.device,
            dtype=self.w_gu_local.dtype,
        )
        w_dn_full = torch.empty(
            (self.num_experts, self.w_dn_local.shape[1], self.w_dn_local.shape[2]),
            device=self.w_dn_local.device,
            dtype=self.w_dn_local.dtype,
        )
        work_gu = dist.all_gather_into_tensor(
            w_gu_full, self.w_gu_local, group=self.shard_group, async_op=True
        )
        work_dn = dist.all_gather_into_tensor(
            w_dn_full, self.w_dn_local, group=self.shard_group, async_op=True
        )
        return (w_gu_full, work_gu, w_dn_full, work_dn)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        prefetched: Optional[Tuple[torch.Tensor, Any, torch.Tensor, Any]] = None,
        dg_shared: Optional[torch.Tensor] = None,
        du_shared: Optional[torch.Tensor] = None,
        ddn_shared: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, H = hidden_states.shape
        x_flat = hidden_states.reshape(-1, H)
        N = x_flat.shape[0]

        sg = F.linear(x_flat, self.sh_gate_w)
        su = F.linear(x_flat, self.sh_up_w)
        if dg_shared is not None:
            sg = sg + dg_shared.reshape(-1, self.shared_inter_dim).to(sg.dtype)
        if du_shared is not None:
            su = su + du_shared.reshape(-1, self.shared_inter_dim).to(su.dtype)
        sh_out = F.linear(F.silu(sg) * su, self.sh_dn_w)
        sh_gate_prob = torch.sigmoid(F.linear(x_flat, self.sh_router_w))
        sh_out = sh_gate_prob * sh_out

        router_logits = F.linear(x_flat, self.gate_w)
        router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        routing_weights, selected_experts = torch.topk(router_probs, self.top_k, dim=-1)
        routing_weights = (routing_weights / routing_weights.sum(dim=-1, keepdim=True)).to(x_flat.dtype)

        flat_exp = selected_experts.reshape(-1)
        sort_idx = torch.argsort(flat_exp, stable=False)
        sorted_exp = flat_exp[sort_idx]
        tok_idx = torch.div(sort_idx, self.top_k, rounding_mode="floor")
        sorted_w = routing_weights.reshape(-1)[sort_idx]

        counts = torch.bincount(sorted_exp, minlength=self.num_experts)
        offs_i32 = counts.cumsum(dim=0).to(torch.int32)

        x_sorted = x_flat.index_select(0, tok_idx)
        y_sorted = _FrozenShardedExpertMLPFn.apply(
            x_sorted,
            offs_i32,
            self.w_gu_local,
            self.w_dn_local,
            self.num_experts,
            self.inter_dim,
            self.shard_group,
            prefetched,
        )
        y_weighted = (y_sorted * sorted_w.unsqueeze(-1)).to(x_flat.dtype)
        inverse = torch.empty_like(sort_idx)
        inverse[sort_idx] = torch.arange(sort_idx.numel(), device=sort_idx.device)
        by_token = y_weighted.index_select(0, inverse).view(N, self.top_k, H)
        order = torch.argsort(selected_experts, dim=-1)
        ordered = torch.gather(by_token, 1, order.unsqueeze(-1).expand(-1, -1, H))
        routed_out = x_flat.new_zeros((N, H))
        for slot in range(self.top_k):
            routed_out = routed_out + ordered[:, slot]

        total = routed_out + sh_out
        if ddn_shared is not None:
            total = total + ddn_shared.reshape(-1, H).to(total.dtype)
        return total.reshape(B, T, H)


class FrozenShardedQwen4PLE(nn.Module):
    def __init__(
        self,
        cfg: Qwen4TextSpec,
        *,
        ngram_weight_slice: torch.Tensor,  # [rows_local, 128] bf16 on HBM3 (or full on CPU if shard_group is None)
        row_start: int,
        row_end: int,
        layer_multipliers: torch.Tensor,
        ngram_heads_vocab_sizes: torch.Tensor,
        ngram_heads_offsets: torch.Tensor,
        key_proj_w: torch.Tensor,  # [8192, 2048]
        value_proj_w: torch.Tensor,  # [2048, 2048]
        norm_key_w: torch.Tensor,  # [8192]
        norm_query_w: torch.Tensor,  # [8192]
        norm_conv_w: torch.Tensor,  # [8192]
        conv1d_w: torch.Tensor,  # [8192, 1, 4]
        shard_group: Any,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.hidden_size = cfg.hidden_size
        self.hc_count = cfg.hc_count
        self.hc_hidden_size = cfg.hidden_size * cfg.hc_count
        self.ngram_size = cfg.ngram_size
        self.context_len = cfg.ngram_size - 1
        self.heads_per_ngram = cfg.heads_per_ngram
        self.ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
        self.eos_token_id = cfg.eos_token_id
        self.eps = cfg.rms_norm_eps
        self.dilation = cfg.ngram_size
        self.conv_pad = (cfg.ple_conv_kernel_size - 1) * self.dilation  # 9
        self.shard_group = shard_group
        self.row_start = int(row_start)
        self.row_end = int(row_end)

        self.register_buffer(
            "layer_multipliers", layer_multipliers.to(device=device, dtype=torch.long).contiguous()
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            ngram_heads_vocab_sizes.to(device=device, dtype=torch.long).contiguous(),
        )
        self.register_buffer(
            "ngram_heads_offsets", ngram_heads_offsets.to(device=device, dtype=torch.long).contiguous()
        )

        if shard_group is not None:
            self.register_buffer(
                "ngram_weight_local",
                ngram_weight_slice.to(device=device, dtype=torch.bfloat16).contiguous(),
            )
            self.ngram_weight_cpu = None
        else:
            self.ngram_weight_local = None
            self.ngram_weight_cpu = ngram_weight_slice.to(device="cpu", dtype=torch.bfloat16).contiguous()

        self.register_buffer(
            "key_proj_w", key_proj_w.to(device=device, dtype=torch.bfloat16).contiguous()
        )
        self.register_buffer(
            "value_proj_w", value_proj_w.to(device=device, dtype=torch.bfloat16).contiguous()
        )
        self.register_buffer(
            "norm_key_w", norm_key_w.to(device=device, dtype=torch.bfloat16).contiguous()
        )
        self.register_buffer(
            "norm_query_w", norm_query_w.to(device=device, dtype=torch.bfloat16).contiguous()
        )
        self.register_buffer(
            "norm_conv_w", norm_conv_w.to(device=device, dtype=torch.bfloat16).contiguous()
        )
        self.register_buffer("conv1d_w", conv1d_w.to(device=device, dtype=torch.bfloat16).contiguous())

    def _shift_right_ignore_eos_packed(
        self, token_history: torch.Tensor, shift: int, seq_idx: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if shift == 0:
            return token_history
        B, S = token_history.shape
        positions = torch.arange(S, device=token_history.device, dtype=torch.long)
        eos_pos = torch.where(token_history == self.eos_token_id, positions, -1)
        prev_eos_inc = torch.cummax(eos_pos, dim=1).values
        prev_eos = torch.cat([eos_pos.new_full((B, 1), -1), prev_eos_inc[:, :-1]], dim=1)
        seg_start = prev_eos + 1
        if seq_idx is not None:
            is_start = F.pad(seq_idx[:, 1:] != seq_idx[:, :-1], (S - seq_idx.shape[1] + 1, 0))
            packed_start = torch.cummax(torch.where(is_start, positions, 0), dim=1).values
            seg_start = torch.maximum(seg_start, packed_start)
        pos_in_seg = positions.unsqueeze(0) - seg_start
        src_pos = positions - shift
        gather_pos = src_pos.clamp_min(0).unsqueeze(0).expand(B, -1)
        shifted = token_history.gather(dim=1, index=gather_pos)
        valid = (pos_in_seg >= shift) & (src_pos.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, token_history.new_full((), self.eos_token_id))

    @torch.no_grad()
    def _lookup_ple_embeddings(
        self, ple_input_ids: torch.Tensor, doc_ids_L: torch.Tensor
    ) -> torch.Tensor:
        """Compute exact `[1, T, 2048]` BF16 hashed 3-gram embeddings across packed documents."""
        B, T = ple_input_ids.shape
        prev_ctx = ple_input_ids.new_full((B, self.context_len), self.eos_token_id)
        token_history = torch.cat([prev_ctx, ple_input_ids.long()], dim=-1)
        shifted = [
            self._shift_right_ignore_eos_packed(token_history, sh, doc_ids_L)
            for sh in range(self.ngram_size)
        ]
        blocks: List[torch.Tensor] = []
        for ng in range(2, self.ngram_size + 1):
            s_i = (ng - 2) * self.heads_per_ngram
            e_i = s_i + self.heads_per_ngram
            mixed = shifted[0] * self.layer_multipliers[0]
            for pos in range(1, ng):
                mixed = torch.bitwise_xor(mixed, shifted[pos] * self.layer_multipliers[pos])
            h_vs = self.ngram_heads_vocab_sizes[s_i:e_i]
            h_off = self.ngram_heads_offsets[s_i:e_i]
            ng_ids = torch.remainder(mixed.unsqueeze(-1), h_vs.view(1, 1, -1))
            blocks.append(ng_ids + h_off.view(1, 1, -1))
        ngram_ids = torch.cat(blocks, dim=-1)[:, -T:].contiguous()  # [1, T, 16]

        if self.shard_group is None:
            assert self.ngram_weight_cpu is not None
            emb_cpu = F.embedding(ngram_ids.cpu(), self.ngram_weight_cpu)
            return emb_cpu.to(
                device=ple_input_ids.device, dtype=torch.bfloat16, non_blocking=True
            ).flatten(-2)

        ws = dist.get_world_size(self.shard_group)
        dev = ple_input_ids.device
        t_tensor = torch.tensor([T], device=dev, dtype=torch.int64)
        t_max_t = t_tensor.clone()
        dist.all_reduce(t_max_t, op=dist.ReduceOp.MAX, group=self.shard_group)
        T_max = int(t_max_t.item())

        if T < T_max:
            my_ids_pad = F.pad(ngram_ids.squeeze(0), (0, 0, 0, T_max - T), value=0).contiguous()
        else:
            my_ids_pad = ngram_ids.squeeze(0).contiguous()  # [T_max, 16]

        all_ids = torch.empty((ws * T_max, self.ngram_heads), device=dev, dtype=torch.int64)
        dist.all_gather_into_tensor(all_ids, my_ids_pad, group=self.shard_group)

        assert self.ngram_weight_local is not None
        n_rows_local = int(self.ngram_weight_local.shape[0])
        in_shard = (all_ids >= self.row_start) & (all_ids < self.row_end)
        local_idx = (all_ids - self.row_start).clamp(0, n_rows_local - 1)
        part_emb = F.embedding(local_idx, self.ngram_weight_local)
        part_emb = torch.where(in_shard.unsqueeze(-1), part_emb, torch.zeros_like(part_emb)).reshape(
            ws * T_max, -1
        )

        my_emb_pad = torch.empty((T_max, self.cfg.ple_embed_dim), device=dev, dtype=torch.bfloat16)
        dist.reduce_scatter_tensor(my_emb_pad, part_emb, op=dist.ReduceOp.SUM, group=self.shard_group)
        return my_emb_pad[:T].unsqueeze(0).contiguous()

    def forward_packed(
        self,
        hidden_states: torch.Tensor,  # [1, T, 8192] bf16
        ple_input_ids: torch.Tensor,  # [1, T] long
        doc_ids_L: torch.Tensor,  # [1, T] long
        cu_seqlens_cpu: List[int],
        *,
        d_ple_emb: Optional[
            torch.Tensor
        ] = None,  # [1, T, 2048] bf16 acoustic PLE bypass on <N> slots (B=0)
    ) -> torch.Tensor:
        embeddings = self._lookup_ple_embeddings(ple_input_ids, doc_ids_L)  # [1, T, 2048]
        if d_ple_emb is not None:
            embeddings = embeddings + d_ple_emb.to(embeddings.dtype)
        key_normed = qwen4_rms_norm(
            F.linear(embeddings, self.key_proj_w),
            self.norm_key_w,
            group_size=self.hidden_size,
            eps=self.eps,
        ).unflatten(-1, (self.hc_count, self.hidden_size))
        value = F.linear(embeddings, self.value_proj_w)
        query_normed = qwen4_rms_norm(
            hidden_states, self.norm_query_w, group_size=self.hidden_size, eps=self.eps
        ).unflatten(-1, (self.hc_count, self.hidden_size))

        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(float(self.hidden_size))
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_val = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2).to(hidden_states.dtype)
        gated_val_normed = qwen4_rms_norm(
            gated_val, self.norm_conv_w, group_size=self.hidden_size, eps=self.eps
        )

        # Varlen causal dilated conv1d (kernel=4, dilation=3 -> left-pad=9, zero cross-doc leakage!)
        conv_chunks: List[torch.Tensor] = []
        for idx_c in range(len(cu_seqlens_cpu) - 1):
            s0, e0 = int(cu_seqlens_cpu[idx_c]), int(cu_seqlens_cpu[idx_c + 1])
            seg_len = e0 - s0
            if seg_len <= 0:
                continue
            seg_t = gated_val_normed[:, s0:e0, :].transpose(1, 2)  # [1, 8192, seg_len]
            c_out = F.conv1d(
                seg_t,
                self.conv1d_w,
                bias=None,
                padding=self.conv_pad,
                groups=self.hc_hidden_size,
                dilation=self.dilation,
            )[:, :, :seg_len]
            conv_chunks.append(F.silu(c_out).transpose(1, 2).to(hidden_states.dtype))
        short_conv_out = torch.cat(conv_chunks, dim=1)
        return gated_val + short_conv_out


class FrozenQwen4Layer(nn.Module):
    """Single frozen `Qwen4MoeTextDecoderLayer` (`linear_attention` GDN or `full_attention` QSA + Sharded 256-Expert MoE)."""

    def __init__(
        self,
        cfg: Qwen4TextSpec,
        layer_idx: int,
        tensors: Dict[str, torch.Tensor],
        moe: FrozenShardedQwen4MoE,
        ple: Optional[FrozenShardedQwen4PLE],
        device: torch.device,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = int(layer_idx)
        self.layer_type = cfg.layer_types[layer_idx]
        self.moe = moe
        self.ple = ple
        self.eps = cfg.rms_norm_eps

        for name in (
            "attn_hc_norm",
            "attn_hc_down",
            "attn_hc_up",
            "attn_hc_inj",
            "mlp_hc_norm",
            "mlp_hc_down",
            "mlp_hc_up",
            "mlp_hc_inj",
        ):
            self.register_buffer(name, tensors[name].to(device=device, dtype=torch.bfloat16).contiguous())

        if self.layer_type == "linear_attention":
            for name in (
                "in_proj_qkv",
                "in_proj_z",
                "in_proj_b",
                "in_proj_a",
                "conv1d_w",
                "gdn_norm_w",
                "out_proj",
            ):
                self.register_buffer(
                    name, tensors[name].to(device=device, dtype=torch.bfloat16).contiguous()
                )
            self.register_buffer(
                "dt_bias", tensors["dt_bias"].to(device=device, dtype=torch.bfloat16).contiguous()
            )
            self.register_buffer(
                "A_log", tensors["A_log"].to(device=device, dtype=torch.float32).contiguous()
            )
        else:
            for name in (
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "q_norm",
                "k_norm",
                "idx_qk_proj",
                "idx_q_norm",
                "idx_k_norm",
            ):
                self.register_buffer(
                    name, tensors[name].to(device=device, dtype=torch.bfloat16).contiguous()
                )

    def _run_gdn_packed(
        self,
        x: torch.Tensor,  # [1, T, 2048]
        cu_seqlens: torch.Tensor,  # [D + 1] int32
        cu_seqlens_i64: torch.Tensor,  # [D + 1] int64
        seq_idx_i32: torch.Tensor,  # [1, T] int32
        cu_seqlens_cpu: List[int],
        *,
        do: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        hk = self.cfg.linear_num_key_heads
        hv = self.cfg.linear_num_value_heads
        dk = self.cfg.linear_key_head_dim
        dv = self.cfg.linear_value_head_dim
        key_dim = hk * dk
        val_dim = hv * dv

        mixed_qkv = F.linear(x, self.in_proj_qkv)  # [1, T, 8192]
        z = F.linear(x, self.in_proj_z).view(B, T, hv, dv)
        b = F.linear(x, self.in_proj_b)
        a = F.linear(x, self.in_proj_a)

        w_sq = self.conv1d_w.squeeze(1)  # [8192, 4]
        if _cuda_causal_conv1d_fn is not None and x.is_cuda:
            mixed_qkv = _cuda_causal_conv1d_fn(
                mixed_qkv.contiguous().transpose(1, 2),
                w_sq,
                None,
                seq_idx=seq_idx_i32,
                activation="silu",
            ).transpose(1, 2)
        else:
            chunks_c: List[torch.Tensor] = []
            for di in range(len(cu_seqlens_cpu) - 1):
                s0, e0 = int(cu_seqlens_cpu[di]), int(cu_seqlens_cpu[di + 1])
                if e0 <= s0:
                    continue
                seg = mixed_qkv[:, s0:e0].transpose(1, 2)
                c_o = F.conv1d(seg, self.conv1d_w, padding=3, groups=mixed_qkv.shape[-1])[
                    :, :, : (e0 - s0)
                ]
                chunks_c.append(F.silu(c_o).transpose(1, 2))
            mixed_qkv = torch.cat(chunks_c, dim=1)

        q, k, v = torch.split(mixed_qkv, [key_dim, key_dim, val_dim], dim=-1)
        q = q.view(B, T, hk, dk)
        k = k.view(B, T, hk, dk)
        v = v.view(B, T, hv, dv)
        beta = torch.sigmoid(b)
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())

        if _fla_chunk_gdr is not None and x.is_cuda:
            rep = hv // hk
            q_r = q.repeat_interleave(rep, dim=2) if rep > 1 else q
            k_r = k.repeat_interleave(rep, dim=2) if rep > 1 else k
            core_out, _ = _fla_chunk_gdr(
                q_r,
                k_r,
                v,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens_i64,
            )
        else:
            outs_g: List[torch.Tensor] = []
            for di in range(len(cu_seqlens_cpu) - 1):
                s0, e0 = int(cu_seqlens_cpu[di]), int(cu_seqlens_cpu[di + 1])
                if e0 <= s0:
                    continue
                yc, _ = _torch_chunk_gdr(
                    q[:, s0:e0],
                    k[:, s0:e0],
                    v[:, s0:e0],
                    g[:, s0:e0],
                    beta[:, s0:e0],
                    chunk_size=64,
                    initial_state=None,
                    output_final_state=False,
                    use_qk_l2norm_in_kernel=True,
                )
                outs_g.append(yc)
            core_out = torch.cat(outs_g, dim=1)
        _ = cu_seqlens

        normed = qwen4_rms_norm_gated_sigmoid(
            core_out.reshape(-1, dv), z.reshape(-1, dv), self.gdn_norm_w, eps=self.eps
        ).reshape(B, T, val_dim)
        out = F.linear(normed, self.out_proj)
        if do is not None:
            out = out + do.to(out.dtype)
        return out

    def _run_qsa_single_long_doc(
        self,
        x_doc: torch.Tensor,  # [1, L, 2048]
        q_doc: torch.Tensor,  # [1, L, 16, 256] (post-norm & RoPE)
        k_doc: torch.Tensor,  # [1, L, 2, 256]  (post-norm & RoPE)
        v_doc: torch.Tensor,  # [1, L, 2, 256]
        cos_doc: torch.Tensor,  # [1, L, 1, 32] fp32
        sin_doc: torch.Tensor,  # [1, L, 1, 32] fp32
    ) -> torch.Tensor:
        """Exact `Qwen4MoeTextQSAIndexer` + sparse SDPA for a single document with `L > indexer_budget (2048)`."""
        _, L, _ = x_doc.shape
        nh = self.cfg.indexer_n_heads
        nkv = self.cfg.indexer_kv_heads
        hd_i = self.cfg.indexer_head_dim
        gsz = self.cfg.indexer_compress_ratio
        budget = self.cfg.indexer_budget

        qk = F.linear(x_doc, self.idx_qk_proj)
        qi, ki = torch.split(qk, [nh * hd_i, nkv * hd_i], dim=-1)
        qi = qwen4_rms_norm(qi.view(1, L, nh, hd_i), self.idx_q_norm, eps=self.eps)
        qi = apply_partial_rope_bthd(qi, cos_doc, sin_doc, self.cfg.rot_dim)
        ki = ki.view(1, L, hd_i)

        # Build exact compression mask `[1, 2*L + 1]` for single unpadded document of length L
        comp_mask = torch.arange(-L, 1, device=x_doc.device, dtype=torch.long).unsqueeze(0) + L
        cos64 = torch.cat([cos_doc.squeeze(2), cos_doc.squeeze(2)], dim=-1).to(ki.dtype)
        sin64 = torch.cat([sin_doc.squeeze(2), sin_doc.squeeze(2)], dim=-1).to(ki.dtype)
        states = torch.cat([ki, cos64, sin64], dim=-1)
        groups, _ = prepare_compression_groups(states, comp_mask, group_size=gsz, tail=None)
        keys_g, cos_g, sin_g = groups.split([hd_i, 64, 64], dim=-1)
        kg = qwen4_rms_norm(keys_g.float().mean(dim=2).to(ki.dtype), self.idx_k_norm, eps=self.eps)
        cg32 = cos_g[:, :, 0, :32].float().unsqueeze(2)
        sg32 = sin_g[:, :, 0, :32].float().unsqueeze(2)
        kg = apply_partial_rope_bthd(kg.unsqueeze(2), cg32, sg32, self.cfg.rot_dim).squeeze(2)

        scores = torch.matmul(qi.float(), kg.transpose(-1, -2).float().unsqueeze(1))
        scores = scores.relu().sum(dim=-2) / math.sqrt(float(hd_i))
        topk_idx = select_compression_indices(scores, comp_mask, budget, group_size=gsz)  # [1, L, <=2051]
        sel_mask = build_selection_mask(topk_idx, L).unsqueeze(1)  # [1, 1, L, L] bool

        rep = self.cfg.num_attention_heads // self.cfg.num_key_value_heads
        qt = q_doc.transpose(1, 2).contiguous()
        kt = k_doc.transpose(1, 2).repeat_interleave(rep, dim=1).contiguous()
        vt = v_doc.transpose(1, 2).repeat_interleave(rep, dim=1).contiguous()
        return F.scaled_dot_product_attention(qt, kt, vt, attn_mask=sel_mask, is_causal=False).transpose(
            1, 2
        )

    def _run_qsa_packed(
        self,
        x: torch.Tensor,  # [1, T, 2048]
        cos: torch.Tensor,  # [1, T, 1, 32] fp32
        sin: torch.Tensor,  # [1, T, 1, 32] fp32
        cu_seqlens: torch.Tensor,  # [D + 1] int32
        max_seqlen: int,
        cu_seqlens_cpu: List[int],
        *,
        dq: Optional[torch.Tensor] = None,
        dq_qonly: Optional[torch.Tensor] = None,
        dk: Optional[torch.Tensor] = None,
        dv: Optional[torch.Tensor] = None,
        do: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        nq = self.cfg.num_attention_heads
        nkv = self.cfg.num_key_value_heads
        hd = self.cfg.head_dim

        q_raw = F.linear(x, self.q_proj)
        k_raw = F.linear(x, self.k_proj)
        v_raw = F.linear(x, self.v_proj)
        if dq is not None:
            q_raw = q_raw + dq.to(q_raw.dtype)
        if dk is not None:
            k_raw = k_raw + dk.to(k_raw.dtype)
        if dv is not None:
            v_raw = v_raw + dv.to(v_raw.dtype)

        q, gate = q_raw.view(B, T, nq, hd * 2).chunk(2, dim=-1)
        if dq_qonly is not None:
            q = q + dq_qonly.view(B, T, nq, hd).to(q.dtype)
        gate = gate.reshape(B, T, nq * hd)
        q = apply_partial_rope_bthd(
            qwen4_rms_norm(q, self.q_norm, eps=self.eps), cos, sin, self.cfg.rot_dim
        )
        k = apply_partial_rope_bthd(
            qwen4_rms_norm(k_raw.view(B, T, nkv, hd), self.k_norm, eps=self.eps),
            cos,
            sin,
            self.cfg.rot_dim,
        )
        v = v_raw.view(B, T, nkv, hd)

        # which is bit-for-bit identical to full causal FlashAttention-2!
        if max_seqlen <= self.cfg.indexer_budget and _fa_varlen_func is not None and x.is_cuda:
            attn_out = _fa_varlen_func(
                q[0],
                k[0],
                v[0],
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=int(max_seqlen),
                max_seqlen_k=int(max_seqlen),
                dropout_p=0.0,
                causal=True,
            ).unsqueeze(0)
        else:
            rep = nq // nkv
            chunks_a: List[torch.Tensor] = []
            for di in range(len(cu_seqlens_cpu) - 1):
                s0, e0 = int(cu_seqlens_cpu[di]), int(cu_seqlens_cpu[di + 1])
                L_d = e0 - s0
                if L_d <= 0:
                    continue
                if L_d <= self.cfg.indexer_budget:
                    if _fa_varlen_func is not None and x.is_cuda:
                        cu_one = torch.tensor([0, L_d], device=x.device, dtype=torch.int32)
                        ac = _fa_varlen_func(
                            q[0, s0:e0],
                            k[0, s0:e0],
                            v[0, s0:e0],
                            cu_seqlens_q=cu_one,
                            cu_seqlens_k=cu_one,
                            max_seqlen_q=L_d,
                            max_seqlen_k=L_d,
                            dropout_p=0.0,
                            causal=True,
                        ).unsqueeze(0)
                    else:
                        qt = q[:, s0:e0].transpose(1, 2)
                        kt = k[:, s0:e0].transpose(1, 2).repeat_interleave(rep, dim=1)
                        vt = v[:, s0:e0].transpose(1, 2).repeat_interleave(rep, dim=1)
                        ac = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True).transpose(1, 2)
                else:
                    ac = self._run_qsa_single_long_doc(
                        x[:, s0:e0], q[:, s0:e0], k[:, s0:e0], v[:, s0:e0], cos[:, s0:e0], sin[:, s0:e0]
                    )
                chunks_a.append(ac)
            attn_out = torch.cat(chunks_a, dim=1)

        gated = attn_out.reshape(B, T, nq * hd) * torch.sigmoid(gate)
        out = F.linear(gated, self.o_proj)
        if do is not None:
            out = out + do.to(out.dtype)
        return out

    def forward_packed(
        self,
        hyper_states: torch.Tensor,  # [1, T, 8192]
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        cu_seqlens_i64: torch.Tensor,
        seq_idx_i32: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_cpu: List[int],
        ple_input_ids: Optional[torch.Tensor] = None,
        doc_ids_L: Optional[torch.Tensor] = None,
        prefetched_moe: Optional[Tuple[torch.Tensor, Any, torch.Tensor, Any]] = None,
        next_moe_layer: Optional[FrozenShardedQwen4MoE] = None,
        d_ple_emb: Optional[torch.Tensor] = None,
        dx_attn: Optional[torch.Tensor] = None,
        dq: Optional[torch.Tensor] = None,
        dq_qonly: Optional[torch.Tensor] = None,
        dk: Optional[torch.Tensor] = None,
        dv: Optional[torch.Tensor] = None,
        do: Optional[torch.Tensor] = None,
        dx_mlp: Optional[torch.Tensor] = None,
        d_mlp_out: Optional[torch.Tensor] = None,
        dg_shared: Optional[torch.Tensor] = None,
        du_shared: Optional[torch.Tensor] = None,
        ddn_shared: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, Any, torch.Tensor, Any]]]:
        if self.ple is not None:
            assert ple_input_ids is not None and doc_ids_L is not None
            hyper_states = hyper_states + self.ple.forward_packed(
                hyper_states, ple_input_ids, doc_ids_L, cu_seqlens_cpu, d_ple_emb=d_ple_emb
            )

        pf_cur = prefetched_moe if prefetched_moe is not None else self.moe.prefetch()

        x_attn, inj_attn = qwen4_hc_gated_residual(
            hyper_states,
            self.attn_hc_norm,
            self.attn_hc_down,
            self.attn_hc_up,
            self.attn_hc_inj,
            hc_count=self.cfg.hc_count,
            hidden_size=self.cfg.hidden_size,
            eps=self.eps,
        )
        if dx_attn is not None:
            # and GDN recurrent projections immediately see acoustic features!
            x_attn = x_attn + dx_attn.to(x_attn.dtype)
        if self.layer_type == "linear_attention":
            attn_out = self._run_gdn_packed(
                x_attn, cu_seqlens, cu_seqlens_i64, seq_idx_i32, cu_seqlens_cpu, do=do
            )
        else:
            attn_out = self._run_qsa_packed(
                x_attn,
                cos,
                sin,
                cu_seqlens,
                max_seqlen,
                cu_seqlens_cpu,
                dq=dq,
                dq_qonly=dq_qonly,
                dk=dk,
                dv=dv,
                do=do,
            )
        assert inj_attn is not None
        hyper_states = qwen4_hc_apply_inject(hyper_states, attn_out, inj_attn)

        x_mlp, inj_mlp = qwen4_hc_gated_residual(
            hyper_states,
            self.mlp_hc_norm,
            self.mlp_hc_down,
            self.mlp_hc_up,
            self.mlp_hc_inj,
            hc_count=self.cfg.hc_count,
            hidden_size=self.cfg.hidden_size,
            eps=self.eps,
        )
        if dx_mlp is not None:
            x_mlp = x_mlp + dx_mlp.to(x_mlp.dtype)
        pf_next = (
            next_moe_layer.prefetch()
            if (next_moe_layer is not None and not torch.is_grad_enabled())
            else None
        )
        mlp_out = self.moe(
            x_mlp,
            prefetched=pf_cur,
            dg_shared=dg_shared,
            du_shared=du_shared,
            ddn_shared=ddn_shared,
        )
        if d_mlp_out is not None:
            mlp_out = mlp_out + d_mlp_out.to(mlp_out.dtype)
        assert inj_mlp is not None
        hyper_states = qwen4_hc_apply_inject(hyper_states, mlp_out, inj_mlp)
        return hyper_states, pf_next


class FrozenQwen4Backbone(nn.Module):
    def __init__(
        self,
        model_dir: Path | str = QWEN4_MODEL_DIR_DEFAULT,
        *,
        device: torch.device | str = "cuda:0",
        shard_group: Any = None,
    ) -> None:
        super().__init__()
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.shard_group = shard_group
        self.cfg = Qwen4TextSpec.from_model_dir(self.model_dir)

        ws = dist.get_world_size(shard_group) if shard_group is not None else 1
        rk = dist.get_rank(shard_group) if shard_group is not None else 0
        assert self.cfg.num_experts % ws == 0, (
            f"num_experts ({self.cfg.num_experts}) must be divisible by ws ({ws})"
        )
        exp_per_rank = self.cfg.num_experts // ws
        exp_lo = rk * exp_per_rank
        exp_hi = exp_lo + exp_per_rank

        idx_map: Dict[str, str] = json.loads(
            (self.model_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
        )["weight_map"]
        open_handles: Dict[str, Any] = {}

        def _get_sf(key: str) -> Any:
            sh = idx_map[key]
            h = open_handles.get(sh)
            if h is None:
                h = safe_open(str(self.model_dir / sh), framework="pt", device="cpu")
                open_handles[sh] = h
            return h

        def _load_full(key: str) -> torch.Tensor:
            return _get_sf(key).get_tensor(key)

        def _load_slice0(key: str, lo: int, hi: int) -> torch.Tensor:
            return _get_sf(key).get_slice(key)[lo:hi]

        self.register_buffer(
            "embed_tokens_L",
            _load_full("model.language_model.embed_tokens.weight")
            .to(device=self.device, dtype=torch.bfloat16)
            .contiguous(),
        )
        self.register_buffer(
            "lm_head_L",
            _load_full("lm_head.weight").to(device=self.device, dtype=torch.bfloat16).contiguous(),
        )
        self.register_buffer(
            "final_hc_norm",
            _load_full("model.language_model.hyper_connection_mixer.hc_norm.weight")
            .to(device=self.device, dtype=torch.bfloat16)
            .contiguous(),
        )
        self.register_buffer(
            "final_hc_down",
            _load_full("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")
            .to(device=self.device, dtype=torch.bfloat16)
            .contiguous(),
        )
        self.register_buffer(
            "final_hc_up",
            _load_full("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")
            .to(device=self.device, dtype=torch.bfloat16)
            .contiguous(),
        )

        layers_list: List[FrozenQwen4Layer] = []
        for li in range(self.cfg.num_layers):
            px = f"model.language_model.layers.{li}"
            ple_mod: Optional[FrozenShardedQwen4PLE] = None
            if li == self.cfg.ple_layer_idx:
                n_parts = 128
                sh0_key = f"{px}.ple.ple_embedding.ngram_embedding.shard_0.weight"
                rows_per_part = int(_get_sf(sh0_key).get_slice(sh0_key).get_shape()[0])
                if shard_group is not None:
                    assert n_parts % ws == 0, f"split_ngram_parts ({n_parts}) not divisible by ws ({ws})"
                    parts_per_rk = n_parts // ws
                    p_lo = rk * parts_per_rk
                    p_hi = p_lo + parts_per_rk
                else:
                    p_lo, p_hi = 0, n_parts
                r_lo = p_lo * rows_per_part
                r_hi = p_hi * rows_per_part
                ng_slice = torch.cat(
                    [
                        _load_full(f"{px}.ple.ple_embedding.ngram_embedding.shard_{pi}.weight")
                        for pi in range(p_lo, p_hi)
                    ],
                    dim=0,
                )
                ple_mod = FrozenShardedQwen4PLE(
                    self.cfg,
                    ngram_weight_slice=ng_slice,
                    row_start=r_lo,
                    row_end=r_hi,
                    layer_multipliers=_load_full(f"{px}.ple.ple_embedding.layer_multipliers"),
                    ngram_heads_vocab_sizes=_load_full(f"{px}.ple.ple_embedding.ngram_heads_vocab_sizes"),
                    ngram_heads_offsets=_load_full(f"{px}.ple.ple_embedding.ngram_heads_offsets"),
                    key_proj_w=_load_full(f"{px}.ple.key_proj.weight"),
                    value_proj_w=_load_full(f"{px}.ple.value_proj.weight"),
                    norm_key_w=_load_full(f"{px}.ple.norm_key.weight"),
                    norm_query_w=_load_full(f"{px}.ple.norm_query.weight"),
                    norm_conv_w=_load_full(f"{px}.ple.norm_conv.weight"),
                    conv1d_w=_load_full(f"{px}.ple.conv1d.weight"),
                    shard_group=shard_group,
                    device=self.device,
                )

            moe_mod = FrozenShardedQwen4MoE(
                self.cfg,
                li,
                gate_w=_load_full(f"{px}.mlp.gate.weight"),
                w_gu_local=_load_slice0(f"{px}.mlp.experts.gate_up_proj", exp_lo, exp_hi),
                w_dn_local=_load_slice0(f"{px}.mlp.experts.down_proj", exp_lo, exp_hi),
                sh_gate_w=_load_full(f"{px}.mlp.shared_expert.gate_proj.weight"),
                sh_up_w=_load_full(f"{px}.mlp.shared_expert.up_proj.weight"),
                sh_dn_w=_load_full(f"{px}.mlp.shared_expert.down_proj.weight"),
                sh_router_w=_load_full(f"{px}.mlp.shared_expert_gate.weight"),
                shard_group=shard_group,
                device=self.device,
            )

            td: Dict[str, torch.Tensor] = {
                "attn_hc_norm": _load_full(f"{px}.attn_hyper_connection.hc_norm.weight"),
                "attn_hc_down": _load_full(f"{px}.attn_hyper_connection.input_mix_weight_down.weight"),
                "attn_hc_up": _load_full(f"{px}.attn_hyper_connection.input_mix_weight_up.weight"),
                "attn_hc_inj": _load_full(f"{px}.attn_hyper_connection.block_inject_weight.weight"),
                "mlp_hc_norm": _load_full(f"{px}.mlp_hyper_connection.hc_norm.weight"),
                "mlp_hc_down": _load_full(f"{px}.mlp_hyper_connection.input_mix_weight_down.weight"),
                "mlp_hc_up": _load_full(f"{px}.mlp_hyper_connection.input_mix_weight_up.weight"),
                "mlp_hc_inj": _load_full(f"{px}.mlp_hyper_connection.block_inject_weight.weight"),
            }
            if self.cfg.layer_types[li] == "linear_attention":
                td["in_proj_qkv"] = _load_full(f"{px}.linear_attn.in_proj_qkv.weight")
                td["in_proj_z"] = _load_full(f"{px}.linear_attn.in_proj_z.weight")
                td["in_proj_b"] = _load_full(f"{px}.linear_attn.in_proj_b.weight")
                td["in_proj_a"] = _load_full(f"{px}.linear_attn.in_proj_a.weight")
                td["conv1d_w"] = _load_full(f"{px}.linear_attn.conv1d.weight")
                td["dt_bias"] = _load_full(f"{px}.linear_attn.dt_bias")
                td["A_log"] = _load_full(f"{px}.linear_attn.A_log")
                td["gdn_norm_w"] = _load_full(f"{px}.linear_attn.norm.weight")
                td["out_proj"] = _load_full(f"{px}.linear_attn.out_proj.weight")
            else:
                td["q_proj"] = _load_full(f"{px}.self_attn.q_proj.weight")
                td["k_proj"] = _load_full(f"{px}.self_attn.k_proj.weight")
                td["v_proj"] = _load_full(f"{px}.self_attn.v_proj.weight")
                td["o_proj"] = _load_full(f"{px}.self_attn.o_proj.weight")
                td["q_norm"] = _load_full(f"{px}.self_attn.q_norm.weight")
                td["k_norm"] = _load_full(f"{px}.self_attn.k_norm.weight")
                td["idx_qk_proj"] = _load_full(f"{px}.self_attn.indexer.index_qk_proj.weight")
                td["idx_q_norm"] = _load_full(f"{px}.self_attn.indexer.q_layernorm.weight")
                td["idx_k_norm"] = _load_full(f"{px}.self_attn.indexer.k_layernorm.weight")

            layers_list.append(FrozenQwen4Layer(self.cfg, li, td, moe_mod, ple_mod, self.device))

        open_handles.clear()
        self.layers = nn.ModuleList(layers_list)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def embed_l_ids(
        self,
        l_ids: torch.Tensor,  # [1, T] long (may contain SLOT_NEUTRAL=-1 or -2)
        neutral_emb_L: torch.Tensor,  # [2048] fp32/bf16
        audio_cont_emb_L: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Embed `l_ids` into `[1, T, 2048]` BF16 AND construct clean `ple_input_ids [1, T]` (`eos_token_id` on `<N>`)."""
        is_neutral = l_ids == -1
        is_cont = l_ids == -2
        safe_ids = l_ids.clamp(min=0, max=self.cfg.vocab_size - 1)
        emb = F.embedding(safe_ids, self.embed_tokens_L)
        if bool(is_neutral.any().item()):
            n_vec = neutral_emb_L.to(device=emb.device, dtype=emb.dtype).view(1, 1, -1)
            emb = torch.where(is_neutral.unsqueeze(-1), n_vec, emb)
        if audio_cont_emb_L is not None and bool(is_cont.any().item()):
            c_vec = audio_cont_emb_L.to(device=emb.device, dtype=emb.dtype).view(1, 1, -1)
            emb = torch.where(is_cont.unsqueeze(-1), c_vec, emb)
        ple_ids = torch.where(l_ids >= 0, safe_ids, torch.full_like(safe_ids, self.cfg.eos_token_id))
        return emb, ple_ids

    def apply_final_mixer(self, hyper_states: torch.Tensor) -> torch.Tensor:
        mixed, _ = qwen4_hc_gated_residual(
            hyper_states,
            self.final_hc_norm,
            self.final_hc_down,
            self.final_hc_up,
            None,
            hc_count=self.cfg.hc_count,
            hidden_size=self.cfg.hidden_size,
            eps=self.cfg.rms_norm_eps,
        )
        return mixed

    def frozen_hash(self) -> str:
        h = hashlib.sha256()
        for t in (
            self.embed_tokens_L[:8],
            self.lm_head_L[:8],
            self.final_hc_norm,
            self.layers[0].moe.gate_w[:4],
        ):
            arr = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            h.update(arr)
        return h.hexdigest()[:16]


# ============================================================================


# ============================================================================
class Qwen4FullAToLLink(nn.Module):
    full_bridge: bool = True

    def __init__(
        self,
        *,
        is_qsa: bool,
        d_s: int = 2304,
        ffn_s: int = 6144,
        d_b: int = 2048,
        q_only_b: int = 4096,
        kv_b: int = 512,
        rank: int = 384,
    ) -> None:
        super().__init__()
        self.is_qsa = bool(is_qsa)
        self.ffn_s = int(ffn_s)
        self.q_only_b = int(q_only_b)
        self.kv_b = int(kv_b)
        self.rank = int(rank)

        self.s2b_attn_pre = LowRankPhasePort(
            d_s, d_b, rank=rank, n_phases=1, zero_init_b=True, out_scale=1.0
        )
        if self.is_qsa:
            self.s2b_qkv: Optional[LowRankPhasePort] = LowRankPhasePort(
                d_s, q_only_b + 2 * kv_b, rank=rank, n_phases=1, zero_init_b=True, out_scale=1.0
            )
        else:
            self.s2b_qkv = None
        self.s2b_o = LowRankPhasePort(d_s, d_b, rank=rank, n_phases=1, zero_init_b=True, out_scale=1.0)
        self.s2b_moe_pre = LowRankPhasePort(
            d_s, d_b, rank=rank, n_phases=1, zero_init_b=True, out_scale=1.0
        )
        self.s2b_moe_post = LowRankPhasePort(
            ffn_s, d_b, rank=rank, n_phases=1, zero_init_b=True, out_scale=1.0
        )

    def split_qkv_b(self, qkv_delta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dq_q, dk, dv = torch.split(qkv_delta, [self.q_only_b, self.kv_b, self.kv_b], dim=-1)
        return dq_q, dk, dv


class AudioStationFeatsList(list):
    ac_bypass: Optional[torch.Tensor] = None


def build_ac_bypass_tensor(
    aut_flat: Optional[torch.Tensor],
    cam_chunks: Optional[torch.Tensor],
    cam_valid: Optional[torch.Tensor] = None,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> Optional[torch.Tensor]:
    """Construct per-modality RMS-normalized `[C, 7168]` (`6144 AuT + 1024 sqrt(2)*CAM++`) physical acoustic/prosody features."""
    if aut_flat is None or aut_flat.numel() == 0:
        return None
    c_n = int(aut_flat.shape[0])
    af = aut_flat.reshape(c_n, 6144).float()
    z_aut = af * torch.rsqrt(af.square().mean(dim=-1, keepdim=True) + 1e-6)
    if cam_chunks is not None and cam_chunks.numel() > 0:
        cf = cam_chunks[:c_n].reshape(c_n, 1024).float().to(af.device)
        z_cam = cf * torch.rsqrt(cf.square().mean(dim=-1, keepdim=True) + 1e-6) * 1.41421356
        if cam_valid is not None and cam_valid.numel() >= c_n:
            z_cam = z_cam * cam_valid[:c_n].reshape(c_n, 1).to(device=af.device, dtype=z_cam.dtype)
    else:
        z_cam = torch.zeros((c_n, 1024), device=af.device, dtype=torch.float32)
    return torch.cat([z_aut, z_cam], dim=-1).to(dtype).contiguous()


def build_qwen4_omni_bridges(
    *,
    bridge_arch: str = "omni_long_ema",
    rank_al: int = 384,
    ple_embed_rank: int = 256,
    device: torch.device | str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """Construct the selected 16-station bridge without a pretrained language or hearing model."""
    from omni_hearing import OmniHearingBridges

    if bridge_arch != "omni_long_ema":
        raise ValueError(f"Unknown OSS architecture {bridge_arch!r}")
    return OmniHearingBridges(
        scheme="long_ema", rank_al=int(rank_al), ple_rank=int(ple_embed_rank), device=device, dtype=dtype
    )


def inspect_qwen4_bridge_ckpt(ckpt_path: Path | str) -> Dict[str, Any]:
    """Validate the released bridge layout independently of filenames."""
    p = Path(ckpt_path)
    with safe_open(str(p), framework="pt", device="cpu") as sf:
        keys = set(sf.keys())
        md = sf.metadata() or {}
        spec = json.loads(md.get("spec_json", "{}"))
        if (
            len(keys) != 549
            or "xkv_adapters.0.ema_logit" not in keys
            or "neutral_emb_L" not in keys
            or tuple(sf.get_slice("neutral_emb_L").get_shape()) != (2048,)
            or spec.get("thinker_num_layers", 24) != 24
        ):
            raise ValueError("Expected a complete Skydive-Neo-OSS long EMA bridge")
        rank = sf.get_slice("link_A_L.0.s2b_moe_pre.a.weight").get_shape()[0]
        ple = sf.get_slice("link_A_L_ple.a.weight").get_shape()[0]
        if (rank, ple) != (384, 256):
            raise ValueError("Unexpected OSS bridge projection sizes")
    return {
        "is_qwen4": True,
        "omni_hearing": True,
        "scheme": "long_ema",
        "bridge_arch": "omni_long_ema",
        "rank_al": rank,
        "ple_embed_rank": ple,
    }


def build_and_load_qwen4_bridges_from_ckpt(
    ckpt_path: Path | str, *, device: torch.device | str = "cuda:0", dtype: torch.dtype = torch.bfloat16
) -> Tuple[nn.Module, Dict[str, Any]]:
    info = inspect_qwen4_bridge_ckpt(ckpt_path)
    br = build_qwen4_omni_bridges(
        bridge_arch=info["bridge_arch"],
        rank_al=info["rank_al"],
        ple_embed_rank=info["ple_embed_rank"],
        device=device,
        dtype=dtype,
    )
    st = load_qwen4_bridges_hotstart(br, ckpt_path)
    if st["loaded"] != st["total_bridge_keys"] or st["skipped_shape"]:
        raise ValueError(f"Bridge tensor mismatch: {st}")
    return br, {**info, **st}


def load_qwen4_bridges_hotstart(
    bridges: nn.Module,
    ckpt_path: Path | str,
) -> Dict[str, int]:

    p = Path(ckpt_path)
    assert p.is_file(), f"Hotstart checkpoint not found: {p}"
    cur_sd = bridges.state_dict()
    loaded = 0
    skipped_shape = 0
    loaded_keys = set()
    with safe_open(str(p), framework="pt", device="cpu") as sf:
        avail = set(sf.keys())

        skip_prefixes = []
        for mod_px, in_k in (
            ("link_AuT_L_embed.", "link_AuT_L_embed.fc1.weight"),
            ("link_AuT_L_ple.", "link_AuT_L_ple.fc1.weight"),
            ("duplex_head.", "duplex_head.in_proj.weight"),
        ):
            if in_k in cur_sd and (
                in_k not in avail or tuple(sf.get_tensor(in_k).shape) != tuple(cur_sd[in_k].shape)
            ):
                skip_prefixes.append(mod_px)
        for ii in range(16):
            xk = f"xkv_adapters.{ii}.in_proj.weight"
            if xk in cur_sd and (
                xk not in avail or tuple(sf.get_tensor(xk).shape) != tuple(cur_sd[xk].shape)
            ):
                skip_prefixes.append(f"xkv_adapters.{ii}.")

        for k, dst in cur_sd.items():
            if k not in avail:
                continue
            if any(k.startswith(px) for px in skip_prefixes):
                skipped_shape += 1
                continue
            src = sf.get_tensor(k)
            if tuple(src.shape) == tuple(dst.shape):
                dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
                loaded += 1
                loaded_keys.add(k)
            else:
                skipped_shape += 1
        if (
            "aut_stem_tap_proj.b.weight" not in loaded_keys
            and getattr(bridges, "aut_stem_tap_proj", None) is not None
        ):
            bridges.aut_stem_tap_proj.b.weight.data.zero_()
        if (
            "aut_deep_tap_projs.0.b.weight" not in loaded_keys
            and getattr(bridges, "aut_deep_tap_projs", None) is not None
        ):
            for _p_aut in bridges.aut_deep_tap_projs:
                _p_aut.b.weight.data.zero_()
        l0_aut = getattr(bridges, "link_AuT_L_embed", None)
        if l0_aut is not None:
            if hasattr(l0_aut, "b") and "link_AuT_L_embed.b.weight" not in loaded_keys:
                l0_aut.b.weight.data.zero_()
            elif hasattr(l0_aut, "fc2") and "link_AuT_L_embed.fc2.weight" not in loaded_keys:
                l0_aut.fc2.weight.data.zero_()
            if (
                getattr(l0_aut, "md_res", None) is not None
                and "link_AuT_L_embed.md_res.fc2.weight" not in loaded_keys
            ):
                l0_aut.md_res.fc2.weight.data.zero_()
        ple_aut = getattr(bridges, "link_AuT_L_ple", None)
        if ple_aut is not None:
            if hasattr(ple_aut, "b") and "link_AuT_L_ple.b.weight" not in loaded_keys:
                ple_aut.b.weight.data.zero_()
            elif hasattr(ple_aut, "fc2") and "link_AuT_L_ple.fc2.weight" not in loaded_keys:
                ple_aut.fc2.weight.data.zero_()
            if (
                getattr(ple_aut, "md_res", None) is not None
                and "link_AuT_L_ple.md_res.fc2.weight" not in loaded_keys
            ):
                ple_aut.md_res.fc2.weight.data.zero_()
        if (
            "link_AuT_L_deep.0.b.weight" not in avail
            and getattr(bridges, "link_AuT_L_deep", None) is not None
        ):
            for _p_ac in bridges.link_AuT_L_deep:
                _p_ac.b.weight.data.zero_()
        if (
            "r_post_summary_projs.0.b.weight" not in avail
            and getattr(bridges, "r_post_summary_projs", None) is not None
        ):
            for _p_sum in bridges.r_post_summary_projs:
                _p_sum.b.weight.data.zero_()
    return {"loaded": loaded, "skipped_shape": skipped_shape, "total_bridge_keys": len(cur_sd)}


def save_qwen4_bridges_safetensors(
    bridges: nn.Module,
    out_path: Path | str,
    *,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    for k, t in bridges.state_dict().items():
        tensors[k] = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    meta = {str(k): str(v) for k, v in (extra_meta or {}).items()}
    meta["arch_version"] = str(bridges.spec.get("arch_version", "Skydive-Neo-OSS"))
    meta["spec_json"] = json.dumps(bridges.spec)
    save_file(tensors, str(out_p), metadata=meta)
    return out_p


class SkydiveNeoOSS(nn.Module):
    def __init__(
        self,
        *,
        backbone_qwen4: FrozenQwen4Backbone,
        bridges: nn.Module,
        vit: Optional[nn.Module] = None,
        device: Optional[torch.device] = None,
        l_coupled_layers: Optional[Sequence[int]] = None,
        a_station_map: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        self.__dict__["backbone_qwen4"] = backbone_qwen4
        self.__dict__["vit"] = vit
        self.bridges = bridges
        self.device = device or backbone_qwen4.device
        eff_l_layers = (
            l_coupled_layers
            if l_coupled_layers is not None
            else getattr(bridges, "l_coupled_layers", QWEN4_COUPLED_10_LAYERS)
        )
        eff_a_map = (
            a_station_map
            if a_station_map is not None
            else getattr(bridges, "a_station_map", QWEN4_A_STATION_MAP)
        )
        self.l_coupled_layers = tuple(int(x) for x in eff_l_layers)
        self.a_station_map = tuple(int(x) for x in eff_a_map)
        assert len(self.l_coupled_layers) == len(self.bridges.link_A_L) == len(self.a_station_map)

    @property
    def language_backbone(self) -> FrozenQwen4Backbone:

        return self.backbone_qwen4

    def freeze_all_except_bridges(
        self,
        *,
        freeze_neutral_emb: bool = False,
    ) -> Tuple[int, int]:
        trainable = 0
        frozen = 0
        for name, p in self.bridges.named_parameters():
            if name == "neutral_emb_L" and freeze_neutral_emb:
                p.requires_grad_(False)
                frozen += p.numel()
            else:
                p.requires_grad_(True)
                trainable += p.numel()
        if self.vit is not None:
            for p in self.vit.parameters():
                p.requires_grad_(False)
        return trainable, frozen

    def forward_packed_128k(
        self,
        *,
        l_ids: torch.Tensor,
        doc_ids_L: torch.Tensor,
        a_src_idx: Optional[torch.Tensor],
        a_station_feats: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]],
        pos_3d_cpu: torch.Tensor,
        vis_embeds: Optional[torch.Tensor] = None,
        station_ckpt: bool = True,
        return_pre_mixer_4stream: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """Run 40-Layer Frozen `Qwen4-35B-A3B` + Layer-0 `link_A_L_embed` + 10-Station QSA `link_A_L` injection."""
        dev = self.device
        bq4 = self.backbone_qwen4
        br = self.bridges

        mL = build_varlen_meta_cpu(doc_ids_L)
        cuL_cpu: List[int] = mL["cu_seqlens"].tolist()
        _, cuL, seqL, mlL = _meta_to_device(mL, dev)
        cuL_i64 = cuL.to(dtype=torch.int64)
        doc_ids_dev = doc_ids_L.to(device=dev, dtype=torch.long, non_blocking=True)
        seq_idx_i32 = doc_ids_dev.to(dtype=torch.int32).contiguous()
        _ = seqL

        pos_3d = pos_3d_cpu.to(device=dev, non_blocking=True)
        cosL, sinL = compute_interleaved_mrope_cos_sin(
            pos_3d, bq4.cfg.rot_dim, bq4.cfg.rope_theta, bq4.cfg.mrope_section
        )

        l_ids_dev = l_ids.to(device=dev, non_blocking=True)
        h_init, ple_input_ids = bq4.embed_l_ids(l_ids_dev, br.neutral_emb_L, br.audio_cont_emb_L)
        dtype = h_init.dtype

        if vis_embeds is not None and vis_embeds.numel() > 0:
            img_mask = l_ids_dev.reshape(-1) == QWEN4_IMAGE_TOKEN_ID
            n_slots = int(img_mask.sum().item())
            assert n_slots == int(vis_embeds.shape[0]), (
                f"Image slot mismatch: {n_slots} vs {vis_embeds.shape[0]}"
            )
            h_flat = h_init.reshape(-1, h_init.shape[-1]).clone()
            h_flat[img_mask] = vis_embeds.to(device=dev, dtype=dtype)
            h_init = h_flat.unsqueeze(0)

        has_audio = (
            (a_station_feats is not None) and (len(a_station_feats) > 0) and (a_src_idx is not None)
        )
        a_src_1d = (
            a_src_idx.to(device=dev, dtype=torch.long, non_blocking=True).reshape(-1)
            if has_audio
            else None
        )

        if has_audio and a_src_1d is not None and hasattr(br, "link_A_L_embed"):
            a_emb_src = a_station_feats[-1][2]  # type: ignore[index]
            if a_emb_src.shape[0] > 0:
                h_init = h_init + br.link_A_L_embed(a_emb_src, gather_idx=a_src_1d).unsqueeze(0).to(dtype)

        ac_bp: Optional[torch.Tensor] = getattr(a_station_feats, "ac_bypass", None) if has_audio else None
        if (
            has_audio
            and a_src_1d is not None
            and ac_bp is not None
            and ac_bp.shape[0] > 0
            and hasattr(br, "link_AuT_L_embed")
        ):
            h_init = h_init + br.link_AuT_L_embed(ac_bp, gather_idx=a_src_1d).unsqueeze(0).to(dtype)

        a_ple_src: Optional[torch.Tensor] = None
        if has_audio and a_src_1d is not None and hasattr(br, "link_A_L_ple"):
            a_top_n2a = a_station_feats[-1][2]  # type: ignore[index]
            if a_top_n2a.shape[0] > 0:
                a_ple_src = a_top_n2a

        hyper_L = h_init.repeat(1, 1, bq4.cfg.hc_count)
        l_layer_to_st = {ll: si for si, ll in enumerate(self.l_coupled_layers)}

        def _run_coupled_layer(
            st_q4: int,
            li_l: int,
            _hyper: torch.Tensor,
            na: Optional[torch.Tensor],
            aa: Optional[torch.Tensor],
            n2a: Optional[torch.Tensor],
            mida: Optional[torch.Tensor],
            pf_moe: Optional[Tuple[torch.Tensor, Any, torch.Tensor, Any]],
            nxt_moe: Optional[FrozenShardedQwen4MoE],
        ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, Any, torch.Tensor, Any]]]:
            ly = bq4.layers[li_l]
            lk = br.link_A_L[st_q4]
            use_wq_cache = bool(station_ckpt and torch.is_grad_enabled())
            with recompute_cache_wq_ctx(use_wq_cache):
                d_ple = (
                    br.link_A_L_ple(a_ple_src, gather_idx=a_src_1d).unsqueeze(0)
                    if (li_l == bq4.cfg.ple_layer_idx and a_ple_src is not None and a_src_1d is not None)
                    else None
                )
                if (
                    li_l == bq4.cfg.ple_layer_idx
                    and ac_bp is not None
                    and ac_bp.shape[0] > 0
                    and a_src_1d is not None
                    and getattr(br, "link_AuT_L_ple", None) is not None
                ):
                    d_ple_ac = br.link_AuT_L_ple(ac_bp, gather_idx=a_src_1d).unsqueeze(0)  # type: ignore[misc]
                    d_ple = d_ple_ac if d_ple is None else (d_ple + d_ple_ac)
                if getattr(lk, "full_bridge", False):
                    has_na = na is not None and na.shape[0] > 0 and a_src_1d is not None
                    dx_attn = lk.s2b_attn_pre(na, gather_idx=a_src_1d).unsqueeze(0) if has_na else None
                    if lk.is_qsa and has_na and lk.s2b_qkv is not None:
                        dq_qonly, dk, dv = lk.split_qkv_b(
                            lk.s2b_qkv(na, gather_idx=a_src_1d).unsqueeze(0)
                        )
                    else:
                        dq_qonly = dk = dv = None
                    do = (
                        lk.s2b_o(aa, gather_idx=a_src_1d).unsqueeze(0)
                        if (aa is not None and aa.shape[0] > 0 and a_src_1d is not None)
                        else None
                    )
                    dx_mlp = (
                        lk.s2b_moe_pre(n2a, gather_idx=a_src_1d).unsqueeze(0)
                        if (n2a is not None and n2a.shape[0] > 0 and a_src_1d is not None)
                        else None
                    )
                    d_mlp_out = (
                        lk.s2b_moe_post(mida, gather_idx=a_src_1d).unsqueeze(0)
                        if (mida is not None and mida.shape[0] > 0 and a_src_1d is not None)
                        else None
                    )
                    if (
                        st_q4 in (3, 7, 11, 15)
                        and ac_bp is not None
                        and ac_bp.shape[0] > 0
                        and a_src_1d is not None
                        and hasattr(br, "link_AuT_L_deep")
                    ):
                        d_ac_2 = br.link_AuT_L_deep[st_q4 // 4](ac_bp, gather_idx=a_src_1d).unsqueeze(0)
                        d_ac_a, d_ac_m = d_ac_2.chunk(2, dim=-1)
                        dx_attn = d_ac_a if dx_attn is None else (dx_attn + d_ac_a)
                        d_mlp_out = d_ac_m if d_mlp_out is None else (d_mlp_out + d_ac_m)
                    return ly.forward_packed(
                        _hyper,
                        cos=cosL,
                        sin=sinL,
                        cu_seqlens=cuL,
                        cu_seqlens_i64=cuL_i64,
                        seq_idx_i32=seq_idx_i32,
                        max_seqlen=mlL,
                        cu_seqlens_cpu=cuL_cpu,
                        ple_input_ids=ple_input_ids if li_l == bq4.cfg.ple_layer_idx else None,
                        doc_ids_L=doc_ids_dev if li_l == bq4.cfg.ple_layer_idx else None,
                        prefetched_moe=pf_moe,
                        next_moe_layer=nxt_moe,
                        d_ple_emb=d_ple,
                        dx_attn=dx_attn,
                        dq_qonly=dq_qonly,
                        dk=dk,
                        dv=dv,
                        do=do,
                        dx_mlp=dx_mlp,
                        d_mlp_out=d_mlp_out,
                    )

                if na is not None and na.shape[0] > 0 and a_src_1d is not None:
                    dq, dk, dv = lk.split_qkv_b(lk.s2b_qkv(na, gather_idx=a_src_1d).unsqueeze(0))
                else:
                    dq = dk = dv = None
                do = (
                    lk.s2b_o(aa, gather_idx=a_src_1d).unsqueeze(0)
                    if (aa is not None and aa.shape[0] > 0 and a_src_1d is not None)
                    else None
                )
                if n2a is not None and n2a.shape[0] > 0 and a_src_1d is not None:
                    dg, du = lk.split_gu_b(lk.s2b_ffn_gu(n2a, gather_idx=a_src_1d).unsqueeze(0))
                else:
                    dg = du = None
                ddn = (
                    lk.s2b_ffn_dn(mida, gather_idx=a_src_1d).unsqueeze(0)
                    if (mida is not None and mida.shape[0] > 0 and a_src_1d is not None)
                    else None
                )
                return ly.forward_packed(
                    _hyper,
                    cos=cosL,
                    sin=sinL,
                    cu_seqlens=cuL,
                    cu_seqlens_i64=cuL_i64,
                    seq_idx_i32=seq_idx_i32,
                    max_seqlen=mlL,
                    cu_seqlens_cpu=cuL_cpu,
                    ple_input_ids=ple_input_ids if li_l == bq4.cfg.ple_layer_idx else None,
                    doc_ids_L=doc_ids_dev if li_l == bq4.cfg.ple_layer_idx else None,
                    prefetched_moe=pf_moe,
                    next_moe_layer=nxt_moe,
                    d_ple_emb=d_ple,
                    dq=dq,
                    dk=dk,
                    dv=dv,
                    do=do,
                    dg_shared=dg,
                    du_shared=du,
                    ddn_shared=ddn,
                )

        def _run_plain_layer(
            li_l: int,
            _hyper: torch.Tensor,
            pf_moe: Optional[Tuple[torch.Tensor, Any, torch.Tensor, Any]],
            nxt_moe: Optional[FrozenShardedQwen4MoE],
        ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, Any, torch.Tensor, Any]]]:
            ly = bq4.layers[li_l]
            use_wq_cache = bool(station_ckpt and torch.is_grad_enabled())
            with recompute_cache_wq_ctx(use_wq_cache):
                d_ple = (
                    br.link_A_L_ple(a_ple_src, gather_idx=a_src_1d).unsqueeze(0)
                    if (li_l == bq4.cfg.ple_layer_idx and a_ple_src is not None and a_src_1d is not None)
                    else None
                )
                if (
                    li_l == bq4.cfg.ple_layer_idx
                    and ac_bp is not None
                    and ac_bp.shape[0] > 0
                    and a_src_1d is not None
                    and getattr(br, "link_AuT_L_ple", None) is not None
                ):
                    d_ple_ac = br.link_AuT_L_ple(ac_bp, gather_idx=a_src_1d).unsqueeze(0)  # type: ignore[misc]
                    d_ple = d_ple_ac if d_ple is None else (d_ple + d_ple_ac)
                return ly.forward_packed(
                    _hyper,
                    cos=cosL,
                    sin=sinL,
                    cu_seqlens=cuL,
                    cu_seqlens_i64=cuL_i64,
                    seq_idx_i32=seq_idx_i32,
                    max_seqlen=mlL,
                    cu_seqlens_cpu=cuL_cpu,
                    ple_input_ids=ple_input_ids if li_l == bq4.cfg.ple_layer_idx else None,
                    doc_ids_L=doc_ids_dev if li_l == bq4.cfg.ple_layer_idx else None,
                    prefetched_moe=pf_moe,
                    next_moe_layer=nxt_moe,
                    d_ple_emb=d_ple,
                )

        pf_moe_carry: Optional[Tuple[torch.Tensor, Any, torch.Tensor, Any]] = None
        if not torch.is_grad_enabled():
            pf_moe_carry = bq4.layers[0].moe.prefetch()

        for li_l in range(bq4.cfg.num_layers):
            nxt_moe = (
                bq4.layers[li_l + 1].moe
                if (li_l + 1 < bq4.cfg.num_layers and not torch.is_grad_enabled())
                else None
            )
            if li_l in l_layer_to_st:
                st_q4 = l_layer_to_st[li_l]
                if has_audio:
                    st_a = self.a_station_map[st_q4]
                    na, aa, n2a, mida = a_station_feats[st_a]  # type: ignore[index]
                    if station_ckpt and torch.is_grad_enabled():
                        hyper_L = checkpoint(
                            lambda _x, _na, _aa, _n2a, _ma, _sq=st_q4, _li=li_l: _run_coupled_layer(
                                _sq, _li, _x, _na, _aa, _n2a, _ma, None, None
                            )[0],
                            hyper_L,
                            na,
                            aa,
                            n2a,
                            mida,
                            use_reentrant=False,
                        )
                        pf_moe_carry = None
                    else:
                        hyper_L, pf_moe_carry = _run_coupled_layer(
                            st_q4, li_l, hyper_L, na, aa, n2a, mida, pf_moe_carry, nxt_moe
                        )
                else:
                    hyper_L, pf_moe_carry = _run_coupled_layer(
                        st_q4, li_l, hyper_L, None, None, None, None, pf_moe_carry, nxt_moe
                    )
            else:
                plain_stride = max(1, int(getattr(self, "plain_ckpt_stride", 2)))
                if station_ckpt and torch.is_grad_enabled() and (li_l % plain_stride == 0):
                    hyper_L = checkpoint(
                        lambda _x, _li=li_l: _run_plain_layer(_li, _x, None, None)[0],
                        hyper_L,
                        use_reentrant=False,
                    )
                    pf_moe_carry = None
                else:
                    hyper_L, pf_moe_carry = _run_plain_layer(li_l, hyper_L, pf_moe_carry, nxt_moe)

        norm_L = bq4.apply_final_mixer(hyper_L)
        if return_pre_mixer_4stream:
            return norm_L, hyper_L
        return norm_L
