#!/usr/bin/env python3
"""Generalized `TP=2/4/8` Lossless Sharded `Qwen3.8-27B` + Native MTP + NVSwitch P2P CUDA-Graphed Engine.

Strict Design Invariants (100% Zero Pruning & 100% Lossless):
  1. ZERO Pruning:
     - Full 64 layers (`48 GDN + 16 Full-Attention`), full `5120 / 17408` dimensions;
     - Full `248,320` vocabulary (`31,040` rows/rank at TP=8) + exact deterministic global argmax;
     - Full 720P visual tokens, Layer-0 `link_A_L_embed` + 16-station `link_A_L` audio bridge.
  2. One-Shot NVSwitch P2P AllReduce + Fused Residual + GemmaRMSNorm + 128-pt RHT:
     - Replaces 128 NCCL AllReduces + 128 Residual Adds + 128 RMSNorm+RHT128 launches inside `verify_graph` /
       `commit_graphs` with 128 single-kernel CUDA-Graph-safe NVLink P2P fused operations!
     - Replaces NCCL `all_gather_into_tensor` in global argmax with ~2 us P2P NVLink argmax!
  3. Flexible Native Qwen3.8-27B MTP Speculative Depth (`draft_k = 1..7`, `M = 2..8`):
     - Sharded `TP=2/4/8` (`fc` split across `ne` / `nh` halves + `n_q_local=3, n_kv_local=1, ffn_local=2176` at TP=8);
     - Per-projection startup auto-tuner choosing faster exact kernel (`c8_g128_u2_splitk4` vs Hopper BF16 cuBLASLt);
     - Zero-copy static 128K arena (`SLOT_SYS`, `SLOT_PRE_SCREEN`, `SLOT_TURN0_ANCHOR`, `SLOT_LIVE`, `SLOT_SYS_REPLY`).
"""
from __future__ import annotations

import sys as _skydive_sys
from pathlib import Path as _SkydivePath

_SKYDIVE_REPO_ROOT = _SkydivePath(__file__).resolve().parents[1]
for _sub in ("engine", "engine/_prim", "server", "mac_client", "training", "benchmarks", "open-skydive/src"):
    _p = str(_SKYDIVE_REPO_ROOT / _sub)
    if _p not in _skydive_sys.path:
        _skydive_sys.path.insert(0, _p)

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open

from fast_tp_27b_kernels import NVSwitchP2PGroup, get_tp_fast_ext
from mtp_4t_av_gui import MTP_CANONICAL_KEY_MAP

try:
    from flash_attn import flash_attn_varlen_func as _fa_varlen_func
    from flash_attn import flash_attn_with_kvcache as _fa_with_kvcache
except Exception:
    _fa_varlen_func = None
    _fa_with_kvcache = None


SLOT_SYS = 0
SLOT_PRE_SCREEN = 1
SLOT_TURN0_ANCHOR = 2
SLOT_LIVE = 3
SLOT_SYS_REPLY = 4
NUM_ARENA_SLOTS = 5


@dataclass
class ArenaSlotMeta:
    computed_len: int = 0
    mrope_pos: int = 0
    mtp_computed_len: int = 0
    has_pending_mtp: bool = False


@dataclass
class Sharded27BLayer:
    layer_idx: int
    layer_type: str
    slot_idx: int
    in_norm: torch.Tensor
    post_norm: torch.Tensor
    su_in: torch.Tensor
    su_mlp: torch.Tensor
    su_out_local: torch.Tensor
    su_dn_local: torch.Tensor
    gu_c8: torch.Tensor
    gu_sc: torch.Tensor
    dn_c8: torch.Tensor
    dn_sc: torch.Tensor
    qkv_c8: Optional[torch.Tensor] = None
    qkv_sc: Optional[torch.Tensor] = None
    o_c8: Optional[torch.Tensor] = None
    o_sc: Optional[torch.Tensor] = None
    q_norm: Optional[torch.Tensor] = None
    k_norm: Optional[torch.Tensor] = None
    qzab_c8: Optional[torch.Tensor] = None
    qzab_sc: Optional[torch.Tensor] = None
    gdn_o_c8: Optional[torch.Tensor] = None
    gdn_o_sc: Optional[torch.Tensor] = None
    conv1d_w: Optional[torch.Tensor] = None
    A_log: Optional[torch.Tensor] = None
    dt_bias: Optional[torch.Tensor] = None
    gdn_norm: Optional[torch.Tensor] = None
    gu_bf16: Optional[torch.Tensor] = None
    dn_bf16: Optional[torch.Tensor] = None
    qkv_bf16: Optional[torch.Tensor] = None
    o_bf16: Optional[torch.Tensor] = None
    qzab_bf16: Optional[torch.Tensor] = None
    gdn_o_bf16: Optional[torch.Tensor] = None


class TPNativeMTPHead:
    """`TP=2/4/8` Sharded Native `Qwen3.8-27B` 1-Layer MTP Predictor (`mtp.*`) with NVSwitch P2P AllReduce."""

    def __init__(
        self,
        qwen38_dir: Path | str,
        *,
        tp_rank: int,
        tp_size: int,
        tp_group: Any,
        device: torch.device,
        p2p: NVSwitchP2PGroup,
        ext_tp: Any,
        eps: float = 1e-6,
    ) -> None:
        assert tp_size in (2, 4, 8) and 0 <= tp_rank < tp_size
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.tp_group = tp_group
        self.device = device
        self.p2p = p2p
        self.ext_tp = ext_tp
        self.eps = float(eps)

        self.n_q_local = 24 // self.tp_size
        self.n_kv_local = max(1, 4 // self.tp_size)
        self.kv_start = (self.tp_rank * 4) // self.tp_size
        self.ffn_local = 17408 // self.tp_size

        p = Path(qwen38_dir)
        if p.is_dir():
            sf_path = p / "model-00018-of-00018.safetensors"
            if not sf_path.is_file():
                idx = json.loads((p / "model.safetensors.index.json").read_text(encoding="utf-8"))
                sf_path = p / idx["weight_map"]["mtp.fc.weight"]
        else:
            sf_path = p
        assert sf_path.is_file(), f"Native MTP safetensors not found: {sf_path}"

        raw: Dict[str, torch.Tensor] = {}
        with safe_open(str(sf_path), framework="pt", device="cpu") as sf:
            for attr_name, ckpt_key in MTP_CANONICAL_KEY_MAP:
                raw[attr_name] = sf.get_tensor(ckpt_key).to(dtype=torch.bfloat16)

        r = self.tp_rank
        half_tp = self.tp_size // 2
        self.fc_use_emb = r < half_tp
        sub_r = r if self.fc_use_emb else (r - half_tp)
        self.fc_col_w = 5120 // half_tp  # 5120 (TP=2), 2560 (TP=4), 1280 (TP=8)
        self.fc_col_off = sub_r * self.fc_col_w
        if self.fc_use_emb:
            self.pre_fc_norm_w = raw["pre_fc_norm_embedding_weight"].to(device).contiguous()
            self.fc_local = raw["fc_weight"][:, self.fc_col_off : self.fc_col_off + self.fc_col_w].to(device).contiguous()
        else:
            self.pre_fc_norm_w = raw["pre_fc_norm_hidden_weight"].to(device).contiguous()
            self.fc_local = (
                raw["fc_weight"][:, 5120 + self.fc_col_off : 5120 + self.fc_col_off + self.fc_col_w].to(device).contiguous()
            )

        self.in_norm_w = raw["input_layernorm_weight"].to(device).contiguous()
        q_row = self.n_q_local * 512
        kv_row = self.n_kv_local * 256
        q_loc = raw["q_proj_weight"][r * q_row : (r + 1) * q_row, :]
        k_loc = raw["k_proj_weight"][self.kv_start * 256 : self.kv_start * 256 + kv_row, :]
        v_loc = raw["v_proj_weight"][self.kv_start * 256 : self.kv_start * 256 + kv_row, :]
        self.qkv_w = torch.cat([q_loc, k_loc, v_loc], dim=0).to(device).contiguous()
        self.kv_w = self.qkv_w[q_row:, :].contiguous()
        self.q_norm_w = raw["q_norm_weight"].to(device).contiguous()
        self.k_norm_w = raw["k_norm_weight"].to(device).contiguous()
        o_col = self.n_q_local * 256
        self.o_local = raw["o_proj_weight"][:, r * o_col : (r + 1) * o_col].to(device).contiguous()

        self.post_norm_w = raw["post_attention_layernorm_weight"].to(device).contiguous()
        f_loc = self.ffn_local
        g_loc = raw["gate_proj_weight"][r * f_loc : (r + 1) * f_loc, :]
        u_loc = raw["up_proj_weight"][r * f_loc : (r + 1) * f_loc, :]
        self.gu_w = torch.cat([g_loc, u_loc], dim=0).to(device).contiguous()
        self.down_local = raw["down_proj_weight"][:, r * f_loc : (r + 1) * f_loc].to(device).contiguous()
        self.norm_w = raw["norm_weight"].to(device).contiguous()

        import frozen_matgptq as fmg

        self.ext_prim = fmg.get_skydive_cuda_ext()

        def _make_i8(w_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            wf = w_bf16.float()
            sc = (wf.abs().amax(dim=-1) / 127.0).clamp_min(1e-8).contiguous()
            wi8 = torch.clamp(torch.round(wf / sc.unsqueeze(-1)), -127.0, 127.0).to(torch.int8).contiguous()
            return wi8, sc

        self.fc_i8, self.fc_sc = _make_i8(self.fc_local)
        self.qkv_i8, self.qkv_sc = _make_i8(self.qkv_w)
        self.o_i8, self.o_sc = _make_i8(self.o_local)
        self.gu_i8, self.gu_sc = _make_i8(self.gu_w)
        self.down_i8, self.down_sc = _make_i8(self.down_local)

        # Shared-KV Split-KV scratch for MTP attention (`2.0 MB`)
        self._gqa_m = torch.empty((4096,), device=device, dtype=torch.float32)
        self._gqa_l = torch.empty((4096,), device=device, dtype=torch.float32)
        self._gqa_out = torch.empty((4096 * 256,), device=device, dtype=torch.float32)

    def _rms_norm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return self.ext_prim.gemma_rms_norm_fwd(x.contiguous(), w, self.eps)[0]

    def _mtp_lin(self, x_3d: torch.Tensor, w_bf16: torch.Tensor, w_i8: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
        if 1 <= x_3d.shape[1] <= 8 and self.ext_tp is not None and (w_i8.shape[1] % 16 == 0):
            return self.ext_tp.i8_rowscale_gemv_t1_bf16(x_3d[0].contiguous(), w_i8, sc).unsqueeze(0)
        return F.linear(x_3d, w_bf16)

    def forward_kvcache(
        self,
        *,
        inputs_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_seqlens_i32: torch.Tensor,
    ) -> torch.Tensor:
        T = int(inputs_embeds.shape[1])
        src = inputs_embeds if self.fc_use_emb else hidden_states
        ext = self.ext_tp
        if ext is not None and self.fc_col_w <= 5120:
            src_n = ext.gemma_rmsnorm_slice_bf16(src.contiguous(), self.pre_fc_norm_w, self.fc_col_off, self.fc_col_w, self.eps)
        else:
            src_n = self._rms_norm(src, self.pre_fc_norm_w)
            if self.fc_col_w < 5120:
                src_n = src_n[:, :, self.fc_col_off : self.fc_col_off + self.fc_col_w].contiguous()
        x_part = self._mtp_lin(src_n, self.fc_local, self.fc_i8, self.fc_sc)
        x, n1 = self.p2p.allreduce_rmsnorm_nores(x_part, self.in_norm_w, self.ext_prim, self.eps)

        qkv = self._mtp_lin(n1, self.qkv_w, self.qkv_i8, self.qkv_sc)
        q, k, v = ext.fa_qkv_norm_rope_split_bf16_tp(
            qkv, self.q_norm_w, self.k_norm_w, cos, sin, self.n_q_local, self.n_kv_local, self.eps
        )
        if ext is not None and (self.n_q_local // self.n_kv_local) in (3, 6) and T <= 8:
            a_fa = ext.gqa_shared_kv_with_kvcache_d256_bf16(
                q, k_cache, v_cache, k, v, cache_seqlens_i32, self._gqa_m, self._gqa_l, self._gqa_out, (T > 1)
            )
        else:
            a_fa = _fa_with_kvcache(q, k_cache, v_cache, k=k, v=v, cache_seqlens=cache_seqlens_i32, causal=(T > 1))
        a = ext.attn_gate_bf16(a_fa, qkv)
        o_part = self._mtp_lin(a, self.o_local, self.o_i8, self.o_sc)
        x, n2 = self.p2p.allreduce_res_rmsnorm(o_part, x, self.post_norm_w, self.ext_prim, self.eps)

        gu = self._mtp_lin(n2, self.gu_w, self.gu_i8, self.gu_sc)
        mid = ext.swiglu_packed_bf16(gu)
        dn_part = self._mtp_lin(mid, self.down_local, self.down_i8, self.down_sc)
        _, h_out = self.p2p.allreduce_res_rmsnorm(dn_part, x, self.norm_w, self.ext_prim, self.eps)
        return h_out

    def forward_prefill_large(
        self,
        *,
        inputs_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        start_len: int,
        kv_only: bool = False,
    ) -> torch.Tensor:
        T = int(inputs_embeds.shape[1])
        src = inputs_embeds if self.fc_use_emb else hidden_states
        src_n = self._rms_norm(src, self.pre_fc_norm_w)
        if self.fc_col_w < 5120:
            src_n = src_n[:, :, self.fc_col_off : self.fc_col_off + self.fc_col_w].contiguous()
        x = F.linear(src_n, self.fc_local)
        if T <= 16 and self.p2p.enabled:
            x = self.p2p.allreduce_bf16(x)
        else:
            dist.all_reduce(x, group=self.tp_group)

        n1 = self._rms_norm(x, self.in_norm_w)
        kv_row = self.n_kv_local * 256
        if kv_only:
            kv = F.linear(n1, self.kv_w)
            k = kv[..., :kv_row].view(1, T, self.n_kv_local, 256).contiguous()
            v = kv[..., kv_row:].view(1, T, self.n_kv_local, 256)
            k = self.ext_prim.partial_rope_bf16(self._rms_norm(k, self.k_norm_w), cos, sin, 64, False)
            end_len = start_len + T
            k_cache[:, start_len:end_len].copy_(k)
            v_cache[:, start_len:end_len].copy_(v)
            return x

        qkv = F.linear(n1, self.qkv_w)
        q, k, v = self.ext_tp.fa_qkv_norm_rope_split_bf16_tp(
            qkv, self.q_norm_w, self.k_norm_w, cos, sin, self.n_q_local, self.n_kv_local, self.eps
        )
        end_len = start_len + T
        k_cache[:, start_len:end_len].copy_(k)
        v_cache[:, start_len:end_len].copy_(v)

        cuq = torch.tensor([0, T], device=self.device, dtype=torch.int32)
        cuk = torch.tensor([0, end_len], device=self.device, dtype=torch.int32)
        a_fa = _fa_varlen_func(
            q.reshape(T, self.n_q_local, 256),
            k_cache[:, :end_len].reshape(end_len, self.n_kv_local, 256),
            v_cache[:, :end_len].reshape(end_len, self.n_kv_local, 256),
            cu_seqlens_q=cuq,
            cu_seqlens_k=cuk,
            max_seqlen_q=T,
            max_seqlen_k=end_len,
            causal=True,
        ).view(1, T, self.n_q_local, 256)
        q_row = self.n_q_local * 512
        gate = qkv[..., :q_row].view(1, T, self.n_q_local, 512)[..., 256:]
        a = (a_fa * torch.sigmoid(gate)).reshape(1, T, self.n_q_local * 256)
        o_part = F.linear(a, self.o_local)
        dist.all_reduce(o_part, group=self.tp_group)
        x = x + o_part

        n2 = self._rms_norm(x, self.post_norm_w)
        gu = F.linear(n2, self.gu_w)
        f_loc = self.ffn_local
        mid = self.ext_prim.swiglu_bf16_fwd(gu[..., :f_loc].contiguous(), gu[..., f_loc:].contiguous())
        dn_part = F.linear(mid, self.down_local)
        dist.all_reduce(dn_part, group=self.tp_group)
        x = x + dn_part
        return self._rms_norm(x, self.norm_w)


class TPSharded27BMTPEngine:
    """High-Throughput `TP=2/4/8` Lossless Speculative Engine."""

    def __init__(
        self,
        *,
        vlm_dir: Path | str,
        qwen38_dir: Path | str,
        bridges: Any,
        l_layer_to_st: Dict[int, int],
        tp_rank: int,
        tp_size: int,
        tp_group: Any,
        device: torch.device,
        draft_k: int = 5,
        max_seq_len: int = 131072,
        enable_p2p: bool = True,
    ) -> None:
        assert tp_size in (2, 4, 8) and 0 <= tp_rank < tp_size
        assert _fa_with_kvcache is not None and _fa_varlen_func is not None, "FlashAttention required on GPU"
        self.vlm_dir = Path(vlm_dir)
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.tp_group = tp_group
        self.device = device
        self.bridges = bridges
        self.l_layer_to_st = l_layer_to_st
        self.draft_k = int(draft_k)
        assert 1 <= self.draft_k <= 7, f"draft_k must be in [1, 7], got {self.draft_k}"
        self.M = 1 + self.draft_k
        self.max_seq_len = int(max_seq_len)

        import backbone_27b as b27_mod
        import frozen_matgptq as fmg
        from model_4t_av_gui import QWEN38_IMAGE_TOKEN_ID, SLOT_NEUTRAL, compute_interleaved_mrope_cos_sin

        self.b27_mod = b27_mod
        self.fmg = fmg
        self.ext_prim = fmg.get_skydive_cuda_ext()
        self.ext_tp = get_tp_fast_ext()
        assert self.ext_tp is not None, "Failed to build SM90 fast_tp_27b_kernels"
        self.lut_l8 = fmg.get_g8_tables(device)["L8"]
        self.QWEN38_IMAGE_TOKEN_ID = QWEN38_IMAGE_TOKEN_ID
        self.SLOT_NEUTRAL = SLOT_NEUTRAL
        self.compute_interleaved_mrope_cos_sin = compute_interleaved_mrope_cos_sin

        self.p2p = NVSwitchP2PGroup(
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            tp_group=self.tp_group,
            device=self.device,
            ext=self.ext_tp if enable_p2p else None,
        )
        if self.tp_rank == 0:
            print(
                f"[TP{self.tp_size}-Engine] NVSwitch One-Shot P2P AllReduce enabled={self.p2p.enabled} "
                f"(draft_k={self.draft_k}, M={self.M})",
                flush=True,
            )

        self.num_layers = 64
        self.dL = 5120
        self.eps = 1e-6
        self.rot_dim = 64
        self.rope_theta = 10000000.0
        self.n_q_local = 24 // self.tp_size
        self.n_kv_local = max(1, 4 // self.tp_size)
        self.kv_start = (self.tp_rank * 4) // self.tp_size
        self.head_dim = 256
        self.gdn_k_local = 16 // self.tp_size
        self.gdn_v_local = 48 // self.tp_size
        self.gdn_dim = 128
        self.ffn_local = 17408 // self.tp_size
        self.vocab_size = 248320
        self.vocab_local = self.vocab_size // self.tp_size
        self.vocab_offset = self.tp_rank * self.vocab_local

        # 1. Load Embed + Final Norm + Sharded Full-248K LM Head
        enh_path = self.vlm_dir / "embed_norm_head.safetensors"
        with safe_open(str(enh_path), framework="pt", device="cpu") as sf:
            self.embed_text_L = sf.get_tensor("embed_tokens.weight").to(device, dtype=torch.bfloat16).contiguous()
            self.final_norm_L = sf.get_tensor("norm.weight").to(device, dtype=torch.bfloat16).contiguous()
            lm_slice = sf.get_slice("lm_head.weight")
            self.lm_head_local = (
                lm_slice[self.vocab_offset : self.vocab_offset + self.vocab_local, :]
                .to(device, dtype=torch.bfloat16)
                .contiguous()
            )
        lm_f = self.lm_head_local.float()
        self.lm_draft_scale = (lm_f.abs().amax(dim=-1) / 127.0).clamp_min(1e-8).contiguous()
        self.lm_draft_i8 = (
            torch.clamp(torch.round(lm_f / self.lm_draft_scale.unsqueeze(-1)), -127.0, 127.0)
            .to(torch.int8)
            .contiguous()
        )
        del lm_f
        self.gemv_scratch_f32 = torch.zeros((8 * 17408,), device=device, dtype=torch.float32)

        # 2. Load All 64 Sharded 27B Layers
        self.layers: List[Sharded27BLayer] = []
        self.fa_indices: List[int] = []
        self.gdn_indices: List[int] = []
        r = self.tp_rank
        o_col = self.n_q_local * 256
        o_sc_col = o_col // 128
        f_loc = self.ffn_local
        f_sc = f_loc // 128
        q_row = self.n_q_local * 512
        kv_row = self.n_kv_local * 256
        kv_off = self.kv_start * 256
        gk_w = self.gdn_k_local * 128
        gv_w = self.gdn_v_local * 128
        gv_sc = gv_w // 128

        for li in range(self.num_layers):
            ltype = "full_attention" if ((li + 1) % 4 == 0) else "linear_attention"
            lpath = self.vlm_dir / f"layer_{li:02d}.safetensors"
            with safe_open(str(lpath), framework="pt", device="cpu") as sf:
                in_norm = sf.get_tensor("input_layernorm.weight").to(device, dtype=torch.bfloat16).contiguous()
                post_norm = sf.get_tensor("post_attention_layernorm.weight").to(device, dtype=torch.bfloat16).contiguous()
                su_in = sf.get_tensor("su_in").to(device, dtype=torch.bfloat16).contiguous()
                su_mlp = sf.get_tensor("su_mlp").to(device, dtype=torch.bfloat16).contiguous()
                su_out_loc = (
                    sf.get_slice("su_out")[r * o_col : (r + 1) * o_col].to(device, dtype=torch.bfloat16).contiguous()
                )
                su_dn_loc = (
                    sf.get_slice("su_dn")[r * f_loc : (r + 1) * f_loc].to(device, dtype=torch.bfloat16).contiguous()
                )

                g_c8 = sf.get_slice("mlp.gate_proj.c8")[r * f_loc : (r + 1) * f_loc, :]
                u_c8 = sf.get_slice("mlp.up_proj.c8")[r * f_loc : (r + 1) * f_loc, :]
                gu_c8 = torch.cat([g_c8, u_c8], dim=0).to(device, dtype=torch.uint8).contiguous()
                g_sc = sf.get_slice("mlp.gate_proj.scale_fp16")[r * f_loc : (r + 1) * f_loc, :]
                u_sc = sf.get_slice("mlp.up_proj.scale_fp16")[r * f_loc : (r + 1) * f_loc, :]
                gu_sc = torch.cat([g_sc, u_sc], dim=0).to(device, dtype=torch.float16).contiguous()

                dn_c8 = sf.get_slice("mlp.down_proj.c8")[:, r * f_loc : (r + 1) * f_loc].to(device, dtype=torch.uint8).contiguous()
                dn_sc = sf.get_slice("mlp.down_proj.scale_fp16")[:, r * f_sc : (r + 1) * f_sc].to(device, dtype=torch.float16).contiguous()

                if ltype == "full_attention":
                    slot = len(self.fa_indices)
                    self.fa_indices.append(li)
                    q_c8 = sf.get_slice("self_attn.q_proj.c8")[r * q_row : (r + 1) * q_row, :]
                    k_c8 = sf.get_slice("self_attn.k_proj.c8")[kv_off : kv_off + kv_row, :]
                    v_c8 = sf.get_slice("self_attn.v_proj.c8")[kv_off : kv_off + kv_row, :]
                    qkv_c8 = torch.cat([q_c8, k_c8, v_c8], dim=0).to(device, dtype=torch.uint8).contiguous()

                    q_sc = sf.get_slice("self_attn.q_proj.scale_fp16")[r * q_row : (r + 1) * q_row, :]
                    k_sc = sf.get_slice("self_attn.k_proj.scale_fp16")[kv_off : kv_off + kv_row, :]
                    v_sc = sf.get_slice("self_attn.v_proj.scale_fp16")[kv_off : kv_off + kv_row, :]
                    qkv_sc = torch.cat([q_sc, k_sc, v_sc], dim=0).to(device, dtype=torch.float16).contiguous()

                    o_c8 = sf.get_slice("self_attn.o_proj.c8")[:, r * o_col : (r + 1) * o_col].to(device, dtype=torch.uint8).contiguous()
                    o_sc = sf.get_slice("self_attn.o_proj.scale_fp16")[:, r * o_sc_col : (r + 1) * o_sc_col].to(device, dtype=torch.float16).contiguous()
                    q_norm = sf.get_tensor("self_attn.q_norm.weight").to(device, dtype=torch.bfloat16).contiguous()
                    k_norm = sf.get_tensor("self_attn.k_norm.weight").to(device, dtype=torch.bfloat16).contiguous()

                    self.layers.append(
                        Sharded27BLayer(
                            layer_idx=li, layer_type=ltype, slot_idx=slot,
                            in_norm=in_norm, post_norm=post_norm, su_in=su_in, su_mlp=su_mlp,
                            su_out_local=su_out_loc, su_dn_local=su_dn_loc,
                            gu_c8=gu_c8, gu_sc=gu_sc, dn_c8=dn_c8, dn_sc=dn_sc,
                            qkv_c8=qkv_c8, qkv_sc=qkv_sc, o_c8=o_c8, o_sc=o_sc,
                            q_norm=q_norm, k_norm=k_norm,
                        )
                    )
                else:
                    slot = len(self.gdn_indices)
                    self.gdn_indices.append(li)
                    qkv_sl = sf.get_slice("linear_attn.in_proj_qkv.c8")
                    qkv_sc_sl = sf.get_slice("linear_attn.in_proj_qkv.scale_fp16")
                    q_part = qkv_sl[r * gk_w : (r + 1) * gk_w, :]
                    k_part = qkv_sl[2048 + r * gk_w : 2048 + (r + 1) * gk_w, :]
                    v_part = qkv_sl[4096 + r * gv_w : 4096 + (r + 1) * gv_w, :]
                    z_part = sf.get_slice("linear_attn.in_proj_z.c8")[r * gv_w : (r + 1) * gv_w, :]
                    a_part = sf.get_slice("linear_attn.in_proj_a.c8")[r * self.gdn_v_local : (r + 1) * self.gdn_v_local, :]
                    b_part = sf.get_slice("linear_attn.in_proj_b.c8")[r * self.gdn_v_local : (r + 1) * self.gdn_v_local, :]
                    qzab_c8 = torch.cat([q_part, k_part, v_part, z_part, a_part, b_part], dim=0).to(device, dtype=torch.uint8).contiguous()

                    qs_part = qkv_sc_sl[r * gk_w : (r + 1) * gk_w, :]
                    ks_part = qkv_sc_sl[2048 + r * gk_w : 2048 + (r + 1) * gk_w, :]
                    vs_part = qkv_sc_sl[4096 + r * gv_w : 4096 + (r + 1) * gv_w, :]
                    zs_part = sf.get_slice("linear_attn.in_proj_z.scale_fp16")[r * gv_w : (r + 1) * gv_w, :]
                    as_part = sf.get_slice("linear_attn.in_proj_a.scale_fp16")[r * self.gdn_v_local : (r + 1) * self.gdn_v_local, :]
                    bs_part = sf.get_slice("linear_attn.in_proj_b.scale_fp16")[r * self.gdn_v_local : (r + 1) * self.gdn_v_local, :]
                    qzab_sc = torch.cat([qs_part, ks_part, vs_part, zs_part, as_part, bs_part], dim=0).to(device, dtype=torch.float16).contiguous()

                    cw_full = sf.get_tensor("linear_attn.conv1d.weight").squeeze(1)
                    cw_loc = torch.cat(
                        [
                            cw_full[r * gk_w : (r + 1) * gk_w],
                            cw_full[2048 + r * gk_w : 2048 + (r + 1) * gk_w],
                            cw_full[4096 + r * gv_w : 4096 + (r + 1) * gv_w],
                        ],
                        dim=0,
                    ).to(device, dtype=torch.bfloat16).contiguous()

                    A_log = sf.get_tensor("linear_attn.A_log")[r * self.gdn_v_local : (r + 1) * self.gdn_v_local].to(device, dtype=torch.float32).contiguous()
                    dt_bias = sf.get_tensor("linear_attn.dt_bias")[r * self.gdn_v_local : (r + 1) * self.gdn_v_local].to(device, dtype=torch.float32).contiguous()
                    gdn_norm = sf.get_tensor("linear_attn.norm.weight").to(device, dtype=torch.float32).contiguous()

                    go_c8 = sf.get_slice("linear_attn.out_proj.c8")[:, r * gv_w : (r + 1) * gv_w].to(device, dtype=torch.uint8).contiguous()
                    go_sc = sf.get_slice("linear_attn.out_proj.scale_fp16")[:, r * gv_sc : (r + 1) * gv_sc].to(device, dtype=torch.float16).contiguous()

                    self.layers.append(
                        Sharded27BLayer(
                            layer_idx=li, layer_type=ltype, slot_idx=slot,
                            in_norm=in_norm, post_norm=post_norm, su_in=su_in, su_mlp=su_mlp,
                            su_out_local=su_out_loc, su_dn_local=su_dn_loc,
                            gu_c8=gu_c8, gu_sc=gu_sc, dn_c8=dn_c8, dn_sc=dn_sc,
                            qzab_c8=qzab_c8, qzab_sc=qzab_sc, gdn_o_c8=go_c8, gdn_o_sc=go_sc,
                            conv1d_w=cw_loc, A_log=A_log, dt_bias=dt_bias, gdn_norm=gdn_norm,
                        )
                    )

        self.n_fa = len(self.fa_indices)
        self.n_gdn = len(self.gdn_indices)
        self.C_qkv_local = 2 * self.gdn_k_local * self.gdn_dim + self.gdn_v_local * self.gdn_dim

        # 3. Native MTP Head
        self.mtp = TPNativeMTPHead(
            qwen38_dir,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            tp_group=self.tp_group,
            device=self.device,
            p2p=self.p2p,
            ext_tp=self.ext_tp,
            eps=self.eps,
        )

        self.gdn_state_is_vk = self._detect_and_verify_gdn_state_layout()

        # 4. Static Tiered 128K Arena
        self.arena_meta: List[ArenaSlotMeta] = [ArenaSlotMeta() for _ in range(NUM_ARENA_SLOTS)]
        self.slot_max_lens: Tuple[int, int, int, int, int] = (
            min(4096, self.max_seq_len),
            min(49152, self.max_seq_len),
            min(16384, self.max_seq_len),
            self.max_seq_len,
            min(4096, self.max_seq_len),
        )
        self.k_arena: List[torch.Tensor] = [
            torch.zeros((self.n_fa, 1, slen, self.n_kv_local, self.head_dim), device=device, dtype=torch.bfloat16)
            for slen in self.slot_max_lens
        ]
        self.v_arena: List[torch.Tensor] = [
            torch.zeros((self.n_fa, 1, slen, self.n_kv_local, self.head_dim), device=device, dtype=torch.bfloat16)
            for slen in self.slot_max_lens
        ]
        self.conv_arena = torch.zeros((NUM_ARENA_SLOTS, self.n_gdn, self.C_qkv_local, 3), device=device, dtype=torch.bfloat16)
        self.gdn_arena = torch.zeros((NUM_ARENA_SLOTS, self.n_gdn, self.gdn_v_local, self.gdn_dim, self.gdn_dim), device=device, dtype=torch.float32)
        self.mtp_k_arena: List[torch.Tensor] = [
            torch.zeros((1, slen, self.n_kv_local, self.head_dim), device=device, dtype=torch.bfloat16)
            for slen in self.slot_max_lens
        ]
        self.mtp_v_arena: List[torch.Tensor] = [
            torch.zeros((1, slen, self.n_kv_local, self.head_dim), device=device, dtype=torch.bfloat16)
            for slen in self.slot_max_lens
        ]
        self.last_hidden_arena = torch.zeros((NUM_ARENA_SLOTS, 1, 1, self.dL), device=device, dtype=torch.bfloat16)
        self.pending_mtp_hidden_arena = torch.zeros((NUM_ARENA_SLOTS, 1, 1, self.dL), device=device, dtype=torch.bfloat16)
        self.pending_mtp_cos_arena = torch.zeros((NUM_ARENA_SLOTS, 1, 1, 1, 32), device=device, dtype=torch.float32)
        self.pending_mtp_sin_arena = torch.zeros((NUM_ARENA_SLOTS, 1, 1, 1, 32), device=device, dtype=torch.float32)

        self._live_rec_snap_meta: Optional[ArenaSlotMeta] = None
        self._live_rec_snap_conv = torch.zeros_like(self.conv_arena[SLOT_LIVE])
        self._live_rec_snap_gdn = torch.zeros_like(self.gdn_arena[SLOT_LIVE])
        self._live_rec_snap_last_hidden = torch.zeros_like(self.last_hidden_arena[SLOT_LIVE])
        self._live_rec_snap_pending_mtp_hidden = torch.zeros_like(self.pending_mtp_hidden_arena[SLOT_LIVE])
        self._live_rec_snap_pending_mtp_cos = torch.zeros_like(self.pending_mtp_cos_arena[SLOT_LIVE])
        self._live_rec_snap_pending_mtp_sin = torch.zeros_like(self.pending_mtp_sin_arena[SLOT_LIVE])

        self.live_k_buf = self.k_arena[SLOT_LIVE]
        self.live_v_buf = self.v_arena[SLOT_LIVE]
        self.live_conv_buf = self.conv_arena[SLOT_LIVE]
        self.live_gdn_buf = self.gdn_arena[SLOT_LIVE]
        self.live_mtp_k_buf = self.mtp_k_arena[SLOT_LIVE]
        self.live_mtp_v_buf = self.mtp_v_arena[SLOT_LIVE]

        self.conv_snap = torch.zeros((self.M, self.n_gdn, self.C_qkv_local, 3), device=device, dtype=torch.bfloat16)
        self.gdn_snap = torch.zeros((self.M, self.n_gdn, self.gdn_v_local, self.gdn_dim, self.gdn_dim), device=device, dtype=torch.float32)

        pos_1d = torch.arange(self.max_seq_len + 64, device=device, dtype=torch.float32)
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.rot_dim, 2, device=device, dtype=torch.float32) / self.rot_dim))
        freqs = torch.outer(pos_1d, inv_freq)
        self.cos_table = torch.cos(freqs).unsqueeze(1).contiguous()
        self.sin_table = torch.sin(freqs).unsqueeze(1).contiguous()

        # Static Graph Buffers (supporting up to M=8)
        self.draft_p_toks_buf = torch.zeros((self.M,), device=device, dtype=torch.long)
        self.draft_p_hiddens_buf = torch.zeros((1, self.M, self.dL), device=device, dtype=torch.bfloat16)
        self.draft_p_cos_buf = torch.zeros((1, self.M, 1, 32), device=device, dtype=torch.float32)
        self.draft_p_sin_buf = torch.zeros((1, self.M, 1, 32), device=device, dtype=torch.float32)
        self.draft_mtp_len_i32 = torch.zeros((1,), device=device, dtype=torch.int32)
        self.draft_self_mrope_buf = torch.zeros((8,), device=device, dtype=torch.long)

        self.verify_in_toks_buf = torch.zeros((self.M,), device=device, dtype=torch.long)
        self.verify_mrope_vec_buf = torch.zeros((self.M,), device=device, dtype=torch.long)
        self.verify_kv_len_i32 = torch.zeros((1,), device=device, dtype=torch.int32)
        self.verify_hidden_buf = torch.zeros((1, self.M, self.dL), device=device, dtype=torch.bfloat16)
        self.result_pack_buf = torch.zeros((2 * self.M,), device=device, dtype=torch.long)

        self.commit_toks_buf = torch.zeros((8,), device=device, dtype=torch.long)
        self.commit_mrope_buf = torch.zeros((8,), device=device, dtype=torch.long)
        self.commit_kv_len_i32 = torch.zeros((1,), device=device, dtype=torch.int32)
        self.commit_mtp_len_i32 = torch.zeros((1,), device=device, dtype=torch.int32)

        self._offsets_8 = torch.arange(8, device=device, dtype=torch.long)
        self._offsets_4 = torch.arange(4, device=device, dtype=torch.long)
        self._m_offsets = torch.arange(self.M, device=device, dtype=torch.long)

        self._argmax_local_bufs = {
            m: torch.zeros((1, m, 2), device=device, dtype=torch.float32) for m in sorted({1, self.M, 4, 8})
        }
        self._argmax_gather_bufs = {
            m: torch.zeros((self.tp_size, m, 2), device=device, dtype=torch.float32) for m in sorted({1, self.M, 4, 8})
        }

        self._gqa_m = torch.empty((4096,), device=device, dtype=torch.float32)
        self._gqa_l = torch.empty((4096,), device=device, dtype=torch.float32)
        self._gqa_out = torch.empty((4096 * 256,), device=device, dtype=torch.float32)
        self._lm_x_i8 = torch.empty((self.dL,), device=device, dtype=torch.int8)
        self._lm_x_sc = torch.empty((1,), device=device, dtype=torch.float32)
        self._lm_blk_val = torch.empty((8192,), device=device, dtype=torch.float32)
        self._lm_blk_idx = torch.empty((8192,), device=device, dtype=torch.int32)

        self.draft_graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        self.verify_graph: Optional[torch.cuda.CUDAGraph] = None
        self.step_graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        self.commit_graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        # Per-projection BF16 vs c8 selection for verify_graph (`M = 1 + draft_k`)
        self.bf16_proj_flags: Dict[str, bool] = {
            "gu": False, "dn": False, "qkv": False, "o": False, "qzab": False, "gdn_o": False,
        }

        self._capture_all_graphs()

    def _rms_norm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return self.ext_prim.gemma_rms_norm_fwd(x.contiguous(), w, self.eps)[0]

    def embed_ids(self, tok_ids: torch.Tensor, neutral_vec: Optional[torch.Tensor] = None) -> torch.Tensor:
        tok_ids = tok_ids.to(self.device, non_blocking=True)
        safe = tok_ids.clamp(min=0)
        emb = F.embedding(safe, self.embed_text_L)
        if neutral_vec is not None:
            is_n = tok_ids < 0
            emb = torch.where(is_n.unsqueeze(-1), neutral_vec.to(emb.dtype).view(1, 1, -1), emb)
        return emb

    def _detect_and_verify_gdn_state_layout(self) -> bool:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        dev = self.device
        H_k, H_v, D = self.gdn_k_local, self.gdn_v_local, 128
        g = torch.Generator(device=dev)
        g.manual_seed(1234)
        q = F.normalize(torch.randn((1, 4, H_k, D), device=dev, dtype=torch.bfloat16, generator=g), dim=-1)
        k = F.normalize(torch.randn((1, 4, H_k, D), device=dev, dtype=torch.bfloat16, generator=g), dim=-1)
        v = torch.randn((1, 4, H_v, D), device=dev, dtype=torch.bfloat16, generator=g)
        gv = -0.2 * torch.rand((1, 4, H_v), device=dev, dtype=torch.float32, generator=g)
        bv = 0.3 * torch.rand((1, 4, H_v), device=dev, dtype=torch.float32, generator=g)
        q_rep = q.repeat_interleave(H_v // H_k, dim=2).contiguous()
        k_rep = k.repeat_interleave(H_v // H_k, dim=2).contiguous()
        y_ref, st_ref = chunk_gated_delta_rule(
            q_rep, k_rep, v, g=gv, beta=bv, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=False
        )
        q_c = torch.cat([q.reshape(1, 4, -1), k.reshape(1, 4, -1), v.reshape(1, 4, -1)], dim=-1).contiguous()
        A_log = torch.zeros((H_v,), device=dev, dtype=torch.float32)
        dt_bias = torch.zeros((H_v,), device=dev, dtype=torch.float32)
        a_in = torch.log(torch.expm1((-gv).clamp_min(1e-6))).to(torch.bfloat16)
        b_in = torch.logit(bv.clamp(1e-5, 1.0 - 1e-5)).to(torch.bfloat16)
        qzab = torch.cat([q_c, torch.zeros((1, 4, H_v * D), device=dev, dtype=torch.bfloat16), a_in, b_in], dim=-1).contiguous()
        a_off = q_c.shape[-1] + H_v * D
        b_off = a_off + H_v

        st_kv = torch.zeros((H_v, D, D), device=dev, dtype=torch.float32)
        y_kv = self.ext_tp.gdn_mstep_recurrent_snap_bf16(
            q_c, qzab, A_log, dt_bias, st_kv, None, H_k, H_v, a_off, b_off, 0, 1, False, False
        )
        err_kv = (st_kv - st_ref[0]).abs().max().item()
        err_vk = (st_kv.transpose(-1, -2) - st_ref[0]).abs().max().item()
        y_err = (y_kv.float() - y_ref.float()).abs().max().item()
        is_vk = err_vk < err_kv
        if self.tp_rank == 0:
            print(
                f"[TP{self.tp_size}-Engine] Verified register M-step GDN kernel "
                f"(H_k={H_k}, H_v={H_v}, state_is_vk={is_vk}, y_err={y_err:.2e})!",
                flush=True,
            )
        assert y_err < 5e-3, f"GDN M-step parity failed: y_err={y_err}"
        return is_vk

    def _tp_argmax_m(self, h_2d: torch.Tensor, M: int, *, use_fast_draft_i8: bool = False) -> torch.Tensor:
        if use_fast_draft_i8 and M == 1:
            max_v, max_i = self.ext_tp.i8_dp4a_gemv_argmax_t1_bf16(
                h_2d.contiguous(),
                self.lm_draft_i8,
                self.lm_draft_scale,
                self._lm_x_i8,
                self._lm_x_sc,
                self._lm_blk_val,
                self._lm_blk_idx,
            )
            if self.p2p.enabled:
                return self.p2p.argmax_global(max_v, max_i, self.vocab_offset)
        else:
            if use_fast_draft_i8 and 1 <= M <= 8:
                logits = self.ext_tp.i8_rowscale_gemv_t1_bf16(h_2d.contiguous(), self.lm_draft_i8, self.lm_draft_scale)
            else:
                logits = F.linear(h_2d, self.lm_head_local)
            max_v, max_i = logits.max(dim=-1)
            if self.p2p.enabled and M <= 16:
                return self.p2p.argmax_global(max_v, max_i, self.vocab_offset)
        loc_buf = self._argmax_local_bufs[M]
        gat_buf = self._argmax_gather_bufs[M]
        loc_buf[0, :, 0].copy_(max_v.float())
        loc_buf[0, :, 1].copy_((max_i + self.vocab_offset).float())
        dist.all_gather_into_tensor(gat_buf, loc_buf, group=self.tp_group)
        best_r = gat_buf[:, :, 0].argmax(dim=0)
        return gat_buf[best_r, torch.arange(M, device=self.device), 1].to(torch.long)

    def _forward_27b_small_graphed(
        self,
        toks_1d: torch.Tensor,
        mrope_1d: torch.Tensor,
        kv_len_i32: torch.Tensor,
        *,
        M_w: int,
        save_snap: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """CUDAGraph-safe 64-layer `TP=2/4/8` forward with fused NVSwitch P2P AllReduce+Res+RMSNorm+RHT128."""
        h_emb = F.embedding(toks_1d, self.embed_text_L).unsqueeze(0)
        h = h_emb
        cos = self.cos_table.index_select(0, mrope_1d).unsqueeze(0)
        sin = self.sin_table.index_select(0, mrope_1d).unsqueeze(0)

        ext = self.ext_tp
        lut = self.lut_l8
        p2p = self.p2p
        C_qkv = self.C_qkv_local
        z_off = C_qkv
        a_off = C_qkv + self.gdn_v_local * 128
        b_off = a_off + self.gdn_v_local
        use_flags = self.bf16_proj_flags if (M_w == self.M) else None

        n_rot = ext.gemma_rmsnorm_rht128_bf16(h, self.layers[0].in_norm, self.layers[0].su_in, self.eps)
        h_norm = h

        for li, ly in enumerate(self.layers):
            slot = ly.slot_idx
            if ly.layer_type == "full_attention":
                if use_flags is not None and use_flags["qkv"] and ly.qkv_bf16 is not None:
                    qkv = F.linear(n_rot, ly.qkv_bf16)
                else:
                    qkv = ext.c8_g128_u2_splitk4_gemv_bf16(n_rot, ly.qkv_c8, ly.qkv_sc, lut, self.gemv_scratch_f32, 8)
                q, k, v = ext.fa_qkv_norm_rope_split_bf16_tp(
                    qkv, ly.q_norm, ly.k_norm, cos, sin, self.n_q_local, self.n_kv_local, self.eps
                )
                if (self.n_q_local // self.n_kv_local) in (3, 6) and M_w <= 8:
                    a_fa = ext.gqa_shared_kv_with_kvcache_d256_bf16(
                        q, self.live_k_buf[slot], self.live_v_buf[slot], k, v, kv_len_i32,
                        self._gqa_m, self._gqa_l, self._gqa_out, (M_w > 1),
                    )
                else:
                    a_fa = _fa_with_kvcache(
                        q, self.live_k_buf[slot], self.live_v_buf[slot], k=k, v=v, cache_seqlens=kv_len_i32, causal=(M_w > 1)
                    )
                a_rot = ext.attn_gate_rht128_bf16(a_fa, qkv, ly.su_out_local)
                if use_flags is not None and use_flags["o"] and ly.o_bf16 is not None:
                    o_part = F.linear(a_rot, ly.o_bf16)
                else:
                    o_part = ext.c8_g128_u2_splitk4_gemv_bf16(a_rot, ly.o_c8, ly.o_sc, lut, self.gemv_scratch_f32, 8)
                h, n2_rot = p2p.allreduce_res_rmsnorm_rht128(o_part, h, ly.post_norm, ly.su_mlp, self.eps)
            else:
                if use_flags is not None and use_flags["qzab"] and ly.qzab_bf16 is not None:
                    qzab = F.linear(n_rot, ly.qzab_bf16)
                else:
                    qzab = ext.c8_g128_u2_splitk4_gemv_bf16(n_rot, ly.qzab_c8, ly.qzab_sc, lut, self.gemv_scratch_f32, 8)
                qkv_c = ext.conv1d_k4_mstep_silu_bf16(
                    qzab, ly.conv1d_w, self.live_conv_buf[slot], self.conv_snap if save_snap else None,
                    C_qkv, slot, self.n_gdn, save_snap,
                )
                y_gdn = ext.gdn_mstep_recurrent_snap_bf16(
                    qkv_c, qzab, ly.A_log, ly.dt_bias, self.live_gdn_buf[slot], self.gdn_snap if save_snap else None,
                    self.gdn_k_local, self.gdn_v_local, a_off, b_off, slot, self.n_gdn, save_snap, self.gdn_state_is_vk,
                )
                a_rot = ext.gated_rmsnorm_rht128_bf16(y_gdn, qzab, ly.gdn_norm, ly.su_out_local, z_off, self.eps)
                if use_flags is not None and use_flags["gdn_o"] and ly.gdn_o_bf16 is not None:
                    o_part = F.linear(a_rot, ly.gdn_o_bf16)
                else:
                    o_part = ext.c8_g128_u2_splitk4_gemv_bf16(a_rot, ly.gdn_o_c8, ly.gdn_o_sc, lut, self.gemv_scratch_f32, 8)
                h, n2_rot = p2p.allreduce_res_rmsnorm_rht128(o_part, h, ly.post_norm, ly.su_mlp, self.eps)

            if use_flags is not None and use_flags["gu"] and ly.gu_bf16 is not None:
                gu = F.linear(n2_rot, ly.gu_bf16)
            else:
                gu = ext.c8_g128_u2_splitk4_gemv_bf16(n2_rot, ly.gu_c8, ly.gu_sc, lut, self.gemv_scratch_f32, 8)
            mid_rot = ext.swiglu_rht128_bf16(gu, ly.su_dn_local)
            if use_flags is not None and use_flags["dn"] and ly.dn_bf16 is not None:
                dn_part = F.linear(mid_rot, ly.dn_bf16)
            else:
                dn_part = ext.c8_g128_u2_splitk4_gemv_bf16(mid_rot, ly.dn_c8, ly.dn_sc, lut, self.gemv_scratch_f32, 8)

            if li + 1 < self.num_layers:
                nxt = self.layers[li + 1]
                h, n_rot = p2p.allreduce_res_rmsnorm_rht128(dn_part, h, nxt.in_norm, nxt.su_in, self.eps)
            else:
                h, h_norm = p2p.allreduce_res_rmsnorm(dn_part, h, self.final_norm_L, self.ext_prim, self.eps)

        return h_emb, h_norm

    @torch.no_grad()
    def _draft_graph_body(self, P_len: int) -> None:
        p_toks = self.draft_p_toks_buf[:P_len]
        p_emb = F.embedding(p_toks, self.embed_text_L).unsqueeze(0)
        p_hid = self.draft_p_hiddens_buf[:, :P_len, :]
        p_cos = self.draft_p_cos_buf[:, :P_len, :, :]
        p_sin = self.draft_p_sin_buf[:, :P_len, :, :]

        h_m = self.mtp.forward_kvcache(
            inputs_embeds=p_emb, hidden_states=p_hid, cos=p_cos, sin=p_sin,
            k_cache=self.live_mtp_k_buf, v_cache=self.live_mtp_v_buf, cache_seqlens_i32=self.draft_mtp_len_i32,
        )
        h_cur = h_m[:, P_len - 1 : P_len, :]
        d_prev = self._tp_argmax_m(h_cur[0], 1, use_fast_draft_i8=True)
        self.verify_in_toks_buf[1:2].copy_(d_prev)

        for step_j in range(1, self.draft_k):
            tmp_len_i32 = self.draft_mtp_len_i32 + (P_len + step_j - 1)
            pos_j = self.draft_self_mrope_buf[step_j - 1 : step_j]
            c_j = self.cos_table.index_select(0, pos_j).unsqueeze(0)
            s_j = self.sin_table.index_select(0, pos_j).unsqueeze(0)
            e_j = F.embedding(d_prev, self.embed_text_L).unsqueeze(0)
            h_cur = self.mtp.forward_kvcache(
                inputs_embeds=e_j, hidden_states=h_cur, cos=c_j, sin=s_j,
                k_cache=self.live_mtp_k_buf, v_cache=self.live_mtp_v_buf, cache_seqlens_i32=tmp_len_i32,
            )
            d_prev = self._tp_argmax_m(h_cur[0], 1, use_fast_draft_i8=True)
            self.verify_in_toks_buf[1 + step_j : 2 + step_j].copy_(d_prev)

    @torch.no_grad()
    def _verify_graph_body(self) -> None:
        _, h_norm = self._forward_27b_small_graphed(
            self.verify_in_toks_buf, self.verify_mrope_vec_buf, self.verify_kv_len_i32, M_w=self.M, save_snap=True
        )
        self.verify_hidden_buf.copy_(h_norm)
        preds = self._tp_argmax_m(h_norm[0], self.M)
        self.result_pack_buf[: self.M].copy_(self.verify_in_toks_buf)
        self.result_pack_buf[self.M :].copy_(preds)

    @torch.no_grad()
    def _commit_small_graph_body(self, M_c: int) -> None:
        toks = self.commit_toks_buf[:M_c]
        mropes = self.commit_mrope_buf[:M_c]
        h_emb, h_norm = self._forward_27b_small_graphed(
            toks, mropes, self.commit_kv_len_i32, M_w=M_c, save_snap=False
        )
        cos_c = self.cos_table.index_select(0, mropes).unsqueeze(0)
        sin_c = self.sin_table.index_select(0, mropes).unsqueeze(0)
        p_hid = self.pending_mtp_hidden_arena[SLOT_LIVE]
        p_cos = self.pending_mtp_cos_arena[SLOT_LIVE]
        p_sin = self.pending_mtp_sin_arena[SLOT_LIVE]
        if M_c == 1:
            hid_cat, cos_cat, sin_cat = p_hid, p_cos, p_sin
        else:
            hid_cat = torch.cat([p_hid, h_norm[:, :-1, :]], dim=1)
            cos_cat = torch.cat([p_cos, cos_c[:, :-1, :, :]], dim=1)
            sin_cat = torch.cat([p_sin, sin_c[:, :-1, :, :]], dim=1)

        self.mtp.forward_kvcache(
            inputs_embeds=h_emb, hidden_states=hid_cat, cos=cos_cat, sin=sin_cat,
            k_cache=self.live_mtp_k_buf, v_cache=self.live_mtp_v_buf, cache_seqlens_i32=self.commit_mtp_len_i32,
        )
        self.last_hidden_arena[SLOT_LIVE].copy_(h_norm[:, -1:, :])
        self.pending_mtp_hidden_arena[SLOT_LIVE].copy_(h_norm[:, -1:, :])
        self.pending_mtp_cos_arena[SLOT_LIVE].copy_(cos_c[:, -1:, :, :])
        self.pending_mtp_sin_arena[SLOT_LIVE].copy_(sin_c[:, -1:, :, :])

    @torch.no_grad()
    def _capture_all_graphs(self) -> None:
        dist.barrier(group=self.tp_group)
        self.draft_p_toks_buf.fill_(100)
        self.draft_mtp_len_i32.fill_(16)
        self.draft_self_mrope_buf.copy_(20 + self._offsets_8)
        self.verify_in_toks_buf.fill_(100)
        self.verify_mrope_vec_buf.copy_(16 + self._m_offsets)
        self.verify_kv_len_i32.fill_(16)
        self.commit_toks_buf.fill_(100)
        self.commit_mrope_buf.copy_(16 + self._offsets_8)
        self.commit_kv_len_i32.fill_(16)
        self.commit_mtp_len_i32.fill_(15)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))

        for p_len in range(1, self.M + 1):
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._draft_graph_body(p_len)
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.tp_group)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                self._draft_graph_body(p_len)
            torch.cuda.synchronize(self.device)
            self.draft_graphs[p_len] = g

        with torch.cuda.stream(s):
            for _ in range(3):
                self._verify_graph_body()
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.tp_group)
        vg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(vg, stream=s):
            self._verify_graph_body()
        torch.cuda.synchronize(self.device)
        self.verify_graph = vg

        # Combined fused `step_graphs[p_len]` = draft(p_len) + verify(M) in ONE single CUDA Graph replay!
        for p_len in range(1, self.M + 1):
            with torch.cuda.stream(s):
                self._draft_graph_body(p_len)
                self._verify_graph_body()
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.tp_group)
            sg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(sg, stream=s):
                self._draft_graph_body(p_len)
                self._verify_graph_body()
            torch.cuda.synchronize(self.device)
            self.step_graphs[p_len] = sg

        for mc in (1, 4, 8):
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._commit_small_graph_body(mc)
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.tp_group)
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, stream=s):
                self._commit_small_graph_body(mc)
            torch.cuda.synchronize(self.device)
            self.commit_graphs[mc] = cg

        torch.cuda.current_stream(self.device).wait_stream(s)
        self.reset_slot(SLOT_LIVE)
        dist.barrier(group=self.tp_group)
        if self.tp_rank == 0:
            print(
                f"[TP{self.tp_size}-Engine] Captured all CUDA Graphs: draft[1..{self.M}], "
                f"verify(M={self.M}, k={self.draft_k}, p2p={self.p2p.enabled}), commit[1,4,8]!",
                flush=True,
            )

    @torch.no_grad()
    def populate_bf16_prefill_cache(self, reserve_free_gb: float = 4.2) -> int:
        if self.layers and self.layers[0].gu_bf16 is not None:
            return sum(1 for ly in self.layers if ly.gu_bf16 is not None)
        torch.cuda.empty_cache()
        free_b, _ = torch.cuda.mem_get_info(self.device)
        min_free_t = torch.tensor([int(free_b)], device=self.device, dtype=torch.long)
        dist.all_reduce(min_free_t, op=dist.ReduceOp.MIN, group=self.tp_group)
        avail_b = int(min_free_t.item()) - int(reserve_free_gb * (1024**3))
        if avail_b <= 0:
            return 0
        # Sharded BF16 bytes per layer scales inversely with tp_size (~365 MB at TP=2, ~185 MB at TP=4, ~95 MB at TP=8)
        per_layer_b = int((730 // self.tp_size + 8) * 1024 * 1024)
        n_cache = max(0, min(self.num_layers, avail_b // per_layer_b))
        lut = self.lut_l8
        ext_prim = self.ext_prim
        for li in range(n_cache):
            ly = self.layers[li]
            ly.gu_bf16 = ext_prim.dequant_c8_g128_to_bf16(ly.gu_c8, ly.gu_sc, lut, 8)
            ly.dn_bf16 = ext_prim.dequant_c8_g128_to_bf16(ly.dn_c8, ly.dn_sc, lut, 8)
            if ly.layer_type == "full_attention":
                ly.qkv_bf16 = ext_prim.dequant_c8_g128_to_bf16(ly.qkv_c8, ly.qkv_sc, lut, 8)
                ly.o_bf16 = ext_prim.dequant_c8_g128_to_bf16(ly.o_c8, ly.o_sc, lut, 8)
            else:
                qzab_raw = ext_prim.dequant_c8_g128_to_bf16(ly.qzab_c8, ly.qzab_sc, lut, 8)
                # Pad `qzab_bf16` rows to a 64-row multiple (e.g. 2060 -> 2112 on TP=8!) so Hopper cuBLASLt
                # dispatches its aligned TMA+WGMMA Split-K kernel (~8.8us instead of 17.2us unaligned fallback -> saves ~0.40ms/verify, 100% bit-exact!)
                r_qz = int(qzab_raw.shape[0])
                r_pad = ((r_qz + 63) // 64) * 64
                if r_pad > r_qz:
                    qz_p = torch.zeros((r_pad, qzab_raw.shape[1]), device=self.device, dtype=torch.bfloat16)
                    qz_p[:r_qz].copy_(qzab_raw)
                    ly.qzab_bf16 = qz_p
                else:
                    ly.qzab_bf16 = qzab_raw
                ly.gdn_o_bf16 = ext_prim.dequant_c8_g128_to_bf16(ly.gdn_o_c8, ly.gdn_o_sc, lut, 8)
        torch.cuda.synchronize(self.device)

        # Auto-tune per-projection `c8_splitk4` vs Hopper BF16 cuBLASLt for `M = 1 + draft_k`
        if n_cache == self.num_layers:
            flag_vec = torch.zeros((6,), device=self.device, dtype=torch.long)
            proj_names = ["gu", "dn", "qkv", "o", "qzab", "gdn_o"]
            if self.tp_rank == 0:
                ly_gdn = self.layers[0]
                ly_fa = self.layers[self.fa_indices[0]]
                cases = [
                    ("gu", ly_gdn.gu_c8, ly_gdn.gu_sc, ly_gdn.gu_bf16),
                    ("dn", ly_gdn.dn_c8, ly_gdn.dn_sc, ly_gdn.dn_bf16),
                    ("qkv", ly_fa.qkv_c8, ly_fa.qkv_sc, ly_fa.qkv_bf16),
                    ("o", ly_fa.o_c8, ly_fa.o_sc, ly_fa.o_bf16),
                    ("qzab", ly_gdn.qzab_c8, ly_gdn.qzab_sc, ly_gdn.qzab_bf16),
                    ("gdn_o", ly_gdn.gdn_o_c8, ly_gdn.gdn_o_sc, ly_gdn.gdn_o_bf16),
                ]
                summary_parts = []
                for ci, (pname, wc8, wsc, wbf) in enumerate(cases):
                    K_in = int(wc8.shape[1])
                    xb = torch.randn((1, self.M, K_in), device=self.device, dtype=torch.bfloat16)
                    for _ in range(5):
                        self.ext_tp.c8_g128_u2_splitk4_gemv_bf16(xb, wc8, wsc, lut, self.gemv_scratch_f32, 8)
                        F.linear(xb, wbf)
                    torch.cuda.synchronize(self.device)
                    e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                    e0.record()
                    for _ in range(40):
                        self.ext_tp.c8_g128_u2_splitk4_gemv_bf16(xb, wc8, wsc, lut, self.gemv_scratch_f32, 8)
                    e1.record()
                    for _ in range(40):
                        F.linear(xb, wbf)
                    e2.record()
                    torch.cuda.synchronize(self.device)
                    us_c8 = (e0.elapsed_time(e1) * 1000.0) / 40.0
                    us_bf = (e1.elapsed_time(e2) * 1000.0) / 40.0
                    use_bf = us_bf < us_c8
                    flag_vec[ci] = 1 if use_bf else 0
                    summary_parts.append(f"{pname}:{'bf16' if use_bf else 'c8'}({us_bf:.1f}v{us_c8:.1f}us)")
                print(f"[TP{self.tp_size}-Engine] M={self.M} Per-Proj AutoTune: {' | '.join(summary_parts)}", flush=True)
            dist.broadcast(flag_vec, src=0, group=self.tp_group)
            changed = False
            for ci, pname in enumerate(proj_names):
                nv = bool(flag_vec[ci].item())
                if nv != self.bf16_proj_flags[pname]:
                    self.bf16_proj_flags[pname] = nv
                    changed = True
            if changed:
                self._capture_all_graphs()

        if self.tp_rank == 0:
            free_after, _ = torch.cuda.mem_get_info(self.device)
            print(
                f"[TP{self.tp_size}-Engine] Pre-cached {n_cache}/{self.num_layers} 27B layers in HBM BF16 "
                f"(Rank-0 free VRAM: {free_after / (1024**3):.2f} GiB).",
                flush=True,
            )
        return n_cache

    @torch.no_grad()
    def reset_slot(self, slot_id: int) -> None:
        self.arena_meta[slot_id] = ArenaSlotMeta()
        self.conv_arena[slot_id].zero_()
        self.gdn_arena[slot_id].zero_()

    @torch.no_grad()
    def clone_slot(self, src_slot: int, dst_slot: int) -> None:
        if src_slot == dst_slot:
            return
        meta = self.arena_meta[src_slot]
        self.arena_meta[dst_slot] = ArenaSlotMeta(
            computed_len=meta.computed_len, mrope_pos=meta.mrope_pos,
            mtp_computed_len=meta.mtp_computed_len, has_pending_mtp=meta.has_pending_mtp,
        )
        L = meta.computed_len
        assert L <= self.slot_max_lens[dst_slot]
        if L > 0:
            self.k_arena[dst_slot][:, :, :L].copy_(self.k_arena[src_slot][:, :, :L])
            self.v_arena[dst_slot][:, :, :L].copy_(self.v_arena[src_slot][:, :, :L])
        ML = meta.mtp_computed_len
        if ML > 0:
            self.mtp_k_arena[dst_slot][:, :ML].copy_(self.mtp_k_arena[src_slot][:, :ML])
            self.mtp_v_arena[dst_slot][:, :ML].copy_(self.mtp_v_arena[src_slot][:, :ML])
        self.conv_arena[dst_slot].copy_(self.conv_arena[src_slot])
        self.gdn_arena[dst_slot].copy_(self.gdn_arena[src_slot])
        self.last_hidden_arena[dst_slot].copy_(self.last_hidden_arena[src_slot])
        self.pending_mtp_hidden_arena[dst_slot].copy_(self.pending_mtp_hidden_arena[src_slot])
        self.pending_mtp_cos_arena[dst_slot].copy_(self.pending_mtp_cos_arena[src_slot])
        self.pending_mtp_sin_arena[dst_slot].copy_(self.pending_mtp_sin_arena[src_slot])

    @torch.no_grad()
    def snapshot_live_recurrent_state(self) -> None:
        meta = self.arena_meta[SLOT_LIVE]
        self._live_rec_snap_meta = ArenaSlotMeta(
            computed_len=meta.computed_len, mrope_pos=meta.mrope_pos,
            mtp_computed_len=meta.mtp_computed_len, has_pending_mtp=meta.has_pending_mtp,
        )
        self._live_rec_snap_conv.copy_(self.conv_arena[SLOT_LIVE])
        self._live_rec_snap_gdn.copy_(self.gdn_arena[SLOT_LIVE])
        self._live_rec_snap_last_hidden.copy_(self.last_hidden_arena[SLOT_LIVE])
        self._live_rec_snap_pending_mtp_hidden.copy_(self.pending_mtp_hidden_arena[SLOT_LIVE])
        self._live_rec_snap_pending_mtp_cos.copy_(self.pending_mtp_cos_arena[SLOT_LIVE])
        self._live_rec_snap_pending_mtp_sin.copy_(self.pending_mtp_sin_arena[SLOT_LIVE])

    @torch.no_grad()
    def restore_live_recurrent_state(self) -> bool:
        sm = self._live_rec_snap_meta
        if sm is None:
            return False
        self.arena_meta[SLOT_LIVE] = ArenaSlotMeta(
            computed_len=sm.computed_len, mrope_pos=sm.mrope_pos,
            mtp_computed_len=sm.mtp_computed_len, has_pending_mtp=sm.has_pending_mtp,
        )
        self.conv_arena[SLOT_LIVE].copy_(self._live_rec_snap_conv)
        self.gdn_arena[SLOT_LIVE].copy_(self._live_rec_snap_gdn)
        self.last_hidden_arena[SLOT_LIVE].copy_(self._live_rec_snap_last_hidden)
        self.pending_mtp_hidden_arena[SLOT_LIVE].copy_(self._live_rec_snap_pending_mtp_hidden)
        self.pending_mtp_cos_arena[SLOT_LIVE].copy_(self._live_rec_snap_pending_mtp_cos)
        self.pending_mtp_sin_arena[SLOT_LIVE].copy_(self._live_rec_snap_pending_mtp_sin)
        self._live_rec_snap_meta = None
        return True

    def _build_chunk_mrope_pos_3d(
        self, start_pos: int, chunk_ids: Sequence[int], grids: Sequence[Tuple[int, int, int]]
    ) -> Tuple[torch.Tensor, int]:
        T_c = len(chunk_ids)
        pos_3d = torch.zeros((3, 1, T_c), dtype=torch.long)
        g_iter = iter(grids)
        cur = int(start_pos)
        p = 0
        img_id = self.QWEN38_IMAGE_TOKEN_ID
        while p < T_c:
            if chunk_ids[p] != img_id:
                q = p + 1
                while q < T_c and chunk_ids[q] != img_id:
                    q += 1
                seg = q - p
                pos_3d[:, 0, p:q] = torch.arange(cur, cur + seg, dtype=torch.long).unsqueeze(0)
                cur += seg
                p = q
            else:
                t_g, h_g, w_g = next(g_iter)
                lt, lh, lw = int(t_g), int(h_g) // 2, int(w_g) // 2
                n_vis = lt * lh * lw
                q = p + n_vis
                pos_w = (torch.arange(lw, dtype=torch.long) + cur).repeat(lh * lt)
                pos_h = (torch.arange(lh, dtype=torch.long) + cur).repeat_interleave(lw).repeat(lt)
                pos_t = torch.arange(lt, dtype=torch.long).repeat_interleave(lh * lw) + cur
                pos_3d[0, 0, p:q] = pos_t
                pos_3d[1, 0, p:q] = pos_h
                pos_3d[2, 0, p:q] = pos_w
                cur += max(int(h_g), int(w_g)) // 2
                p = q
        return pos_3d.to(self.device, non_blocking=True), cur

    @torch.no_grad()
    def prefill_small_live_graphed(self, token_ids: Sequence[int]) -> None:
        meta = self.arena_meta[SLOT_LIVE]
        assert meta.has_pending_mtp and len(token_ids) > 0
        idx = 0
        N = len(token_ids)
        for step_w, offs in ((8, self._offsets_8), (4, self._offsets_4)):
            while idx + step_w <= N:
                sub = token_ids[idx : idx + step_w]
                self.commit_toks_buf[:step_w].copy_(torch.tensor(sub, device=self.device, dtype=torch.long))
                self.commit_mrope_buf[:step_w].copy_(meta.mrope_pos + offs)
                self.commit_kv_len_i32.fill_(meta.computed_len)
                self.commit_mtp_len_i32.fill_(meta.mtp_computed_len)
                self.commit_graphs[step_w].replay()
                meta.computed_len += step_w
                meta.mrope_pos += step_w
                meta.mtp_computed_len += step_w
                idx += step_w
        while idx < N:
            self.commit_toks_buf[0] = int(token_ids[idx])
            self.commit_mrope_buf[0] = int(meta.mrope_pos)
            self.commit_kv_len_i32.fill_(meta.computed_len)
            self.commit_mtp_len_i32.fill_(meta.mtp_computed_len)
            self.commit_graphs[1].replay()
            meta.computed_len += 1
            meta.mrope_pos += 1
            meta.mtp_computed_len += 1
            idx += 1

    @torch.no_grad()
    def prefill_chunk(
        self,
        slot_id: int,
        chunk_ids: Sequence[int],
        *,
        vis_embeds: Optional[torch.Tensor] = None,
        grids: Sequence[Tuple[int, int, int]] = (),
        a_station_feats: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
        a_src_1d: Optional[torch.Tensor] = None,
    ) -> None:
        T = len(chunk_ids)
        assert T > 0
        meta = self.arena_meta[slot_id]

        if (
            slot_id == SLOT_LIVE
            and meta.has_pending_mtp
            and T <= 24
            and vis_embeds is None
            and not grids
            and a_station_feats is None
            and all(t >= 0 and t != self.QWEN38_IMAGE_TOKEN_ID for t in chunk_ids)
            and max(meta.computed_len, meta.mrope_pos) + T + 8 < self.max_seq_len
        ):
            self.prefill_small_live_graphed(chunk_ids)
            return

        pos_3d, next_pos = self._build_chunk_mrope_pos_3d(meta.mrope_pos, chunk_ids, grids)
        cosL, sinL = self.compute_interleaved_mrope_cos_sin(pos_3d, self.rot_dim, self.rope_theta)

        ids_t = torch.tensor([list(chunk_ids)], dtype=torch.long, device=self.device)
        from operations import embed_l_ids_v3

        hL = embed_l_ids_v3(self, ids_t, self.bridges.neutral_emb_L, self.bridges.audio_cont_emb_L)
        if vis_embeds is not None and vis_embeds.numel() > 0:
            img_mask = ids_t.reshape(-1) == self.QWEN38_IMAGE_TOKEN_ID
            h_flat = hL.reshape(-1, self.dL).clone()
            h_flat[img_mask] = vis_embeds.to(device=self.device, dtype=torch.bfloat16)
            hL = h_flat.unsqueeze(0)

        has_audio = a_station_feats is not None and a_src_1d is not None and len(a_station_feats) > 0
        if has_audio and hasattr(self.bridges, "link_A_L_embed"):
            a_emb_src = a_station_feats[-1][2]
            if a_emb_src.shape[0] > 0:
                hL = hL + self.bridges.link_A_L_embed(a_emb_src, gather_idx=a_src_1d).unsqueeze(0).to(torch.bfloat16)
        h_embed = hL
        r = self.tp_rank
        start_len = meta.computed_len
        end_len = start_len + T
        assert end_len < self.slot_max_lens[slot_id]

        cuq = torch.tensor([0, T], device=self.device, dtype=torch.int32)
        cuk = torch.tensor([0, end_len], device=self.device, dtype=torch.int32)
        lut = self.lut_l8
        ext_prim = self.ext_prim
        ext_tp = self.ext_tp
        p2p = self.p2p
        use_p2p = p2p.enabled and (T <= 16)
        C_qkv = self.C_qkv_local
        z_off = C_qkv
        a_off = C_qkv + self.gdn_v_local * 128
        b_off = a_off + self.gdn_v_local
        q_row = self.n_q_local * 512
        kv_row = self.n_kv_local * 256
        f_loc = self.ffn_local

        def _lin(x_rot: torch.Tensor, c8: torch.Tensor, sc: torch.Tensor, w_bf16_opt: Optional[torch.Tensor]) -> torch.Tensor:
            if T <= 8:
                return ext_tp.c8_g128_u2_splitk4_gemv_bf16(x_rot, c8, sc, lut, self.gemv_scratch_f32, 8)
            w_q = w_bf16_opt if w_bf16_opt is not None else ext_prim.dequant_c8_g128_to_bf16(c8, sc, lut, 8)
            return F.linear(x_rot, w_q)

        for li, ly in enumerate(self.layers):
            slot = ly.slot_idx
            n_rot = ext_tp.gemma_rmsnorm_rht128_bf16(hL, ly.in_norm, ly.su_in, self.eps)
            if ly.layer_type == "full_attention":
                qkv = _lin(n_rot, ly.qkv_c8, ly.qkv_sc, ly.qkv_bf16)  # type: ignore[arg-type]
                st_idx = self.l_layer_to_st.get(li, -1) if has_audio else -1
                if st_idx < 0:
                    q, k, v = ext_tp.fa_qkv_norm_rope_split_bf16_tp(
                        qkv, ly.q_norm, ly.k_norm, cosL, sinL, self.n_q_local, self.n_kv_local, self.eps
                    )
                    self.k_arena[slot_id][slot, :, start_len:end_len].copy_(k)
                    self.v_arena[slot_id][slot, :, start_len:end_len].copy_(v)
                    a_fa = _fa_varlen_func(
                        q.reshape(T, self.n_q_local, 256),
                        self.k_arena[slot_id][slot, :, :end_len].reshape(end_len, self.n_kv_local, 256),
                        self.v_arena[slot_id][slot, :, :end_len].reshape(end_len, self.n_kv_local, 256),
                        cu_seqlens_q=cuq, cu_seqlens_k=cuk, max_seqlen_q=T, max_seqlen_k=end_len, causal=True,
                    ).view(1, T, self.n_q_local, 256)
                    a_rot = ext_tp.attn_gate_rht128_bf16(a_fa, qkv, ly.su_out_local)
                    o_part = _lin(a_rot, ly.o_c8, ly.o_sc, ly.o_bf16)  # type: ignore[arg-type]
                    if use_p2p:
                        hL, n2_rot = p2p.allreduce_res_rmsnorm_rht128(o_part, hL, ly.post_norm, ly.su_mlp, self.eps)
                    else:
                        dist.all_reduce(o_part, group=self.tp_group)
                        hL = hL + o_part
                        n2_rot = ext_tp.gemma_rmsnorm_rht128_bf16(hL, ly.post_norm, ly.su_mlp, self.eps)

                    gu = _lin(n2_rot, ly.gu_c8, ly.gu_sc, ly.gu_bf16)
                    mid_rot = ext_tp.swiglu_rht128_bf16(gu, ly.su_dn_local)
                    dn_part = _lin(mid_rot, ly.dn_c8, ly.dn_sc, ly.dn_bf16)
                    if use_p2p:
                        dn_part = p2p.allreduce_bf16(dn_part)
                    else:
                        dist.all_reduce(dn_part, group=self.tp_group)
                    hL = hL + dn_part
                else:
                    qg = qkv[..., :q_row].view(1, T, self.n_q_local, 512)
                    q = qg[..., :256]
                    gate = qg[..., 256:]
                    k = qkv[..., q_row : q_row + kv_row].view(1, T, self.n_kv_local, 256)
                    v = qkv[..., q_row + kv_row :].view(1, T, self.n_kv_local, 256)

                    lk_AL = self.bridges.link_A_L[st_idx]
                    na, aa, n2a, mida = a_station_feats[st_idx]  # type: ignore[index]
                    dq_f, dk_f, dv_f = lk_AL.split_qkv_b(lk_AL.s2b_qkv(na, gather_idx=a_src_1d).unsqueeze(0))
                    q = q + dq_f.to(torch.bfloat16).view(1, T, 24, 256)[:, :, r * self.n_q_local : (r + 1) * self.n_q_local, :]
                    k = k + dk_f.to(torch.bfloat16).view(1, T, 4, 256)[:, :, self.kv_start : self.kv_start + self.n_kv_local, :]
                    v = v + dv_f.to(torch.bfloat16).view(1, T, 4, 256)[:, :, self.kv_start : self.kv_start + self.n_kv_local, :]

                    q = ext_prim.partial_rope_bf16(self._rms_norm(q.contiguous(), ly.q_norm), cosL, sinL, 64, False)
                    k = ext_prim.partial_rope_bf16(self._rms_norm(k.contiguous(), ly.k_norm), cosL, sinL, 64, False)

                    self.k_arena[slot_id][slot, :, start_len:end_len].copy_(k)
                    self.v_arena[slot_id][slot, :, start_len:end_len].copy_(v)
                    a_fa = _fa_varlen_func(
                        q.reshape(T, self.n_q_local, 256),
                        self.k_arena[slot_id][slot, :, :end_len].reshape(end_len, self.n_kv_local, 256),
                        self.v_arena[slot_id][slot, :, :end_len].reshape(end_len, self.n_kv_local, 256),
                        cu_seqlens_q=cuq, cu_seqlens_k=cuk, max_seqlen_q=T, max_seqlen_k=end_len, causal=True,
                    ).view(1, T, self.n_q_local, 256)

                    a = (a_fa * torch.sigmoid(gate)).reshape(1, T, self.n_q_local * 256)
                    a_rot = ext_prim.rht128_fused_bf16(a.contiguous(), ly.su_out_local, True)
                    o_part = _lin(a_rot, ly.o_c8, ly.o_sc, ly.o_bf16)  # type: ignore[arg-type]
                    if use_p2p:
                        o_part = p2p.allreduce_bf16(o_part)
                    else:
                        dist.all_reduce(o_part, group=self.tp_group)
                    o_part = o_part + lk_AL.s2b_o(aa, gather_idx=a_src_1d).unsqueeze(0).to(torch.bfloat16)
                    hL = hL + o_part

                    n2_rot = ext_tp.gemma_rmsnorm_rht128_bf16(hL, ly.post_norm, ly.su_mlp, self.eps)
                    gu = _lin(n2_rot, ly.gu_c8, ly.gu_sc, ly.gu_bf16)
                    g_L, u_L = gu[..., :f_loc], gu[..., f_loc:]
                    dg_f, du_f = lk_AL.split_gu_b(lk_AL.s2b_ffn_gu(n2a, gather_idx=a_src_1d).unsqueeze(0))
                    g_L = g_L + dg_f[..., r * f_loc : (r + 1) * f_loc].to(torch.bfloat16)
                    u_L = u_L + du_f[..., r * f_loc : (r + 1) * f_loc].to(torch.bfloat16)
                    mid = ext_prim.swiglu_bf16_fwd(g_L.contiguous(), u_L.contiguous())
                    mid_rot = ext_prim.rht128_fused_bf16(mid, ly.su_dn_local, True)
                    dn_part = _lin(mid_rot, ly.dn_c8, ly.dn_sc, ly.dn_bf16)
                    if use_p2p:
                        dn_part = p2p.allreduce_bf16(dn_part)
                    else:
                        dist.all_reduce(dn_part, group=self.tp_group)
                    dn_part = dn_part + lk_AL.s2b_ffn_dn(mida, gather_idx=a_src_1d).unsqueeze(0).to(torch.bfloat16)
                    hL = hL + dn_part
            else:
                qzab = _lin(n_rot, ly.qzab_c8, ly.qzab_sc, ly.qzab_bf16)  # type: ignore[arg-type]
                qkv_c = ext_tp.conv1d_k4_mstep_silu_bf16(
                    qzab, ly.conv1d_w, self.conv_arena[slot_id, slot], None, C_qkv, slot, self.n_gdn, False
                )
                y_gdn = ext_tp.gdn_mstep_recurrent_snap_bf16(
                    qkv_c, qzab, ly.A_log, ly.dt_bias, self.gdn_arena[slot_id, slot], None,
                    self.gdn_k_local, self.gdn_v_local, a_off, b_off, slot, self.n_gdn, False, self.gdn_state_is_vk,
                )
                a_rot = ext_tp.gated_rmsnorm_rht128_bf16(y_gdn, qzab, ly.gdn_norm, ly.su_out_local, z_off, self.eps)
                o_part = _lin(a_rot, ly.gdn_o_c8, ly.gdn_o_sc, ly.gdn_o_bf16)  # type: ignore[arg-type]
                if use_p2p:
                    hL, n2_rot = p2p.allreduce_res_rmsnorm_rht128(o_part, hL, ly.post_norm, ly.su_mlp, self.eps)
                else:
                    dist.all_reduce(o_part, group=self.tp_group)
                    hL = hL + o_part
                    n2_rot = ext_tp.gemma_rmsnorm_rht128_bf16(hL, ly.post_norm, ly.su_mlp, self.eps)

                gu = _lin(n2_rot, ly.gu_c8, ly.gu_sc, ly.gu_bf16)
                mid_rot = ext_tp.swiglu_rht128_bf16(gu, ly.su_dn_local)
                dn_part = _lin(mid_rot, ly.dn_c8, ly.dn_sc, ly.dn_bf16)
                if use_p2p:
                    dn_part = p2p.allreduce_bf16(dn_part)
                else:
                    dist.all_reduce(dn_part, group=self.tp_group)
                hL = hL + dn_part

        meta.computed_len = end_len
        meta.mrope_pos = next_pos
        h_norm_all = self._rms_norm(hL, self.final_norm_L)
        self.last_hidden_arena[slot_id].copy_(h_norm_all[:, -1:, :])

        if not meta.has_pending_mtp:
            if T > 1:
                self.mtp.forward_prefill_large(
                    inputs_embeds=h_embed[:, 1:, :], hidden_states=h_norm_all[:, :-1, :],
                    cos=cosL[:, :-1, :, :], sin=sinL[:, :-1, :, :],
                    k_cache=self.mtp_k_arena[slot_id], v_cache=self.mtp_v_arena[slot_id],
                    start_len=meta.mtp_computed_len, kv_only=True,
                )
                meta.mtp_computed_len += T - 1
        else:
            hid_cat = torch.cat([self.pending_mtp_hidden_arena[slot_id], h_norm_all[:, :-1, :]], dim=1)
            cos_cat = torch.cat([self.pending_mtp_cos_arena[slot_id], cosL[:, :-1, :, :]], dim=1)
            sin_cat = torch.cat([self.pending_mtp_sin_arena[slot_id], sinL[:, :-1, :, :]], dim=1)
            self.mtp.forward_prefill_large(
                inputs_embeds=h_embed, hidden_states=hid_cat, cos=cos_cat, sin=sin_cat,
                k_cache=self.mtp_k_arena[slot_id], v_cache=self.mtp_v_arena[slot_id],
                start_len=meta.mtp_computed_len, kv_only=True,
            )
            meta.mtp_computed_len += T

        self.pending_mtp_hidden_arena[slot_id].copy_(h_norm_all[:, -1:, :])
        self.pending_mtp_cos_arena[slot_id].copy_(cosL[:, -1:, :, :])
        self.pending_mtp_sin_arena[slot_id].copy_(sinL[:, -1:, :, :])
        meta.has_pending_mtp = True

    @torch.no_grad()
    def _tp_gumbel_sample_row(self, scaled_1d: torch.Tensor, rng_seed: int) -> int:
        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(rng_seed) + 100003 * int(self.tp_rank))
        u = torch.empty_like(scaled_1d).uniform_(1e-6, 1.0 - 1e-6, generator=gen)
        noisy = scaled_1d - (-u.log()).log()
        max_v, max_i = noisy.max(dim=-1)
        if self.p2p.enabled:
            return int(self.p2p.argmax_global(max_v.unsqueeze(0), max_i.unsqueeze(0), self.vocab_offset)[0].item())
        loc_buf = self._argmax_local_bufs[1]
        gat_buf = self._argmax_gather_bufs[1]
        loc_buf[0, 0, 0] = max_v
        loc_buf[0, 0, 1] = (max_i + self.vocab_offset).float()
        dist.all_gather_into_tensor(gat_buf, loc_buf, group=self.tp_group)
        best_r = int(gat_buf[:, 0, 0].argmax().item())
        return int(gat_buf[best_r, 0, 1].item())

    @torch.no_grad()
    def _tp_spec_verify_temperature(
        self, h_M: torch.Tensor, drafts: List[int], temperature: float, step_seed: int
    ) -> List[int]:
        M = int(h_M.shape[0])
        k_draft = M - 1
        inv_T = 1.0 / max(1e-5, float(temperature))
        scaled = F.linear(h_M, self.lm_head_local).float() * inv_T

        max_loc = scaled.amax(dim=-1)
        sumexp_loc = torch.exp(scaled - max_loc.unsqueeze(-1)).sum(dim=-1)
        loc_buf = self._argmax_local_bufs[M]
        gat_buf = self._argmax_gather_bufs[M]
        loc_buf[0, :, 0].copy_(max_loc)
        loc_buf[0, :, 1].copy_(sumexp_loc)
        dist.all_gather_into_tensor(gat_buf, loc_buf, group=self.tp_group)

        g_max = gat_buf[:, :, 0].amax(dim=0)
        g_sum = (gat_buf[:, :, 1] * torch.exp(gat_buf[:, :, 0] - g_max.unsqueeze(0))).sum(dim=0)
        log_Z = g_max + torch.log(g_sum.clamp_min(1e-20))

        p_draft = torch.zeros((k_draft,), device=self.device, dtype=torch.float32)
        v0 = self.vocab_offset
        v1 = v0 + self.vocab_local
        for j in range(k_draft):
            dj = int(drafts[j])
            if v0 <= dj < v1:
                p_draft[j] = torch.exp(scaled[j, dj - v0] - log_Z[j])
        dist.all_reduce(p_draft, op=dist.ReduceOp.SUM, group=self.tp_group)
        p_list = p_draft.tolist()

        gen_shared = torch.Generator(device="cpu")
        gen_shared.manual_seed(int(step_seed) & 0x7FFFFFFF)
        u_list = torch.rand((k_draft,), generator=gen_shared).tolist()

        preds = [0] * M
        for j in range(k_draft):
            if u_list[j] < p_list[j]:
                preds[j] = int(drafts[j])
            else:
                dj = int(drafts[j])
                row_j = scaled[j].clone()
                if v0 <= dj < v1:
                    row_j[dj - v0] = -1e30
                preds[j] = self._tp_gumbel_sample_row(row_j, step_seed + 37 * (j + 1))
                return preds
        preds[k_draft] = self._tp_gumbel_sample_row(scaled[k_draft], step_seed + 997)
        return preds

    @torch.no_grad()
    def decode_live_speculative(
        self,
        *,
        max_new_tokens: int,
        im_end_id: int,
        tc_close_id: int,
        temperature: float = 0.0,
        rng_seed: int = 0,
        t1_reference: bool = False,
    ) -> Tuple[List[int], bool, Dict[str, Any]]:
        assert self.verify_graph is not None
        meta = self.arena_meta[SLOT_LIVE]
        cur_len = int(meta.computed_len)
        cur_mrope = int(meta.mrope_pos)
        mtp_len = int(meta.mtp_computed_len)
        assert meta.has_pending_mtp and mtp_len == cur_len - 1, f"MTP invariant violated: {mtp_len} vs {cur_len}"
        use_temp = float(temperature) > 1e-5

        h0 = self.last_hidden_arena[SLOT_LIVE][0]
        if not use_temp:
            t_cur = int(self._tp_argmax_m(h0, 1)[0].item())
        else:
            sc0 = (F.linear(h0, self.lm_head_local).float() / float(temperature)).squeeze(0)
            t_cur = self._tp_gumbel_sample_row(sc0, rng_seed + 17)
        if t_cur == im_end_id:
            return [], False, {"verify_steps": 0, "drafted": 0, "accepted": 0, "tokens_per_verify": 1.0}
        gen_ids: List[int] = [t_cur]
        if t_cur == tc_close_id:
            return gen_ids, True, {"verify_steps": 0, "drafted": 0, "accepted": 0, "tokens_per_verify": 1.0}

        if t1_reference:
            steps_t1 = 0
            stopped_t1 = False
            while len(gen_ids) < max_new_tokens:
                self.prefill_small_live_graphed([t_cur])
                steps_t1 += 1
                h_next = self.last_hidden_arena[SLOT_LIVE][0]
                t_next = int(self._tp_argmax_m(h_next, 1)[0].item())
                if t_next == im_end_id:
                    break
                gen_ids.append(t_next)
                if t_next == tc_close_id:
                    stopped_t1 = True
                    break
                t_cur = t_next
            return gen_ids, stopped_t1, {
                "verify_steps": steps_t1, "drafted": 0, "accepted": 0,
                "accept_rate": 0.0, "tokens_per_verify": 1.0, "mode": "t1_c8_reference",
            }

        p_len = 1
        self.draft_p_toks_buf[0] = t_cur
        self.draft_p_hiddens_buf[:, 0:1, :].copy_(self.pending_mtp_hidden_arena[SLOT_LIVE])
        self.draft_p_cos_buf[:, 0:1, :, :].copy_(self.pending_mtp_cos_arena[SLOT_LIVE])
        self.draft_p_sin_buf[:, 0:1, :, :].copy_(self.pending_mtp_sin_arena[SLOT_LIVE])

        verify_steps = 0
        total_drafted = 0
        total_accepted = 0
        stopped_on_tc = False
        M = self.M
        k_draft = self.draft_k

        import gc as _gc
        _gc_was = _gc.isenabled()
        if _gc_was:
            _gc.disable()

        # Prepare step 0 scalars in 1 kernel (pending buffers already populated above)
        self.ext_tp.prep_spec_step_buffers(
            self.draft_mtp_len_i32, self.draft_self_mrope_buf,
            self.verify_in_toks_buf, self.verify_mrope_vec_buf, self.verify_kv_len_i32,
            self.draft_p_toks_buf, self.draft_p_hiddens_buf, self.draft_p_cos_buf, self.draft_p_sin_buf,
            self.verify_hidden_buf, self.cos_table, self.sin_table,
            cur_len, cur_mrope, mtp_len, cur_mrope, p_len, M, t_cur,
            0, 0, 0, 0, 0, 0, 0, 0, False,
        )

        while len(gen_ids) < max_new_tokens:
            self.step_graphs[p_len].replay()

            mtp_len += p_len
            verify_steps += 1
            total_drafted += k_draft

            pack = self.result_pack_buf.tolist()
            drafts = pack[1:M]
            if not use_temp:
                preds = pack[M:]
            else:
                preds = self._tp_spec_verify_temperature(
                    self.verify_hidden_buf[0], drafts, float(temperature), rng_seed + verify_steps * 1009
                )

            r_commit = 0
            done = False
            next_t_cur = -1

            for j in range(k_draft):
                true_tok = int(preds[j])
                if true_tok == im_end_id:
                    r_commit = j
                    done = True
                    break
                gen_ids.append(true_tok)
                if true_tok == tc_close_id:
                    r_commit = j
                    if true_tok == drafts[j]:
                        total_accepted += 1
                    stopped_on_tc = True
                    done = True
                    break
                if len(gen_ids) >= max_new_tokens:
                    r_commit = j
                    if true_tok == drafts[j]:
                        total_accepted += 1
                    done = True
                    break
                if true_tok == drafts[j]:
                    total_accepted += 1
                    if j == k_draft - 1:
                        r_commit = k_draft
                        bonus_tok = int(preds[k_draft])
                        if bonus_tok == im_end_id:
                            done = True
                            break
                        gen_ids.append(bonus_tok)
                        if bonus_tok == tc_close_id:
                            stopped_on_tc = True
                            done = True
                            break
                        if len(gen_ids) >= max_new_tokens:
                            done = True
                            break
                        next_t_cur = bonus_tok
                else:
                    r_commit = j
                    next_t_cur = true_tok
                    break

            a_commit = r_commit + 1
            self.live_conv_buf.copy_(self.conv_snap[a_commit - 1])
            self.live_gdn_buf.copy_(self.gdn_snap[a_commit - 1])

            prev_mrope = cur_mrope
            cur_len += a_commit
            cur_mrope += a_commit

            if done:
                c_ver = self.cos_table[prev_mrope : prev_mrope + a_commit].unsqueeze(0)
                s_ver = self.sin_table[prev_mrope : prev_mrope + a_commit].unsqueeze(0)
                if r_commit > 0:
                    acc_t = torch.tensor(drafts[:r_commit], device=self.device, dtype=torch.long)
                    acc_e = F.embedding(acc_t, self.embed_text_L).unsqueeze(0)
                    self.draft_mtp_len_i32.fill_(mtp_len)
                    self.mtp.forward_kvcache(
                        inputs_embeds=acc_e, hidden_states=self.verify_hidden_buf[:, :r_commit, :],
                        cos=c_ver[:, :r_commit, :, :], sin=s_ver[:, :r_commit, :, :],
                        k_cache=self.live_mtp_k_buf, v_cache=self.live_mtp_v_buf, cache_seqlens_i32=self.draft_mtp_len_i32,
                    )
                    mtp_len += r_commit
                self.last_hidden_arena[SLOT_LIVE].copy_(self.verify_hidden_buf[:, a_commit - 1 : a_commit, :])
                self.pending_mtp_hidden_arena[SLOT_LIVE].copy_(self.verify_hidden_buf[:, a_commit - 1 : a_commit, :])
                self.pending_mtp_cos_arena[SLOT_LIVE].copy_(c_ver[:, -1:, :, :])
                self.pending_mtp_sin_arena[SLOT_LIVE].copy_(s_ver[:, -1:, :, :])
                break

            t_cur = next_t_cur
            p_len = a_commit
            tk = [0, 0, 0, 0, 0, 0, 0, 0]
            for ii in range(r_commit):
                tk[ii] = int(drafts[ii])
            tk[r_commit] = int(t_cur)
            self.ext_tp.prep_spec_step_buffers(
                self.draft_mtp_len_i32, self.draft_self_mrope_buf,
                self.verify_in_toks_buf, self.verify_mrope_vec_buf, self.verify_kv_len_i32,
                self.draft_p_toks_buf, self.draft_p_hiddens_buf, self.draft_p_cos_buf, self.draft_p_sin_buf,
                self.verify_hidden_buf, self.cos_table, self.sin_table,
                cur_len, cur_mrope, mtp_len, prev_mrope, p_len, M, t_cur,
                tk[0], tk[1], tk[2], tk[3], tk[4], tk[5], tk[6], tk[7], True,
            )

        if _gc_was:
            _gc.enable()

        meta.computed_len = cur_len
        meta.mrope_pos = cur_mrope
        meta.mtp_computed_len = mtp_len
        meta.has_pending_mtp = True

        stats = {
            "verify_steps": verify_steps,
            "drafted": total_drafted,
            "accepted": total_accepted,
            "accept_rate": round(float(total_accepted) / float(max(1, total_drafted)), 4),
            "tokens_per_verify": round(float(len(gen_ids)) / float(max(1, verify_steps)), 3),
        }
        return gen_ids, stopped_on_tc, stats
