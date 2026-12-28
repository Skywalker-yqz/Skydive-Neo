"""Skydive-Neo Causal Audio Adapter, CrossLink and auxiliary heads."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from crosslink import (  # noqa: E402
    ChunkPoolPort,
    LowRankPhasePort,
    SideTowerLayer,
    bf16_linear,
    rms_norm_weighted,
)

R15B_COUPLED_16_LAYERS: Tuple[int, ...] = tuple(range(20, 36))        # (20, 21, ..., 35)
R15B_STEM_TAP_LAYERS: Tuple[int, ...] = (11, 17)                      # Detached mid-stem acoustic/SER tap -> A_0
L27B_COUPLED_16_LAYERS: Tuple[int, ...] = tuple(range(3, 64, 4))

D_15B = 2048
Q_15B = 4096   # 32 * 128
KV_15B = 512   # 4 * 128
O_15B = 4096

D_27B = 5120
FFN_27B = 17408
Q_27B = 6144   # 24 * 256 (Q half only; Gate half remains 100% frozen!)
KV_27B = 1024  # 4 * 256
O_27B = 6144

CAM_CHUNK_DIM = 1024   # 2 x 512-d causal CAM++ pre-StatsPool frames per 240ms chunk
CAM_EMB_DIM = 192      # L2-normalized 192-d CAM++ utterance timbre vector
SER_NUM_CLASSES = 7    # neutral, happy, sad, angry, surprised, fearful, disgusted


def _mlp2_fp32(x: torch.Tensor, fc1: nn.Linear, fc2: nn.Linear) -> torch.Tensor:
    h = F.silu(F.linear(x.float(), fc1.weight.float(), fc1.bias.float() if fc1.bias is not None else None))
    return F.linear(h, fc2.weight.float(), fc2.bias.float() if fc2.bias is not None else None)


class RToAStepLink(nn.Module):
    """Unidirectional 15B to Causal Audio Adapter link with four ports."""

    def __init__(
        self,
        *,
        d_s: int = 2304,
        ffn_s: int = 6144,
        q_s: int = 2304,
        kv_s: int = 768,
        d_b: int = D_15B,
        o_b: int = O_15B,
        rank: int = 128,
        n_phases: int = 3,
        is_last_s: bool = False,
        b2s_zero_init: bool = False,
    ) -> None:
        super().__init__()
        self.q_s, self.kv_s, self.ffn_s = int(q_s), int(kv_s), int(ffn_s)
        self.is_last_s = bool(is_last_s)
        self.b2s_qkv = ChunkPoolPort(
            d_b, q_s + 2 * kv_s, rank=rank, n_phases=n_phases, zero_init_b=b2s_zero_init, out_scale=1.0
        )
        self.b2s_o = ChunkPoolPort(
            o_b, d_s, rank=rank, n_phases=n_phases, zero_init_b=b2s_zero_init, out_scale=1.0
        )
        self.b2s_ffn_gu = ChunkPoolPort(
            d_b, 2 * ffn_s, rank=rank, n_phases=n_phases, zero_init_b=b2s_zero_init, out_scale=1.0
        )
        self.b2s_ffn_dn: Optional[ChunkPoolPort] = (
            None
            if self.is_last_s
            else ChunkPoolPort(
                d_b, d_s, rank=rank, n_phases=n_phases, zero_init_b=b2s_zero_init, out_scale=1.0
            )
        )

    def split_qkv_s(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return x.split((self.q_s, self.kv_s, self.kv_s), dim=-1)

    def split_gu_s(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return x.split((self.ffn_s, self.ffn_s), dim=-1)


class AToLStepLink(nn.Module):
    """Unidirectional adapter to 27B CrossLink with four ports."""

    def __init__(
        self,
        *,
        d_s: int = 2304,
        ffn_s: int = 6144,
        d_b: int = D_27B,
        ffn_b: int = FFN_27B,
        q_b: int = Q_27B,
        kv_b: int = KV_27B,
        rank: int = 192,
    ) -> None:
        super().__init__()
        self.q_b, self.kv_b, self.ffn_b = int(q_b), int(kv_b), int(ffn_b)
        self.s2b_qkv = LowRankPhasePort(d_s, q_b + 2 * kv_b, rank=rank, n_phases=1, zero_init_b=True, out_scale=1.0)
        self.s2b_o = LowRankPhasePort(d_s, d_b, rank=rank, n_phases=1, zero_init_b=True, out_scale=1.0)
        self.s2b_ffn_gu = LowRankPhasePort(d_s, 2 * ffn_b, rank=rank, n_phases=1, zero_init_b=True, out_scale=1.0)
        self.s2b_ffn_dn = LowRankPhasePort(ffn_s, d_b, rank=rank, n_phases=1, zero_init_b=True, out_scale=1.0)

    def split_qkv_b(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return x.split((self.q_b, self.kv_b, self.kv_b), dim=-1)

    def split_gu_b(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return x.split((self.ffn_b, self.ffn_b), dim=-1)


class SkydiveBridges(nn.Module):
    """Skydive-4T bridge container for speech input and GUI actions."""

    def __init__(
        self,
        *,
        stage: str = "desktop",
        n_stations: int = 16,
        d_side: int = 2304,
        ffn_side: int = 6144,
        n_q_side: int = 18,
        n_kv_side: int = 6,
        head_dim_side: int = 128,
        d_15b: int = D_15B,
        o_15b: int = O_15B,
        d_27b: int = D_27B,
        ffn_27b: int = FFN_27B,
        q_27b: int = Q_27B,
        kv_27b: int = KV_27B,
        o_27b: int = O_27B,
        rank_ra: int = 128,
        rank_al: int = 192,
        window_size_A: int = 64,
    ) -> None:
        super().__init__()
        assert stage == "desktop", f"Invalid stage: {stage}"
        self.stage = str(stage)
        self.has_voice = False
        self.n_stations = int(n_stations)
        self.d_side = int(d_side)
        self.ffn_side = int(ffn_side)
        self.q_side = int(n_q_side * head_dim_side)
        self.kv_side = int(n_kv_side * head_dim_side)
        self.d_15b = int(d_15b)
        self.d_27b = int(d_27b)

        self.spec: Dict[str, Any] = {
            "arch_version": "Skydive-Neo",
            "stage": self.stage,
            "n_stations": self.n_stations,
            "d_side": self.d_side,
            "ffn_side": self.ffn_side,
            "n_q_side": int(n_q_side),
            "n_kv_side": int(n_kv_side),
            "head_dim_side": int(head_dim_side),
            "rank_ra": int(rank_ra),
            "rank_al": int(rank_al),
            "window_size_A": int(window_size_A),
        }

        # Shared L placeholder embeddings (neutral listening slot -1, audio continuation slot -2)
        self.neutral_emb_L = nn.Parameter(torch.randn(self.d_27b, dtype=torch.float32) * 0.02)
        self.audio_cont_emb_L = nn.Parameter(torch.randn(self.d_27b, dtype=torch.float32) * 0.02)

        # ---- Hearing / Async Turn-Taking Half: 15B acoustic trunk (no_grad) -> Causal Audio Adapter -> Single 27B L ----
        self.init_emb_A = nn.Parameter(torch.randn(self.d_side, dtype=torch.float32) * 0.02)
        self.r_stem_tap_logits = nn.Parameter(torch.zeros(len(R15B_STEM_TAP_LAYERS), dtype=torch.float32))
        self.r_stem_tap_proj = LowRankPhasePort(
            3 * self.d_15b, self.d_side, rank=min(128, self.d_side), n_phases=1, zero_init_b=True, out_scale=1.0
        )
        self.cam_in_norm_A = nn.RMSNorm(CAM_CHUNK_DIM)
        self.cam_in_fc1_A = nn.Linear(CAM_CHUNK_DIM, 512, bias=True)
        self.cam_in_fc2_A = nn.Linear(512, self.d_side, bias=False)
        nn.init.normal_(self.cam_in_fc1_A.weight, 0.0, 1.0 / math.sqrt(float(CAM_CHUNK_DIM)))
        nn.init.zeros_(self.cam_in_fc1_A.bias)
        nn.init.zeros_(self.cam_in_fc2_A.weight)
        self.cam_missing_emb_A = nn.Parameter(torch.zeros(self.d_side, dtype=torch.float32))

        self.tower_A = nn.ModuleList([
            SideTowerLayer(
                d=self.d_side, ffn=self.ffn_side, n_q=n_q_side, n_kv=n_kv_side,
                head_dim=head_dim_side, is_last=(i == self.n_stations - 1), window_size=window_size_A,
            )
            for i in range(self.n_stations)
        ])
        self.link_R_A = nn.ModuleList([
            RToAStepLink(
                d_s=self.d_side, ffn_s=self.ffn_side, q_s=self.q_side, kv_s=self.kv_side,
                d_b=self.d_15b, o_b=o_15b, rank=rank_ra, n_phases=3,
                is_last_s=(i == self.n_stations - 1), b2s_zero_init=False,
            )
            for i in range(self.n_stations)
        ])
        self.link_A_L = nn.ModuleList([
            AToLStepLink(
                d_s=self.d_side, ffn_s=self.ffn_side, d_b=self.d_27b, ffn_b=ffn_27b,
                q_b=q_27b, kv_b=kv_27b, rank=rank_al,
            )
            for _ in range(self.n_stations)
        ])

        # Async Causal Audio Adapter heads (evaluated on T_A audio ticks, zero dependency on L!)
        self.a_out_norm = nn.RMSNorm(self.d_side)
        self.gate_a_fc1 = nn.Linear(self.d_side, 256, bias=True)
        self.gate_a_fc2 = nn.Linear(256, 2, bias=True)
        nn.init.zeros_(self.gate_a_fc2.weight)
        nn.init.zeros_(self.gate_a_fc2.bias)

        self.sd_head_fc1_A = nn.Linear(self.d_side, 256, bias=True)
        self.sd_head_fc2_A = nn.Linear(256, 3, bias=True)
        nn.init.zeros_(self.sd_head_fc2_A.weight)
        nn.init.zeros_(self.sd_head_fc2_A.bias)

        self.ser_head_fc1_A = nn.Linear(self.d_side, 256, bias=True)
        self.ser_head_fc2_A = nn.Linear(256, SER_NUM_CLASSES, bias=True)
        nn.init.zeros_(self.ser_head_fc2_A.weight)
        nn.init.zeros_(self.ser_head_fc2_A.bias)

    def project_r_stem_tap(self, stem_chunks: List[torch.Tensor], *, dtype: torch.dtype) -> torch.Tensor:
        """Blend 15B acoustic trunk mid-stem layers (L11, L17) directly onto T_A audio ticks `[1, T_A, d_side]`."""
        w = F.softmax(self.r_stem_tap_logits.float(), dim=0).to(dtype)
        blended = sum(w[i] * stem_chunks[i].to(dtype) for i in range(len(stem_chunks)))
        n_c = int(blended.shape[0])
        return self.r_stem_tap_proj(blended.reshape(n_c, -1)).unsqueeze(0).to(dtype)

    def project_cam_in_A(
        self,
        cam_chunks: Optional[torch.Tensor],          # [T_A, 1024]
        T_A: int,
        *,
        cam_valid_mask_A: Optional[torch.Tensor] = None,  # [T_A] bool
        dtype: torch.dtype,
    ) -> torch.Tensor:
        dev = self.init_emb_A.device
        if cam_chunks is None or cam_chunks.numel() == 0:
            return self.cam_missing_emb_A.to(device=dev, dtype=dtype).view(1, 1, -1).expand(1, T_A, -1)
        x = cam_chunks.to(device=dev, dtype=torch.float32).clone()
        if x.shape[0] < T_A:
            pad = torch.zeros((T_A - x.shape[0], x.shape[1]), device=dev, dtype=torch.float32)
            x = torch.cat([x, pad], dim=0)
        elif x.shape[0] > T_A:
            x = x[:T_A]
        h = self.cam_in_norm_A(x)
        h = F.silu(F.linear(h, self.cam_in_fc1_A.weight.float(), self.cam_in_fc1_A.bias.float()))
        proj = F.linear(h, self.cam_in_fc2_A.weight.float()).to(dtype)
        if cam_valid_mask_A is not None:
            vm = cam_valid_mask_A.to(device=dev, dtype=torch.bool).reshape(-1)[:T_A]
            miss = self.cam_missing_emb_A.to(device=dev, dtype=dtype).view(1, -1)
            proj = torch.where(vm.unsqueeze(-1), proj, miss)
        return proj.unsqueeze(0)

    def compute_a_heads(self, hA: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute async audio-tick heads `[T_A, ...]` on `Causal Audio Adapter` final output."""
        a_n = rms_norm_weighted(hA[0].float(), self.a_out_norm.weight.float())
        return {
            "gate_a_logits": _mlp2_fp32(a_n, self.gate_a_fc1, self.gate_a_fc2),
            "sd_logits": _mlp2_fp32(a_n, self.sd_head_fc1_A, self.sd_head_fc2_A),
            "ser_logits": _mlp2_fp32(a_n, self.ser_head_fc1_A, self.ser_head_fc2_A),
        }
