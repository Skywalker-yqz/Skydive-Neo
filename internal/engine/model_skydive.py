"""Skydive-4T layer mapping and original bridge checkpoint I/O."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from torch.utils.checkpoint import checkpoint
from operations import _meta_to_device, build_varlen_meta_cpu, _f15b_mixer_split, _f15b_moe_split, _pack_3frame_chunks
from backbone_15b import Frozen15BBackbone, compute_full_rope, qwen_rms_norm
from backbone_27b import Frozen27BBackbone, compute_partial_rope
from bridges_skydive import (
    SkydiveBridges, R15B_COUPLED_16_LAYERS, R15B_STEM_TAP_LAYERS, L27B_COUPLED_16_LAYERS,
)


class SkydiveCore(nn.Module):
    """Map 16 acoustic layers to all 16 full-attention layers in the VLM."""

    def __init__(
        self,
        *,
        backbone_15b: Optional[Frozen15BBackbone],
        backbone_27b: Frozen27BBackbone,
        bridges: SkydiveBridges,
        L_bits: int = 8,
        device: Optional[torch.device] = None,
        r_coupled_layers: Sequence[int] = R15B_COUPLED_16_LAYERS,
        r_stem_tap_layers: Sequence[int] = R15B_STEM_TAP_LAYERS,
        l_coupled_layers: Sequence[int] = L27B_COUPLED_16_LAYERS,
    ) -> None:
        super().__init__()
        self.__dict__["backbone_15b"] = backbone_15b
        self.__dict__["backbone_27b"] = backbone_27b
        self.bridges = bridges
        self.L_bits = int(L_bits)
        self.device = device or backbone_27b.device
        self.r_coupled_layers = tuple(r_coupled_layers)
        self.r_stem_tap_layers = tuple(r_stem_tap_layers)
        self.l_coupled_layers = tuple(l_coupled_layers)
        self.n_stations = bridges.n_stations
        assert len(self.r_coupled_layers) == self.n_stations
        assert len(self.l_coupled_layers) == self.n_stations

    def forward_hear_stream(
        self,
        *,
        r_init: torch.Tensor,                           # [1, T_R, D_15B]
        doc_ids_R: torch.Tensor,                        # [1, T_R]
        r_tap_idx: torch.Tensor,                        # [N_tap]
        r_turn_frame_spans: List[Tuple[int, int]],      # chunk spans summing to T_A chunks
        doc_ids_A: torch.Tensor,                        # [1, T_A]
        cam_in_chunks: Optional[torch.Tensor] = None,   # [T_A, 1024]
        cam_in_valid_mask_A: Optional[torch.Tensor] = None,  # [T_A] bool
        do_ckpt: bool = True,
        return_r_final: bool = False,
    ) -> Dict[str, Any]:
        """Extract frozen 15B features and run the Causal Audio Adapter every 240 ms.

        The acoustic trunk does not receive updates from the adapter. The adapter
        follows the audio clock independently of the vision-language model.
        """
        assert self.backbone_15b is not None, "forward_hear_stream requires backbone_15b!"
        dev = self.device
        br = self.bridges
        b15 = self.backbone_15b
        dtype = torch.bfloat16

        mR = build_varlen_meta_cpu(doc_ids_R)
        posR, cuR, _, mlR = _meta_to_device(mR, dev)
        cosR, sinR = compute_full_rope(posR, b15.cfg.head_dim, b15.cfg.rope_theta)

        r_tap_d = r_tap_idx.to(dev, dtype=torch.long)
        n_chunks = sum((e - s + 2) // 3 for s, e in r_turn_frame_spans)
        T_A = int(doc_ids_A.shape[1])
        assert T_A == n_chunks, f"doc_ids_A length ({T_A}) != r_turn_frame_spans chunks ({n_chunks})!"

        # 1) Full 36-layer 15B acoustic trunk under `torch.no_grad()` -> capture detached 3-frame chunks for all 16 stations!
        r_first = self.r_coupled_layers[0]
        stem_taps_set = set(self.r_stem_tap_layers)
        r_layer_to_st = {lr: si for si, lr in enumerate(self.r_coupled_layers)}
        stem_chunks: List[torch.Tensor] = []
        r_station_chunks: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = [None] * self.n_stations  # type: ignore[list-item]

        with torch.no_grad():
            hR = r_init.to(dev, dtype=dtype)
            for li_r in range(b15.cfg.num_layers):
                ly_R = b15.layers[li_r]
                if li_r in r_layer_to_st:
                    st_idx = r_layer_to_st[li_r]
                    n_R = ly_R.pre_attn_norm(hR)
                    o_R, a_R, pf_moe_R = _f15b_mixer_split(ly_R, hR, cosR, sinR, cuR, mlR, n_pre=n_R)
                    hR = hR + o_R
                    n2_R = qwen_rms_norm(hR, ly_R.post_norm, ly_R.cfg.rms_norm_eps)
                    hR, _, moe_out_R = _f15b_moe_split(ly_R, hR, pf_moe_R, dh_extra=None)
                    if r_tap_d.numel() > 0:
                        rc_n = _pack_3frame_chunks(n_R[0].index_select(0, r_tap_d), r_turn_frame_spans).detach().clone()
                        rc_a = _pack_3frame_chunks(a_R[0].index_select(0, r_tap_d), r_turn_frame_spans).detach().clone()
                        rc_n2 = _pack_3frame_chunks(n2_R[0].index_select(0, r_tap_d), r_turn_frame_spans).detach().clone()
                        rc_m = _pack_3frame_chunks(moe_out_R[0].index_select(0, r_tap_d), r_turn_frame_spans).detach().clone()
                        r_station_chunks[st_idx] = (rc_n, rc_a, rc_n2, rc_m)
                else:
                    hR = ly_R.forward_packed(hR, cosR, sinR, cuR, mlR)
                    if li_r in stem_taps_set and r_tap_d.numel() > 0:
                        t_f = hR[0].index_select(0, r_tap_d).float()
                        t_n = (t_f * torch.rsqrt(t_f.square().mean(dim=-1, keepdim=True) + 1e-6)).to(dtype)
                        stem_chunks.append(_pack_3frame_chunks(t_n, r_turn_frame_spans).detach().clone())
            norm_R = b15.apply_final_norm(hR) if return_r_final else None

        # 2) Run Causal Audio Adapter strictly on T_A audio ticks (`1:1` with packed 3-frame R chunks!)
        mA = build_varlen_meta_cpu(doc_ids_A)
        posA, cuA, _, mlA = _meta_to_device(mA, dev)
        cuA_cpu = mA["cu_seqlens"].tolist()
        rot_s = br.tower_A[0].rot_dim
        cosS, sinS = compute_partial_rope(posA, rot_s, self.backbone_27b.cfg.rope_theta)

        hA = br.init_emb_A.to(device=dev, dtype=dtype).view(1, 1, br.d_side).expand(1, T_A, -1).contiguous()
        hA = hA + br.project_cam_in_A(cam_in_chunks, T_A, cam_valid_mask_A=cam_in_valid_mask_A, dtype=dtype)
        if len(stem_chunks) == len(self.r_stem_tap_layers):
            hA = hA + br.project_r_stem_tap(stem_chunks, dtype=dtype)

        a_station_feats: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

        def _a_station(st_idx: int, _hA: torch.Tensor):
            ly_A = br.tower_A[st_idx]
            lk_RA = br.link_R_A[st_idx]
            rc_n, rc_a, rc_n2, rc_m = r_station_chunks[st_idx]

            n_A = ly_A.pre_attn(_hA)
            dq_A, dk_A, dv_A = lk_RA.split_qkv_s(lk_RA.b2s_qkv.forward_pooled(rc_n).unsqueeze(0))
            o_A, a_A = ly_A.forward_mixer(n_A, cosS, sinS, cuA, mlA, dq=dq_A, dk=dk_A, dv=dv_A, cu_seqlens_cpu=cuA_cpu)
            o_A = o_A + lk_RA.b2s_o.forward_pooled(rc_a).unsqueeze(0).to(o_A.dtype)
            _hA = _hA + o_A

            dg_A, du_A = lk_RA.split_gu_s(lk_RA.b2s_ffn_gu.forward_pooled(rc_n2).unsqueeze(0))
            n2_A, mid_A = ly_A.forward_ffn_gu(_hA, dg=dg_A, du=du_A)
            dn_A = ly_A.forward_ffn_down(mid_A)
            if dn_A is not None:
                if lk_RA.b2s_ffn_dn is not None:
                    dn_A = dn_A + lk_RA.b2s_ffn_dn.forward_pooled(rc_m).unsqueeze(0).to(dn_A.dtype)
                _hA = _hA + dn_A
            return _hA, n_A[0], a_A[0], n2_A[0], mid_A[0]

        for st_idx in range(self.n_stations):
            if do_ckpt and torch.is_grad_enabled():
                hA, na, aa, n2a, mida = checkpoint(
                    lambda _x, _s=st_idx: _a_station(_s, _x), hA, use_reentrant=False
                )
            else:
                hA, na, aa, n2a, mida = _a_station(st_idx, hA)
            a_station_feats.append((na, aa, n2a, mida))

        a_heads = br.compute_a_heads(hA)
        out: Dict[str, Any] = {
            "hA": hA,
            "a_station_feats": a_station_feats,
            **a_heads,
        }
        if return_r_final:
            out["norm_R"] = norm_R
        return out

    def save_bridges(self, out_dir: Path, tag: str, extra_meta: Optional[Dict[str, Any]] = None) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in self.bridges.state_dict().items()}
        fp = out_dir / f"Skydive-Neo-{tag}.safetensors"
        save_file(sd, str(fp))
        meta = {
            "spec": self.bridges.spec,
            "tag": tag,
            "ckpt": fp.name,
            "n_keys": len(sd),
            **(extra_meta or {}),
        }
        (out_dir / f"Skydive-Neo-{tag}.meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return fp

    def load_bridges_partial(self, ckpt_path: Path | str) -> Tuple[int, int]:
        sd = load_file(str(ckpt_path), device="cpu")
        cur = self.bridges.state_dict()
        matched = {
            k: v.to(device=cur[k].device, dtype=cur[k].dtype)
            for k, v in sd.items()
            if k in cur and tuple(cur[k].shape) == tuple(v.shape)
        }
        self.bridges.load_state_dict(matched, strict=False)
        return len(matched), len(sd)
