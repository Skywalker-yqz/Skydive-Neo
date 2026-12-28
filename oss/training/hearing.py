"""Frozen streaming audio, speaker features and the trainable OSS bridge."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from causal_cam import CausalCAMExtractor
from omni_hearing import (
    FrozenQwen3OmniThinker24L,
    OmniHearingBridges,
    Qwen3OmniWhisperMelFrontend,
    StreamingQwen3OmniAudioTower,
)
from operations import estimate_au_chunks
from qwen4_model import SkydiveNeoOSS


class UnifiedHearingRunner:
    def __init__(
        self,
        *,
        av_model: SkydiveNeoOSS,
        cam_ext: CausalCAMExtractor,
        device: torch.device,
        shard_group: Any,
        qwen3_omni_dir: Path,
        streaming_aut_ckpt: Path,
    ) -> None:
        self.av_model = av_model
        self.cam_ext = cam_ext
        self.device = device

        self.q3_mel_fe = Qwen3OmniWhisperMelFrontend(qwen3_omni_dir, device=device)
        self.q3_aut = StreamingQwen3OmniAudioTower(
            qwen3_omni_dir, merged_streaming_ckpt=streaming_aut_ckpt, device=device
        )
        self.q3_thinker24 = FrozenQwen3OmniThinker24L(
            qwen3_omni_dir, num_layers=24, device=device, shard_group=shard_group, fp8_infer=False
        )
        self.hash_hear = self.q3_aut.frozen_hash() + "_" + self.q3_thinker24.frozen_hash()

    def verify_frozen_hash(self) -> None:
        cur = self.q3_aut.frozen_hash() + "_" + self.q3_thinker24.frozen_hash()
        assert cur == self.hash_hear, "Frozen Qwen3-Omni AuT/Thinker mutated!"

    def forward_pack(
        self,
        pk: Dict[str, Any],
        *,
        allow_grad: bool,
    ) -> Tuple[Any, torch.Tensor, float, Optional[Dict[str, torch.Tensor]], List[int]]:
        assert self.q3_aut is not None and self.q3_mel_fe is not None
        br_ns: OmniHearingBridges = self.av_model.bridges  # type: ignore[assignment]
        wavs_np: List[np.ndarray] = [
            (
                w.detach().cpu().numpy().astype(np.float32, copy=False)
                if isinstance(w, torch.Tensor)
                else np.asarray(w, dtype=np.float32)
            )
            for w in pk["wavs"]
        ]
        chunk_counts = [max(1, estimate_au_chunks(int(w.size))) for w in wavs_np]
        with torch.no_grad():
            cam_chunks = self.cam_ext.extract_chunk_240ms_512x2(wavs_np, chunk_counts).to(self.device)

            aut_out_3f, aut_16_taps = self.q3_aut.forward_streaming_causal(
                wavs_np,
                chunk_counts,
                self.q3_mel_fe,
                grad_ckpt=False,
            )
            th_16_taps = self.q3_thinker24.forward_packed_audio(aut_out_3f, chunk_counts)
        hear_reg_loss = torch.zeros((), device=self.device, dtype=torch.float32)
        with torch.set_grad_enabled(bool(allow_grad and torch.is_grad_enabled())):
            a_feats, dup_out = br_ns.build_station_feats_and_duplex(
                aut_out_3f=aut_out_3f,
                aut_16_taps=aut_16_taps,
                thinker_16_taps=th_16_taps,
                cam_chunks=cam_chunks,
                chunk_counts=chunk_counts,
                grad_ckpt=bool(allow_grad and torch.is_grad_enabled()),
            )
        return a_feats, hear_reg_loss, float(hear_reg_loss.detach().item()), dup_out, chunk_counts
