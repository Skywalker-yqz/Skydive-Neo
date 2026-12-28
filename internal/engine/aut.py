"""Skydive-Neo acoustic prompts, frozen AuT and causal mel features."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

import numpy as np
import torch
from safetensors import safe_open

from skydive_paths import AUDIO_DIR

M15_DIR_DEFAULT = AUDIO_DIR


class AcousticPromptTokenizer:
    """Map the two fixed prompt strings to the original embedding rows, stored consecutively."""

    def __init__(self, model_dir):
        prompts = json.loads((Path(model_dir) / "prompts.json").read_text(encoding="utf-8"))
        prefix = build_15b_r_before_text("generic", "en", generic_prompt=True)
        suffix = "<|im_end|>\n<|im_start|>assistant\n"
        if [len(prompts.get(text, ())) for text in (prefix, suffix)] != [12, 5]:
            raise ValueError("Expected the paired 12 + 5 acoustic prompt embeddings.")
        self.rows = {prefix: tuple(range(12)), suffix: tuple(range(12, 17))}

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if add_special_tokens or text not in self.rows:
            raise ValueError("Only the fixed Skydive-Neo acoustic prompts are supported.")
        return list(self.rows[text])


def build_15b_r_before_text(subset: str, lang: str, generic_prompt: bool = True) -> str:
    """Exact 15B-ASR `before` prompt (zero GT, strictly before audio frames)."""
    if generic_prompt:
        return "<|im_start|>user\n<|ASR|>Convert the following speech to text: "
    raise ValueError("Use generic_prompt=True for Skydive-Neo.")


def load_frozen_15b_audio_frontend(m15_dir: str, device: torch.device) -> SimpleNamespace:
    """Load ONLY frozen `thinker.audio_tower` + `thinker.audio_adapter` from shard 1 (~1.3 GB BF16)."""
    root = Path(m15_dir)
    from transformers import WhisperFeatureExtractor
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder
    import aut_adapter
    from audio_block_mask import apply_block_mask_patch
    from audio_contract import audio_contract_from_config

    config = json.loads((root / "config.json").read_text(encoding="utf-8"))["thinker_config"]
    tcfg = SimpleNamespace(**config)
    tcfg.audio_config = Qwen3OmniMoeAudioEncoderConfig(**tcfg.audio_config)
    tcfg.text_config = SimpleNamespace(**tcfg.text_config)
    tcfg.audio_config._attn_implementation = "eager"

    audio_tower = Qwen3OmniMoeAudioEncoder._from_config(tcfg.audio_config)
    audio_tower.config._attn_implementation = "eager"
    block_b = int(getattr(tcfg, "audio_block_mask_B", 0) or 0)
    if block_b:
        contract = audio_contract_from_config(tcfg)
        apply_block_mask_patch(
            audio_tower,
            B=block_b,
            align_80ms=True,
            frame_align_position=contract["audio_frame_align_position"],
            block_region=contract["audio_block_region"],
        )
    audio_adapter = aut_adapter.AuTAdapter(**aut_adapter._audio_adapter_kwargs(tcfg))

    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    at_shards = sorted({v for k, v in index.items() if k.startswith("thinker.audio_tower.")})
    aa_shards = sorted({v for k, v in index.items() if k.startswith("thinker.audio_adapter.")})
    shards = sorted(set(at_shards) | set(aa_shards))

    at_sd: Dict[str, torch.Tensor] = {}
    aa_sd: Dict[str, torch.Tensor] = {}
    for sh in shards:
        with safe_open(str(root / sh), framework="pt", device="cpu") as sf_f:
            for k in sf_f.keys():
                if k.startswith("thinker.audio_tower."):
                    at_sd[k[len("thinker.audio_tower."):]] = sf_f.get_tensor(k)
                elif k.startswith("thinker.audio_adapter."):
                    aa_sd[k[len("thinker.audio_adapter."):]] = sf_f.get_tensor(k)

    audio_tower.load_state_dict(at_sd, strict=True)
    audio_adapter.load_state_dict(aa_sd, strict=True)
    audio_tower = audio_tower.to(device=device, dtype=torch.bfloat16).eval()
    audio_adapter = audio_adapter.to(device=device, dtype=torch.bfloat16).eval()
    for p in audio_tower.parameters():
        p.requires_grad_(False)
    for p in audio_adapter.parameters():
        p.requires_grad_(False)

    feature_extractor = WhisperFeatureExtractor.from_pretrained(str(root), local_files_only=True)
    return SimpleNamespace(
        audio_encoder=audio_tower,
        audio_adapter=audio_adapter,
        feature_extractor=feature_extractor,
        tokenizer=AcousticPromptTokenizer(root),
        device=str(device),
        dtype=torch.bfloat16,
        block=2,
        region_frames=int(audio_tower.n_window_infer) // 8,
    )


@torch.inference_mode()
def _causal_mel_1shot(frontend: SimpleNamespace, wav_16k: np.ndarray) -> torch.Tensor:
    """Bit-exact 1-shot vectorized `AuT` CausalMel (320ms warmup + running cummax) -> [128, L_mel]."""
    dev = frontend.device
    if not hasattr(frontend, "_mel_filters_dev"):
        frontend._mel_filters_dev = torch.from_numpy(
            np.asarray(frontend.feature_extractor.mel_filters, dtype=np.float32)
        ).to(dev)
        frontend._hann_dev = torch.hann_window(400, device=dev, dtype=torch.float32)

    n_fft, hop, pad = 400, 160, 200
    x = torch.from_numpy(np.asarray(wav_16k, dtype=np.float32)).to(dev)
    n_raw = int(x.shape[0])
    total = n_raw // hop
    if n_raw <= pad or total <= 0:
        return torch.zeros((frontend._mel_filters_dev.shape[1], 0), device=dev, dtype=torch.float32)

    # Exact reflection padding
    buf = torch.cat([x[1 : pad + 1].flip(0), x], dim=0)
    need = (total - 1) * hop + n_fft
    if buf.shape[0] < need:
        k = need - int(buf.shape[0])
        buf = torch.cat([buf, buf[-k - 1 : -1].flip(0)], dim=0)
    seg = buf[:need]
    frames = seg.unfold(0, n_fft, hop) * frontend._hann_dev
    spec = torch.fft.rfft(frames, n=n_fft, dim=-1)
    mag = spec.abs().pow(2).T
    logs = torch.clamp(frontend._mel_filters_dev.T @ mag, min=1e-10).log10()  # [128, total]

    # Exact 320ms (32-frame) warmup + causal running cummax
    peak = logs.amax(dim=0, keepdim=True)  # [1, total]
    if total <= 32:
        running = peak.amax(dim=-1, keepdim=True).expand_as(peak)
    else:
        w_peak = peak[:, :32].amax(dim=-1, keepdim=True)
        run_head = w_peak.expand(1, 32)
        run_tail = torch.maximum(peak[:, 32:].cummax(dim=-1).values, w_peak)
        running = torch.cat([run_head, run_tail], dim=-1)
    return (torch.maximum(logs, running - 8.0) + 4.0) / 4.0


@torch.inference_mode()
def encode_wavs_15b_aut_fast(
    frontend: SimpleNamespace,
    wavs: List[np.ndarray],
    *,
    pad_to_200_mel: bool = False,
) -> List[torch.Tensor]:
    """Batched 1-shot exact `AuT` + `audio_adapter` (~200x faster than 80ms Python loop!).

    When `pad_to_200_mel=True`, mirrors online `worker.py` bit-for-bit: right-pads each waveform
    to a multiple of 200 mel frames (2.00s = 32,000 samples) before AuT so the 13Hz->12.5Hz
    center-bin ratio stays strictly 26/25 == 1.04 across growing prefixes, then slices `[:f_real]`.
    Also preserves ultra-short utterances (< 48 mel frames, e.g. 0.3s fillers) with `f_real >= 1`.
    """
    mels: List[torch.Tensor] = []
    valid_idx: List[int] = []
    real_f_caps: List[Optional[int]] = []
    for i, w in enumerate(wavs):
        w_arr = np.asarray(w, dtype=np.float32).reshape(-1)
        if pad_to_200_mel:
            n_real_mel = int(w_arr.size) // 160
            if n_real_mel <= 0:
                continue
            f_real = max(1, n_real_mel // 8)
            pad_mel = ((max(n_real_mel, 48) + 199) // 200) * 200
            need_samp = pad_mel * 160
            if w_arr.size < need_samp:
                w_in = np.pad(w_arr, (0, need_samp - w_arr.size), mode="constant")
            else:
                w_in = w_arr[:need_samp]
            m = _causal_mel_1shot(frontend, w_in)
            if m.shape[-1] >= 48:
                mels.append(m)
                valid_idx.append(i)
                real_f_caps.append(f_real)
        else:
            m = _causal_mel_1shot(frontend, w_arr)
            if m.shape[-1] >= 48:  # >= 6 AuT frames
                mels.append(m)
                valid_idx.append(i)
                real_f_caps.append(None)

    results: List[Optional[torch.Tensor]] = [None] * len(wavs)
    if not mels:
        return [torch.zeros((0, 2048), dtype=torch.bfloat16) for _ in wavs]

    dev = frontend.device
    lens = torch.tensor([m.shape[-1] for m in mels], device=dev, dtype=torch.long)
    flattened = torch.cat(mels, dim=-1).to(dtype=frontend.dtype)
    enc = frontend.audio_encoder(input_features=flattened, feature_lens=lens).last_hidden_state
    out = frontend.audio_adapter(enc).to(dtype=torch.bfloat16)
    out_lens = (lens // 8).tolist()
    splits = out.split(out_lens, dim=0)
    for idx, feat, f_cap in zip(valid_idx, splits, real_f_caps):
        if f_cap is not None:
            feat = feat[: min(int(feat.shape[0]), int(f_cap))]
        results[idx] = feat.cpu()
    return [r if r is not None else torch.zeros((0, 2048), dtype=torch.bfloat16) for r in results]
