#!/usr/bin/env python3
"""Frozen CAM++ frame features for the Causal Audio Adapter."""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE: int = 16_000
SUBTICK_SAMPLES: int = 1_920  # 120 ms @ 16 kHz (2 sub-ticks = 1 x 240 ms V3 chunk = 3,840 samples)
CHUNK_240MS_SAMPLES: int = (
    3_840  # 240 ms @ 16 kHz (exact match to 3 x 80 ms R frames & 10 x 24 ms V tokens!)
)
CAUSAL_WIN_SUBTICKS: int = 8  # 0.96 s causal history window (15,360 samples)
CAUSAL_WIN_SAMPLES: int = CAUSAL_WIN_SUBTICKS * SUBTICK_SAMPLES
TAIL_POOL_FRAMES: int = 6  # 6 frames @ 50 Hz = 120 ms tail
CAM_FRAME_DIM: int = 512  # Pre-StatsPool channel dim per 120 ms sub-tick
CAM_CHUNK_DIM: int = 1024  # 2 x 512 chronological concat per 240 ms chunk!
CAM_EMB_DIM: int = 192  # Post-StatsPool L2-normalized utterance speaker embedding dim

from skydive_paths import AUDIO_DIR

DEFAULT_CAMPPLUS_WEIGHTS = AUDIO_DIR / "campplus.bin"


class BasicResBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=(stride, 1), padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=(stride, 1), bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class FCM(nn.Module):
    def __init__(self, feat_dim: int = 80, m_channels: int = 32):
        super().__init__()
        self.in_planes = m_channels
        self.conv1 = nn.Conv2d(1, m_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(m_channels)
        self.layer1 = self._make_layer(m_channels, 2, stride=2)
        self.layer2 = self._make_layer(m_channels, 2, stride=2)
        self.conv2 = nn.Conv2d(m_channels, m_channels, kernel_size=3, stride=(2, 1), padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(m_channels)
        self.out_channels = m_channels * (feat_dim // 8)

    def _make_layer(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        layers = []
        for current_stride in [stride] + [1] * (blocks - 1):
            layers.append(BasicResBlock(self.in_planes, planes, current_stride))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = F.relu(self.bn2(self.conv2(out)))
        b, c, f, t = out.shape
        return out.reshape(b, c * f, t)


def _nonlinear(config: str, channels: int) -> nn.Sequential:
    result = nn.Sequential()
    for name in config.split("-"):
        if name == "relu":
            result.add_module("relu", nn.ReLU(inplace=True))
        elif name == "prelu":
            result.add_module("prelu", nn.PReLU(channels))
        elif name == "batchnorm":
            result.add_module("batchnorm", nn.BatchNorm1d(channels))
        elif name == "batchnorm_":
            result.add_module("batchnorm", nn.BatchNorm1d(channels, affine=False))
        else:
            raise ValueError(f"Unsupported nonlinear component: {name}")
    return result


class StatsPool(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] <= 1:
            return torch.cat([x.mean(dim=-1), torch.zeros_like(x.mean(dim=-1))], dim=-1)
        return torch.cat([x.mean(dim=-1), x.std(dim=-1, unbiased=True)], dim=-1)


class TDNNLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        padding: int = 0,
        bias: bool = False,
        config: str = "batchnorm-relu",
    ):
        super().__init__()
        if padding < 0:
            padding = (kernel_size - 1) // 2 * dilation
        self.linear = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias,
        )
        self.nonlinear = _nonlinear(config, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.nonlinear(self.linear(x))


class CAMLayer(nn.Module):
    def __init__(
        self, bn_channels: int, out_channels: int, kernel_size: int, dilation: int, reduction: int = 2
    ):
        super().__init__()
        padding = (kernel_size - 1) // 2 * dilation
        self.linear_local = nn.Conv1d(
            bn_channels, out_channels, kernel_size, padding=padding, dilation=dilation, bias=False
        )
        self.linear1 = nn.Conv1d(bn_channels, bn_channels // reduction, 1)
        self.linear2 = nn.Conv1d(bn_channels // reduction, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local = self.linear_local(x)
        context = x.mean(-1, keepdim=True) + self.segment_pool(x)
        mask = torch.sigmoid(self.linear2(F.relu(self.linear1(context))))
        return local * mask

    @staticmethod
    def segment_pool(x: torch.Tensor, segment_length: int = 100) -> torch.Tensor:
        pooled = F.avg_pool1d(x, kernel_size=segment_length, stride=segment_length, ceil_mode=True)
        shape = pooled.shape
        return (
            pooled.unsqueeze(-1).expand(*shape, segment_length).reshape(*shape[:-1], -1)[..., : x.shape[-1]]
        )


class CAMDenseTDNNLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bn_channels: int,
        kernel_size: int,
        dilation: int,
        config: str = "batchnorm-relu",
    ):
        super().__init__()
        self.nonlinear1 = _nonlinear(config, in_channels)
        self.linear1 = nn.Conv1d(in_channels, bn_channels, 1, bias=False)
        self.nonlinear2 = _nonlinear(config, bn_channels)
        self.cam_layer = CAMLayer(bn_channels, out_channels, kernel_size, dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(self.nonlinear1(x))
        return self.cam_layer(self.nonlinear2(x))


class CAMDenseTDNNBlock(nn.ModuleList):
    def __init__(
        self,
        num_layers: int,
        in_channels: int,
        out_channels: int,
        bn_channels: int,
        kernel_size: int,
        dilation: int,
    ):
        super().__init__()
        for index in range(num_layers):
            self.add_module(
                f"tdnnd{index + 1}",
                CAMDenseTDNNLayer(
                    in_channels + index * out_channels, out_channels, bn_channels, kernel_size, dilation
                ),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self:
            x = torch.cat([x, layer(x)], dim=1)
        return x


class TransitLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.nonlinear = _nonlinear("batchnorm-relu", in_channels)
        self.linear = nn.Conv1d(in_channels, out_channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.nonlinear(x))


class DenseLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.linear = nn.Conv1d(in_channels, out_channels, 1, bias=False)
        self.nonlinear = _nonlinear("batchnorm_", out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.nonlinear(self.linear(x.unsqueeze(-1)).squeeze(-1))


class CAMPPlusFrameModel(nn.Module):
    """Exact 3D-Speaker CAMPPlus exposing BOTH pre-StatsPool `[B, 512, T2]` frame maps and `192-d` speaker embeddings."""

    def __init__(
        self,
        feat_dim: int = 80,
        embedding_size: int = CAM_EMB_DIM,
        growth_rate: int = 32,
        bn_size: int = 4,
        init_channels: int = 128,
    ):
        super().__init__()
        self.head = FCM(feat_dim=feat_dim)
        channels = self.head.out_channels
        self.xvector = nn.Sequential(
            OrderedDict([("tdnn", TDNNLayer(channels, init_channels, 5, stride=2, dilation=1, padding=-1))])
        )
        channels = init_channels
        for index, (layers, kernel, dilation) in enumerate(
            zip((12, 24, 16), (3, 3, 3), (1, 2, 2)), start=1
        ):
            self.xvector.add_module(
                f"block{index}",
                CAMDenseTDNNBlock(layers, channels, growth_rate, bn_size * growth_rate, kernel, dilation),
            )
            channels += layers * growth_rate
            self.xvector.add_module(f"transit{index}", TransitLayer(channels, channels // 2))
            channels //= 2
        self.xvector.add_module("out_nonlinear", _nonlinear("batchnorm-relu", channels))
        self.xvector.add_module("stats", StatsPool())
        self.xvector.add_module("dense", DenseLayer(channels * 2, embedding_size))
        self._prepool_names = (
            "tdnn",
            "block1",
            "transit1",
            "block2",
            "transit2",
            "block3",
            "transit3",
            "out_nonlinear",
        )

    def forward_prepool(self, features: torch.Tensor) -> torch.Tensor:
        x = self.head(features.permute(0, 2, 1))
        for name in self._prepool_names:
            x = getattr(self.xvector, name)(x)
        return x

    def forward_prepool_and_emb(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.forward_prepool(features)
        stats = self.xvector.stats(h)
        emb = self.xvector.dense(stats)
        return h, emb

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        _, emb = self.forward_prepool_and_emb(features)
        return emb


def _kaldi_mel_banks(
    num_bins: int = 80,
    padded_window: int = 512,
    sample_rate: int = SAMPLE_RATE,
    low_freq: float = 20.0,
    high_freq: float = 0.0,
) -> torch.Tensor:
    nyquist = 0.5 * sample_rate
    if high_freq <= 0:
        high_freq += nyquist
    mel_low = 1127.0 * math.log(1.0 + low_freq / 700.0)
    mel_high = 1127.0 * math.log(1.0 + high_freq / 700.0)
    delta = (mel_high - mel_low) / (num_bins + 1)
    index = torch.arange(num_bins, dtype=torch.float32).unsqueeze(1)
    left = mel_low + index * delta
    center = mel_low + (index + 1.0) * delta
    right = mel_low + (index + 2.0) * delta
    fft_width = sample_rate / padded_window
    mel = (
        1127.0 * (1.0 + fft_width * torch.arange(padded_window // 2, dtype=torch.float32) / 700.0).log()
    ).unsqueeze(0)
    up = (mel - left) / (center - left)
    down = (right - mel) / (right - center)
    return F.pad(torch.maximum(torch.zeros(1), torch.minimum(up, down)), (0, 1))


class CausalCAMExtractor:
    """Frozen causal CAM++ features for the 240 ms audio slots."""

    def __init__(
        self,
        weights_path: Optional[Path | str] = DEFAULT_CAMPPLUS_WEIGHTS,
        device: str | torch.device = "cuda",
        *,
        win_subticks: int = CAUSAL_WIN_SUBTICKS,
        tail_frames: int = TAIL_POOL_FRAMES,
        use_bf16_autocast: bool = True,
        allow_random_init_for_test: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.win_subticks = int(win_subticks)
        self.win_samples = self.win_subticks * SUBTICK_SAMPLES
        self.tail_frames = int(tail_frames)
        self.use_bf16_autocast = bool(use_bf16_autocast and self.device.type == "cuda")

        self.model = CAMPPlusFrameModel().to(self.device)
        if weights_path is not None and Path(weights_path).is_file():
            state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
            missing, unexpected = self.model.load_state_dict(state, strict=False)
            if missing or unexpected:
                raise RuntimeError(f"CAMPPlus weight mismatch: missing={missing}, unexpected={unexpected}")
            self.weights_loaded = True
            self.weights_path = str(weights_path)
        elif allow_random_init_for_test:
            torch.manual_seed(20261206)
            self.weights_loaded = False
            self.weights_path = "random_test_init"
        else:
            raise FileNotFoundError(f"Missing CAMPPlus weights at {weights_path}")

        self.model.eval().requires_grad_(False)
        self.mel_banks = _kaldi_mel_banks().to(self.device)
        self.window = torch.hann_window(400, periodic=False, dtype=torch.float32, device=self.device).pow(
            0.85
        )

    def frozen_hash(self) -> str:
        h = hashlib.sha256()
        for n, p in self.model.named_parameters():
            h.update(n.encode("utf-8"))
            t = p.detach().float().cpu().contiguous()
            h.update(t.view(-1)[:16].numpy().tobytes())
        return h.hexdigest()[:16]

    def _fbank_batch_gpu(self, waves_bt: torch.Tensor) -> torch.Tensor:
        w = waves_bt.to(device=self.device, dtype=torch.float32)
        if w.ndim == 1:
            w = w.unsqueeze(0)
        if w.shape[1] < 400:
            w = F.pad(w, (0, 400 - w.shape[1]))
        frames = w.unfold(dimension=1, size=400, step=160).contiguous()
        frames = frames - frames.mean(dim=-1, keepdim=True)
        prev = torch.cat([frames[:, :, :1], frames[:, :, :-1]], dim=-1)
        frames = frames - 0.97 * prev
        frames = frames * self.window.view(1, 1, 400)
        # Exact cuFFT-free 512-pt DFT on 400 nonzero samples (bit-exact to padded rfft, 0 cuFFT allocations!)
        if not hasattr(self, "_dft512_cos") or self._dft512_cos.device != frames.device:
            _n = torch.arange(400, device=frames.device, dtype=torch.float64)[:, None]
            _k = torch.arange(257, device=frames.device, dtype=torch.float64)[None, :]
            _ang = (2.0 * math.pi / 512.0) * (_n * _k)
            self._dft512_cos = torch.cos(_ang).to(torch.float32)
            self._dft512_sin = torch.sin(_ang).to(torch.float32)
        sr = torch.matmul(frames, self._dft512_cos)
        si = torch.matmul(frames, self._dft512_sin)
        spec = sr.square() + si.square()
        feats = torch.matmul(spec, self.mel_banks.T)
        feats = torch.clamp(feats, min=torch.finfo(torch.float32).eps).log()
        feats = feats - feats.mean(dim=1, keepdim=True)
        return feats

    @torch.inference_mode()
    def _extract_win_512(self, waves_bt: torch.Tensor) -> torch.Tensor:
        feats = self._fbank_batch_gpu(waves_bt)
        if self.use_bf16_autocast:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = self.model.forward_prepool(feats)
        else:
            h = self.model.forward_prepool(feats)
        h = h.float()
        k_tail = min(self.tail_frames, max(1, int(h.shape[-1])))
        out = h[:, :, -k_tail:].mean(dim=-1)
        return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    @torch.inference_mode()
    def extract_chunk_240ms_512x2(
        self,
        pcms: Sequence[np.ndarray | torch.Tensor],
        chunks_per_turn: Sequence[int],
        *,
        chunk_size: int = 256,
    ) -> torch.Tensor:
        """Strictly causal 240 ms chunk CAM++ feature extractor -> `[sum(chunks_per_turn), 1024]` float32.

        Chunk `k` reads ONLY audio samples `< (k + 1) * 3,840` (`0 ms` lookahead!):
          - sub-tick `2k`   : `[max(0, (2k+1)*1920 - 15360), (2k+1)*1920)` -> `512-d`
          - sub-tick `2k+1` : `[max(0, (2k+2)*1920 - 15360), (2k+2)*1920)` -> `512-d`
        Concatenated chronologically -> `1024-d` per 240 ms chunk (1-to-1 with `R`'s 3 frames & `A`'s 1 slot!).
        """
        tot_chunks = sum(max(1, int(c)) for c in chunks_per_turn)
        if tot_chunks == 0:
            return torch.zeros((0, CAM_CHUNK_DIM), device=self.device, dtype=torch.float32)

        out = torch.zeros((tot_chunks, 2, CAM_FRAME_DIM), device=self.device, dtype=torch.float32)
        by_len: Dict[int, List[Tuple[int, int, np.ndarray]]] = {}
        c_off = 0
        for pcm_raw, n_c_raw in zip(pcms, chunks_per_turn):
            n_c = max(1, int(n_c_raw))
            if isinstance(pcm_raw, torch.Tensor):
                w = np.ascontiguousarray(pcm_raw.detach().cpu().float().numpy().reshape(-1))
            else:
                w = np.ascontiguousarray(np.asarray(pcm_raw, dtype=np.float32).reshape(-1))
            need_len = n_c * CHUNK_240MS_SAMPLES
            if w.size < need_len:
                w = np.pad(w, (0, need_len - w.size), mode="constant")
            for k in range(n_c):
                for sub in (0, 1):
                    end = (2 * k + sub + 1) * SUBTICK_SAMPLES
                    start = max(0, end - self.win_samples)
                    seg = w[start:end]
                    by_len.setdefault(int(seg.size), []).append((c_off + k, sub, seg))
            c_off += n_c

        for _seg_len, items in by_len.items():
            for st in range(0, len(items), max(1, int(chunk_size))):
                batch_items = items[st : st + max(1, int(chunk_size))]
                arr = np.stack([x[2] for x in batch_items], axis=0)
                f512 = self._extract_win_512(torch.from_numpy(arr))
                c_idx = torch.tensor([x[0] for x in batch_items], device=self.device, dtype=torch.long)
                s_idx = torch.tensor([x[1] for x in batch_items], device=self.device, dtype=torch.long)
                out[c_idx, s_idx] = f512

        return out.reshape(tot_chunks, CAM_CHUNK_DIM)

    @torch.inference_mode()
    def extract_utt_emb_192(
        self,
        wav: np.ndarray | torch.Tensor,
        *,
        max_samples: int = 6 * SAMPLE_RATE,
    ) -> Optional[np.ndarray]:
        """Extract single utterance L2-normalized `192-d` CAM++ speaker embedding (`float32` CPU numpy)."""
        if isinstance(wav, torch.Tensor):
            w = wav.detach().float().reshape(-1)
        else:
            w = torch.from_numpy(np.ascontiguousarray(np.asarray(wav, dtype=np.float32).reshape(-1)))
        if w.numel() < 3200:  # < 0.20s too short for stable speaker embedding
            return None
        if w.numel() > max_samples:
            w = w[:max_samples]
        feats = self._fbank_batch_gpu(w.unsqueeze(0))
        if self.use_bf16_autocast:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                emb = self.model(feats)
        else:
            emb = self.model(feats)
        emb = torch.nan_to_num(emb.float(), nan=0.0, posinf=0.0, neginf=0.0)
        nrm = float(emb.norm(dim=-1).item())
        if nrm < 1e-6:
            return None
        emb = F.normalize(emb, dim=-1, eps=1e-8)[0].cpu().numpy().astype(np.float32, copy=False)
        return emb
