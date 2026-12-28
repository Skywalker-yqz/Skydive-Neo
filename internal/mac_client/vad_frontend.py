#!/usr/bin/env python3
"""Skydive-Neo microphone gain, Silero VAD and optional local bilingual captions."""
from __future__ import annotations

# --- skydive_4t modular repo path bootstrap ---
import sys as _skydive_sys
from pathlib import Path as _SkydivePath
_SKYDIVE_REPO_ROOT = _SkydivePath(__file__).resolve().parents[1]
for _sub in ("engine", "engine/_prim", "server", "mac_client", "training", "benchmarks", "open-skydive/src"):
    _p = str(_SKYDIVE_REPO_ROOT / _sub)
    if _p not in _skydive_sys.path:
        _skydive_sys.path.insert(0, _p)
# ----------------------------------------------

from collections import deque
from dataclasses import dataclass
import importlib.util
import math
import os
from pathlib import Path
from typing import Any, Deque, List, Optional

import numpy as np
import onnxruntime as ort
from openskydive.audio.vad import VADEvent

from skydive_paths import MODEL_ROOT


def _mac_assets() -> Path:
    override = os.environ.get("SKYDIVE_MAC_ASSETS")
    if override:
        return Path(override).expanduser().resolve()
    packaged = MODEL_ROOT / "desktop"
    if not packaged.is_dir():
        packaged = MODEL_ROOT / "mac_client"
    return packaged if packaged.is_dir() else Path(__file__).resolve().parent / "assets"


SR_16K = 16000
SILERO_FRAME_SAMPLES = 512  # 32 ms @ 16 kHz
SILERO_CONTEXT_SAMPLES = 64

# Adaptive indoor gain
DEFAULT_INDOOR_GAIN = 2.8
MIN_INDOOR_GAIN = 1.0
MAX_INDOOR_GAIN = 3.8
MAX_POST_GAIN_FLOOR_RMS = 0.0045
LIMITER_KNEE = 0.85
LIMITER_SPAN = 0.14
SENSITIVITY_GAIN_MULTIPLIERS = (0.75, 1.0, 1.2, 1.35)


def soft_limit_f32(samples: np.ndarray) -> np.ndarray:
    """Transparent `skydive` soft limiter: linear within `[-0.85, +0.85]`, smooth `tanh` knee bounded `< 0.99`."""
    abs_x = np.abs(samples)
    if float(np.max(abs_x)) <= LIMITER_KNEE:
        return samples
    over = np.maximum(0.0, abs_x - LIMITER_KNEE)
    limited = LIMITER_KNEE + LIMITER_SPAN * np.tanh(over / LIMITER_SPAN)
    return np.where(abs_x <= LIMITER_KNEE, samples, np.sign(samples) * limited).astype(np.float32)


class SkydiveMicGainState:
    """Continuous indoor microphone gain & noise-floor tracker."""

    def __init__(self, initial_gain: float = DEFAULT_INDOOR_GAIN, sensitivity: int = 1) -> None:
        g = float(initial_gain)
        self.calibrated: float = g if (MIN_INDOOR_GAIN <= g <= MAX_INDOOR_GAIN) else DEFAULT_INDOOR_GAIN
        self.sensitivity: int = max(0, min(3, int(sensitivity)))
        self.noise_floor_rms: Optional[float] = None
        self.quiet_frames: int = 0

    @property
    def effective_gain(self) -> float:
        mult = SENSITIVITY_GAIN_MULTIPLIERS[self.sensitivity]
        base = min(MAX_INDOOR_GAIN, max(MIN_INDOOR_GAIN, self.calibrated * mult))
        if self.noise_floor_rms is not None and self.noise_floor_rms > 1e-6:
            return min(base, max(1.0, MAX_POST_GAIN_FLOOR_RMS / self.noise_floor_rms))
        return base

    def apply_gain(self, raw_f32: np.ndarray) -> np.ndarray:
        g = self.effective_gain
        if abs(g - 1.0) < 1e-4:
            return raw_f32
        return soft_limit_f32(raw_f32 * np.float32(g))

    def observe_quiet_frame(self, raw_f32: np.ndarray) -> None:
        """Update ambient noise-floor estimate strictly on Silero-confirmed non-speech frames (`prob < 0.15`)."""
        raw_rms = float(np.sqrt(np.mean(raw_f32 * raw_f32))) if raw_f32.size > 0 else 0.0
        # Ignore digital-zero Bluetooth hardware noise-gate frames (`< -72 dBFS`) so Bluetooth wake frames keep 2.8x gain
        if raw_rms < 0.00025 or raw_rms > 0.03:
            return
        self.quiet_frames += 1
        if self.noise_floor_rms is None:
            self.noise_floor_rms = raw_rms
        else:
            alpha = 0.08 if self.quiet_frames < 25 else 0.03
            self.noise_floor_rms = (1.0 - alpha) * self.noise_floor_rms + alpha * raw_rms


def _resolve_silero_onnx_path() -> str:
    local_override = _mac_assets() / "silero_vad.onnx"
    if local_override.is_file():
        return str(local_override)
    spec = importlib.util.find_spec("silero_vad")
    if spec is not None and spec.submodule_search_locations:
        cand = Path(list(spec.submodule_search_locations)[0]) / "data" / "silero_vad.onnx"
        if cand.is_file():
            return str(cand)
    raise FileNotFoundError("Set SKYDIVE_MAC_ASSETS to the directory containing silero_vad.onnx")


@dataclass
class SkydiveSileroVAD:
    """Skydive Stateful Neural VAD (`Silero VAD v6 ONNX` + `SkydiveMicGainState` + Hysteresis Turn Framing)."""

    rate: int = SR_16K
    onset_threshold: float = 0.50
    offset_threshold: float = 0.30
    min_speech_ms: int = 96        # 3 x 32ms frames required to open utterance
    hangover_ms: int = 192         # <= 200ms (6 x 32ms = 192ms) of neural non-speech (< 0.30) to close utterance fast!
    pre_roll_ms: int = 224         # 7 x 32ms frames of pre-onset audio retained before speech onset
    max_utterance_s: float = 22.0
    enable_indoor_gain: bool = True

    def __post_init__(self) -> None:
        if self.rate != SR_16K:
            raise ValueError(f"SkydiveSileroVAD requires 16000 Hz audio, got {self.rate}")
        onnx_path = _resolve_silero_onnx_path()
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 3
        self._ort = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"], sess_options=opts)
        self._sr_arr = np.array(SR_16K, dtype=np.int64)

        self.gain_state = SkydiveMicGainState(initial_gain=DEFAULT_INDOOR_GAIN if self.enable_indoor_gain else 1.0)
        self.min_onset_frames = max(2, math.ceil(self.min_speech_ms / 32.0))
        # Floor division guarantees `hangover_ms <= 200` never rounds up above 200ms (`200 // 32 = 6` -> `192ms <= 200ms`)!
        self.hangover_frames = max(3, int(self.hangover_ms) // 32)
        self.pre_roll_frames = max(3, math.ceil(self.pre_roll_ms / 32.0))

        self.last_prob: float = 0.0
        self.is_frame_voiced: bool = False
        self.total_samples: int = 0
        self._bar_pair_count: int = 0
        self._bar_amp_acc: float = 0.0
        self._bar_prob_acc: float = 0.0
        self._bar_gated_acc: int = 0
        self.wave_bars: Deque[float] = deque([0.02] * 56, maxlen=56)
        self.wave_gated: Deque[int] = deque([0] * 56, maxlen=56)
        self.wave_probs: Deque[float] = deque([0.0] * 56, maxlen=56)
        self.reset()

    def reset(self) -> None:
        self._h_state = np.zeros((2, 1, 128), dtype=np.float32)
        self._ctx = np.zeros((1, SILERO_CONTEXT_SAMPLES), dtype=np.float32)
        self._pending_raw = np.zeros(0, dtype=np.float32)
        self._pre_pcm: Deque[bytes] = deque(maxlen=self.pre_roll_frames)
        self._onset_pcm: List[bytes] = []
        self._active_buf = bytearray()
        self._active: bool = False
        self._onset_run: int = 0
        self._silent_frames: int = 0
        self._strong_voiced_frames: int = 0
        self.last_prob = 0.0
        self.is_frame_voiced = False

    def _push_ui_wave_frame(self, gained_512: np.ndarray, prob: float, gated_now: bool, retro_mark_bars: int = 0) -> None:
        """Aggregate every 2 x 32ms (= 64ms) frames into a 56-bar (~3.6s) rolling oscilloscope + VAD input gate mask."""
        rms = float(np.sqrt(np.mean(gained_512 * gained_512))) if gained_512.size > 0 else 0.0
        peak = float(np.max(np.abs(gained_512))) if gained_512.size > 0 else 0.0
        # Perceptual log-compressed amplitude in [0.03, 1.0] for crisp waveform rendering
        db = 20.0 * math.log10(max(1e-5, 0.65 * rms + 0.35 * peak))
        amp_norm = min(1.0, max(0.03, (db + 52.0) / 46.0))

        if retro_mark_bars > 0:
            n_m = min(len(self.wave_gated), retro_mark_bars)
            for k in range(1, n_m + 1):
                self.wave_gated[-k] = 1

        self._bar_amp_acc = max(self._bar_amp_acc, amp_norm)
        self._bar_prob_acc = max(self._bar_prob_acc, prob)
        if gated_now or retro_mark_bars > 0:
            self._bar_gated_acc = 1
        self._bar_pair_count += 1
        if self._bar_pair_count >= 2:
            self.wave_bars.append(round(self._bar_amp_acc, 3))
            self.wave_probs.append(round(self._bar_prob_acc, 3))
            self.wave_gated.append(int(self._bar_gated_acc))
            self._bar_pair_count = 0
            self._bar_amp_acc = 0.0
            self._bar_prob_acc = 0.0
            self._bar_gated_acc = 0

    def snapshot_waveform_telemetry(self) -> dict:
        return {
            "vad_active": bool(self._active),
            "vad_prob": round(float(self.last_prob), 3),
            "vad_gain": round(float(self.gain_state.effective_gain), 2),
            "wave_bars": list(self.wave_bars),
            "wave_gated": list(self.wave_gated),
        }

    @staticmethod
    def _f32_to_pcm16_bytes(arr_f32: np.ndarray) -> bytes:
        return np.clip(np.round(arr_f32 * 32767.0), -32768.0, 32767.0).astype("<i2").tobytes()

    def _step_32ms_frame(self, raw_512: np.ndarray) -> List[VADEvent]:
        self.total_samples += SILERO_FRAME_SAMPLES
        t_sec = self.total_samples / float(SR_16K)

        gained_512 = self.gain_state.apply_gain(raw_512) if self.enable_indoor_gain else raw_512
        x_in = np.concatenate([self._ctx, gained_512[None, :]], axis=1)
        ort_out, self._h_state = self._ort.run(
            None,
            {"input": x_in, "state": self._h_state, "sr": self._sr_arr},
        )
        self._ctx = x_in[:, -SILERO_CONTEXT_SAMPLES:]
        prob = float(ort_out[0, 0])
        self.last_prob = prob

        if not self._active and prob < 0.15:
            self.gain_state.observe_quiet_frame(raw_512)

        pcm_bytes = self._f32_to_pcm16_bytes(gained_512)
        events: List[VADEvent] = []

        if not self._active:
            voiced_onset = prob >= self.onset_threshold
            self.is_frame_voiced = voiced_onset
            if voiced_onset:
                self._onset_run += 1
                self._onset_pcm.append(pcm_bytes)
                if self._onset_run >= self.min_onset_frames:
                    retro_frames = len(self._pre_pcm) + len(self._onset_pcm)
                    self._active = True
                    self._silent_frames = 0
                    self._strong_voiced_frames = self._onset_run
                    self._active_buf = bytearray(b"".join(self._pre_pcm) + b"".join(self._onset_pcm))
                    self._pre_pcm.clear()
                    self._onset_pcm.clear()
                    self._onset_run = 0
                    self._push_ui_wave_frame(gained_512, prob, True, retro_mark_bars=max(1, retro_frames // 2))
                    events.append(VADEvent("start", pcm=bytes(self._active_buf), t=t_sec))
                    events.append(VADEvent("speech", pcm=bytes(self._active_buf), t=t_sec))
                else:
                    self._push_ui_wave_frame(gained_512, prob, False)
            else:
                # Move any unconfirmed 1-2 frame blip back into pre-roll ring so soft consonant onsets are never lost
                for b in self._onset_pcm:
                    self._pre_pcm.append(b)
                self._onset_pcm.clear()
                self._onset_run = 0
                self._pre_pcm.append(pcm_bytes)
                self._push_ui_wave_frame(gained_512, prob, False)
            return events

        # Active utterance state: hysteresis (`offset_threshold = 0.30`) keeps short words & bilingual pauses intact!
        voiced_cont = prob >= self.offset_threshold
        self.is_frame_voiced = voiced_cont
        self._active_buf.extend(pcm_bytes)
        # Highlight bars inside active utterance before trailing hangover cutoff as gated-in!
        self._push_ui_wave_frame(gained_512, prob, voiced_cont or (self._silent_frames <= 5))
        if prob >= self.onset_threshold:
            self._strong_voiced_frames += 1

        if voiced_cont:
            self._silent_frames = 0
        else:
            self._silent_frames += 1

        events.append(VADEvent("speech", pcm=bytes(self._active_buf), t=t_sec))

        dur_s = len(self._active_buf) / 2.0 / float(SR_16K)
        if self._silent_frames >= self.hangover_frames or dur_s >= self.max_utterance_s:
            full_pcm = bytes(self._active_buf)
            strong_frames = self._strong_voiced_frames
            self._active = False
            self._active_buf = bytearray()
            self._silent_frames = 0
            self._strong_voiced_frames = 0
            self._onset_run = 0
            self._onset_pcm.clear()
            self._pre_pcm.clear()
            # Require >= 4 frames (128ms) of confident speech (`prob >= 0.50`) so crisp short commands ("上"/"左") pass while clicks never emit fake EOT
            if strong_frames >= 4:
                events.append(VADEvent("end", pcm=full_pcm, t=t_sec))
        return events

    def feed(self, pcm16_chunk: bytes) -> List[VADEvent]:
        if not pcm16_chunk:
            return []
        n_even = (len(pcm16_chunk) // 2) * 2
        if n_even <= 0:
            return []
        samples = np.frombuffer(pcm16_chunk[:n_even], dtype="<i2").astype(np.float32) / 32768.0
        if self._pending_raw.size > 0:
            self._pending_raw = np.concatenate([self._pending_raw, samples])
        else:
            self._pending_raw = samples

        out_events: List[VADEvent] = []
        off = 0
        total = int(self._pending_raw.size)
        while total - off >= SILERO_FRAME_SAMPLES:
            frame_512 = self._pending_raw[off : off + SILERO_FRAME_SAMPLES]
            off += SILERO_FRAME_SAMPLES
            out_events.extend(self._step_32ms_frame(frame_512))
        if off > 0:
            self._pending_raw = self._pending_raw[off:].copy()
        return out_events


def downsample_pcm16_waveform_bars(pcm16_bytes: bytes, n_bars: int = 36) -> List[float]:
    """Compute a compact `n_bars` normalized envelope (`0.04..1.0`) for an utterance's captured VAD audio."""
    if not pcm16_bytes or len(pcm16_bytes) < 4:
        return [0.04] * n_bars
    arr = np.frombuffer(pcm16_bytes[: (len(pcm16_bytes) // 2) * 2], dtype="<i2").astype(np.float32) / 32768.0
    if arr.size < n_bars:
        return [0.04] * n_bars
    splits = np.array_split(arr, n_bars)
    bars: List[float] = []
    for seg in splits:
        if seg.size == 0:
            bars.append(0.04)
            continue
        rms = float(np.sqrt(np.mean(seg * seg)))
        pk = float(np.max(np.abs(seg)))
        db = 20.0 * math.log10(max(1e-5, 0.6 * rms + 0.4 * pk))
        bars.append(round(min(1.0, max(0.04, (db + 50.0) / 44.0)), 3))
    return bars


class LocalStreamingSherpaASR:
    """Zero-inference-impact Local Bilingual (zh+en) Streaming Zipformer ASR (`sherpa-onnx`, int8 CPU).

    Strictly used for:
      1. Live streaming text preview in `SkydiveHUD.app` (`on_partial` callback every ~80ms while speaking);
      2. Attaching recognized speech transcript to trajectory steps for full observability
         (`skydive_4t` continues receiving 100% pure audio waveforms `<N>`, zero text shortcut!).
    """

    def __init__(
        self,
        model_dir: Optional[Path] = None,
        on_partial: Optional[ Any ] = None,
        num_threads: int = 2,
    ) -> None:
        import queue
        import threading

        self.on_partial = on_partial
        self._lock = threading.Lock()
        self._recognizer: Any = None
        self._stream: Any = None
        self._stream_id: str = ""
        self._fed_bytes: int = 0
        self._latest_text: str = ""
        self._final_cache: dict[str, str] = {}

        mdir = model_dir or (_mac_assets() / "asr" / "sherpa_zh_en_int8")
        tok_p = mdir / "tokens.txt"
        enc_p = mdir / "encoder-epoch-99-avg-1.int8.onnx"
        dec_p = mdir / "decoder-epoch-99-avg-1.onnx"
        joi_p = mdir / "joiner-epoch-99-avg-1.int8.onnx"
        if tok_p.is_file() and enc_p.is_file() and dec_p.is_file() and joi_p.is_file():
            import sherpa_onnx

            self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(tok_p),
                encoder=str(enc_p),
                decoder=str(dec_p),
                joiner=str(joi_p),
                num_threads=max(1, int(num_threads)),
                sample_rate=SR_16K,
                feature_dim=80,
                decoding_method="greedy_search",
            )

        self._q: "queue.Queue[tuple[str, str, bytes]]" = queue.Queue()
        self._worker = threading.Thread(target=self._run_worker, name="local-streaming-asr", daemon=True)
        self._worker.start()

    @property
    def available(self) -> bool:
        return self._recognizer is not None

    def _decode_chunk_locked(self, pcm_delta: bytes) -> str:
        if self._recognizer is None or self._stream is None or len(pcm_delta) < 2:
            return self._latest_text
        arr = np.frombuffer(pcm_delta[: (len(pcm_delta) // 2) * 2], dtype="<i2").astype(np.float32) / 32768.0
        self._stream.accept_waveform(SR_16K, arr)
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)
        txt = str(self._recognizer.get_result(self._stream) or "").strip()
        self._latest_text = txt
        return txt

    def close(self) -> None:
        """Let the caption thread finish native decoding before Python shuts down."""
        import threading

        if self._worker.is_alive():
            self._q.put(("close", "", b""))
            if threading.current_thread() is not self._worker:
                self._worker.join()

    def _run_worker(self) -> None:
        while True:
            cmd, sid, payload = self._q.get()
            if cmd == "close":
                return
            if self._recognizer is None:
                continue
            try:
                if cmd == "start":
                    with self._lock:
                        self._stream_id = sid
                        self._stream = self._recognizer.create_stream()
                        self._fed_bytes = len(payload)
                        self._latest_text = ""
                        txt = self._decode_chunk_locked(payload)
                    if self.on_partial is not None:
                        self.on_partial(sid, txt, False)
                elif cmd == "delta":
                    with self._lock:
                        if sid != self._stream_id or self._stream is None:
                            continue
                        prev = self._latest_text
                        txt = self._decode_chunk_locked(payload)
                    if txt != prev and self.on_partial is not None:
                        self.on_partial(sid, txt, False)
            except Exception:
                pass

    def on_vad_start(self, stream_id: str, initial_pcm16: bytes) -> None:
        if not self.available:
            return
        with self._lock:
            self._fed_bytes = len(initial_pcm16)
        self._q.put(("start", stream_id, bytes(initial_pcm16)))

    def on_vad_speech(self, stream_id: str, full_pcm16: bytes) -> None:
        if not self.available:
            return
        with self._lock:
            fed = self._fed_bytes
            # Push every ~80ms (2,560 bytes) of newly captured VAD audio for smooth streaming captions!
            if len(full_pcm16) - fed < 2560:
                return
            delta = bytes(full_pcm16[fed:])
            self._fed_bytes = len(full_pcm16)
        self._q.put(("delta", stream_id, delta))

    def finalize_utterance(self, stream_id: str, final_pcm16: bytes) -> str:
        """Finalize streaming ASR at EOT (`~3-8ms` since prefix was already decoded during speech!)."""
        if not self.available:
            return ""
        with self._lock:
            if stream_id != self._stream_id or self._stream is None:
                st = self._recognizer.create_stream()
                arr = np.frombuffer(final_pcm16[: (len(final_pcm16) // 2) * 2], dtype="<i2").astype(np.float32) / 32768.0
                st.accept_waveform(SR_16K, arr)
                st.accept_waveform(SR_16K, np.zeros(4800, dtype=np.float32))
                st.input_finished()
                while self._recognizer.is_ready(st):
                    self._recognizer.decode_stream(st)
                txt = str(self._recognizer.get_result(st) or "").strip()
            else:
                if len(final_pcm16) > self._fed_bytes:
                    self._decode_chunk_locked(final_pcm16[self._fed_bytes :])
                    self._fed_bytes = len(final_pcm16)
                self._stream.accept_waveform(SR_16K, np.zeros(4800, dtype=np.float32))
                self._stream.input_finished()
                while self._recognizer.is_ready(self._stream):
                    self._recognizer.decode_stream(self._stream)
                txt = str(self._recognizer.get_result(self._stream) or "").strip()
                self._latest_text = txt
                self._stream = None
            self._final_cache[stream_id] = txt
            if len(self._final_cache) > 64:
                self._final_cache.pop(next(iter(self._final_cache)))
        if self.on_partial is not None:
            self.on_partial(stream_id, txt, True)
        return txt
